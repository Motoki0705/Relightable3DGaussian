"""Render a frozen checkpoint at exact synthetic cameras and lighting assignments."""

import json
import os
import time
from pathlib import Path
import re
import tempfile

import numpy as np
import torch

from gaussian_renderer import render_fn_dict
from utils.graphics_utils import srgb_to_rgb

from .data import render_camera
from .fit import Pipeline, STAGE_STEPS, hemisphere_for
from .lighting import Sky, prepare_sun
from .run_state import Measurement, digest, make_env, publish_json, read_checkpoint, restore_model
from .visibility import TraceScene, VisibilityCache, cache_key, populate


def render_params(hemisphere, chunk, env, **extra):
    return dict(hemisphere_cache=hemisphere, brdf_chunk=chunk, env_light=env,
                freeze_geometry=True, **extra)


def image_tensor(tensor):
    return tensor.permute(1, 2, 0).contiguous().cpu().numpy()


@torch.no_grad()
def bake(args, payload, gpu):
    measure = Measurement(gpu, "visibility", args.output)
    state = read_checkpoint(args.checkpoint)
    if state["stage"] != "geometry" or state["identity"]["scene_sha256"] != payload["scene_sha256"]:
        raise ValueError("Visibility bake requires the matching geometry checkpoint")
    if payload["profile"] == "production" and (
        state["step"] != STAGE_STEPS["geometry"]
        or state["identity"]["train_ids"] != payload["train_ids"]
    ):
        raise ValueError("Production visibility bake requires the completed geometry fit")
    model = restore_model(state)
    identity = hemisphere_for(model, payload, state["frozen_sha256"])
    del state
    tracer = TraceScene(model, identity["units_per_metre"], identity["bias_m"], identity["near_m"],
                        identity["caster_plan"])
    cache = populate(args.cache, model, identity, args.chunk, measure.guard, tracer)
    paths = sorted(cache.directory.iterdir())
    files = sum(f.stat().st_size for f in paths)
    measure.finish(len(model.get_xyz), directions=identity["samples"],
                   caster_gaussians=len(tracer.caster_points), frozen_sha256=identity["frozen_sha256"],
                   input_checkpoint_sha256=digest(args.checkpoint), visibility_bytes=files,
                   cache=str(cache.directory), cache_files_sha256={f.name: digest(f) for f in paths})


@torch.no_grad()
def render_scene(args, payload, gpu):
    measure = Measurement(gpu, "render", args.output)
    checkpoint_sha = digest(args.checkpoint)
    if payload["profile"] == "production":
        if args.smoke or args.sunlight_gate is None:
            raise ValueError("Production rendering requires a passed direct-sun qualification")
        gate = json.loads(args.sunlight_gate.read_text())
        if (gate["schema"] != "r3dg_direct_sun_v1" or gate["passed"] is not True
                or gate["checkpoint_sha256"] != checkpoint_sha
                or gate["receiver_plan_sha256"] != payload["receiver_plan_sha256"]):
            raise ValueError("Production rendering requires a passed gate for this checkpoint and court")
    state = read_checkpoint(args.checkpoint)
    if (state["stage"] != "material"
            or state["identity"]["scene_sha256"] != payload["scene_sha256"]
            or (not args.smoke and state["step"] != STAGE_STEPS["material"])):
        raise ValueError("Render requires the matching material checkpoint")
    model = restore_model(state)
    identity = hemisphere_for(model, payload, state["frozen_sha256"])
    if state["identity"]["hemisphere_key"] != cache_key(identity):
        raise ValueError("Material checkpoint and the active visibility cache schema differ")
    frozen = state["frozen_sha256"]
    env = make_env(None, state)
    del state
    hemisphere = VisibilityCache(args.cache, identity)
    tracer = TraceScene(model, identity["units_per_metre"], identity["bias_m"], identity["near_m"],
                        identity["caster_plan"])
    background = torch.zeros(3, device="cuda")
    render_neilf = render_fn_dict["neilf"]
    pipe = Pipeline()
    rows = payload["render"]
    ids = [row["camera"]["base_sample_id"] for row in rows]
    if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch("[a-f0-9]{64}", uid) for uid in ids):
        raise ValueError("Render rows need unique frozen sample IDs")

    args.output.mkdir(parents=True, exist_ok=True)
    run = {
        "schema": "r3dg_linear_render_v1",
        "request_sha256": digest(args.request),
        "checkpoint_sha256": checkpoint_sha,
        "frozen_sha256": frozen,
        "fork_commit": os.environ["S2_FORK_COMMIT"],
        "qa": args.qa,
    }
    summaries = []
    reused = 0
    for row in rows:
        camera = render_camera(row["camera"])
        uid = camera.image_name
        measure.guard()
        path = args.output / f"{uid}.npz"
        receipt_path = args.output / f"{uid}.json"
        try:
            entry = {"base_sample_id": uid, "file": path.name, "light_id": row["light_id"]}
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text())
                if receipt != {"run": run, "render": {**receipt["render"], **entry}}:
                    raise ValueError("Rendered view has a different receipt identity")
                if digest(path) != receipt["render"]["sha256"]:
                    raise ValueError("Rendered view does not match its receipt")
                summaries.append(receipt["render"])
                reused += 1
                continue
            start = time.perf_counter()
            sky = Sky(row["light"])
            sun = prepare_sun(args.cache, row["light"], model, hemisphere, args.chunk, measure.guard, tracer)
            edited_params = render_params(hemisphere, args.chunk, sky, new_lighting=True, sun=sun)
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            edited = render_neilf(camera, model, pipe, background, dict_params=edited_params)
            end.record()
            end.synchronize()
            measure.cuda_seconds.append(begin.elapsed_time(end) / 1000)
            linear = image_tensor(edited["pbr_env_linear"])
            arrays = {"linear_rgb": linear}
            if args.qa:
                sky_params = render_params(hemisphere, args.chunk, sky, new_lighting=True)
                original_params = render_params(hemisphere, args.chunk, env)
                sky_only = render_neilf(camera, model, pipe, background, dict_params=sky_params)
                original = render_neilf(camera, model, pipe, background, dict_params=original_params)
                arrays.update(
                    sky_linear=image_tensor(sky_only["pbr_env_linear"]),
                    learned_pbr_linear=image_tensor(original["pbr_env_linear"]),
                    sh_linear=image_tensor(srgb_to_rgb(original["render"].clamp(0, 1))),
                    base_color_linear=image_tensor(edited["base_color_linear"]),
                    alpha=image_tensor(edited["opacity"]),
                )
            if any(not np.isfinite(array).all() for array in arrays.values()):
                raise RuntimeError("Nonfinite rendered arrays")
            with tempfile.TemporaryDirectory(dir=args.output) as tmp_dir:
                temp = Path(tmp_dir) / path.name
                np.savez(temp, **arrays)
                temp.replace(path)
            entry.update(sha256=digest(path), sun_cache=sun.cache.directory.name)
            publish_json(receipt_path, {"run": run, "render": entry})
            summaries.append(entry)
            measure.step_seconds.append(time.perf_counter() - start)
            print(f"S2 rendered {uid} {row['light_id']}", flush=True)
        except Exception as exc:
            publish_json(args.output / "failed.json", {
                **run, "base_sample_id": uid, "light_id": row["light_id"], "error": str(exc),
            })
            raise

    (args.output / "failed.json").unlink(missing_ok=True)
    publish_json(args.output / "renders.json", {**run, "views": summaries})
    measure.finish(len(model.get_xyz), renders=len(rows), reused_views=reused,
                   sun_cache_keys=sorted({entry["sun_cache"] for entry in summaries}))
