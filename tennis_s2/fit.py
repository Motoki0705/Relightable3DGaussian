"""Two training stages using the public R3DG losses and rasterizer."""

import random
import time

import numpy as np
import torch

from gaussian_renderer import render_fn_dict
from scene.gaussian_model import GaussianModel

from .data import capture_camera, read_captures, seed_points
from .run_state import (Measurement, checkpoint_path, digest, ensure_sunlight_gate, freeze_model, make_env, publish_json, read_checkpoint,
                        restore_model, restore_rng, save_checkpoint, seed_rng)
from .settings import STAGE_STEPS, options
from .visibility import VisibilityCache, cache_key, frozen_digest, hemisphere_identity


HEMISPHERE_SAMPLES = 64


class Pipeline:
    debug = False
    compute_cov3D_python = False
    compute_SHs_python = False


def hemisphere_for(model, payload, digest):
    plan = payload.get("receiver_plan")
    return hemisphere_identity(model, HEMISPHERE_SAMPLES, digest, payload["units_per_metre"],
                               payload["ray_bias_m"], payload["ray_near_m"],
                               {name: plan[name] for name in ("weather_box", "nht_from_reference_court")}
                               if plan is not None else None)


def update_density(model, result, opt, step, extent, measurement):
    with torch.no_grad():
        if step >= opt.densify_until_iter:
            return
        visible = result["visibility_filter"]
        model.add_densification_stats(result["viewspace_points"], visible, result["weights"])
        model.max_radii2D[visible] = torch.maximum(model.max_radii2D[visible], result["radii"][visible])
        if step > opt.densify_from_iter and step % opt.densification_interval == 0:
            threshold = 20 if step > opt.opacity_reset_interval else None
            measurement.record_density(step, "before", len(model.get_xyz))
            model.densify_and_prune(opt.densify_grad_threshold, 0.005, extent, threshold,
                                    opt.densify_grad_normal_threshold)
            measurement.record_density(step, "after", len(model.get_xyz))
        if step % opt.opacity_reset_interval == 0:
            model.reset_opacity()


def fit(args, payload, gpu):
    if args.screen_gradients_only and (
        args.stage != "geometry" or payload["profile"] != "production" or args.smoke or args.seed != 42
    ):
        raise ValueError("Screen-gradient-only fitting requires B00 production geometry with seed 42")
    train_ids = payload["train_ids"]
    split, extent = read_captures(payload["scene_root"], train_ids)
    captures = split["train"]
    material = args.stage == "material"
    density = "screen-only" if args.screen_gradients_only else args.density_diagnostic
    opt = options(args.stage, density)
    identity = {
        "scene_sha256": payload["scene_sha256"], "train_ids": train_ids,
        "seed": args.seed, "optimization": vars(opt),
        "brdf_chunk": args.chunk if material else None, "hemisphere_key": None,
    }
    if not 0 < args.stop_after <= opt.iterations or args.save_every < 1:
        raise ValueError("Invalid training interval")
    if args.density_diagnostic is not None and (args.stop_after > 6000 or args.seed != 42):
        raise ValueError("The B00 density diagnostic uses seed 42 and at most 6,000 updates")
    if args.resume and args.initialize_from:
        raise ValueError("Choose a same-stage resume or a stage initialization")
    if bool(args.initialize_from) != (material and not args.resume):
        raise ValueError("New material training needs a geometry checkpoint")
    measurement = Measurement(gpu, args.stage, args.output)
    seed_rng(args.seed)
    source = args.resume or args.initialize_from
    state = read_checkpoint(source) if source is not None else None
    if state is not None:
        if state["identity"]["scene_sha256"] != identity["scene_sha256"]:
            raise ValueError("Checkpoint and capture scene differ")
        if material and payload["profile"] == "production" and not args.smoke:
            ensure_sunlight_gate(args.sunlight_gate, payload, state["frozen_sha256"])
        if args.resume and state["stage"] != args.stage:
            raise ValueError("Cannot resume a different stage")
        if args.initialize_from and (state["stage"] != "geometry" or
                                     state["identity"]["train_ids"] != train_ids or
                                     state["identity"]["seed"] != args.seed or
                                     (not args.smoke and state["step"] != STAGE_STEPS["geometry"])):
            raise ValueError("Incompatible geometry initialization")
        model = restore_model(state, to_material=bool(args.initialize_from), opt=opt, resume=bool(args.resume))
    else:
        model = GaussianModel(3)
        model.create_from_pcd(seed_points(payload["scene_root"]), extent)

    if not args.resume:
        model.training_setup(opt)

    frozen = None
    env = None
    params = {}
    if material:
        freeze_model(model)
        frozen = frozen_digest(model)
        hemisphere = VisibilityCache(args.cache, hemisphere_for(model, payload, frozen))
        identity["hemisphere_key"] = cache_key(hemisphere.identity)
        env = make_env(opt, state if args.resume else None, train=True)
        params.update(env_light=env, hemisphere_cache=hemisphere, brdf_chunk=args.chunk, freeze_geometry=True)

    first = 0
    remaining = []
    if args.resume:
        if state["identity"] != identity:
            raise ValueError("Same-stage resume requires the original settings")
        first = state["step"]
        remaining = state["remaining_cameras"]
        if len(remaining) != len(set(remaining)) or not set(remaining) <= set(train_ids):
            raise ValueError("Invalid remaining camera order in checkpoint")
        restore_rng(state["rng"])
    if first >= args.stop_after:
        raise ValueError("The stop step must follow the checkpoint")
    if args.expected_start_step is not None and first != args.expected_start_step:
        raise ValueError(f"Expected previous step {args.expected_start_step}, found {first}")
    if not material:
        publish_json(args.output / "geometry-settings.json", {
            "identity": identity, "first_step": first + 1,
            "stop_after": args.stop_after, "cameras_extent": extent,
        })
        measurement.record_density(first, "initial", len(model.get_xyz))
    background = torch.zeros(3, device="cuda")
    render = render_fn_dict["neilf" if material else "render"]
    pipeline = Pipeline()

    for step in range(first + 1, args.stop_after + 1):
        measurement.guard()
        start = time.perf_counter()
        if not remaining:
            remaining = list(train_ids)
        uid = remaining.pop(random.randrange(len(remaining)))
        camera = capture_camera(captures[uid])
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        if not material:
            model.update_learning_rate(step)
            if step % 1000 == 0:
                model.oneupSHdegree()
        result = render(camera, model, pipeline, background, opt=opt, is_training=True,
                        dict_params=params, iteration=step)
        loss = result["loss"]
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Nonfinite {args.stage} loss at step {step}")
        loss.backward()
        if not material:
            update_density(model, result, opt, step, extent, measurement)
        model.step()
        if env is not None:
            env.step()
        end.record()
        end.synchronize()
        measurement.cuda_seconds.append(begin.elapsed_time(end) / 1000)
        measurement.step_seconds.append(time.perf_counter() - start)
        print(f"{args.stage} step={step} capture={uid} loss={result['tb_dict']['loss']:.8g}", flush=True)
        del result, loss, camera

        if step % args.save_every == 0 or step == args.stop_after:
            if material and frozen_digest(model) != frozen:
                raise RuntimeError("Material optimization changed the frozen geometry")
            path = checkpoint_path(args.output, args.stage, step)
            save_checkpoint(path, model, env, args.stage, step, identity, remaining)
            if step == opt.iterations:
                model.save_ply(str(args.output / f"{args.stage}-{step:06d}.ply"))

    steady = measurement.step_seconds[1:] or measurement.step_seconds
    ply = path.with_suffix(".ply")
    measurement.finish(
        len(model.get_xyz), first_step=first + 1, last_step=args.stop_after, frozen_sha256=frozen_digest(model),
        steady_median_seconds_per_step=float(np.median(steady)), checkpoint=str(path),
        checkpoint_sha256=digest(path), input_checkpoint_sha256=digest(source) if source else None,
        point_cloud_sha256=digest(ply) if ply.is_file() else None,
        cameras_extent=extent,
        split_counts={name: len(rows) for name, rows in split.items()}, train_views=len(train_ids),
    )
