"""Small analytic post, panel, full-K camera and checkpoint smoke fixture."""

import json
import math

import numpy as np
import torch

from gaussian_renderer import render_fn_dict
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud

from .data import make_camera
from .fit import Pipeline, hemisphere_for, options
from .lighting import Sky, prepare_sun
from .render import image_tensor, render_params
from .run_state import (Measurement, make_env, read_checkpoint, restore_model, restore_rng,
                        save_checkpoint, seed_rng)
from .visibility import TraceScene, frozen_digest, populate


def geometry():
    x, y = np.meshgrid(np.linspace(-2, 2, 39), np.linspace(-1.2, 1.2, 23))
    ground = np.stack((x.ravel(), y.ravel(), np.zeros(x.size)), axis=-1)
    z = np.linspace(0.025, 1, 40)
    post = np.stack((np.zeros_like(z), np.zeros_like(z), z), axis=-1)
    y_panel = np.linspace(0.58, 0.82, 13)
    panel = np.stack((np.full_like(y_panel, 0.60), y_panel, np.full_like(y_panel, 0.25)), axis=-1)
    points = np.concatenate((ground, post, panel))
    normals = np.tile([0, 0, 1.0], (len(points), 1))
    normals[len(ground):, 2] = -1  # Both light directions see the two blocker surfaces.
    cloud = BasicPointCloud(points=points, colors=np.full_like(points, 0.5), normals=normals)
    model = GaussianModel(3)
    model.create_from_pcd(cloud, 3.0)
    sigmas = ([0.07, 0.07, 0.008], [0.025, 0.025, 0.022], [0.015, 0.018, 0.006])
    with torch.no_grad():
        start = 0
        for sigma, end in zip(sigmas, (len(ground), len(ground) + len(post), len(points))):
            model._scaling[start:end] = torch.tensor(sigma, device="cuda").log()
            start = end
        model._opacity[:] = math.log(0.94 / 0.06)
    model.training_setup(options("geometry"))
    return model


def trace_fixture(tracer, recipes, expected_shadow_length):
    entries = []
    for sign, recipe in zip((1, -1), recipes, strict=True):
        dirs = torch.tensor(recipe["disk_samples"]["directions_in_nht_scene"],
                            dtype=torch.float32, device="cuda")
        distance = torch.linspace(0.7, 1.32, 125, device="cuda")
        zero = torch.zeros_like(distance)
        ground = torch.stack((-sign * distance, zero, zero), dim=-1)
        samples = dirs[None].expand(len(ground), -1, -1)
        visibility = tracer.trace(ground[:, None].expand_as(samples), samples)[..., 0]
        blocked = visibility < 0.5
        if not blocked[0].all() or blocked[-1].any():
            raise RuntimeError("The post must shadow the near receiver and leave the far receiver lit")
        endpoint = [distance[blocked[:, column]].max().item() for column in range(len(dirs))]
        # A Gaussian post has a finite diameter and opacity support beyond its 1 m center.
        if any(not expected_shadow_length - 0.04 <= length <= expected_shadow_length + 0.11
               for length in endpoint):
            raise RuntimeError(f"Post shadow endpoint disagrees with the 45 degree projection: {endpoint}")

        panel = torch.tensor([[0.6 - sign * 0.25, 0.7, 0.0], [0.6 + sign * 0.25, 0.7, 0.0]],
                             dtype=torch.float32, device="cuda")
        dirs_by_receiver = dirs[None].expand(2, -1, -1)
        panel_visibility = tracer.trace(panel[:, None].expand_as(dirs_by_receiver), dirs_by_receiver)[..., 0]
        if not (panel_visibility[0] < 0.1).all() or not (panel_visibility[1] > 0.9).all():
            raise RuntimeError(f"Wrong visibility for the thin panel: {panel_visibility.tolist()}")
        entries.append(dict(sign=sign, expected_m=expected_shadow_length, endpoints_m=endpoint,
                            post_visibility=visibility[[0, -1]].tolist(), panel_visibility=panel_visibility.tolist()))
    return entries


def trace_weather_box(model, payload):
    box = {
        "reference_court": "court-000", "minimum_m": [-2.1, -1.3, -0.01],
        "maximum_m": [0.4, 1.3, 1.2],
    }
    plan = {"weather_box": box, "nht_from_reference_court": np.eye(4).tolist()}
    trace = TraceScene(model, payload["units_per_metre"], payload["ray_bias_m"], payload["ray_near_m"], plan)
    checks = []
    for sign, recipe in zip((1, -1), payload["fixtures"], strict=True):
        directions = trace.points.new_tensor(recipe["disk_samples"]["directions_in_nht_scene"])
        rays = directions[None].expand(2, -1, -1)
        probes = trace.points.new_tensor([[0.6 - sign * 0.25, 0.7, 0], [-sign * 0.8, 0, 0]])
        visibility = trace.trace(probes[:, None].expand_as(rays), rays)[..., 0]
        if not (visibility[0] > 0.9).all() or not (visibility[1] < 0.1).all():
            raise RuntimeError("The weather box must exclude panel casters and keep post casters")
        checks.append({"sign": sign, "outside_panel_visibility": visibility[0].tolist(),
                       "inside_post_visibility": visibility[1].tolist()})
    if len(trace.points) != len(model.get_xyz) or len(trace.caster_points) >= len(trace.points):
        raise RuntimeError("The weather box must restrict casters while retaining every receiver")
    return {"receivers": len(trace.points), "casters": len(trace.caster_points), "checks": checks}


def verify_brdf_chunks(camera, model, env, hemisphere, chunk):
    renderer = render_fn_dict["neilf"]
    black = torch.zeros(3, device="cuda")
    opt = options("material")
    count = len(model.get_xyz)
    model._visibility_tracing = hemisphere.tensor("visibility", 0, count)
    model._incident_dirs = hemisphere.tensor("directions", 0, count)
    model._incident_areas = hemisphere.tensor("areas", 0, count)
    parameters = (model._base_color, model._roughness, model._incidents_dc, env.env)
    full = renderer(camera, model, Pipeline(), black, opt=opt, is_training=True,
                    dict_params=dict(env_light=env, freeze_geometry=True))
    full_grads = torch.autograd.grad(full["loss"], parameters)
    chunked = renderer(camera, model, Pipeline(), black, opt=opt, is_training=True,
                       dict_params=render_params(hemisphere, min(chunk, 256), env))
    chunked_grads = torch.autograd.grad(chunked["loss"], parameters)
    torch.testing.assert_close(full["pbr"], chunked["pbr"], atol=2e-6, rtol=1e-5)
    for full_grad, chunked_grad in zip(full_grads, chunked_grads, strict=True):
        torch.testing.assert_close(full_grad, chunked_grad, atol=2e-6, rtol=1e-4)
    model._visibility_tracing = model._incident_dirs = model._incident_areas = None
    return (full["pbr"] - chunked["pbr"]).abs().max().item()


def material_step(camera, model, env, hemisphere, chunk):
    black = torch.zeros(3, device="cuda")
    params = render_params(hemisphere, chunk, env)
    out = render_fn_dict["neilf"](camera, model, Pipeline(), black,
                                  opt=options("material"), is_training=True, dict_params=params)
    out["loss"].backward()
    grads = [model._base_color.grad, model._roughness.grad, model._incidents_dc.grad, env.env.grad]
    if not all(g is not None and g.isfinite().all() and g.abs().max() > 0 for g in grads):
        raise RuntimeError("BRDF backward must reach albedo, roughness, local SH and global light")
    values = [float(g.abs().max()) for g in grads]
    model.step()
    env.step()
    return values


def fixture(args, payload, gpu):
    measure = Measurement(gpu, "fixture", args.output)
    seed_rng(42)
    original = geometry()
    trace = TraceScene(original, payload["units_per_metre"], payload["ray_bias_m"], payload["ray_near_m"])
    shadows = trace_fixture(trace, payload["fixtures"], payload["expected_shadow_m"])
    weather_box = trace_weather_box(original, payload)

    ident = hemisphere_for(original, payload, frozen_digest(original))
    hemisphere = populate(args.cache, original, ident, args.chunk, measure.guard, trace)
    geometry_path = args.output / "fixture-geometry.pt"
    save_checkpoint(geometry_path, original, None, "geometry", 0, {"fixture": True}, [])
    state = read_checkpoint(geometry_path)
    opt = options("material")
    model = restore_model(state, to_material=True)
    model.training_setup(opt)
    env = make_env(opt, train=True)
    w, h = 96, 74
    # Check the raster viewport and its distinct noncentral focal lengths and principal point.
    fx, fy, cx, cy = 101.0, 94.0, 46.25, 35.75
    K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    camera = make_camera(w, h, K, np.diag([1, -1, -1]), [0, 0, 5], "fixture",
                         rgb=torch.full((3, h, w), 0.41, device="cuda"))
    point = torch.tensor([0.35, -0.2, 0.75, 1], device="cuda")
    clip = point @ camera.full_proj_transform
    pixels = ((clip[:2] / clip[3] + 1) * point.new_tensor([w, h]) - 1) / 2
    torch.testing.assert_close(pixels, point.new_tensor([54.567647, 40.173529]), atol=2e-5, rtol=0)

    chunk_error = verify_brdf_chunks(camera, model, env, hemisphere, args.chunk)
    gradients = material_step(camera, model, env, hemisphere, args.chunk)
    resume_path = args.output / "fixture-material.pt"
    save_checkpoint(resume_path, model, env, "material", 1, {"fixture": True}, ["held-out"])
    material_step(camera, model, env, hemisphere, args.chunk)
    saved = read_checkpoint(resume_path)
    restored = restore_model(saved, opt=opt, resume=True)
    restored_env = make_env(opt, saved, train=True)
    restore_rng(saved["rng"])
    material_step(camera, restored, restored_env, hemisphere, args.chunk)
    torch.testing.assert_close(model._base_color, restored._base_color, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(model._roughness, restored._roughness, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(env.env, restored_env.env, atol=1e-6, rtol=1e-5)
    if frozen_digest(restored) != ident["frozen_sha256"]:
        raise RuntimeError("Fixture geometry changed during material fitting")

    with torch.no_grad():
        black = torch.zeros(3, device="cuda")
        renderer = render_fn_dict["neilf"]
        recipe = payload["fixtures"][0]
        sky = Sky(recipe)
        sky_out = renderer(camera, restored, Pipeline(), black,
                           dict_params=render_params(hemisphere, args.chunk, sky, new_lighting=True))
        sun = prepare_sun(args.cache, recipe, restored, hemisphere, args.chunk, measure.guard, trace)
        edited = renderer(camera, restored, Pipeline(), black,
                          dict_params=render_params(hemisphere, args.chunk, sky, new_lighting=True, sun=sun))
        sky_linear, linear = sky_out["pbr_env_linear"], edited["pbr_env_linear"]
        delta = linear - sky_linear
        if (not linear.isfinite().all() or linear.min() < 0 or delta.min() < -2e-6
                or delta.max() <= 0.05):
            raise RuntimeError("Solar compositing must add finite, positive linear radiance")
        np.savez(args.output / "fixture-linear.npz", linear_rgb=image_tensor(linear),
                 sky_linear=image_tensor(sky_linear), alpha=image_tensor(edited["opacity"]))
    (args.output / "fixture-checks.json").write_text(json.dumps({
        "post_and_panel": shadows, "noncentral_projected_pixel": pixels.tolist(),
        "weather_box": weather_box,
        "brdf_gradient_max": gradients, "max_direct_linear_increment": float(delta.max()),
        "chunked_brdf_max_abs_error": chunk_error,
        "same_stage_checkpoint": True, "geometry_sha256": ident["frozen_sha256"],
    }, indent=2) + "\n")
    measure.finish(len(restored.get_xyz), checkpoint=str(resume_path))
