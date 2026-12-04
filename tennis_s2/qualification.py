"""Collect georeferenced direct-sun and captured-view evidence before material fitting."""

import os

import numpy as np
import torch

from bvh import RayTracer
from gaussian_renderer.render import render_view

from .court import court_matrix, interior_court_points, profile_distances, shadow_interval, transform_points
from .data import make_camera, read_captures
from .fit import Pipeline, STAGE_STEPS, hemisphere_for, options
from .run_state import Measurement, digest, publish_json, read_checkpoint, restore_model, seed_rng
from .visibility import TraceScene, VisibilityCache


def light_visibility(points, directions, weights, tracer, chunk, guard):
    out = []
    for part in points.split(chunk):
        guard()
        origins = part[:, None].expand(-1, len(directions), -1)
        rays = directions[None].expand_as(origins)
        out.append(tracer.trace(origins, rays)[..., 0] @ weights)
    return torch.cat(out)


def distribution(values):
    quantiles = values.quantile(values.new_tensor([0.01, 0.1, 0.5, 0.9, 0.99])).tolist()
    return {"count": len(values), **dict(zip(("p01", "p10", "p50", "p90", "p99"), quantiles, strict=True))}


def net_and_post_profiles(plan, matrix, sun, disks, tracer, args, measure):
    rows = []
    for x, height in plan["net"]["profile"]:
        offsets, shadow, length = profile_distances(height, sun, matrix.device)
        xy = offsets[:, None] * shadow + offsets.new_tensor([x, 0.0])
        ground = transform_points(torch.column_stack((xy, offsets.new_zeros(len(xy)))), matrix).float()
        values = light_visibility(ground, *disks, tracer, args.chunk, measure.guard)
        rows.append({
            "net_x_m": x, "net_height_m": height, "expected_length_m": length,
            "shadow_unit_xy": shadow.tolist(), "distance_m": offsets.tolist(), "visibility": values.tolist(),
            **shadow_interval(offsets.tolist(), values.tolist(), length, plan["ground_alignment_q95_m"]),
        })
    post_x = plan["net"]["post_x_m"]
    return rows, {
        "net_midpoint": any(r["passed"] for r in rows if r["net_x_m"] == 0),
        "negative_x_post": any(r["passed"] for r in rows if r["net_x_m"] < -post_x / 2
                               and r["net_height_m"] == plan["net"]["post_height_m"]),
        "positive_x_post": any(r["passed"] for r in rows if r["net_x_m"] > post_x / 2
                               and r["net_height_m"] == plan["net"]["post_height_m"]),
    }


def first_hits(points, direction, tracer, chunk, guard):
    hits = []
    for part in points.split(chunk):
        guard()
        hits.append(tracer.tracer.trace_first_hit(
            part, direction.expand_as(part), tracer.caster_points, tracer.inverse_cov,
            tracer.opacity, tracer.caster_normals, origin_offset=tracer.bias,
            min_distance=tracer.near,
        ))
    return torch.cat(hits)


def capture_evidence(model, ids, scene_root, train_ids, guard):
    if not len(ids):
        return model.get_xyz.new_zeros(0), ids.new_zeros(0)
    split, _ = read_captures(scene_root, train_ids)
    background = model.get_xyz.new_zeros(3)
    maximum = background.new_zeros(len(ids))
    best_view = ids.new_full((len(ids),), -1)
    pipe = Pipeline()
    for index, capture_id in enumerate(train_ids):
        guard()
        info = split["train"][capture_id]
        intrinsic = [[info.fx, 0, info.cx], [0, info.fy, info.cy], [0, 0, 1]]
        camera = make_camera(info.width, info.height, intrinsic, info.R.T, info.T, capture_id, info.uid)
        image = render_view(camera, model, pipe, background, 1.0, None,
                            computer_pseudo_normal=False, max_pixel_weight=True)
        weights = image["weights"][ids, 0]
        best_view = torch.where(weights > maximum, index, best_view)
        maximum = torch.maximum(weights, maximum)
        del image, camera
    return maximum, best_view


@torch.no_grad()
def verify_observation_kernels():
    # The back Gaussian has the wider bounding box. The first hit is by ray depth,
    # regardless of BVH ordering. The near-plane Gaussian and the missed ray test -1.
    points = torch.tensor([[0, 0, 2], [0, 0, 1], [0, 0, 0.008]], dtype=torch.float32, device="cuda")
    scales = points.new_tensor([[0.04, 0.04, 0.5], [0.04, 0.04, 0.02], [0.04, 0.04, 0.001]])
    rotations = points.new_zeros((3, 4))
    rotations[:, 0] = 1
    covariance = points.new_zeros((3, 6))
    covariance[:, [0, 3, 5]] = scales.reciprocal().square()
    normals = points.new_tensor([[0, 0, -1]]).expand_as(points).contiguous()
    opacity = points.new_full((3,), 0.6)
    origins = points.new_tensor([[0.01, 0.01, 0], [0.5, 0.5, 0]])
    directions = points.new_tensor([[0, 0, 1]]).expand_as(origins).contiguous()
    raytracer = RayTracer(points, scales, rotations)
    hit = raytracer.trace_first_hit(origins, directions, points, covariance, opacity, normals,
                                    origin_offset=0.005, min_distance=0.005)
    if hit.tolist() != [1, -1]:
        raise RuntimeError(f"Unexpected analytic first hits: {hit.tolist()}")

    # Compare both raster modes on the existing court fixture and camera.
    from .fixture import geometry
    seed_rng(42)
    model = geometry()
    state = make_camera(96, 74, [[101, 0, 46.25], [0, 94, 35.75], [0, 0, 1]],
                        np.diag([1, -1, -1]), [0, 0, 5], "observation-fixture")
    inputs = (state, model, Pipeline(), points.new_zeros(3), 1.0, None)
    total = render_view(*inputs, computer_pseudo_normal=False)
    peak = render_view(*inputs, computer_pseudo_normal=False, max_pixel_weight=True)
    torch.testing.assert_close(total["render"], peak["render"], atol=0, rtol=0)
    weights = peak["weights"]
    if (not ((weights >= 0) & (weights <= 1)).all() or not (weights > 0).any()
            or (weights > total["weights"] + 1e-5).any() or not (total["weights"] > 1).any()):
        raise RuntimeError("The diagnostic renderer must return per-pixel maxima")
    return {"first_hits": hit.tolist(), "rgb_exact": True, "max_pixel_weight": float(weights.max())}


@torch.no_grad()
def probe(args, payload, gpu):
    if payload["profile"] != "production":
        raise ValueError("The direct-sun measurements require the production B00 request")
    measure = Measurement(gpu, "direct-sun-trace", args.output)
    native_fixture = verify_observation_kernels()
    state = read_checkpoint(args.checkpoint)
    if (state["stage"] != "geometry" or state["step"] != STAGE_STEPS["geometry"]
            or state["identity"]["scene_sha256"] != payload["scene_sha256"]
            or state["identity"]["train_ids"] != payload["train_ids"]
            or state["identity"]["optimization"] != vars(options("geometry"))):
        raise ValueError("Direct-sun measurement requires the completed matching geometry checkpoint")
    model = restore_model(state)
    frozen = state["frozen_sha256"]
    identity = hemisphere_for(model, payload, frozen)
    del state
    VisibilityCache(args.cache, identity)
    plan = payload["receiver_plan"]
    tracer = TraceScene(model, identity["units_per_metre"], identity["bias_m"], identity["near_m"], plan)
    caster_ids = tracer.caster_mask.nonzero().flatten()
    if tracer.tracer is None:
        raise ValueError("The weather box contains no B00 caster centres")
    matrix = court_matrix(plan, tracer.points)
    inverse = torch.linalg.inv(matrix)
    selected = [row for row in payload["render"] if row["camera"]["base_sample_id"] in payload["direct_sun_ids"]]
    angle_pairs = {(row["light"]["azimuth_deg"], row["light"]["elevation_deg"]) for row in selected}
    if len(selected) != 8 or angle_pairs != {(a, e) for a in (0, 90, 180, 270) for e in (45, 75)}:
        raise ValueError("Direct-sun measurement needs the eight fixed light assignments")

    traces = {}
    lights = []
    for index, row in enumerate(selected):
        light_id, light = row["light_id"], row["light"]
        sun = tracer.points.new_tensor(light["direction_to_sun_in_court"])
        center = tracer.points.new_tensor(light["direction_to_sun_in_nht_scene"])
        directions = tracer.points.new_tensor(light["disk_samples"]["directions_in_nht_scene"])
        weights = directions.new_tensor(light["disk_samples"]["weights_sr"])
        if (directions.shape != (16, 3) or weights.shape != (16,) or not (weights > 0).all()
                or not torch.allclose(directions.norm(dim=-1), directions.new_ones(16), atol=2e-6, rtol=0)
                or not torch.allclose(center.norm(), center.new_ones(()), atol=2e-6, rtol=0)):
            raise ValueError(f"Invalid solar directions or disk quadrature for {light_id}")
        disks = directions, weights / weights.sum()
        interior = interior_court_points(plan, matrix, sun)
        vis = light_visibility(interior, *disks, tracer, args.chunk, measure.guard)
        blocked = (vis < 0.5).nonzero().flatten()
        full_hits = caster_ids.new_full((len(interior),), -1)
        if len(blocked):
            hits = first_hits(interior[blocked], center, tracer, args.chunk, measure.guard)
            attributed = hits >= 0
            full_hits[blocked[attributed]] = caster_ids[hits[attributed].long()]
        traces[f"visibility_{index}"] = vis.cpu().numpy()
        traces[f"first_hit_{index}"] = full_hits.cpu().numpy()
        traces[f"floor_xy_m_{index}"] = transform_points(interior, inverse)[:, :2].float().cpu().numpy()
        profiles, shadows = net_and_post_profiles(plan, matrix, sun, disks, tracer, args, measure)
        lights.append({
            "light_id": light_id, "base_sample_id": row["camera"]["base_sample_id"],
            "azimuth_deg": light["azimuth_deg"], "elevation_deg": light["elevation_deg"],
            "interior_visibility": distribution(vis), "shadow_checks": shadows, "profiles": profiles,
        })
        print(f"{light_id}: {len(blocked)} blocked / {len(interior)} receivers", flush=True)

    observed = np.unique(np.concatenate([traces[f"first_hit_{i}"] for i in range(len(lights))]))
    observed = observed[observed >= 0]
    ids = torch.as_tensor(observed, device=model.get_xyz.device)
    caster_count = len(caster_ids)
    del tracer, caster_ids
    maximum, view_index = capture_evidence(model, ids, payload["scene_root"], payload["train_ids"], measure.guard)
    traces.update(
        gaussian_id=observed,
        center_m=transform_points(model.get_xyz[ids], inverse).cpu().numpy(),
        opacity=model.get_opacity[ids, 0].cpu().numpy(),
        sigma_max_m=(model.get_scaling[ids].amax(-1) / payload["units_per_metre"]).cpu().numpy(),
        max_pixel_weight=maximum.cpu().numpy(),
        max_capture_index=view_index.cpu().numpy(),
    )
    path = args.output / "direct-sun-trace.npz"
    temp = args.output / ".direct-sun-trace.npz"
    np.savez_compressed(temp, **traces)
    temp.replace(path)
    receipt = args.output / "direct-sun-trace.json"
    publish_json(receipt, {
        "schema": "r3dg_direct_sun_trace_v2",
        "trace_sha256": digest(path), "request_sha256": digest(args.request),
        "checkpoint_sha256": digest(args.checkpoint), "frozen_sha256": frozen,
        "receiver_plan_sha256": payload["receiver_plan_sha256"], "fork_commit": os.environ["S2_FORK_COMMIT"],
        "gaussians": len(model.get_xyz), "caster_gaussians": caster_count,
        "capture_ids": payload["train_ids"], "native_fixture": native_fixture, "lights": lights,
    })
    measure.finish(len(model.get_xyz), caster_gaussians=caster_count,
                   trace_sha256=digest(path), receipt_sha256=digest(receipt))
