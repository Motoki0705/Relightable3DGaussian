"""Measure direct sunlight on the S1 court-plane and shadow probes."""

import os

import torch

from .court import court_matrix, interior_court_points, profile_distances, shadow_interval, transform_points
from .fit import STAGE_STEPS, hemisphere_for
from .run_state import Measurement, digest, publish_json, read_checkpoint, restore_model
from .visibility import TraceScene, VisibilityCache, cache_key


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


def sample_closed_ground(points, visibility):
    indices = (visibility < 0.9).nonzero().flatten()
    if len(indices) > 2048:
        offsets = torch.arange(2048, device=indices.device) * len(indices) // 2048
        indices = indices[offsets]
    return points[indices]


def blocker_groups(model, plan, matrix, tracer, failed, args, payload, measure):
    """Re-trace closed receivers by height to locate independently blocking strata."""
    metric = transform_points(model.get_xyz, torch.linalg.inv(matrix))
    height = metric[:, 2]
    uncertainty = plan["ground_alignment_q95_m"]
    post_height = plan["net"]["post_height_m"] + uncertainty
    upper_half = plan["weather_box"]["maximum_m"][2] / 2
    masks = (
        ("near_floor", height <= uncertainty),
        ("through_post_height", (height > uncertainty) & (height <= post_height)),
        ("above_posts", (height > post_height) & (height <= upper_half)),
        ("upper_weather_box", height > upper_half),
    )
    common = (payload["units_per_metre"], payload["ray_bias_m"], payload["ray_near_m"])
    sigma = model.get_scaling.amax(-1) / common[0]
    alpha = model.get_opacity[:, 0]
    stats = {}
    for label, mask in masks:
        inside = tracer.caster_mask & mask
        if not inside.any():
            stats[label] = {"casters": 0}
            continue
        sub = TraceScene(model, *common, plan, diagnostic_mask=mask)
        measure.guard()
        stats[label] = {
            "casters": len(sub.caster_points),
            "centre_x_m": distribution(metric[inside, 0].float()),
            "centre_y_m": distribution(metric[inside, 1].float()),
            "centre_height_m": distribution(height[inside].float()),
            "sigma_max_m": distribution(sigma[inside]),
            "opacity": distribution(alpha[inside]),
            "closed_ground_probes": {
                light_id: {
                    "count": len(points),
                    "fraction_still_below_0_9": float(
                        (light_visibility(points, *disks, sub, args.chunk, measure.guard) < 0.9).float().mean()
                    ),
                }
                for light_id, (points, disks) in failed.items()
            },
        }
        del sub
    return stats


@torch.no_grad()
def probe(args, payload, gpu):
    if payload["profile"] != "production":
        raise ValueError("The direct-sun qualification requires the production B00 request")
    measure = Measurement(gpu, "direct-sun", args.output)
    state = read_checkpoint(args.checkpoint)
    if (state["stage"] != "material" or state["step"] != STAGE_STEPS["material"]
            or state["identity"]["scene_sha256"] != payload["scene_sha256"]
            or state["identity"]["train_ids"] != payload["train_ids"]):
        raise ValueError("Direct-sun qualification requires the completed matching material checkpoint")
    model = restore_model(state)
    frozen = state["frozen_sha256"]
    identity = hemisphere_for(model, payload, frozen)
    if state["identity"]["hemisphere_key"] != cache_key(identity):
        raise ValueError("Direct-sun qualification and material visibility identities differ")
    del state
    VisibilityCache(args.cache, identity)
    plan = payload["receiver_plan"]
    tracer = TraceScene(model, identity["units_per_metre"], identity["bias_m"], identity["near_m"],
                        identity["caster_plan"])
    matrix = court_matrix(plan, tracer.points)
    selected = {row["light_id"]: row for row in payload["render"]
                if row["camera"]["base_sample_id"] in payload["direct_sun_ids"]}
    angle_pairs = {(row["light"]["azimuth_deg"], row["light"]["elevation_deg"]) for row in selected.values()}
    if len(selected) != 8 or angle_pairs != {(a, e) for a in (0, 90, 180, 270) for e in (45, 75)}:
        raise ValueError("Direct-sun qualification needs the eight fixed light assignments")
    results, failed = {}, {}
    for light_id, row in selected.items():
        light = row["light"]
        sun = matrix.new_tensor(light["direction_to_sun_in_court"], dtype=torch.float32)
        directions = matrix.new_tensor(light["disk_samples"]["directions_in_nht_scene"], dtype=torch.float32)
        weights = directions.new_tensor(light["disk_samples"]["weights_sr"])
        if (directions.shape != (16, 3) or weights.shape != (16,) or not (weights > 0).all()
                or not torch.allclose(directions.norm(dim=-1), directions.new_ones(16), atol=2e-6, rtol=0)):
            raise ValueError(f"Invalid shared solar disk quadrature for {light_id}")
        disks = (directions, weights / weights.sum())
        interior = interior_court_points(plan, matrix, sun)
        visibility = light_visibility(interior, *disks, tracer, args.chunk, measure.guard)
        ground = distribution(visibility)
        profiles, shadows = net_and_post_profiles(plan, matrix, sun, disks, tracer, args, measure)
        perpendicular = light["azimuth_deg"] in (90, 270)
        ground_passed = ground["p50"] >= 0.9
        passed = ground_passed and (not perpendicular or all(shadows.values()))
        if not passed:
            closed = sample_closed_ground(interior, visibility)
            if len(closed):
                failed[light_id] = (closed, disks)
        results[light_id] = {
            "base_sample_id": row["camera"]["base_sample_id"],
            "interior_visibility": ground,
            "fraction_interior_visibility_ge_0_9": float((visibility >= 0.9).float().mean()),
            "ground_passed": ground_passed, "shadow_gate_applied": perpendicular,
            "shadow_checks": shadows, "profiles": profiles, "passed": passed,
        }
        print(f"{light_id}: floor p50={ground['p50']:.5f}, shadows={shadows}, passed={passed}", flush=True)

    passed = all(r["passed"] for r in results.values())
    decision = {
        "schema": "r3dg_direct_sun_v1", "passed": passed,
        "request_sha256": digest(args.request), "checkpoint_sha256": digest(args.checkpoint),
        "receiver_plan_sha256": payload["receiver_plan_sha256"], "frozen_sha256": frozen,
        "fork_commit": os.environ["S2_FORK_COMMIT"], "gaussians": len(tracer.points),
        "caster_gaussians": len(tracer.caster_points), "lights": results,
        "height_group_diagnostics": (
            {} if passed else blocker_groups(model, plan, matrix, tracer, failed, args, payload, measure)
        ),
    }
    path = args.output / "direct-sun.json"
    publish_json(path, decision)
    measure.finish(len(tracer.points), caster_gaussians=len(tracer.caster_points),
                   gate_sha256=digest(path), passed=decision["passed"])
