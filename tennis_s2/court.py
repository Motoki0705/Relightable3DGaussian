"""The frozen court frame and its direct-sun measurement geometry."""

import numpy as np
import torch


def court_matrix(plan, like):
    matrix = torch.as_tensor(plan["nht_from_reference_court"], dtype=torch.float64, device=like.device)
    if (matrix.shape != (4, 4) or not torch.isfinite(matrix).all()
            or matrix[3].tolist() != [0, 0, 0, 1]):
        raise ValueError("Invalid court-to-scene transform")
    return matrix


def transform_points(points, matrix):
    return points.to(matrix.dtype) @ matrix[:3, :3].T + matrix[:3, 3]


def weather_box_mask(xyz, plan):
    matrix = court_matrix(plan, xyz)
    box = plan["weather_box"]
    bounds = matrix.new_tensor([box["minimum_m"], box["maximum_m"]])
    if (box["reference_court"] != "court-000" or bounds.shape != (2, 3)
            or not torch.isfinite(bounds).all() or not (bounds[1] > bounds[0]).all()):
        raise ValueError("Invalid shared weather box")
    metric = transform_points(xyz, torch.linalg.inv(matrix))
    return ((metric >= bounds[0]) & (metric <= bounds[1])).all(-1)


def interior_court_points(plan, matrix, sun):
    """Use the same grid, perimeter and net-shadow exclusion as the S1 probe."""
    axes = [torch.linspace(-n, n, int(2 * n / 0.035) + 1, device=matrix.device)
            for n in plan["playable_half_extent_m"]]
    xy = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 2)
    inside = (xy.abs() < xy.new_tensor(plan["playable_half_extent_m"]) - 1.0).all(-1)
    band = abs(sun[1] / sun[2]) * plan["net"]["post_height_m"] + plan["ground_alignment_q95_m"]
    xy = xy[inside & (xy[:, 1].abs() > band)]
    return transform_points(torch.column_stack((xy, xy.new_zeros(len(xy)))), matrix).float()


def profile_distances(height, sun, device):
    horizontal = sun[:2].norm()
    length = float(height * horizontal / sun[2])
    distance = torch.linspace(-0.6, length + 0.6, 161, device=device)
    return distance, -sun[:2] / horizontal, length


def shadow_interval(distances, visibility, expected_length, tolerance):
    """Measure the sub-0.5 segment at the predicted middle of the cast shadow."""
    distances = np.asarray(distances)
    blocked = np.asarray(visibility) < 0.5
    changes = np.flatnonzero(np.diff(np.r_[False, blocked, False]))
    all_intervals = [[float(distances[first]), float(distances[stop - 1])]
                     for first, stop in changes.reshape(-1, 2)]
    interval = next((pair for pair in all_intervals if pair[0] <= expected_length / 2 <= pair[1]), None)
    if interval is None:
        return {"interval_m": None, "intervals_m": all_intervals, "passed": False}
    start, end = interval
    return {
        "interval_m": interval,
        "intervals_m": all_intervals,
        "observed_length_m": float(end - start),
        "end_error_m": float(abs(end - expected_length)),
        "passed": bool(abs(start) <= tolerance and abs(end - expected_length) <= tolerance
                       and (start + end) / 2 > 0),
    }
