"""FP32, disk-backed chunks for the fixed R3DG hemisphere and solar directions."""

import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import torch

from bvh import RayTracer
from scene.gaussian_model import sample_incident_rays

from .court import weather_box_mask


FROZEN_FIELDS = ("_xyz", "_rotation", "_scaling", "_normal", "_opacity", "_shs_dc", "_shs_rest")
SCHEMA = "r3dg_visibility_v3"


def frozen_digest(model):
    digest = hashlib.sha256()
    for name in FROZEN_FIELDS:
        array = getattr(model, name).detach().cpu().contiguous().numpy()
        digest.update(json.dumps((name, list(array.shape), str(array.dtype))).encode())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def cache_key(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()


class TraceScene:
    def __init__(self, model, units_per_metre, bias_m, near_m, caster_plan=None, *, diagnostic_mask=None):
        self.points = model.get_xyz.detach()
        self.normals = model.get_normal.detach()
        self.caster_mask = (slice(None) if caster_plan is None
                            else weather_box_mask(self.points, caster_plan))
        if diagnostic_mask is not None:
            self.caster_mask = self.caster_mask & diagnostic_mask
        self.caster_points = self.points[self.caster_mask]
        scales = model.get_scaling.detach()[self.caster_mask]
        rotations = model.get_rotation.detach()[self.caster_mask]
        self.caster_normals = self.normals[self.caster_mask]
        self.opacity = model.get_opacity[:, 0].detach()[self.caster_mask].contiguous()
        self.inverse_cov = model.get_inverse_covariance().detach()[self.caster_mask]
        self.bias = units_per_metre * bias_m
        self.near = units_per_metre * near_m
        self.tracer = RayTracer(self.caster_points, scales, rotations) if len(self.caster_points) else None

    def trace(self, origins, directions):
        if self.tracer is None:
            return origins.new_ones((*origins.shape[:-1], 1))
        return self.tracer.trace_visibility(
            origins, directions, self.caster_points, self.inverse_cov, self.opacity, self.caster_normals,
            origin_offset=self.bias, min_distance=self.near,
        )["visibility"]


def hemisphere_identity(model, count, geometry_digest, units, bias_m, near_m, caster_plan=None):
    return {
        "schema": SCHEMA, "kind": "fibonacci_hemisphere", "gaussians": len(model.get_xyz),
        "frozen_sha256": geometry_digest, "samples": count, "units_per_metre": units,
        "bias_m": bias_m, "near_m": near_m, "random_rotate": False,
        "caster_plan": caster_plan,
    }


def sun_identity(hemisphere, directions):
    return {
        **hemisphere, "kind": "solar_disk", "samples": len(directions),
        "directions_scene": directions,
    }


def cache_shapes(identity):
    dims = (identity["gaussians"], identity["samples"])
    shapes = {"visibility": (*dims, 1)}
    if identity["kind"] == "fibonacci_hemisphere":
        shapes.update(directions=(*dims, 3), areas=(*dims, 1))
    return shapes


class VisibilityCache:
    def __init__(self, root, identity):
        self.identity = identity
        self.directory = root / cache_key(identity)
        if json.loads((self.directory / "manifest.json").read_text()) != identity:
            raise ValueError(f"Visibility identity mismatch: {self.directory}")
        self.arrays = {}
        for name, shape in cache_shapes(identity).items():
            array = np.load(self.directory / f"{name}.npy", mmap_mode="c", allow_pickle=False)
            if array.shape != shape or array.dtype != np.float32:
                raise ValueError(f"Invalid visibility array: {self.directory}/{name}.npy")
            self.arrays[name] = array

    def tensor(self, name, start, end):
        return torch.from_numpy(self.arrays[name][start:end]).to("cuda")


@torch.no_grad()
def populate(root, model, identity, chunk_size, guard, trace_scene=None):
    target = root / cache_key(identity)
    if target.is_dir():
        return VisibilityCache(root, identity)
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")
    root.mkdir(parents=True, exist_ok=True)
    trace = trace_scene or TraceScene(
        model, identity["units_per_metre"], identity["bias_m"], identity["near_m"],
        identity["caster_plan"],
    )
    count = identity["samples"]
    sun_directions = None
    if identity["kind"] == "solar_disk":
        directions = np.asarray(identity["directions_scene"], dtype=np.float32)
        if (directions.shape != (count, 3) or count < 1 or not np.isfinite(directions).all()
                or not np.allclose(np.linalg.norm(directions, axis=1), 1, atol=2e-6, rtol=0)):
            raise ValueError("Solar samples must be finite unit directions")
        sun_directions = torch.from_numpy(directions).to("cuda")

    with tempfile.TemporaryDirectory(dir=root, prefix=".visibility-") as tmp:
        directory = Path(tmp)
        arrays = {
            name: np.lib.format.open_memmap(
                directory / f"{name}.npy", mode="w+", dtype=np.float32, shape=shape,
            )
            for name, shape in cache_shapes(identity).items()
        }
        for start in range(0, identity["gaussians"], chunk_size):
            guard()
            end = min(start + chunk_size, identity["gaussians"])
            points, normals = trace.points[start:end], trace.normals[start:end]
            if sun_directions is None:
                dirs, areas = sample_incident_rays(normals, False, count)
                values = trace.trace(points[:, None].expand_as(dirs), dirs)
                arrays["directions"][start:end] = dirs.cpu().numpy()
                arrays["areas"][start:end] = areas.cpu().numpy()
            else:
                # The BRDF contribution of rays behind a receiving normal is zero.
                front = normals @ sun_directions.T > 0
                rows, columns = front.nonzero(as_tuple=True)
                values = points.new_zeros((end - start, count, 1))
                if rows.numel():
                    values[rows, columns] = trace.trace(points[rows], sun_directions[columns])
            arrays["visibility"][start:end] = values.cpu().numpy()
        guard()
        for array in arrays.values():
            array.flush()
        (directory / "manifest.json").write_text(json.dumps(identity, sort_keys=True) + "\n")
        directory.rename(target)
    return VisibilityCache(root, identity)


def validate_trace_scale(units, bias_m, near_m):
    if not all(math.isfinite(x) and x > 0 for x in (units, bias_m, near_m)):
        raise ValueError("Scene scale and both metric ray distances must be positive")
