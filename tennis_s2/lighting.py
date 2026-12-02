"""Use the common D65 sky and integrate the solar disk with directional visibility."""

from functools import partial
import math

import torch
from torch.utils.checkpoint import checkpoint

from gaussian_renderer.neilf import GGX_specular, rendering_equation
from .visibility import populate, sun_identity


class Sky:
    def __init__(self, recipe):
        self.axis = torch.tensor(recipe["sky"]["axis_in_nht_scene"], device="cuda", dtype=torch.float32)
        self.color = torch.tensor(recipe["linear_color"]["sun_and_sky_rgb"],
                                  device="cuda", dtype=torch.float32)
        self.scale = recipe["sky"]["scale"]

    def direct_light(self, directions):
        z = (directions @ self.axis).clamp(-1, 1)
        return torch.where(z >= 0, self.scale * (1 + z), 0)[..., None] * self.color


class SolarDisk:
    def __init__(self, recipe, cache):
        self.cache = cache
        self.directions = torch.tensor(cache.identity["directions_scene"], device="cuda", dtype=torch.float32)
        weights = torch.tensor(recipe["disk_samples"]["weights_sr"], device="cuda", dtype=torch.float32)
        if (weights.shape != (len(self.directions),) or not torch.isfinite(weights).all()
                or not (weights > 0).all()):
            raise ValueError("Solar disk requires one positive solid-angle weight per direction")
        self.center = torch.tensor(recipe["direction_to_sun_in_nht_scene"], device="cuda", dtype=torch.float32)
        self.cos_radius = math.cos(math.radians(recipe["sun_disk_diameter_deg"] / 2))
        self.radiance = recipe["sun_radiance"] * torch.tensor(
            recipe["linear_color"]["sun_and_sky_rgb"], device="cuda", dtype=torch.float32,
        )
        self.weighted_radiance = weights[:, None] * self.radiance

    def background(self, directions):
        return ((directions @ self.center) >= self.cos_radius)[..., None] * self.radiance

    def reflected(self, start, end, base_color, roughness, normals, views):
        vis = self.cache.tensor("visibility", start, end)
        dirs = self.directions[None]
        cosine = (normals[:, None] * dirs).sum(-1, keepdim=True).clamp_min(0)
        transport = vis * cosine * self.weighted_radiance
        specular = GGX_specular(normals, views, dirs, roughness, fresnel=0.04)
        return ((base_color[:, None] / math.pi + specular) * transport).sum(dim=-2)


def prepare_sun(root, recipe, model, hemisphere, chunk, guard, trace_scene):
    directions = recipe["disk_samples"]["directions_in_nht_scene"]
    identity = sun_identity(hemisphere.identity, directions)
    cache = populate(root, model, identity, chunk, guard, trace_scene)
    return SolarDisk(recipe, cache)


BRDF_RESULTS = ("diffuse_light", "specular", "incident_lights", "local_incident_lights",
                "global_incident_lights", "incident_visibility")


def integrate_chunk(base, roughness, normals, views, incidents, *, cache, start, end, env, sun):
    color, extra = rendering_equation(
        base, roughness, normals, views, incidents, env,
        visibility_precompute=cache.tensor("visibility", start, end),
        incident_dirs_precompute=cache.tensor("directions", start, end),
        incident_areas_precompute=cache.tensor("areas", start, end),
    )
    if sun is not None:
        color = color + sun.reflected(start, end, base, roughness, normals, views)
    return (color, extra["diffuse_light"], extra["specular"],
            *(extra[key].mean(dim=-2, keepdim=True) for key in BRDF_RESULTS[2:]))


def integrate_model(model, normals, views, env, params, is_training):
    cache = params["hemisphere_cache"]
    chunk = params["brdf_chunk"]
    count = len(normals)
    base, roughness = model.get_base_color, model.get_roughness
    incidents = None if params.get("new_lighting") else model.get_incidents
    outputs = []
    for start in range(0, count, chunk):
        end = min(start + chunk, count)
        integrate = partial(
            integrate_chunk, cache=cache, start=start, end=end, env=env, sun=params.get("sun"),
        )
        inputs = (base[start:end], roughness[start:end], normals[start:end], views[start:end],
                  None if incidents is None else incidents[start:end])
        # Only the sliced inputs and reduced outputs survive to backward. Larger
        # per-ray tensors are transferred and recomputed one chunk at a time.
        output = (checkpoint(integrate, *inputs, use_reentrant=False, preserve_rng_state=False)
                  if is_training else integrate(*inputs))
        outputs.append(output)
    color, *extra = [torch.cat(parts, dim=0) for parts in zip(*outputs)]
    return color, dict(zip(BRDF_RESULTS, extra))
