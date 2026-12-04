"""Optimization settings for the mask-free B00 adaptation."""

from argparse import ArgumentParser

from arguments import OptimizationParams

STAGE_STEPS = {"geometry": 30_000, "material": 10_000}
DENSITY_DIAGNOSTIC_OVERRIDES = {
    "screen-only": {"densify_grad_normal_threshold": None},
    "dense-only": {"percent_dense": 0.01},
    "screen-and-dense": {"densify_grad_normal_threshold": None, "percent_dense": 0.01},
}


def options(stage, density_diagnostic=None):
    opt = OptimizationParams(ArgumentParser())
    opt.iterations = STAGE_STEPS[stage]
    if stage == "geometry":
        # The official Tanks and Temples geometry recipe overrides the global
        # defaults for real scenes. B00 has no object mask for the entropy loss.
        opt.densify_grad_normal_threshold = 1e-8
        opt.lambda_depth_var = 2e-2
        opt.lambda_normal_render_depth = 0.01
        opt.lambda_normal_smooth = 0.01
    else:
        opt.lambda_light = 0.0001
        opt.lambda_base_color_smooth = 0.01
        opt.lambda_roughness_smooth = 0.01
    if density_diagnostic is not None:
        if stage != "geometry" or density_diagnostic not in DENSITY_DIAGNOSTIC_OVERRIDES:
            raise ValueError("Density diagnostics require a supported geometry arm")
        for name, value in DENSITY_DIAGNOSTIC_OVERRIDES[density_diagnostic].items():
            setattr(opt, name, value)
    return opt
