"""Optimization settings for the mask-free B00 adaptation."""

from argparse import ArgumentParser

from arguments import OptimizationParams

STAGE_STEPS = {"geometry": 30_000, "material": 10_000}


def options(stage):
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
    return opt
