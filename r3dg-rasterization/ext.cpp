/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include <torch/extension.h>
#include "rasterize_points.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using pybind11::arg;
  m.def("rasterize_gaussians", &RasterizeGaussiansCUDA,
        arg("background"), arg("means3D"), arg("features"), arg("colors"), arg("opacity"),
        arg("scales"), arg("rotations"), arg("scale_modifier"), arg("cov3D_precomp"),
        arg("viewmatrix"), arg("projmatrix"), arg("tan_fovx"), arg("tan_fovy"), arg("cx"),
        arg("cy"), arg("image_height"), arg("image_width"), arg("sh"), arg("degree"),
        arg("campos"), arg("prefiltered"), arg("computer_pseudo_normal"), arg("debug"),
        arg("max_pixel_weight") = false);
  m.def("rasterize_gaussians_backward", &RasterizeGaussiansBackwardCUDA);
  m.def("mark_visible", &markVisible);
}