#pragma once

#include <ATen/ATen.h>

at::Tensor project_cuda(const at::Tensor& points, const at::Tensor& K,
                        double depth, int radius, int width, int height);
