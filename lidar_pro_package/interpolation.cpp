#include <cmath>
#include <torch/extension.h>
#include "utils.h"

namespace {
at::Tensor project(const at::Tensor& points, const at::Tensor& K,
                   double depth, int radius, int width, int height) {
    TORCH_CHECK(points.is_cuda() && points.device() == K.device(),
                "points and camera_in must be on the same CUDA device");
    TORCH_CHECK(points.is_contiguous() && K.is_contiguous(),
                "points and camera_in must be contiguous");
    TORCH_CHECK(points.dim() == 2 && points.size(1) == 3, "expected points [N, 3]");
    TORCH_CHECK(K.dim() == 2 && K.size(0) == 3 && K.size(1) == 3,
                "expected camera_in [3, 3]");
    TORCH_CHECK(points.scalar_type() == K.scalar_type() &&
                (points.scalar_type() == at::kFloat || points.scalar_type() == at::kDouble),
                "points and camera_in must have matching float32 or float64 dtypes");
    TORCH_CHECK(std::isfinite(depth) && depth > 0 && radius >= 0 && width > 0 && height > 0,
                "invalid projection depth, radius or image size");
    return project_cuda(points, K, depth, radius, width, height);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("project", &project, "Rasterize positive camera-space depths (CUDA)");
}
