#include "utils.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <type_traits>

namespace {
// Zero denotes an empty pixel. Positive IEEE-754 depths have the same order
// as their unsigned bit patterns, so concurrent splats keep the nearest one.
template <typename scalar_t>
__device__ void write_nearest(scalar_t* pixel, scalar_t value) {
    using UInt = typename std::conditional<sizeof(scalar_t) == 4,
                                          unsigned int, unsigned long long>::type;
    auto* address = reinterpret_cast<UInt*>(pixel);
    const UInt bits = sizeof(scalar_t) == 4 ? __float_as_uint(value)
                                            : __double_as_longlong(value);
    if (atomicCAS(address, UInt(0), bits) > bits) {
        atomicMin(address, bits);
    }
}

template <typename scalar_t>
__global__ void project_kernel(const scalar_t* points, const scalar_t* K,
                               scalar_t* image, int64_t count, scalar_t depth,
                               int64_t radius, int64_t width, int64_t height) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const scalar_t x = points[3 * i], y = points[3 * i + 1], z = points[3 * i + 2];
    if (!(z > 0 && z <= depth) || !isfinite(z)) return;

    // Eq. (2), pinhole intrinsics with last row [0, 0, 1].
    const scalar_t u = (K[0] * x + K[1] * y + K[2] * z) / z;
    const scalar_t v = (K[3] * x + K[4] * y + K[5] * z) / z;
    if (!(u >= 0 && u < width && v >= 0 && v < height)) return;
    const int64_t col = static_cast<int64_t>(u), row = static_cast<int64_t>(v);
    for (int64_t j = row > radius ? row - radius : 0; j <= row + radius && j < height; ++j) {
        for (int64_t k = col > radius ? col - radius : 0; k <= col + radius && k < width; ++k) {
            write_nearest(image + j * width + k, z);
        }
    }
}
}  // namespace

at::Tensor project_cuda(const at::Tensor& points, const at::Tensor& K,
                        double depth, int radius, int width, int height) {
    const c10::cuda::CUDAGuard device_guard(points.device());
    auto image = at::zeros({height, width}, points.options());
    const int64_t count = points.size(0);
    if (!count) return image;

    constexpr int threads = 256;
    const int64_t blocks = (count + threads - 1) / threads;
    const auto stream = c10::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(points.scalar_type(), "lidar_project", [&] {
        project_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            points.data_ptr<scalar_t>(), K.data_ptr<scalar_t>(), image.data_ptr<scalar_t>(),
            count, static_cast<scalar_t>(depth), radius, width, height);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return image;
}
