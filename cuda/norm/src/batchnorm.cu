#include "cuda/norm.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

__global__ void batchnorm2d_inference_nchw_kernel(
    const float* input,
    const float* scale,
    const float* bias,
    float* output,
    const int c,
    const int h,
    const int w,
    const std::int64_t total) {
    const std::int64_t linear = detail::global_thread_id_1d();
    if (linear >= total) {
        return;
    }
    const std::int64_t spatial = static_cast<std::int64_t>(h) * w;
    const std::int64_t channel = (linear / spatial) % c;
    output[linear] = input[linear] * scale[channel] + bias[channel];
}

}  // namespace

cudaError_t batchnorm2d_inference_nchw(
    const float* input,
    const float* scale,
    const float* bias,
    float* output,
    const int n,
    const int c,
    const int h,
    const int w,
    cudaStream_t stream) {
    if (input == nullptr || scale == nullptr || bias == nullptr || output == nullptr || n <= 0 || c <= 0 ||
        h <= 0 || w <= 0) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t total = static_cast<std::int64_t>(n) * c * h * w;
    batchnorm2d_inference_nchw_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        input, scale, bias, output, c, h, w, total);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
