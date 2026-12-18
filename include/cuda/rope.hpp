#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {

cudaError_t rope_1d(
    const float* x,
    const float* cos,
    const float* sin,
    float* output,
    std::int64_t batch,
    std::int64_t seq_len,
    std::int64_t num_heads,
    std::int64_t head_dim,
    cudaStream_t stream = nullptr);

cudaError_t rope_2d(
    const float* x,
    const float* cos_h,
    const float* sin_h,
    const float* cos_w,
    const float* sin_w,
    float* output,
    std::int64_t batch,
    std::int64_t h_grid,
    std::int64_t w_grid,
    std::int64_t num_heads,
    std::int64_t head_dim,
    cudaStream_t stream = nullptr);

}  // namespace wgkernel::cuda
