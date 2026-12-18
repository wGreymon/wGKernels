#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {

cudaError_t batchnorm2d_inference_nchw(
    const float* input,
    const float* scale,
    const float* bias,
    float* output,
    int n,
    int c,
    int h,
    int w,
    cudaStream_t stream = nullptr);

cudaError_t rmsnorm(
    const float* input,
    const float* weight,
    float* output,
    std::int64_t outer_size,
    std::int64_t hidden_size,
    float eps,
    cudaStream_t stream = nullptr);

cudaError_t layernorm(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    std::int64_t outer_size,
    std::int64_t hidden_size,
    float eps,
    cudaStream_t stream = nullptr);

cudaError_t groupnorm(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int n,
    int c,
    int h,
    int w,
    int num_groups,
    float eps,
    cudaStream_t stream = nullptr);

}  // namespace wgkernel::cuda
