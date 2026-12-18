#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {

cudaError_t fused_swiglu(
    const float* gate,
    const float* up,
    float* output,
    std::int64_t numel,
    cudaStream_t stream = nullptr);

cudaError_t fused_residual_rmsnorm(
    const float* input,
    const float* residual,
    const float* weight,
    float* output,
    float* updated_residual,
    std::int64_t num_rows,
    std::int64_t hidden_dim,
    float eps = 1e-6F,
    cudaStream_t stream = nullptr);

cudaError_t fused_bias_relu(
    const float* input,
    const float* bias,
    float* output,
    std::int64_t outer_size,
    std::int64_t channels,
    std::int64_t inner_size,
    cudaStream_t stream = nullptr);

cudaError_t fused_bias_gelu(
    const float* input,
    const float* bias,
    float* output,
    std::int64_t outer_size,
    std::int64_t channels,
    std::int64_t inner_size,
    cudaStream_t stream = nullptr);

cudaError_t fused_conv2d_bias_silu(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    std::int64_t batch,
    std::int64_t in_channels,
    std::int64_t in_h,
    std::int64_t in_w,
    std::int64_t out_channels,
    std::int64_t kernel_h,
    std::int64_t kernel_w,
    std::int64_t out_h,
    std::int64_t out_w,
    std::int64_t stride_h,
    std::int64_t stride_w,
    std::int64_t pad_h,
    std::int64_t pad_w,
    std::int64_t dilation_h,
    std::int64_t dilation_w,
    std::int64_t groups,
    cudaStream_t stream = nullptr);

}  // namespace wgkernel::cuda
