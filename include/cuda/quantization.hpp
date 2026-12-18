#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {

cudaError_t quantize_per_tensor_int8(
    const float* input,
    std::int8_t* output,
    std::int64_t numel,
    float scale,
    cudaStream_t stream = nullptr);

cudaError_t dequantize_per_tensor_int8(
    const std::int8_t* input,
    float* output,
    std::int64_t numel,
    float scale,
    cudaStream_t stream = nullptr);

cudaError_t quantize_per_token_int8(
    const float* input,
    std::int8_t* output,
    float* scales,
    std::int64_t num_tokens,
    std::int64_t hidden_dim,
    cudaStream_t stream = nullptr);

cudaError_t w8a8_gemm(
    const std::int8_t* act_int8,
    const std::int8_t* weight_int8,
    const float* act_scales,
    const float* weight_scales,
    float* output,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k,
    cudaStream_t stream = nullptr);

cudaError_t w8a16_gemv(
    const void* x_fp16,
    const std::int8_t* weight_int8,
    const float* weight_scales,
    void* output_fp16,
    std::int64_t n,
    std::int64_t k,
    cudaStream_t stream = nullptr);

}  // namespace wgkernel::cuda
