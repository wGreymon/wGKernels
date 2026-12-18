#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {

cudaError_t sgemm(
    const float* lhs,
    const float* rhs,
    float* output,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k,
    cudaStream_t stream = nullptr);

cudaError_t sgemm_tiled(
    const float* lhs,
    const float* rhs,
    float* output,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k,
    cudaStream_t stream = nullptr);

cudaError_t batched_sgemm(
    const float* lhs,
    const float* rhs,
    float* output,
    std::int64_t batch,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k,
    cudaStream_t stream = nullptr);

cudaError_t hgemm(
    const void* lhs,
    const void* rhs,
    void* output,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k,
    cudaStream_t stream = nullptr);

}  // namespace wgkernel::cuda
