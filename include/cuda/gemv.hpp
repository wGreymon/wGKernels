#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {

cudaError_t sgemv(
    const float* mat,
    const float* vec,
    float* output,
    std::int64_t m,
    std::int64_t k,
    cudaStream_t stream = nullptr);

cudaError_t batched_sgemv(
    const float* mat,
    const float* vec,
    float* output,
    std::int64_t batch,
    std::int64_t m,
    std::int64_t k,
    cudaStream_t stream = nullptr);

}  // namespace wgkernel::cuda
