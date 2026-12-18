#include "cuda/gemv.hpp"
#include "wgkernel/cuda/reduce_utils.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace wgkernel::cuda {
namespace {

__global__ void batched_sgemv_kernel(
    const float* mat,
    const float* vec,
    float* output,
    const std::int64_t batch,
    const std::int64_t m,
    const std::int64_t k) {
    __shared__ float warp_scratch[reduce_detail::kBlockSize / reduce_detail::kWarpSize];

    const std::int64_t total_rows = batch * m;
    for (std::int64_t global_row = blockIdx.x; global_row < total_rows; global_row += gridDim.x) {
        const std::int64_t b = global_row / m;
        const std::int64_t row = global_row % m;
        const float* row_ptr = mat + (b * m + row) * k;
        const float* vec_ptr = vec + b * k;

        float acc = 0.0f;
        for (std::int64_t col = threadIdx.x; col < k; col += blockDim.x) {
            acc += row_ptr[col] * vec_ptr[col];
        }
        const float sum = reduce_detail::block_reduce_warp(
            acc, warp_scratch, 0.0f, reduce_detail::SumReducer {});
        if (threadIdx.x == 0) {
            output[global_row] = sum;
        }
    }
}

}  // namespace

cudaError_t sgemv(
    const float* mat,
    const float* vec,
    float* output,
    const std::int64_t m,
    const std::int64_t k,
    cudaStream_t stream) {
    return batched_sgemv(mat, vec, output, 1, m, k, stream);
}

cudaError_t batched_sgemv(
    const float* mat,
    const float* vec,
    float* output,
    const std::int64_t batch,
    const std::int64_t m,
    const std::int64_t k,
    cudaStream_t stream) {
    if (mat == nullptr || vec == nullptr || output == nullptr || batch <= 0 || m <= 0 || k <= 0) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t total_rows = batch * m;
    const int blocks = static_cast<int>(std::min<std::int64_t>(total_rows, 65535));
    batched_sgemv_kernel<<<blocks, reduce_detail::kBlockSize, 0, stream>>>(mat, vec, output, batch, m, k);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
