#include "cuda/reduce.hpp"
#include "wgkernel/cuda/reduce_utils.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace wgkernel::cuda {
namespace {

__global__ void row_softmax_kernel(
    const float* input,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t inner_size) {
    __shared__ float warp_scratch[reduce_detail::kBlockSize / reduce_detail::kWarpSize];

    for (std::int64_t row = blockIdx.x; row < outer_size; row += gridDim.x) {
        const float* row_in = input + row * inner_size;
        float* row_out = output + row * inner_size;

        float local_max = -INFINITY;
        for (std::int64_t col = threadIdx.x; col < inner_size; col += blockDim.x) {
            const float value = row_in[col];
            local_max = value > local_max ? value : local_max;
        }
        const float row_max = reduce_detail::block_reduce_warp(
            local_max, warp_scratch, -INFINITY, reduce_detail::MaxReducer {});

        float local_sum = 0.0f;
        for (std::int64_t col = threadIdx.x; col < inner_size; col += blockDim.x) {
            const float exp_val = expf(row_in[col] - row_max);
            row_out[col] = exp_val;
            local_sum += exp_val;
        }
        const float row_sum = reduce_detail::block_reduce_warp(
            local_sum, warp_scratch, 0.0f, reduce_detail::SumReducer {});

        const float inv_sum = 1.0f / row_sum;
        for (std::int64_t col = threadIdx.x; col < inner_size; col += blockDim.x) {
            row_out[col] *= inv_sum;
        }
    }
}

}  // namespace

cudaError_t row_softmax(
    const float* input,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t inner_size,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || outer_size <= 0 || inner_size <= 0) {
        return cudaErrorInvalidValue;
    }

    const int blocks = static_cast<int>(std::min<std::int64_t>(outer_size, 65535));
    row_softmax_kernel<<<blocks, reduce_detail::kBlockSize, 0, stream>>>(
        input, output, outer_size, inner_size);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
