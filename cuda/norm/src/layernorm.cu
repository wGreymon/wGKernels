#include "cuda/norm.hpp"
#include "wgkernel/cuda/reduce_utils.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace wgkernel::cuda {
namespace {

__global__ void layernorm_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t hidden_size,
    const float eps) {
    __shared__ float warp_scratch[reduce_detail::kBlockSize / reduce_detail::kWarpSize];

    for (std::int64_t row = blockIdx.x; row < outer_size; row += gridDim.x) {
        const float* row_in = input + row * hidden_size;
        float* row_out = output + row * hidden_size;

        float local_sum = 0.0f;
        for (std::int64_t col = threadIdx.x; col < hidden_size; col += blockDim.x) {
            local_sum += row_in[col];
        }
        const float mean =
            reduce_detail::block_reduce_warp(local_sum, warp_scratch, 0.0f, reduce_detail::SumReducer {}) /
            static_cast<float>(hidden_size);

        float local_var = 0.0f;
        for (std::int64_t col = threadIdx.x; col < hidden_size; col += blockDim.x) {
            const float diff = row_in[col] - mean;
            local_var += diff * diff;
        }
        const float var_sum =
            reduce_detail::block_reduce_warp(local_var, warp_scratch, 0.0f, reduce_detail::SumReducer {});
        const float inv_std = rsqrtf(var_sum / static_cast<float>(hidden_size) + eps);

        for (std::int64_t col = threadIdx.x; col < hidden_size; col += blockDim.x) {
            float val = (row_in[col] - mean) * inv_std;
            if (weight != nullptr) {
                val *= weight[col];
            }
            if (bias != nullptr) {
                val += bias[col];
            }
            row_out[col] = val;
        }
    }
}

}  // namespace

cudaError_t layernorm(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t hidden_size,
    const float eps,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || outer_size <= 0 || hidden_size <= 0 || eps < 0.0f) {
        return cudaErrorInvalidValue;
    }

    const int blocks = static_cast<int>(std::min<std::int64_t>(outer_size, 65535));
    layernorm_kernel<<<blocks, reduce_detail::kBlockSize, 0, stream>>>(
        input, weight, bias, output, outer_size, hidden_size, eps);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
