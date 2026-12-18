#include "cuda/norm.hpp"
#include "wgkernel/cuda/reduce_utils.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace wgkernel::cuda {
namespace {

struct SumReducer {
    __device__ float operator()(const float lhs, const float rhs) const {
        return lhs + rhs;
    }
};

__global__ void rmsnorm_kernel(
    const float* input,
    const float* weight,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t hidden_size,
    const float eps) {
    __shared__ float warp_sums[reduce_detail::kBlockSize / reduce_detail::kWarpSize];
    __shared__ float shared_inv_rms;

    const int thread_id = threadIdx.x;
    const int lane_id = thread_id & (reduce_detail::kWarpSize - 1);
    const int warp_id = thread_id / reduce_detail::kWarpSize;
    const int num_warps = blockDim.x / reduce_detail::kWarpSize;

    for (std::int64_t row = blockIdx.x; row < outer_size; row += gridDim.x) {
        const float* row_in = input + row * hidden_size;
        float* row_out = output + row * hidden_size;

        float sq_sum = 0.0f;
        for (std::int64_t col = thread_id; col < hidden_size; col += blockDim.x) {
            const float value = row_in[col];
            sq_sum += value * value;
        }

        sq_sum = reduce_detail::warp_reduce(sq_sum, SumReducer {});
        if (lane_id == 0) {
            warp_sums[warp_id] = sq_sum;
        }
        __syncthreads();

        if (warp_id == 0) {
            float block_sum = lane_id < num_warps ? warp_sums[lane_id] : 0.0f;
            block_sum = reduce_detail::warp_reduce(block_sum, SumReducer {});
            if (lane_id == 0) {
                shared_inv_rms = rsqrtf(block_sum / static_cast<float>(hidden_size) + eps);
            }
        }
        __syncthreads();

        const float inv_rms = shared_inv_rms;
        for (std::int64_t col = thread_id; col < hidden_size; col += blockDim.x) {
            row_out[col] = row_in[col] * inv_rms * weight[col];
        }
        __syncthreads();
    }
}

}  // namespace

cudaError_t rmsnorm(
    const float* input,
    const float* weight,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t hidden_size,
    const float eps,
    cudaStream_t stream) {
    if (input == nullptr || weight == nullptr || output == nullptr || outer_size <= 0 || hidden_size <= 0 ||
        eps < 0.0f) {
        return cudaErrorInvalidValue;
    }

    const int blocks = static_cast<int>(std::min<std::int64_t>(outer_size, 65535));
    rmsnorm_kernel<<<blocks, reduce_detail::kBlockSize, 0, stream>>>(
        input, weight, output, outer_size, hidden_size, eps);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
