#include "cuda/norm.hpp"
#include "wgkernel/cuda/reduce_utils.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace wgkernel::cuda {
namespace {

__global__ void groupnorm_nchw_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    const int num_groups,
    const int group_channels,
    const std::int64_t spatial,
    const std::int64_t total_instances,
    const float eps) {
    __shared__ float warp_scratch[reduce_detail::kBlockSize / reduce_detail::kWarpSize];
    const std::int64_t group_size = static_cast<std::int64_t>(group_channels) * spatial;

    for (std::int64_t inst = blockIdx.x; inst < total_instances; inst += gridDim.x) {
        const int group = static_cast<int>(inst % num_groups);
        const std::int64_t base = inst * group_size;

        float local_sum = 0.0f;
        for (std::int64_t idx = threadIdx.x; idx < group_size; idx += blockDim.x) {
            local_sum += input[base + idx];
        }
        const float mean =
            reduce_detail::block_reduce_warp(local_sum, warp_scratch, 0.0f, reduce_detail::SumReducer {}) /
            static_cast<float>(group_size);

        float local_var = 0.0f;
        for (std::int64_t idx = threadIdx.x; idx < group_size; idx += blockDim.x) {
            const float diff = input[base + idx] - mean;
            local_var += diff * diff;
        }
        const float var_sum =
            reduce_detail::block_reduce_warp(local_var, warp_scratch, 0.0f, reduce_detail::SumReducer {});
        const float inv_std = rsqrtf(var_sum / static_cast<float>(group_size) + eps);

        for (std::int64_t idx = threadIdx.x; idx < group_size; idx += blockDim.x) {
            const int channel = group * group_channels + static_cast<int>(idx / spatial);
            float val = (input[base + idx] - mean) * inv_std;
            if (weight != nullptr) {
                val *= weight[channel];
            }
            if (bias != nullptr) {
                val += bias[channel];
            }
            output[base + idx] = val;
        }
    }
}

}  // namespace

cudaError_t groupnorm(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    const int n,
    const int c,
    const int h,
    const int w,
    const int num_groups,
    const float eps,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || n <= 0 || c <= 0 || h <= 0 || w <= 0 || num_groups <= 0 ||
        c % num_groups != 0 || eps < 0.0f) {
        return cudaErrorInvalidValue;
    }

    const int group_channels = c / num_groups;
    const std::int64_t spatial = static_cast<std::int64_t>(h) * w;
    const std::int64_t total_instances = static_cast<std::int64_t>(n) * num_groups;
    const int blocks = static_cast<int>(std::min<std::int64_t>(total_instances, 65535));
    groupnorm_nchw_kernel<<<blocks, reduce_detail::kBlockSize, 0, stream>>>(
        input, weight, bias, output, num_groups, group_channels, spatial, total_instances, eps);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
