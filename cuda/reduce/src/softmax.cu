#include "cuda/reduce.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace wgkernel::cuda {
namespace {

constexpr std::size_t kScalarScratchBytes = 256;

__global__ void exp_sub_max_kernel(
    const float* input,
    const float* max_value_ptr,
    float* output,
    const std::int64_t numel) {
    const std::int64_t index = detail::global_thread_id_1d();
    if (index < numel) {
        const float max_value = max_value_ptr[0];
        output[index] = expf(input[index] - max_value);
    }
}

__global__ void scale_inv_kernel(
    float* output,
    const float* sum_value_ptr,
    const std::int64_t numel) {
    const std::int64_t index = detail::global_thread_id_1d();
    if (index < numel) {
        const float inv_sum = 1.0f / sum_value_ptr[0];
        output[index] *= inv_sum;
    }
}

}  // namespace

std::size_t softmax_workspace_size(const std::int64_t numel) {
    if (numel <= 0) {
        return 0;
    }
    return kScalarScratchBytes + std::max(reduce_max_workspace_size(numel), reduce_sum_workspace_size(numel));
}

cudaError_t softmax(
    const float* input,
    float* output,
    const std::int64_t numel,
    void* workspace,
    const std::size_t workspace_bytes,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || numel <= 0 || workspace == nullptr) {
        return cudaErrorInvalidValue;
    }
    const std::size_t required = softmax_workspace_size(numel);
    if (workspace_bytes < required) {
        return cudaErrorInvalidValue;
    }

    auto* scalars = static_cast<float*>(workspace);
    float* d_max = scalars;
    float* d_sum = scalars + 1;
    void* inner_ws = static_cast<char*>(workspace) + kScalarScratchBytes;
    const std::size_t inner_bytes = workspace_bytes - kScalarScratchBytes;

    cudaError_t status = reduce_max(input, d_max, numel, inner_ws, inner_bytes, stream);
    if (status != cudaSuccess) {
        return status;
    }

    const int blocks = detail::launch_blocks_1d(numel);
    exp_sub_max_kernel<<<blocks, detail::kDefaultBlockSize, 0, stream>>>(input, d_max, output, numel);
    status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }

    status = reduce_sum(output, d_sum, numel, inner_ws, inner_bytes, stream);
    if (status != cudaSuccess) {
        return status;
    }

    scale_inv_kernel<<<blocks, detail::kDefaultBlockSize, 0, stream>>>(output, d_sum, numel);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
