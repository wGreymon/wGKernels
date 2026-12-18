#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace wgkernel::cuda {

std::size_t prefix_sum_1d_workspace_size(std::int64_t numel);

cudaError_t prefix_sum_1d(
    const float* input,
    float* output,
    std::int64_t numel,
    void* workspace,
    std::size_t workspace_bytes,
    bool exclusive = false,
    cudaStream_t stream = nullptr);

cudaError_t topk_topp_sampling(
    const float* probs,
    const float* uniform_samples,
    std::int64_t* output_ids,
    std::int64_t batch,
    std::int64_t vocab_size,
    std::int64_t top_k = 0,
    float top_p = 1.0F,
    cudaStream_t stream = nullptr);

}  // namespace wgkernel::cuda
