#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {

cudaError_t moe_topk_router(
    const float* logits,
    float* topk_weights,
    std::int64_t* topk_ids,
    std::int64_t num_tokens,
    std::int64_t num_experts,
    std::int64_t top_k,
    bool renormalize = true,
    cudaStream_t stream = nullptr);

cudaError_t moe_token_permute(
    const float* hidden_states,
    const std::int64_t* topk_ids,
    float* permuted_hidden,
    std::int64_t* sorted_token_indices,
    std::int64_t* expert_offsets,
    std::int64_t num_tokens,
    std::int64_t hidden_dim,
    std::int64_t top_k,
    std::int64_t num_experts,
    cudaStream_t stream = nullptr);

cudaError_t moe_token_unpermute(
    const float* permuted_outputs,
    const std::int64_t* sorted_token_indices,
    const float* topk_weights,
    float* output,
    std::int64_t num_tokens,
    std::int64_t out_dim,
    std::int64_t top_k,
    cudaStream_t stream = nullptr);

cudaError_t grouped_sgemm(
    const float* inputs,
    const float* weights,
    const std::int64_t* expert_offsets,
    float* outputs,
    std::int64_t total_tokens,
    std::int64_t num_experts,
    std::int64_t k_dim,
    std::int64_t n_dim,
    cudaStream_t stream = nullptr);

}  // namespace wgkernel::cuda
