#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {

cudaError_t self_attention(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    std::int64_t batch,
    std::int64_t query_length,
    std::int64_t key_value_length,
    std::int64_t head_dim,
    std::int64_t value_dim,
    bool causal,
    cudaStream_t stream = nullptr);

cudaError_t self_attention_flash(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    std::int64_t batch,
    std::int64_t query_length,
    std::int64_t key_value_length,
    std::int64_t head_dim,
    std::int64_t value_dim,
    bool causal,
    cudaStream_t stream = nullptr);

cudaError_t paged_attention_decode(
    const float* query,
    const float* key_cache,
    const float* value_cache,
    const std::int32_t* block_tables,
    const std::int32_t* context_lens,
    float* output,
    std::int64_t batch,
    std::int64_t num_heads,
    std::int64_t num_kv_heads,
    std::int64_t head_dim,
    std::int64_t num_blocks,
    std::int64_t block_size,
    std::int64_t max_num_blocks_per_seq,
    cudaStream_t stream = nullptr);

cudaError_t linear_attention(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    std::int64_t batch,
    std::int64_t seq_len,
    std::int64_t head_dim,
    std::int64_t value_dim,
    float eps = 1e-6F,
    cudaStream_t stream = nullptr);

}  // namespace wgkernel::cuda
