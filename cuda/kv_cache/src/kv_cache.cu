#include "cuda/kv_cache.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

__global__ void reshape_and_cache_kernel(
    const float* key,
    const float* value,
    float* key_cache,
    float* value_cache,
    const std::int64_t* slot_mapping,
    const std::int64_t num_blocks,
    const std::int64_t block_size,
    const std::int64_t token_stride,
    const std::int64_t total_elements) {
    const std::int64_t idx = detail::global_thread_id_1d();
    if (idx >= total_elements) {
        return;
    }

    const std::int64_t token_idx = idx / token_stride;
    const std::int64_t slot = slot_mapping[token_idx];
    if (slot < 0) {
        return;
    }

    const std::int64_t block_idx = slot / block_size;
    if (block_idx >= num_blocks) {
        return;
    }

    const std::int64_t block_offset = slot % block_size;
    const std::int64_t in_token_offset = idx % token_stride;
    const std::int64_t dst_idx = (block_idx * block_size + block_offset) * token_stride + in_token_offset;

    key_cache[dst_idx] = key[idx];
    value_cache[dst_idx] = value[idx];
}

}  // namespace

cudaError_t reshape_and_cache(
    const float* key,
    const float* value,
    float* key_cache,
    float* value_cache,
    const std::int64_t* slot_mapping,
    const std::int64_t num_tokens,
    const std::int64_t num_blocks,
    const std::int64_t block_size,
    const std::int64_t num_kv_heads,
    const std::int64_t head_dim,
    cudaStream_t stream) {
    if (key_cache == nullptr || value_cache == nullptr || num_tokens < 0 || num_blocks <= 0 || block_size <= 0 ||
        num_kv_heads <= 0 || head_dim <= 0) {
        return cudaErrorInvalidValue;
    }
    if (num_tokens == 0) {
        return cudaSuccess;
    }
    if (key == nullptr || value == nullptr || slot_mapping == nullptr) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t token_stride = num_kv_heads * head_dim;
    const std::int64_t total_elements = num_tokens * token_stride;
    reshape_and_cache_kernel<<<detail::launch_blocks_1d(total_elements), detail::kDefaultBlockSize, 0, stream>>>(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        num_blocks,
        block_size,
        token_stride,
        total_elements);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
