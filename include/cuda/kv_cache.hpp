#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {

cudaError_t reshape_and_cache(
    const float* key,
    const float* value,
    float* key_cache,
    float* value_cache,
    const std::int64_t* slot_mapping,
    std::int64_t num_tokens,
    std::int64_t num_blocks,
    std::int64_t block_size,
    std::int64_t num_kv_heads,
    std::int64_t head_dim,
    cudaStream_t stream = nullptr);

}  // namespace wgkernel::cuda
