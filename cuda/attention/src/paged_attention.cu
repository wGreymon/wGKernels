#include "cuda/attention.hpp"
#include "attention_common.cuh"

#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

constexpr int kPagedBlockSize = 256;

__device__ __forceinline__ std::int64_t lookup_kv_slot_offset(
    const std::int32_t* block_tables,
    const std::int64_t b,
    const std::int64_t token_pos,
    const std::int64_t kv_head,
    const std::int64_t head_dim,
    const std::int64_t num_blocks,
    const std::int64_t block_size,
    const std::int64_t num_kv_heads,
    const std::int64_t max_num_blocks_per_seq) {
    const std::int64_t logical_block = token_pos / block_size;
    if (logical_block >= max_num_blocks_per_seq) {
        return -1;
    }
    const std::int32_t physical_block = block_tables[b * max_num_blocks_per_seq + logical_block];
    if (physical_block < 0 || static_cast<std::int64_t>(physical_block) >= num_blocks) {
        return -1;
    }
    const std::int64_t block_offset = token_pos % block_size;
    return ((static_cast<std::int64_t>(physical_block) * block_size + block_offset) * num_kv_heads + kv_head) *
        head_dim;
}

__global__ void paged_attention_decode_kernel(
    const float* query,
    const float* key_cache,
    const float* value_cache,
    const std::int32_t* block_tables,
    const std::int32_t* context_lens,
    float* output,
    const std::int64_t num_heads,
    const std::int64_t group_size,
    const std::int64_t num_kv_heads,
    const std::int64_t head_dim,
    const std::int64_t num_blocks,
    const std::int64_t block_size,
    const std::int64_t max_num_blocks_per_seq,
    const float scale) {
    const std::int64_t row_idx = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t b = row_idx / num_heads;
    const std::int64_t q_head = row_idx % num_heads;
    const std::int64_t kv_head = q_head / group_size;
    const int tid = static_cast<int>(threadIdx.x);

    const float* q_row = query + row_idx * head_dim;
    float* out_row = output + row_idx * head_dim;

    const std::int64_t ctx_len = static_cast<std::int64_t>(context_lens[b]);
    if (ctx_len <= 0) {
        for (std::int64_t d = tid; d < head_dim; d += kPagedBlockSize) {
            out_row[d] = 0.0F;
        }
        return;
    }

    __shared__ float s_scalar;
    __shared__ float s_weights[kPagedBlockSize];
    __shared__ std::int64_t s_kv_offsets[kPagedBlockSize];

    float local_max = -INFINITY;
    for (std::int64_t t = tid; t < ctx_len; t += kPagedBlockSize) {
        const std::int64_t kv_offset = lookup_kv_slot_offset(
            block_tables, b, t, kv_head, head_dim, num_blocks, block_size, num_kv_heads, max_num_blocks_per_seq);
        if (kv_offset >= 0) {
            const float* k_row = key_cache + kv_offset;
            float dot = 0.0F;
            for (std::int64_t d = 0; d < head_dim; ++d) {
                dot += q_row[d] * k_row[d];
            }
            local_max = fmaxf(local_max, dot * scale);
        }
    }
    const float row_max = attention_detail::block_reduce_max<kPagedBlockSize>(local_max, &s_scalar);

    for (std::int64_t d = tid; d < head_dim; d += kPagedBlockSize) {
        out_row[d] = 0.0F;
    }

    float local_sum = 0.0F;
    for (std::int64_t t_base = 0; t_base < ctx_len; t_base += kPagedBlockSize) {
        const std::int64_t remaining = ctx_len - t_base;
        const int valid = static_cast<int>(remaining < kPagedBlockSize ? remaining : kPagedBlockSize);
        const std::int64_t t = t_base + tid;

        float weight = 0.0F;
        std::int64_t kv_offset = -1;
        if (tid < valid) {
            kv_offset = lookup_kv_slot_offset(
                block_tables, b, t, kv_head, head_dim, num_blocks, block_size, num_kv_heads, max_num_blocks_per_seq);
            if (kv_offset >= 0) {
                const float* k_row = key_cache + kv_offset;
                float dot = 0.0F;
                for (std::int64_t d = 0; d < head_dim; ++d) {
                    dot += q_row[d] * k_row[d];
                }
                weight = expf(dot * scale - row_max);
                local_sum += weight;
            }
        }
        s_weights[tid] = weight;
        s_kv_offsets[tid] = kv_offset;
        __syncthreads();

        for (std::int64_t d = tid; d < head_dim; d += kPagedBlockSize) {
            float acc = 0.0F;
            for (int j = 0; j < valid; ++j) {
                const std::int64_t offset = s_kv_offsets[j];
                if (offset >= 0) {
                    acc += s_weights[j] * value_cache[offset + d];
                }
            }
            out_row[d] += acc;
        }
        __syncthreads();
    }

    const float total_sum = attention_detail::block_reduce_sum<kPagedBlockSize>(local_sum, &s_scalar);
    const float inv_sum = (total_sum > 0.0F) ? (1.0F / total_sum) : 0.0F;
    for (std::int64_t d = tid; d < head_dim; d += kPagedBlockSize) {
        out_row[d] *= inv_sum;
    }
}

}  // namespace

cudaError_t paged_attention_decode(
    const float* query,
    const float* key_cache,
    const float* value_cache,
    const std::int32_t* block_tables,
    const std::int32_t* context_lens,
    float* output,
    const std::int64_t batch,
    const std::int64_t num_heads,
    const std::int64_t num_kv_heads,
    const std::int64_t head_dim,
    const std::int64_t num_blocks,
    const std::int64_t block_size,
    const std::int64_t max_num_blocks_per_seq,
    cudaStream_t stream) {
    if (query == nullptr || key_cache == nullptr || value_cache == nullptr || block_tables == nullptr ||
        context_lens == nullptr || output == nullptr || batch <= 0 || num_heads <= 0 || num_kv_heads <= 0 ||
        head_dim <= 0 || num_blocks <= 0 || block_size <= 0 || max_num_blocks_per_seq <= 0 ||
        (num_heads % num_kv_heads) != 0) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t group_size = num_heads / num_kv_heads;
    const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
    const unsigned int num_rows = static_cast<unsigned int>(batch * num_heads);
    paged_attention_decode_kernel<<<num_rows, kPagedBlockSize, 0, stream>>>(
        query,
        key_cache,
        value_cache,
        block_tables,
        context_lens,
        output,
        num_heads,
        group_size,
        num_kv_heads,
        head_dim,
        num_blocks,
        block_size,
        max_num_blocks_per_seq,
        scale);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
