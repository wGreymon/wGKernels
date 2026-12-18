#include "cuda/attention.hpp"
#include "attention_common.cuh"

#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

constexpr int kFlashBlockThreads = 128;
constexpr int kTileBc = 32;
constexpr int kTileDim = 32;

__global__ void flash_attention_like_kernel(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    const std::int64_t query_length,
    const std::int64_t key_value_length,
    const std::int64_t head_dim,
    const std::int64_t value_dim,
    const float scale,
    const bool causal) {
    const std::int64_t row_idx = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t b = row_idx / query_length;
    const std::int64_t qi = row_idx % query_length;
    const int tid = static_cast<int>(threadIdx.x);

    const float* q_row = query + (b * query_length + qi) * head_dim;
    const float* k_batch = key + b * key_value_length * head_dim;
    const float* v_batch = value + b * key_value_length * value_dim;
    float* out_row = output + (b * query_length + qi) * value_dim;

    const std::int64_t kv_limit = causal
        ? ((qi + 1) < key_value_length ? (qi + 1) : key_value_length)
        : key_value_length;

    __shared__ float s_scores[kTileBc];
    __shared__ float s_q[kTileDim];
    __shared__ float s_k[kTileBc][kTileDim + 1];
    __shared__ float s_v[kTileBc][kTileDim + 1];
    __shared__ float s_m_tile;
    __shared__ float s_l_tile;

    for (std::int64_t vd = tid; vd < value_dim; vd += kFlashBlockThreads) {
        out_row[vd] = 0.0F;
    }

    float m_prev = -INFINITY;
    float l_prev = 0.0F;

    for (std::int64_t k_base = 0; k_base < kv_limit; k_base += kTileBc) {
        const std::int64_t remaining_k = kv_limit - k_base;
        const int tile_k = static_cast<int>(remaining_k < kTileBc ? remaining_k : kTileBc);

        if (tid < kTileBc) {
            s_scores[tid] = 0.0F;
        }
        __syncthreads();

        for (std::int64_t d_base = 0; d_base < head_dim; d_base += kTileDim) {
            const std::int64_t remaining_d = head_dim - d_base;
            const int tile_d = static_cast<int>(remaining_d < kTileDim ? remaining_d : kTileDim);

            if (tid < tile_d) {
                s_q[tid] = q_row[d_base + tid];
            }
            for (int idx = tid; idx < tile_k * kTileDim; idx += kFlashBlockThreads) {
                const int kj = idx / kTileDim;
                const int dj = idx % kTileDim;
                s_k[kj][dj] = (dj < tile_d) ? k_batch[(k_base + kj) * head_dim + d_base + dj] : 0.0F;
            }
            __syncthreads();

            if (tid < tile_k) {
                float partial = 0.0F;
                for (int dj = 0; dj < tile_d; ++dj) {
                    partial += s_q[dj] * s_k[tid][dj];
                }
                s_scores[tid] += partial;
            }
            __syncthreads();
        }

        if (tid < kTileBc) {
            const float raw = (tid < tile_k) ? (s_scores[tid] * scale) : -INFINITY;
            s_scores[tid] = raw;
            const float m_tile = attention_detail::warp_reduce_max(raw);
            if (tid == 0) {
                s_m_tile = m_tile;
            }
        }
        __syncthreads();

        const float m_new = fmaxf(m_prev, s_m_tile);
        const float alpha = (l_prev > 0.0F) ? expf(m_prev - m_new) : 0.0F;

        if (tid < kTileBc) {
            const float p = (tid < tile_k) ? expf(s_scores[tid] - m_new) : 0.0F;
            s_scores[tid] = p;
            const float l_tile = attention_detail::warp_reduce_sum(p);
            if (tid == 0) {
                s_l_tile = l_tile;
            }
        }
        __syncthreads();

        for (std::int64_t v_base = 0; v_base < value_dim; v_base += kTileDim) {
            const std::int64_t remaining_v = value_dim - v_base;
            const int tile_v = static_cast<int>(remaining_v < kTileDim ? remaining_v : kTileDim);

            for (int idx = tid; idx < tile_k * kTileDim; idx += kFlashBlockThreads) {
                const int kj = idx / kTileDim;
                const int vj = idx % kTileDim;
                s_v[kj][vj] = (vj < tile_v) ? v_batch[(k_base + kj) * value_dim + v_base + vj] : 0.0F;
            }
            __syncthreads();

            if (tid < tile_v) {
                float acc = 0.0F;
                for (int kj = 0; kj < tile_k; ++kj) {
                    acc += s_scores[kj] * s_v[kj][tid];
                }
                const std::int64_t vd = v_base + tid;
                out_row[vd] = out_row[vd] * alpha + acc;
            }
            __syncthreads();
        }

        m_prev = m_new;
        l_prev = l_prev * alpha + s_l_tile;
    }

    const float inv_l = (l_prev > 0.0F) ? (1.0F / l_prev) : 0.0F;
    for (std::int64_t vd = tid; vd < value_dim; vd += kFlashBlockThreads) {
        out_row[vd] *= inv_l;
    }
}

}  // namespace

cudaError_t self_attention_flash(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    const std::int64_t batch,
    const std::int64_t query_length,
    const std::int64_t key_value_length,
    const std::int64_t head_dim,
    const std::int64_t value_dim,
    const bool causal,
    cudaStream_t stream) {
    if (query == nullptr || key == nullptr || value == nullptr || output == nullptr ||
        batch <= 0 || query_length <= 0 || key_value_length <= 0 || head_dim <= 0 || value_dim <= 0) {
        return cudaErrorInvalidValue;
    }

    const float scale = 1.0F / sqrtf(static_cast<float>(head_dim));
    const unsigned int num_rows = static_cast<unsigned int>(batch * query_length);
    flash_attention_like_kernel<<<num_rows, kFlashBlockThreads, 0, stream>>>(
        query,
        key,
        value,
        output,
        query_length,
        key_value_length,
        head_dim,
        value_dim,
        scale,
        causal);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
