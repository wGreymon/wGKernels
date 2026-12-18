#include "cuda/attention.hpp"
#include "attention_common.cuh"

#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

constexpr int kStandardBlockSize = 256;

__global__ void standard_attention_kernel(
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

    __shared__ float s_scalar;
    __shared__ float s_weights[kStandardBlockSize];

    float local_max = -INFINITY;
    for (std::int64_t ki = tid; ki < kv_limit; ki += kStandardBlockSize) {
        const float* k_row = k_batch + ki * head_dim;
        float dot = 0.0F;
        for (std::int64_t d = 0; d < head_dim; ++d) {
            dot += q_row[d] * k_row[d];
        }
        const float score = dot * scale;
        local_max = fmaxf(local_max, score);
    }
    const float row_max = attention_detail::block_reduce_max<kStandardBlockSize>(local_max, &s_scalar);

    for (std::int64_t vd = tid; vd < value_dim; vd += kStandardBlockSize) {
        out_row[vd] = 0.0F;
    }

    float local_sum = 0.0F;
    for (std::int64_t k_base = 0; k_base < kv_limit; k_base += kStandardBlockSize) {
        const std::int64_t remaining = kv_limit - k_base;
        const int valid = static_cast<int>(remaining < kStandardBlockSize ? remaining : kStandardBlockSize);
        const std::int64_t ki = k_base + tid;

        float weight = 0.0F;
        if (tid < valid) {
            const float* k_row = k_batch + ki * head_dim;
            float dot = 0.0F;
            for (std::int64_t d = 0; d < head_dim; ++d) {
                dot += q_row[d] * k_row[d];
            }
            weight = expf(dot * scale - row_max);
            local_sum += weight;
        }
        s_weights[tid] = weight;
        __syncthreads();

        for (std::int64_t vd = tid; vd < value_dim; vd += kStandardBlockSize) {
            float acc = 0.0F;
            for (int j = 0; j < valid; ++j) {
                acc += s_weights[j] * v_batch[(k_base + j) * value_dim + vd];
            }
            out_row[vd] += acc;
        }
        __syncthreads();
    }

    const float total_sum = attention_detail::block_reduce_sum<kStandardBlockSize>(local_sum, &s_scalar);
    const float inv_sum = (total_sum > 0.0F) ? (1.0F / total_sum) : 0.0F;
    for (std::int64_t vd = tid; vd < value_dim; vd += kStandardBlockSize) {
        out_row[vd] *= inv_sum;
    }
}

}  // namespace

cudaError_t self_attention(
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
    standard_attention_kernel<<<num_rows, kStandardBlockSize, 0, stream>>>(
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
