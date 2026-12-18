#include "cuda/attention.hpp"
#include "attention_common.cuh"

#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

constexpr int kLinearBlockSize = 256;
constexpr int kMaxHeadDimChunks = 4;  // Supports head_dim <= 1024.

__device__ __forceinline__ float phi_feature(const float x) {
    return (x > 0.0F) ? (x + 1.0F) : expf(x);
}

__global__ void linear_attention_kernel(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    const std::int64_t seq_len,
    const std::int64_t head_dim,
    const std::int64_t value_dim,
    const float eps) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t b = idx / value_dim;
    const std::int64_t vd = idx % value_dim;
    const int tid = static_cast<int>(threadIdx.x);

    const float* q_batch = query + b * seq_len * head_dim;
    const float* k_batch = key + b * seq_len * head_dim;
    const float* v_batch = value + b * seq_len * value_dim;
    float* out_batch = output + b * seq_len * value_dim;

    float s_state[kMaxHeadDimChunks] = {0.0F, 0.0F, 0.0F, 0.0F};
    float z_state[kMaxHeadDimChunks] = {0.0F, 0.0F, 0.0F, 0.0F};

    __shared__ float s_num;
    __shared__ float s_den;

    for (std::int64_t t = 0; t < seq_len; ++t) {
        const float v_val = v_batch[t * value_dim + vd];
        float local_num = 0.0F;
        float local_den = 0.0F;

        for (int c = 0; c < kMaxHeadDimChunks; ++c) {
            const std::int64_t d = static_cast<std::int64_t>(tid) + static_cast<std::int64_t>(c) * kLinearBlockSize;
            if (d < head_dim) {
                const float phi_k = phi_feature(k_batch[t * head_dim + d]);
                const float phi_q = phi_feature(q_batch[t * head_dim + d]);
                s_state[c] += phi_k * v_val;
                z_state[c] += phi_k;
                local_num += phi_q * s_state[c];
                local_den += phi_q * z_state[c];
            }
        }

        const float total_num = attention_detail::block_reduce_sum<kLinearBlockSize>(local_num, &s_num);
        const float total_den = attention_detail::block_reduce_sum<kLinearBlockSize>(local_den, &s_den);

        if (tid == 0) {
            out_batch[t * value_dim + vd] = total_num / (total_den + eps);
        }
    }
}

}  // namespace

cudaError_t linear_attention(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    const std::int64_t batch,
    const std::int64_t seq_len,
    const std::int64_t head_dim,
    const std::int64_t value_dim,
    const float eps,
    cudaStream_t stream) {
    if (query == nullptr || key == nullptr || value == nullptr || output == nullptr ||
        batch <= 0 || seq_len <= 0 || head_dim <= 0 || value_dim <= 0 ||
        head_dim > static_cast<std::int64_t>(kMaxHeadDimChunks) * kLinearBlockSize || eps <= 0.0F) {
        return cudaErrorInvalidValue;
    }

    const unsigned int num_blocks = static_cast<unsigned int>(batch * value_dim);
    linear_attention_kernel<<<num_blocks, kLinearBlockSize, 0, stream>>>(
        query, key, value, output, seq_len, head_dim, value_dim, eps);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
