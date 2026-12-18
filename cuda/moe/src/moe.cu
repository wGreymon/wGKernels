#include "cuda/moe.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

constexpr int kWarpSize = 32;
constexpr unsigned kFullMask = 0xffffffffU;
constexpr int kRouterBlockSize = 128;
constexpr int kPermuteBlockSize = 256;
constexpr int kMaxExpertsScan = 2048;

struct ValIdx {
    float val;
    std::int64_t idx;
};

__device__ __forceinline__ ValIdx better_val_idx(const ValIdx a, const ValIdx b) {
    if (b.val > a.val) {
        return b;
    }
    if (b.val == a.val && b.idx < a.idx) {
        return b;
    }
    return a;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(kFullMask, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

template <int kBlockSize>
__device__ __forceinline__ float block_reduce_max(float val, float* shared_scalar) {
    constexpr int kNumWarps = kBlockSize / kWarpSize;
    __shared__ float s_warps[kNumWarps];
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;

    val = warp_reduce_max(val);
    if (lane == 0) {
        s_warps[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float acc = (lane < kNumWarps) ? s_warps[lane] : -INFINITY;
        acc = warp_reduce_max(acc);
        if (lane == 0) {
            *shared_scalar = acc;
        }
    }
    __syncthreads();
    return *shared_scalar;
}

template <int kBlockSize>
__device__ __forceinline__ float block_reduce_sum(float val, float* shared_scalar) {
    constexpr int kNumWarps = kBlockSize / kWarpSize;
    __shared__ float s_warps[kNumWarps];
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        s_warps[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float acc = (lane < kNumWarps) ? s_warps[lane] : 0.0F;
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            *shared_scalar = acc;
        }
    }
    __syncthreads();
    return *shared_scalar;
}

template <int kBlockSize>
__device__ __forceinline__ ValIdx block_reduce_argmax(ValIdx val, ValIdx* shared_out) {
    constexpr int kNumWarps = kBlockSize / kWarpSize;
    __shared__ float s_vals[kNumWarps];
    __shared__ std::int64_t s_idxs[kNumWarps];
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;

    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        const float other_val = __shfl_down_sync(kFullMask, val.val, offset);
        const std::int64_t other_idx = __shfl_down_sync(kFullMask, val.idx, offset);
        val = better_val_idx(val, ValIdx{other_val, other_idx});
    }
    if (lane == 0) {
        s_vals[warp_id] = val.val;
        s_idxs[warp_id] = val.idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        ValIdx acc = (lane < kNumWarps) ? ValIdx{s_vals[lane], s_idxs[lane]} : ValIdx{-INFINITY, -1};
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            const float other_val = __shfl_down_sync(kFullMask, acc.val, offset);
            const std::int64_t other_idx = __shfl_down_sync(kFullMask, acc.idx, offset);
            acc = better_val_idx(acc, ValIdx{other_val, other_idx});
        }
        if (lane == 0) {
            *shared_out = acc;
        }
    }
    __syncthreads();
    return *shared_out;
}

__global__ void moe_topk_router_kernel(
    const float* logits,
    float* topk_weights,
    std::int64_t* topk_ids,
    const std::int64_t num_experts,
    const std::int64_t top_k,
    const bool renormalize) {
    const std::int64_t token_idx = static_cast<std::int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const float* row_logits = logits + token_idx * num_experts;
    float* out_w = topk_weights + token_idx * top_k;
    std::int64_t* out_ids = topk_ids + token_idx * top_k;

    __shared__ float s_scalar;
    __shared__ ValIdx s_best;

    float local_max = -INFINITY;
    for (std::int64_t e = tid; e < num_experts; e += kRouterBlockSize) {
        local_max = fmaxf(local_max, row_logits[e]);
    }
    const float row_max = block_reduce_max<kRouterBlockSize>(local_max, &s_scalar);

    float local_sum = 0.0F;
    for (std::int64_t e = tid; e < num_experts; e += kRouterBlockSize) {
        local_sum += expf(row_logits[e] - row_max);
    }
    const float row_sum = block_reduce_sum<kRouterBlockSize>(local_sum, &s_scalar);
    const float inv_sum = (row_sum > 0.0F) ? (1.0F / row_sum) : 0.0F;

    float topk_sum = 0.0F;
    for (std::int64_t r = 0; r < top_k; ++r) {
        ValIdx local_best{-INFINITY, num_experts};
        for (std::int64_t e = tid; e < num_experts; e += kRouterBlockSize) {
            bool used = false;
            for (std::int64_t prev = 0; prev < r; ++prev) {
                if (out_ids[prev] == e) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                const float prob = expf(row_logits[e] - row_max) * inv_sum;
                local_best = better_val_idx(local_best, ValIdx{prob, e});
            }
        }
        const ValIdx best = block_reduce_argmax<kRouterBlockSize>(local_best, &s_best);
        if (tid == 0) {
            out_ids[r] = best.idx;
            out_w[r] = best.val;
        }
        topk_sum += best.val;
        __syncthreads();
    }

    if (renormalize && topk_sum > 0.0F) {
        const float inv_topk_sum = 1.0F / topk_sum;
        for (std::int64_t r = tid; r < top_k; r += kRouterBlockSize) {
            out_w[r] *= inv_topk_sum;
        }
    }
}

__global__ void count_experts_kernel(
    const std::int64_t* topk_ids,
    std::int64_t* expert_offsets,
    const std::int64_t total_routed) {
    const std::int64_t e = static_cast<std::int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid >> 5;
    constexpr int kNumWarps = kPermuteBlockSize / kWarpSize;

    std::int64_t local_count = 0;
    for (std::int64_t i = tid; i < total_routed; i += kPermuteBlockSize) {
        if (topk_ids[i] == e) {
            ++local_count;
        }
    }

    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        local_count += __shfl_down_sync(kFullMask, local_count, offset);
    }

    __shared__ std::int64_t s_warps[kNumWarps];
    if (lane == 0) {
        s_warps[warp_id] = local_count;
    }
    __syncthreads();

    if (tid == 0) {
        std::int64_t total = 0;
        for (int w = 0; w < kNumWarps; ++w) {
            total += s_warps[w];
        }
        expert_offsets[e + 1] = total;
        if (e == 0) {
            expert_offsets[0] = 0;
        }
    }
}

__global__ void scan_expert_offsets_kernel(std::int64_t* expert_offsets, const std::int64_t num_experts) {
    if (threadIdx.x != 0) {
        return;
    }
    std::int64_t running = 0;
    expert_offsets[0] = 0;
    for (std::int64_t e = 1; e <= num_experts; ++e) {
        running += expert_offsets[e];
        expert_offsets[e] = running;
    }
}

__global__ void scatter_sorted_indices_kernel(
    const std::int64_t* topk_ids,
    const std::int64_t* expert_offsets,
    std::int64_t* sorted_token_indices,
    const std::int64_t total_routed) {
    const std::int64_t e = static_cast<std::int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ int s_scan[kPermuteBlockSize];
    std::int64_t write_pos = expert_offsets[e];

    for (std::int64_t base = 0; base < total_routed; base += kPermuteBlockSize) {
        const std::int64_t r = base + tid;
        const int match = (r < total_routed && topk_ids[r] == e) ? 1 : 0;
        s_scan[tid] = match;
        __syncthreads();

        for (int offset = 1; offset < kPermuteBlockSize; offset <<= 1) {
            const int prev = (tid >= offset) ? s_scan[tid - offset] : 0;
            __syncthreads();
            s_scan[tid] += prev;
            __syncthreads();
        }

        if (match) {
            const int rank = s_scan[tid] - 1;
            sorted_token_indices[write_pos + rank] = r;
        }
        write_pos += s_scan[kPermuteBlockSize - 1];
        __syncthreads();
    }
}

__global__ void gather_permuted_hidden_kernel(
    const float* hidden_states,
    const std::int64_t* sorted_token_indices,
    float* permuted_hidden,
    const std::int64_t total_routed,
    const std::int64_t hidden_dim,
    const std::int64_t top_k) {
    const std::int64_t idx = detail::global_thread_id_1d();
    const std::int64_t total = total_routed * hidden_dim;
    if (idx >= total) {
        return;
    }
    const std::int64_t row = idx / hidden_dim;
    const std::int64_t col = idx % hidden_dim;
    const std::int64_t entry_idx = sorted_token_indices[row];
    const std::int64_t token_idx = entry_idx / top_k;
    permuted_hidden[idx] = hidden_states[token_idx * hidden_dim + col];
}

__global__ void unpermute_atomic_kernel(
    const float* permuted_outputs,
    const std::int64_t* sorted_token_indices,
    const float* topk_weights,
    float* output,
    const std::int64_t num_tokens,
    const std::int64_t out_dim,
    const std::int64_t top_k) {
    const std::int64_t total_routed = num_tokens * top_k;
    const std::int64_t total = total_routed * out_dim;
    const std::int64_t idx = detail::global_thread_id_1d();
    if (idx >= total) {
        return;
    }

    const std::int64_t row = idx / out_dim;
    const std::int64_t col = idx % out_dim;
    const std::int64_t entry_idx = sorted_token_indices[row];
    if (entry_idx < 0 || entry_idx >= total_routed) {
        return;
    }

    const std::int64_t token_idx = entry_idx / top_k;
    const float weight = topk_weights[entry_idx];
    atomicAdd(&output[token_idx * out_dim + col], weight * permuted_outputs[idx]);
}

constexpr int kGemmTile = 16;

__device__ __forceinline__ std::int64_t find_expert_for_row(
    const std::int64_t row,
    const std::int64_t* expert_offsets,
    const std::int64_t num_experts) {
    if (row < expert_offsets[0] || row >= expert_offsets[num_experts]) {
        return -1;
    }
    std::int64_t lo = 0;
    std::int64_t hi = num_experts;
    while (lo < hi) {
        const std::int64_t mid = lo + (hi - lo) / 2;
        if (expert_offsets[mid + 1] <= row) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo < num_experts && expert_offsets[lo] <= row && row < expert_offsets[lo + 1]) {
        return lo;
    }
    return -1;
}

__global__ void grouped_sgemm_kernel(
    const float* inputs,
    const float* weights,
    const std::int64_t* expert_offsets,
    float* outputs,
    const std::int64_t total_tokens,
    const std::int64_t num_experts,
    const std::int64_t k_dim,
    const std::int64_t n_dim) {
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const std::int64_t m = static_cast<std::int64_t>(blockIdx.y) * kGemmTile + ty;
    const std::int64_t n = static_cast<std::int64_t>(blockIdx.x) * kGemmTile + tx;

    const bool valid_m = m < total_tokens;
    const std::int64_t expert_id = valid_m ? find_expert_for_row(m, expert_offsets, num_experts) : -1;

    __shared__ float s_a[kGemmTile][kGemmTile + 1];
    float acc = 0.0F;

    for (std::int64_t k_base = 0; k_base < k_dim; k_base += kGemmTile) {
        const std::int64_t k_idx = k_base + tx;
        s_a[ty][tx] = (valid_m && k_idx < k_dim) ? inputs[m * k_dim + k_idx] : 0.0F;
        __syncthreads();

        if (valid_m && n < n_dim && expert_id >= 0) {
            const std::int64_t remaining = k_dim - k_base;
            const int valid_k = static_cast<int>(remaining < kGemmTile ? remaining : kGemmTile);
            const float* w_expert = weights + expert_id * k_dim * n_dim;
            for (int kk = 0; kk < valid_k; ++kk) {
                acc += s_a[ty][kk] * w_expert[(k_base + kk) * n_dim + n];
            }
        }
        __syncthreads();
    }

    if (valid_m && n < n_dim) {
        outputs[m * n_dim + n] = acc;
    }
}

}  // namespace

cudaError_t moe_topk_router(
    const float* logits,
    float* topk_weights,
    std::int64_t* topk_ids,
    const std::int64_t num_tokens,
    const std::int64_t num_experts,
    const std::int64_t top_k,
    const bool renormalize,
    cudaStream_t stream) {
    if (num_tokens < 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts) {
        return cudaErrorInvalidValue;
    }
    if (num_tokens == 0) {
        return cudaSuccess;
    }
    if (logits == nullptr || topk_weights == nullptr || topk_ids == nullptr) {
        return cudaErrorInvalidValue;
    }

    moe_topk_router_kernel<<<static_cast<unsigned int>(num_tokens), kRouterBlockSize, 0, stream>>>(
        logits, topk_weights, topk_ids, num_experts, top_k, renormalize);
    return cudaGetLastError();
}

cudaError_t moe_token_permute(
    const float* hidden_states,
    const std::int64_t* topk_ids,
    float* permuted_hidden,
    std::int64_t* sorted_token_indices,
    std::int64_t* expert_offsets,
    const std::int64_t num_tokens,
    const std::int64_t hidden_dim,
    const std::int64_t top_k,
    const std::int64_t num_experts,
    cudaStream_t stream) {
    if (expert_offsets == nullptr || num_tokens < 0 || hidden_dim <= 0 || top_k <= 0 || num_experts <= 0 ||
        num_experts > kMaxExpertsScan) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t total_routed = num_tokens * top_k;
    if (total_routed == 0) {
        return cudaMemsetAsync(
            expert_offsets,
            0,
            static_cast<std::size_t>(num_experts + 1) * sizeof(std::int64_t),
            stream);
    }
    if (hidden_states == nullptr || topk_ids == nullptr || permuted_hidden == nullptr ||
        sorted_token_indices == nullptr) {
        return cudaErrorInvalidValue;
    }

    count_experts_kernel<<<static_cast<unsigned int>(num_experts), kPermuteBlockSize, 0, stream>>>(
        topk_ids, expert_offsets, total_routed);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }

    scan_expert_offsets_kernel<<<1, 1, 0, stream>>>(expert_offsets, num_experts);
    status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }

    scatter_sorted_indices_kernel<<<static_cast<unsigned int>(num_experts), kPermuteBlockSize, 0, stream>>>(
        topk_ids, expert_offsets, sorted_token_indices, total_routed);
    status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }

    const std::int64_t total_elems = total_routed * hidden_dim;
    gather_permuted_hidden_kernel<<<detail::launch_blocks_1d(total_elems), detail::kDefaultBlockSize, 0, stream>>>(
        hidden_states, sorted_token_indices, permuted_hidden, total_routed, hidden_dim, top_k);
    return cudaGetLastError();
}

cudaError_t moe_token_unpermute(
    const float* permuted_outputs,
    const std::int64_t* sorted_token_indices,
    const float* topk_weights,
    float* output,
    const std::int64_t num_tokens,
    const std::int64_t out_dim,
    const std::int64_t top_k,
    cudaStream_t stream) {
    if (num_tokens < 0 || out_dim <= 0 || top_k <= 0) {
        return cudaErrorInvalidValue;
    }
    if (num_tokens == 0) {
        return cudaSuccess;
    }
    if (permuted_outputs == nullptr || sorted_token_indices == nullptr || topk_weights == nullptr ||
        output == nullptr) {
        return cudaErrorInvalidValue;
    }

    const cudaError_t status = cudaMemsetAsync(
        output,
        0,
        static_cast<std::size_t>(num_tokens * out_dim) * sizeof(float),
        stream);
    if (status != cudaSuccess) {
        return status;
    }

    const std::int64_t total = num_tokens * top_k * out_dim;
    unpermute_atomic_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        permuted_outputs, sorted_token_indices, topk_weights, output, num_tokens, out_dim, top_k);
    return cudaGetLastError();
}

cudaError_t grouped_sgemm(
    const float* inputs,
    const float* weights,
    const std::int64_t* expert_offsets,
    float* outputs,
    const std::int64_t total_tokens,
    const std::int64_t num_experts,
    const std::int64_t k_dim,
    const std::int64_t n_dim,
    cudaStream_t stream) {
    if (total_tokens < 0 || num_experts <= 0 || k_dim <= 0 || n_dim <= 0) {
        return cudaErrorInvalidValue;
    }
    if (total_tokens == 0) {
        return cudaSuccess;
    }
    if (inputs == nullptr || weights == nullptr || expert_offsets == nullptr || outputs == nullptr) {
        return cudaErrorInvalidValue;
    }

    const dim3 block(kGemmTile, kGemmTile);
    const dim3 grid(
        static_cast<unsigned int>(detail::ceil_div(n_dim, static_cast<std::int64_t>(kGemmTile))),
        static_cast<unsigned int>(detail::ceil_div(total_tokens, static_cast<std::int64_t>(kGemmTile))));
    grouped_sgemm_kernel<<<grid, block, 0, stream>>>(
        inputs, weights, expert_offsets, outputs, total_tokens, num_experts, k_dim, n_dim);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
