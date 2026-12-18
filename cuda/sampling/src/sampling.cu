#include "cuda/sampling.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>
#include <math.h>

#include <cstddef>
#include <cstdint>

namespace wgkernel::cuda {
namespace {

constexpr int kScanBlockSize = 256;
constexpr int kSamplingBlockSize = 256;
constexpr int kMaxSamplingVocabSize = 4096;

__global__ void block_scan_kernel(
    const float* input,
    float* output,
    float* block_sums,
    const std::int64_t numel,
    const bool exclusive) {
    __shared__ float s_buf[kScanBlockSize];
    const int tid = static_cast<int>(threadIdx.x);
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * kScanBlockSize + tid;

    const float x = (idx < numel) ? input[idx] : 0.0F;
    s_buf[tid] = x;
    __syncthreads();

    for (int offset = 1; offset < kScanBlockSize; offset <<= 1) {
        const float prev = (tid >= offset) ? s_buf[tid - offset] : 0.0F;
        __syncthreads();
        s_buf[tid] += prev;
        __syncthreads();
    }

    const float inclusive = s_buf[tid];
    if (idx < numel) {
        const float excl = (tid == 0) ? 0.0F : s_buf[tid - 1];
        output[idx] = exclusive ? excl : inclusive;
    }
    if (block_sums != nullptr && tid == kScanBlockSize - 1) {
        block_sums[blockIdx.x] = inclusive;
    }
}

__global__ void add_block_offsets_kernel(
    float* output,
    const float* block_offsets,
    const std::int64_t numel) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * kScanBlockSize + threadIdx.x;
    if (idx < numel) {
        output[idx] += block_offsets[blockIdx.x];
    }
}

__global__ void topk_topp_sampling_kernel(
    const float* probs,
    const float* uniform_samples,
    std::int64_t* output_ids,
    const std::int64_t vocab_size,
    const int padded_m,
    const std::int64_t top_k,
    const float top_p) {
    const std::int64_t b = static_cast<std::int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ float s_probs[kMaxSamplingVocabSize];
    __shared__ std::int32_t s_ids[kMaxSamplingVocabSize];

    const float* row_probs = probs + b * vocab_size;
    for (int i = tid; i < padded_m; i += kSamplingBlockSize) {
        if (i < vocab_size) {
            s_probs[i] = row_probs[i];
            s_ids[i] = static_cast<std::int32_t>(i);
        } else {
            s_probs[i] = -INFINITY;
            s_ids[i] = static_cast<std::int32_t>(vocab_size);
        }
    }
    __syncthreads();

    for (int k = 2; k <= padded_m; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int idx = tid; idx < padded_m; idx += kSamplingBlockSize) {
                const int ixj = idx ^ j;
                if (ixj > idx) {
                    const bool ascending_pair = ((idx & k) == 0);
                    const float p0 = s_probs[idx];
                    const float p1 = s_probs[ixj];
                    const std::int32_t id0 = s_ids[idx];
                    const std::int32_t id1 = s_ids[ixj];
                    const bool zero_first = (p0 > p1) || (p0 == p1 && id0 < id1);
                    if (ascending_pair ? (!zero_first) : zero_first) {
                        s_probs[idx] = p1;
                        s_probs[ixj] = p0;
                        s_ids[idx] = id1;
                        s_ids[ixj] = id0;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const std::int64_t effective_k = (top_k <= 0 || top_k > vocab_size) ? vocab_size : top_k;
        float cum = 0.0F;
        std::int64_t keep_count = 0;
        for (std::int64_t r = 0; r < effective_k; ++r) {
            if (r == 0 || cum < top_p) {
                cum += s_probs[r];
                ++keep_count;
            } else {
                break;
            }
        }

        const float threshold = uniform_samples[b] * cum;
        float running = 0.0F;
        std::int64_t chosen_r = keep_count - 1;
        for (std::int64_t r = 0; r < keep_count; ++r) {
            running += s_probs[r];
            if (running > threshold) {
                chosen_r = r;
                break;
            }
        }
        output_ids[b] = static_cast<std::int64_t>(s_ids[chosen_r]);
    }
}

}  // namespace

std::size_t prefix_sum_1d_workspace_size(const std::int64_t numel) {
    if (numel <= kScanBlockSize) {
        return 0;
    }
    std::size_t total_bytes = 0;
    std::int64_t n = numel;
    while (n > kScanBlockSize) {
        const std::int64_t blocks = detail::ceil_div(n, static_cast<std::int64_t>(kScanBlockSize));
        total_bytes += static_cast<std::size_t>(2 * blocks) * sizeof(float);
        n = blocks;
    }
    return total_bytes;
}

cudaError_t prefix_sum_1d(
    const float* input,
    float* output,
    const std::int64_t numel,
    void* workspace,
    const std::size_t workspace_bytes,
    const bool exclusive,
    cudaStream_t stream) {
    if (numel < 0) {
        return cudaErrorInvalidValue;
    }
    if (numel == 0) {
        return cudaSuccess;
    }
    if (input == nullptr || output == nullptr) {
        return cudaErrorInvalidValue;
    }

    const std::size_t required = prefix_sum_1d_workspace_size(numel);
    if (workspace_bytes < required || (required > 0 && workspace == nullptr)) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t blocks = detail::ceil_div(numel, static_cast<std::int64_t>(kScanBlockSize));
    if (blocks == 1) {
        block_scan_kernel<<<1, kScanBlockSize, 0, stream>>>(input, output, nullptr, numel, exclusive);
        return cudaGetLastError();
    }

    auto* base_ptr = static_cast<char*>(workspace);
    float* block_sums = reinterpret_cast<float*>(base_ptr);
    float* block_offsets = block_sums + blocks;
    const std::size_t level_bytes = static_cast<std::size_t>(2 * blocks) * sizeof(float);

    block_scan_kernel<<<static_cast<unsigned int>(blocks), kScanBlockSize, 0, stream>>>(
        input, output, block_sums, numel, exclusive);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }

    status = prefix_sum_1d(
        block_sums,
        block_offsets,
        blocks,
        base_ptr + level_bytes,
        workspace_bytes - level_bytes,
        true,
        stream);
    if (status != cudaSuccess) {
        return status;
    }

    add_block_offsets_kernel<<<static_cast<unsigned int>(blocks), kScanBlockSize, 0, stream>>>(
        output, block_offsets, numel);
    return cudaGetLastError();
}

cudaError_t topk_topp_sampling(
    const float* probs,
    const float* uniform_samples,
    std::int64_t* output_ids,
    const std::int64_t batch,
    const std::int64_t vocab_size,
    const std::int64_t top_k,
    const float top_p,
    cudaStream_t stream) {
    if (batch < 0 || vocab_size <= 0 || vocab_size > kMaxSamplingVocabSize || top_k < 0 ||
        top_p <= 0.0F || top_p > 1.0F) {
        return cudaErrorInvalidValue;
    }
    if (batch == 0) {
        return cudaSuccess;
    }
    if (probs == nullptr || uniform_samples == nullptr || output_ids == nullptr) {
        return cudaErrorInvalidValue;
    }

    int padded_m = 1;
    while (padded_m < vocab_size) {
        padded_m <<= 1;
    }

    topk_topp_sampling_kernel<<<static_cast<unsigned int>(batch), kSamplingBlockSize, 0, stream>>>(
        probs, uniform_samples, output_ids, vocab_size, padded_m, top_k, top_p);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
