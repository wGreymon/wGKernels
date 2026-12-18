#include "cuda/embedding_indexing.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace wgkernel::cuda {
namespace {

__global__ void embedding_kernel(
    const float* weight,
    const std::int64_t* indices,
    float* output,
    const std::int64_t num_embeddings,
    const std::int64_t embedding_dim,
    const std::int64_t total) {
    const std::int64_t index = detail::global_thread_id_1d();
    if (index >= total) {
        return;
    }

    const std::int64_t index_pos = index / embedding_dim;
    const std::int64_t dim = index % embedding_dim;
    const std::int64_t emb_idx = indices[index_pos];
    output[index] = (emb_idx >= 0 && emb_idx < num_embeddings)
        ? weight[emb_idx * embedding_dim + dim]
        : 0.0f;
}

__global__ void slice_1d_kernel(
    const float* input,
    float* output,
    const std::int64_t input_numel,
    const std::int64_t start,
    const std::int64_t step,
    const std::int64_t output_numel) {
    const std::int64_t index = detail::global_thread_id_1d();
    if (index >= output_numel) {
        return;
    }
    const std::int64_t input_index = start + index * step;
    output[index] = (input_index >= 0 && input_index < input_numel) ? input[input_index] : 0.0f;
}

__global__ void gather_1d_kernel(
    const float* input,
    const std::int64_t input_numel,
    const std::int64_t* indices,
    float* output,
    const std::int64_t output_numel) {
    const std::int64_t index = detail::global_thread_id_1d();
    if (index >= output_numel) {
        return;
    }
    const std::int64_t src_index = indices[index];
    output[index] = (src_index >= 0 && src_index < input_numel) ? input[src_index] : 0.0f;
}

__global__ void topk_1d_kernel(
    const float* input,
    float* values,
    std::int64_t* indices,
    const std::int64_t numel,
    const int k) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }

    for (int out = 0; out < k; ++out) {
        float best_value = -INFINITY;
        std::int64_t best_index = -1;
        for (std::int64_t index = 0; index < numel; ++index) {
            bool used = false;
            for (int prev = 0; prev < out; ++prev) {
                if (indices[prev] == index) {
                    used = true;
                    break;
                }
            }
            const float val = input[index];
            if (!used && (best_index < 0 || val > best_value || (val == best_value && index < best_index))) {
                best_value = val;
                best_index = index;
            }
        }
        values[out] = best_value;
        indices[out] = best_index;
    }
}

__global__ void sort_1d_kernel(
    const float* input,
    float* values,
    std::int64_t* indices,
    const std::int64_t numel,
    const bool descending) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }

    for (std::int64_t index = 0; index < numel; ++index) {
        values[index] = input[index];
        indices[index] = index;
    }

    for (std::int64_t i = 0; i < numel; ++i) {
        for (std::int64_t j = i + 1; j < numel; ++j) {
            const bool value_better = descending ? (values[j] > values[i]) : (values[j] < values[i]);
            const bool tie_better = (values[j] == values[i]) && (indices[j] < indices[i]);
            if (value_better || tie_better) {
                const float value = values[i];
                values[i] = values[j];
                values[j] = value;
                const std::int64_t index = indices[i];
                indices[i] = indices[j];
                indices[j] = index;
            }
        }
    }
}

__global__ void scatter_1d_kernel(
    const std::int64_t* indices,
    const float* src,
    float* output,
    const std::int64_t dst_numel,
    const std::int64_t src_numel) {
    const std::int64_t index = detail::global_thread_id_1d();
    if (index >= src_numel) {
        return;
    }
    const std::int64_t dst_idx = indices[index];
    if (dst_idx >= 0 && dst_idx < dst_numel) {
        output[dst_idx] = src[index];
    }
}

}  // namespace

cudaError_t embedding(
    const float* weight,
    const std::int64_t* indices,
    float* output,
    const std::int64_t num_indices,
    const std::int64_t num_embeddings,
    const std::int64_t embedding_dim,
    cudaStream_t stream) {
    if (weight == nullptr || indices == nullptr || output == nullptr || num_indices <= 0 || num_embeddings <= 0 ||
        embedding_dim <= 0) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t total = num_indices * embedding_dim;
    embedding_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        weight, indices, output, num_embeddings, embedding_dim, total);
    return cudaGetLastError();
}

cudaError_t slice_1d(
    const float* input,
    float* output,
    const std::int64_t input_numel,
    const std::int64_t start,
    const std::int64_t step,
    const std::int64_t output_numel,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || input_numel <= 0 || step == 0 || output_numel <= 0) {
        return cudaErrorInvalidValue;
    }
    slice_1d_kernel<<<detail::launch_blocks_1d(output_numel), detail::kDefaultBlockSize, 0, stream>>>(
        input, output, input_numel, start, step, output_numel);
    return cudaGetLastError();
}

cudaError_t gather_1d(
    const float* input,
    const std::int64_t input_numel,
    const std::int64_t* indices,
    float* output,
    const std::int64_t output_numel,
    cudaStream_t stream) {
    if (input == nullptr || indices == nullptr || output == nullptr || input_numel <= 0 || output_numel <= 0) {
        return cudaErrorInvalidValue;
    }
    gather_1d_kernel<<<detail::launch_blocks_1d(output_numel), detail::kDefaultBlockSize, 0, stream>>>(
        input, input_numel, indices, output, output_numel);
    return cudaGetLastError();
}

cudaError_t topk_1d(
    const float* input,
    float* values,
    std::int64_t* indices,
    const std::int64_t numel,
    const int k,
    cudaStream_t stream) {
    if (input == nullptr || values == nullptr || indices == nullptr || numel <= 0 || k <= 0 || k > numel) {
        return cudaErrorInvalidValue;
    }
    topk_1d_kernel<<<1, 1, 0, stream>>>(input, values, indices, numel, k);
    return cudaGetLastError();
}

cudaError_t sort_1d(
    const float* input,
    float* values,
    std::int64_t* indices,
    const std::int64_t numel,
    const bool descending,
    cudaStream_t stream) {
    if (input == nullptr || values == nullptr || indices == nullptr || numel <= 0) {
        return cudaErrorInvalidValue;
    }
    sort_1d_kernel<<<1, 1, 0, stream>>>(input, values, indices, numel, descending);
    return cudaGetLastError();
}

cudaError_t scatter_1d(
    const float* dst,
    const std::int64_t dst_numel,
    const std::int64_t* indices,
    const float* src,
    float* output,
    const std::int64_t src_numel,
    cudaStream_t stream) {
    if (dst == nullptr || indices == nullptr || src == nullptr || output == nullptr || dst_numel <= 0 ||
        src_numel <= 0) {
        return cudaErrorInvalidValue;
    }
    const cudaError_t status = cudaMemcpyAsync(
        output, dst, static_cast<std::size_t>(dst_numel) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    if (status != cudaSuccess) {
        return status;
    }
    scatter_1d_kernel<<<detail::launch_blocks_1d(src_numel), detail::kDefaultBlockSize, 0, stream>>>(
        indices, src, output, dst_numel, src_numel);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
