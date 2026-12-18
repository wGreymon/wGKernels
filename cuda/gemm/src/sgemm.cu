#include "cuda/gemm.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

constexpr int kTile = 16;

__global__ void sgemm_naive_kernel(
    const float* lhs,
    const float* rhs,
    float* output,
    const std::int64_t m,
    const std::int64_t n,
    const std::int64_t k) {
    const std::int64_t col = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (row >= m || col >= n) {
        return;
    }

    float acc = 0.0f;
    for (std::int64_t inner = 0; inner < k; ++inner) {
        acc += lhs[row * k + inner] * rhs[inner * n + col];
    }
    output[row * n + col] = acc;
}

__global__ void sgemm_tiled_kernel(
    const float* lhs,
    const float* rhs,
    float* output,
    const std::int64_t m,
    const std::int64_t n,
    const std::int64_t k) {
    __shared__ float tile_a[kTile][kTile];
    __shared__ float tile_b[kTile][kTile];

    const std::int64_t col = static_cast<std::int64_t>(blockIdx.x) * kTile + threadIdx.x;
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.y) * kTile + threadIdx.y;

    float acc = 0.0f;
    const std::int64_t num_tiles = (k + kTile - 1) / kTile;
    for (std::int64_t t = 0; t < num_tiles; ++t) {
        const std::int64_t a_col = t * kTile + threadIdx.x;
        tile_a[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k) ? lhs[row * k + a_col] : 0.0f;

        const std::int64_t b_row = t * kTile + threadIdx.y;
        tile_b[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? rhs[b_row * n + col] : 0.0f;

        __syncthreads();

        for (int e = 0; e < kTile; ++e) {
            acc += tile_a[threadIdx.y][e] * tile_b[e][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        output[row * n + col] = acc;
    }
}

__global__ void batched_sgemm_tiled_kernel(
    const float* lhs,
    const float* rhs,
    float* output,
    const std::int64_t m,
    const std::int64_t n,
    const std::int64_t k) {
    __shared__ float tile_a[kTile][kTile];
    __shared__ float tile_b[kTile][kTile];

    const std::int64_t b = blockIdx.z;
    const float* a_batch = lhs + b * (m * k);
    const float* b_batch = rhs + b * (k * n);
    float* c_batch = output + b * (m * n);

    const std::int64_t col = static_cast<std::int64_t>(blockIdx.x) * kTile + threadIdx.x;
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.y) * kTile + threadIdx.y;

    float acc = 0.0f;
    const std::int64_t num_tiles = (k + kTile - 1) / kTile;
    for (std::int64_t t = 0; t < num_tiles; ++t) {
        const std::int64_t a_col = t * kTile + threadIdx.x;
        tile_a[threadIdx.y][threadIdx.x] =
            (row < m && a_col < k) ? a_batch[row * k + a_col] : 0.0f;

        const std::int64_t b_row = t * kTile + threadIdx.y;
        tile_b[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? b_batch[b_row * n + col] : 0.0f;

        __syncthreads();

        for (int e = 0; e < kTile; ++e) {
            acc += tile_a[threadIdx.y][e] * tile_b[e][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        c_batch[row * n + col] = acc;
    }
}

}  // namespace

cudaError_t sgemm(
    const float* lhs,
    const float* rhs,
    float* output,
    const std::int64_t m,
    const std::int64_t n,
    const std::int64_t k,
    cudaStream_t stream) {
    if (lhs == nullptr || rhs == nullptr || output == nullptr || m <= 0 || n <= 0 || k <= 0) {
        return cudaErrorInvalidValue;
    }

    const dim3 block(kTile, kTile);
    const dim3 grid(
        static_cast<unsigned>((n + kTile - 1) / kTile),
        static_cast<unsigned>((m + kTile - 1) / kTile));
    sgemm_naive_kernel<<<grid, block, 0, stream>>>(lhs, rhs, output, m, n, k);
    return cudaGetLastError();
}

cudaError_t sgemm_tiled(
    const float* lhs,
    const float* rhs,
    float* output,
    const std::int64_t m,
    const std::int64_t n,
    const std::int64_t k,
    cudaStream_t stream) {
    if (lhs == nullptr || rhs == nullptr || output == nullptr || m <= 0 || n <= 0 || k <= 0) {
        return cudaErrorInvalidValue;
    }

    const dim3 block(kTile, kTile);
    const dim3 grid(
        static_cast<unsigned>((n + kTile - 1) / kTile),
        static_cast<unsigned>((m + kTile - 1) / kTile));
    sgemm_tiled_kernel<<<grid, block, 0, stream>>>(lhs, rhs, output, m, n, k);
    return cudaGetLastError();
}

cudaError_t batched_sgemm(
    const float* lhs,
    const float* rhs,
    float* output,
    const std::int64_t batch,
    const std::int64_t m,
    const std::int64_t n,
    const std::int64_t k,
    cudaStream_t stream) {
    if (lhs == nullptr || rhs == nullptr || output == nullptr || batch <= 0 || m <= 0 || n <= 0 || k <= 0) {
        return cudaErrorInvalidValue;
    }

    const dim3 block(kTile, kTile);
    const dim3 grid(
        static_cast<unsigned>((n + kTile - 1) / kTile),
        static_cast<unsigned>((m + kTile - 1) / kTile),
        static_cast<unsigned>(batch));
    batched_sgemm_tiled_kernel<<<grid, block, 0, stream>>>(lhs, rhs, output, m, n, k);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
