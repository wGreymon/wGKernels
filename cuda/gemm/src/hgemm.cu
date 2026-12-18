#include "cuda/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

constexpr int kTile = 16;

__global__ void hgemm_tiled_kernel(
    const __half* lhs,
    const __half* rhs,
    __half* output,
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
            (row < m && a_col < k) ? __half2float(lhs[row * k + a_col]) : 0.0f;

        const std::int64_t b_row = t * kTile + threadIdx.y;
        tile_b[threadIdx.y][threadIdx.x] =
            (b_row < k && col < n) ? __half2float(rhs[b_row * n + col]) : 0.0f;

        __syncthreads();

        for (int e = 0; e < kTile; ++e) {
            acc += tile_a[threadIdx.y][e] * tile_b[e][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        output[row * n + col] = __float2half(acc);
    }
}

}  // namespace

cudaError_t hgemm(
    const void* lhs,
    const void* rhs,
    void* output,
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
    hgemm_tiled_kernel<<<grid, block, 0, stream>>>(
        static_cast<const __half*>(lhs),
        static_cast<const __half*>(rhs),
        static_cast<__half*>(output),
        m,
        n,
        k);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
