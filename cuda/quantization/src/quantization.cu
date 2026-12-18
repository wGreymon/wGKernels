#include "cuda/quantization.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

constexpr int kWarpSize = 32;
constexpr unsigned kFullMask = 0xffffffffU;
constexpr int kReduceBlockSize = 256;
constexpr int kW8A8Tile = 16;

__device__ __forceinline__ std::int8_t float_to_int8_clamped(
    const float val,
    const float min_val,
    const float max_val) {
    float q = rintf(val);
    q = fmaxf(min_val, fminf(max_val, q));
    return static_cast<std::int8_t>(static_cast<int>(q));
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

__global__ void quantize_per_tensor_int8_kernel(
    const float* input,
    std::int8_t* output,
    const std::int64_t numel,
    const float inv_scale) {
    const std::int64_t idx = detail::global_thread_id_1d();
    if (idx < numel) {
        output[idx] = float_to_int8_clamped(input[idx] * inv_scale, -128.0F, 127.0F);
    }
}

__global__ void dequantize_per_tensor_int8_kernel(
    const std::int8_t* input,
    float* output,
    const std::int64_t numel,
    const float scale) {
    const std::int64_t idx = detail::global_thread_id_1d();
    if (idx < numel) {
        output[idx] = static_cast<float>(input[idx]) * scale;
    }
}

__global__ void quantize_per_token_int8_kernel(
    const float* input,
    std::int8_t* output,
    float* scales,
    const std::int64_t hidden_dim) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid >> 5;
    constexpr int kNumWarps = kReduceBlockSize / kWarpSize;

    const float* x_row = input + row * hidden_dim;
    std::int8_t* out_row = output + row * hidden_dim;

    float local_max = 0.0F;
    for (std::int64_t d = tid; d < hidden_dim; d += kReduceBlockSize) {
        local_max = fmaxf(local_max, fabsf(x_row[d]));
    }

    local_max = warp_reduce_max(local_max);
    __shared__ float s_warps[kNumWarps];
    __shared__ float s_inv_scale;
    if (lane == 0) {
        s_warps[warp_id] = local_max;
    }
    __syncthreads();

    if (warp_id == 0) {
        float acc = (lane < kNumWarps) ? s_warps[lane] : 0.0F;
        acc = warp_reduce_max(acc);
        if (lane == 0) {
            const float scale = (acc > 0.0F) ? (acc / 127.0F) : 1.0F;
            scales[row] = scale;
            s_inv_scale = 1.0F / scale;
        }
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    for (std::int64_t d = tid; d < hidden_dim; d += kReduceBlockSize) {
        out_row[d] = float_to_int8_clamped(x_row[d] * inv_scale, -127.0F, 127.0F);
    }
}

__global__ void w8a8_gemm_kernel(
    const std::int8_t* act_int8,
    const std::int8_t* weight_int8,
    const float* act_scales,
    const float* weight_scales,
    float* output,
    const std::int64_t m,
    const std::int64_t n,
    const std::int64_t k) {
    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const std::int64_t row_m = static_cast<std::int64_t>(blockIdx.y) * kW8A8Tile + ty;
    const std::int64_t col_n = static_cast<std::int64_t>(blockIdx.x) * kW8A8Tile + tx;
    const std::int64_t load_n = static_cast<std::int64_t>(blockIdx.x) * kW8A8Tile + ty;

    __shared__ std::int8_t s_a[kW8A8Tile][kW8A8Tile + 1];
    __shared__ std::int8_t s_w[kW8A8Tile][kW8A8Tile + 1];

    std::int32_t acc = 0;
    for (std::int64_t k_base = 0; k_base < k; k_base += kW8A8Tile) {
        const std::int64_t k_idx = k_base + tx;
        s_a[ty][tx] = (row_m < m && k_idx < k) ? act_int8[row_m * k + k_idx] : static_cast<std::int8_t>(0);
        s_w[ty][tx] = (load_n < n && k_idx < k) ? weight_int8[load_n * k + k_idx] : static_cast<std::int8_t>(0);
        __syncthreads();

        const std::int64_t remaining = k - k_base;
        const int valid_k = static_cast<int>(remaining < kW8A8Tile ? remaining : kW8A8Tile);
        for (int kk = 0; kk < valid_k; ++kk) {
            acc += static_cast<std::int32_t>(s_a[ty][kk]) * static_cast<std::int32_t>(s_w[tx][kk]);
        }
        __syncthreads();
    }

    if (row_m < m && col_n < n) {
        output[row_m * n + col_n] = static_cast<float>(acc) * act_scales[row_m] * weight_scales[col_n];
    }
}

__global__ void w8a16_gemv_kernel(
    const __half* x_fp16,
    const std::int8_t* weight_int8,
    const float* weight_scales,
    __half* output_fp16,
    const std::int64_t k) {
    const std::int64_t n_idx = static_cast<std::int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid >> 5;
    constexpr int kNumWarps = kReduceBlockSize / kWarpSize;

    const std::int8_t* w_row = weight_int8 + n_idx * k;
    float local_sum = 0.0F;
    for (std::int64_t ki = tid; ki < k; ki += kReduceBlockSize) {
        local_sum += __half2float(x_fp16[ki]) * static_cast<float>(w_row[ki]);
    }

    local_sum = warp_reduce_sum(local_sum);
    __shared__ float s_warps[kNumWarps];
    if (lane == 0) {
        s_warps[warp_id] = local_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane < kNumWarps) ? s_warps[lane] : 0.0F;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            output_fp16[n_idx] = __float2half(total * weight_scales[n_idx]);
        }
    }
}

}  // namespace

cudaError_t quantize_per_tensor_int8(
    const float* input,
    std::int8_t* output,
    const std::int64_t numel,
    const float scale,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || numel <= 0 || scale <= 0.0F) {
        return cudaErrorInvalidValue;
    }
    const float inv_scale = 1.0F / scale;
    quantize_per_tensor_int8_kernel<<<detail::launch_blocks_1d(numel), detail::kDefaultBlockSize, 0, stream>>>(
        input, output, numel, inv_scale);
    return cudaGetLastError();
}

cudaError_t dequantize_per_tensor_int8(
    const std::int8_t* input,
    float* output,
    const std::int64_t numel,
    const float scale,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || numel <= 0 || scale <= 0.0F) {
        return cudaErrorInvalidValue;
    }
    dequantize_per_tensor_int8_kernel<<<detail::launch_blocks_1d(numel), detail::kDefaultBlockSize, 0, stream>>>(
        input, output, numel, scale);
    return cudaGetLastError();
}

cudaError_t quantize_per_token_int8(
    const float* input,
    std::int8_t* output,
    float* scales,
    const std::int64_t num_tokens,
    const std::int64_t hidden_dim,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || scales == nullptr || num_tokens <= 0 || hidden_dim <= 0) {
        return cudaErrorInvalidValue;
    }
    quantize_per_token_int8_kernel<<<static_cast<unsigned int>(num_tokens), kReduceBlockSize, 0, stream>>>(
        input, output, scales, hidden_dim);
    return cudaGetLastError();
}

cudaError_t w8a8_gemm(
    const std::int8_t* act_int8,
    const std::int8_t* weight_int8,
    const float* act_scales,
    const float* weight_scales,
    float* output,
    const std::int64_t m,
    const std::int64_t n,
    const std::int64_t k,
    cudaStream_t stream) {
    if (act_int8 == nullptr || weight_int8 == nullptr || act_scales == nullptr || weight_scales == nullptr ||
        output == nullptr || m <= 0 || n <= 0 || k <= 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 block(kW8A8Tile, kW8A8Tile);
    const dim3 grid(
        static_cast<unsigned int>(detail::ceil_div(n, static_cast<std::int64_t>(kW8A8Tile))),
        static_cast<unsigned int>(detail::ceil_div(m, static_cast<std::int64_t>(kW8A8Tile))));
    w8a8_gemm_kernel<<<grid, block, 0, stream>>>(act_int8, weight_int8, act_scales, weight_scales, output, m, n, k);
    return cudaGetLastError();
}

cudaError_t w8a16_gemv(
    const void* x_fp16,
    const std::int8_t* weight_int8,
    const float* weight_scales,
    void* output_fp16,
    const std::int64_t n,
    const std::int64_t k,
    cudaStream_t stream) {
    if (x_fp16 == nullptr || weight_int8 == nullptr || weight_scales == nullptr || output_fp16 == nullptr ||
        n <= 0 || k <= 0) {
        return cudaErrorInvalidValue;
    }
    w8a16_gemv_kernel<<<static_cast<unsigned int>(n), kReduceBlockSize, 0, stream>>>(
        static_cast<const __half*>(x_fp16),
        weight_int8,
        weight_scales,
        static_cast<__half*>(output_fp16),
        k);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
