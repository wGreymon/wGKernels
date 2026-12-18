#pragma once

#include <cuda_runtime.h>
#include <math.h>

namespace wgkernel::cuda::attention_detail {

constexpr int kWarpSize = 32;
constexpr unsigned kFullMask = 0xffffffffU;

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
    __shared__ float warp_vals[kNumWarps];

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp_id = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) {
        warp_vals[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float acc = (lane < kNumWarps) ? warp_vals[lane] : -INFINITY;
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
    __shared__ float warp_vals[kNumWarps];

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp_id = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        warp_vals[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float acc = (lane < kNumWarps) ? warp_vals[lane] : 0.0F;
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            *shared_scalar = acc;
        }
    }
    __syncthreads();
    return *shared_scalar;
}

}  // namespace wgkernel::cuda::attention_detail
