#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda::detail {

constexpr int kDefaultBlockSize = 256;

inline std::int64_t ceil_div(const std::int64_t value, const std::int64_t divisor) {
    return (value + divisor - 1) / divisor;
}

inline int launch_blocks_1d(const std::int64_t numel, const int block_size = kDefaultBlockSize) {
    return static_cast<int>(ceil_div(numel, static_cast<std::int64_t>(block_size)));
}

inline __device__ std::int64_t global_thread_id_1d() {
    return static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

inline __device__ std::int64_t grid_stride_1d() {
    return static_cast<std::int64_t>(blockDim.x) * gridDim.x;
}

}  // namespace wgkernel::cuda::detail
