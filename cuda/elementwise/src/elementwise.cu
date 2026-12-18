#include "cuda/elementwise.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

template <typename Op>
__global__ void binary_kernel(
    const float* a,
    const float* b,
    float* output,
    const std::int64_t numel,
    Op op) {
    const std::int64_t index = detail::global_thread_id_1d();
    if (index < numel) {
        output[index] = op(a[index], b[index]);
    }
}

struct AddOp {
    __device__ float operator()(const float a, const float b) const { return a + b; }
};

struct SubOp {
    __device__ float operator()(const float a, const float b) const { return a - b; }
};

struct MulOp {
    __device__ float operator()(const float a, const float b) const { return a * b; }
};

bool invalid_binary_args(const float* a, const float* b, const float* output, const std::int64_t numel) {
    return a == nullptr || b == nullptr || output == nullptr || numel <= 0;
}

}  // namespace

cudaError_t add(const float* a, const float* b, float* output, const std::int64_t numel, cudaStream_t stream) {
    if (invalid_binary_args(a, b, output, numel)) {
        return cudaErrorInvalidValue;
    }
    binary_kernel<<<detail::launch_blocks_1d(numel), detail::kDefaultBlockSize, 0, stream>>>(
        a, b, output, numel, AddOp {});
    return cudaGetLastError();
}

cudaError_t sub(const float* a, const float* b, float* output, const std::int64_t numel, cudaStream_t stream) {
    if (invalid_binary_args(a, b, output, numel)) {
        return cudaErrorInvalidValue;
    }
    binary_kernel<<<detail::launch_blocks_1d(numel), detail::kDefaultBlockSize, 0, stream>>>(
        a, b, output, numel, SubOp {});
    return cudaGetLastError();
}

cudaError_t mul(const float* a, const float* b, float* output, const std::int64_t numel, cudaStream_t stream) {
    if (invalid_binary_args(a, b, output, numel)) {
        return cudaErrorInvalidValue;
    }
    binary_kernel<<<detail::launch_blocks_1d(numel), detail::kDefaultBlockSize, 0, stream>>>(
        a, b, output, numel, MulOp {});
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
