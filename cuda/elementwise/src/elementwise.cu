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

__global__ void bias_add_kernel(
    const float* input,
    const float* bias,
    float* output,
    const std::int64_t numel,
    const std::int64_t inner_size) {
    const std::int64_t index = detail::global_thread_id_1d();
    if (index < numel) {
        output[index] = input[index] + bias[index % inner_size];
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

struct DivOp {
    __device__ float operator()(const float a, const float b) const { return a / b; }
};

template <typename Op>
cudaError_t launch_binary(
    const float* a,
    const float* b,
    float* output,
    const std::int64_t numel,
    cudaStream_t stream,
    Op op) {
    if (a == nullptr || b == nullptr || output == nullptr || numel <= 0) {
        return cudaErrorInvalidValue;
    }
    binary_kernel<<<detail::launch_blocks_1d(numel), detail::kDefaultBlockSize, 0, stream>>>(
        a, b, output, numel, op);
    return cudaGetLastError();
}

}  // namespace

cudaError_t add(const float* a, const float* b, float* output, const std::int64_t numel, cudaStream_t stream) {
    return launch_binary(a, b, output, numel, stream, AddOp {});
}

cudaError_t sub(const float* a, const float* b, float* output, const std::int64_t numel, cudaStream_t stream) {
    return launch_binary(a, b, output, numel, stream, SubOp {});
}

cudaError_t mul(const float* a, const float* b, float* output, const std::int64_t numel, cudaStream_t stream) {
    return launch_binary(a, b, output, numel, stream, MulOp {});
}

cudaError_t div(const float* a, const float* b, float* output, const std::int64_t numel, cudaStream_t stream) {
    return launch_binary(a, b, output, numel, stream, DivOp {});
}

cudaError_t bias_add(
    const float* input,
    const float* bias,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t inner_size,
    cudaStream_t stream) {
    if (input == nullptr || bias == nullptr || output == nullptr || outer_size <= 0 || inner_size <= 0) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t numel = outer_size * inner_size;
    bias_add_kernel<<<detail::launch_blocks_1d(numel), detail::kDefaultBlockSize, 0, stream>>>(
        input, bias, output, numel, inner_size);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
