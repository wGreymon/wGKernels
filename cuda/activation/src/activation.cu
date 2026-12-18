#include "cuda/activation.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace wgkernel::cuda {
namespace {

template <typename Op>
__global__ void unary_kernel(const float* input, float* output, const std::int64_t numel, Op op) {
    const std::int64_t index = detail::global_thread_id_1d();
    if (index < numel) {
        output[index] = op(input[index]);
    }
}

struct SiluOp {
    __device__ float operator()(const float x) const { return x / (1.0f + expf(-x)); }
};

struct SigmoidOp {
    __device__ float operator()(const float x) const { return 1.0f / (1.0f + expf(-x)); }
};

struct ExpOp {
    __device__ float operator()(const float x) const { return expf(x); }
};

struct ReluOp {
    __device__ float operator()(const float x) const { return x > 0.0f ? x : 0.0f; }
};

struct GeluOp {
    __device__ float operator()(const float x) const {
        constexpr float kInvSqrt2 = 0.70710678118654752440f;
        return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
    }
};

template <typename Op>
cudaError_t launch_unary(const float* input, float* output, const std::int64_t numel, cudaStream_t stream, Op op) {
    if (input == nullptr || output == nullptr || numel <= 0) {
        return cudaErrorInvalidValue;
    }
    unary_kernel<<<detail::launch_blocks_1d(numel), detail::kDefaultBlockSize, 0, stream>>>(input, output, numel, op);
    return cudaGetLastError();
}

}  // namespace

cudaError_t silu(const float* input, float* output, const std::int64_t numel, cudaStream_t stream) {
    return launch_unary(input, output, numel, stream, SiluOp {});
}

cudaError_t sigmoid(const float* input, float* output, const std::int64_t numel, cudaStream_t stream) {
    return launch_unary(input, output, numel, stream, SigmoidOp {});
}

cudaError_t exp(const float* input, float* output, const std::int64_t numel, cudaStream_t stream) {
    return launch_unary(input, output, numel, stream, ExpOp {});
}

cudaError_t relu(const float* input, float* output, const std::int64_t numel, cudaStream_t stream) {
    return launch_unary(input, output, numel, stream, ReluOp {});
}

cudaError_t gelu(const float* input, float* output, const std::int64_t numel, cudaStream_t stream) {
    return launch_unary(input, output, numel, stream, GeluOp {});
}

}  // namespace wgkernel::cuda
