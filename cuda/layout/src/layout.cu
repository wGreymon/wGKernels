#include "cuda/layout.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

__global__ void concat_nchw_axis1_kernel(
    const float* a,
    const float* b,
    float* output,
    const int c_a,
    const int c_b,
    const int h,
    const int w,
    const std::int64_t total) {
    const std::int64_t linear = detail::global_thread_id_1d();
    if (linear >= total) {
        return;
    }

    const std::int64_t c_out = static_cast<std::int64_t>(c_a) + c_b;
    std::int64_t tmp = linear;
    const std::int64_t ow = tmp % w;
    tmp /= w;
    const std::int64_t oh = tmp % h;
    tmp /= h;
    const std::int64_t channel = tmp % c_out;
    const std::int64_t batch = tmp / c_out;

    if (channel < c_a) {
        output[linear] = a[((batch * c_a + channel) * h + oh) * w + ow];
    } else {
        const std::int64_t b_channel = channel - c_a;
        output[linear] = b[((batch * c_b + b_channel) * h + oh) * w + ow];
    }
}

__global__ void nchw_to_nhwc_kernel(
    const float* input,
    float* output,
    const int c,
    const int h,
    const int w,
    const std::int64_t total) {
    const std::int64_t linear = detail::global_thread_id_1d();
    if (linear >= total) {
        return;
    }

    std::int64_t tmp = linear;
    const std::int64_t channel = tmp % c;
    tmp /= c;
    const std::int64_t ow = tmp % w;
    tmp /= w;
    const std::int64_t oh = tmp % h;
    const std::int64_t batch = tmp / h;

    output[linear] = input[((batch * c + channel) * h + oh) * w + ow];
}

__global__ void nhwc_to_nchw_kernel(
    const float* input,
    float* output,
    const int c,
    const int h,
    const int w,
    const std::int64_t total) {
    const std::int64_t linear = detail::global_thread_id_1d();
    if (linear >= total) {
        return;
    }

    std::int64_t tmp = linear;
    const std::int64_t ow = tmp % w;
    tmp /= w;
    const std::int64_t oh = tmp % h;
    tmp /= h;
    const std::int64_t channel = tmp % c;
    const std::int64_t batch = tmp / c;

    output[linear] = input[((batch * h + oh) * w + ow) * c + channel];
}

__global__ void copy_1d_kernel(const float* input, float* output, const std::int64_t numel) {
    const std::int64_t index = detail::global_thread_id_1d();
    if (index < numel) {
        output[index] = input[index];
    }
}

__global__ void transpose_2d_kernel(
    const float* input,
    float* output,
    const std::int64_t rows,
    const std::int64_t cols,
    const std::int64_t total) {
    const std::int64_t index = detail::global_thread_id_1d();
    if (index >= total) {
        return;
    }
    const std::int64_t col = index % cols;
    const std::int64_t row = index / cols;
    output[col * rows + row] = input[index];
}

}  // namespace

cudaError_t concat_nchw_axis1(
    const float* a,
    const float* b,
    float* output,
    const int n,
    const int c_a,
    const int c_b,
    const int h,
    const int w,
    cudaStream_t stream) {
    if (a == nullptr || b == nullptr || output == nullptr || n <= 0 || c_a <= 0 || c_b <= 0 || h <= 0 || w <= 0) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t total = static_cast<std::int64_t>(n) * (c_a + c_b) * h * w;
    concat_nchw_axis1_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        a, b, output, c_a, c_b, h, w, total);
    return cudaGetLastError();
}

cudaError_t permute_nchw_to_nhwc(
    const float* input,
    float* output,
    const int n,
    const int c,
    const int h,
    const int w,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || n <= 0 || c <= 0 || h <= 0 || w <= 0) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t total = static_cast<std::int64_t>(n) * c * h * w;
    nchw_to_nhwc_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        input, output, c, h, w, total);
    return cudaGetLastError();
}

cudaError_t permute_nhwc_to_nchw(
    const float* input,
    float* output,
    const int n,
    const int c,
    const int h,
    const int w,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || n <= 0 || c <= 0 || h <= 0 || w <= 0) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t total = static_cast<std::int64_t>(n) * c * h * w;
    nhwc_to_nchw_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        input, output, c, h, w, total);
    return cudaGetLastError();
}

cudaError_t copy_1d(const float* input, float* output, const std::int64_t numel, cudaStream_t stream) {
    if (input == nullptr || output == nullptr || numel <= 0) {
        return cudaErrorInvalidValue;
    }
    copy_1d_kernel<<<detail::launch_blocks_1d(numel), detail::kDefaultBlockSize, 0, stream>>>(input, output, numel);
    return cudaGetLastError();
}

cudaError_t transpose_2d(
    const float* input,
    float* output,
    const std::int64_t rows,
    const std::int64_t cols,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || rows <= 0 || cols <= 0) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t total = rows * cols;
    transpose_2d_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        input, output, rows, cols, total);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
