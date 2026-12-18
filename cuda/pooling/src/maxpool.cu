#include "cuda/pooling.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace wgkernel::cuda {
namespace {

__global__ void maxpool2d_nchw_kernel(
    const float* input,
    float* output,
    const int c,
    const int h_in,
    const int w_in,
    const int h_out,
    const int w_out,
    const int k_h,
    const int k_w,
    const int stride_h,
    const int stride_w,
    const int pad_h,
    const int pad_w,
    const std::int64_t total) {
    const std::int64_t linear = detail::global_thread_id_1d();
    if (linear >= total) {
        return;
    }

    std::int64_t tmp = linear;
    const std::int64_t ow = tmp % w_out;
    tmp /= w_out;
    const std::int64_t oh = tmp % h_out;
    tmp /= h_out;
    const std::int64_t channel = tmp % c;
    const std::int64_t batch = tmp / c;

    float max_value = -INFINITY;
    for (int kh = 0; kh < k_h; ++kh) {
        const std::int64_t ih = oh * stride_h - pad_h + kh;
        if (ih < 0 || ih >= h_in) {
            continue;
        }
        for (int kw = 0; kw < k_w; ++kw) {
            const std::int64_t iw = ow * stride_w - pad_w + kw;
            if (iw < 0 || iw >= w_in) {
                continue;
            }
            const std::int64_t input_index = ((batch * c + channel) * h_in + ih) * w_in + iw;
            const float value = input[input_index];
            max_value = value > max_value ? value : max_value;
        }
    }
    output[linear] = max_value;
}

}  // namespace

cudaError_t maxpool2d_nchw(
    const float* input,
    float* output,
    const int n,
    const int c,
    const int h_in,
    const int w_in,
    const int h_out,
    const int w_out,
    const int k_h,
    const int k_w,
    const int stride_h,
    const int stride_w,
    const int pad_h,
    const int pad_w,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || n <= 0 || c <= 0 || h_in <= 0 || w_in <= 0 || h_out <= 0 ||
        w_out <= 0 || k_h <= 0 || k_w <= 0 || stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t total = static_cast<std::int64_t>(n) * c * h_out * w_out;
    maxpool2d_nchw_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        input,
        output,
        c,
        h_in,
        w_in,
        h_out,
        w_out,
        k_h,
        k_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        total);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
