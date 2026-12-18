#include "cuda/pooling.hpp"
#include "wgkernel/cuda/launch.cuh"
#include "wgkernel/cuda/reduce_utils.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace wgkernel::cuda {
namespace {

__global__ void avgpool2d_nchw_kernel(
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

    float sum = 0.0f;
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
            sum += input[((batch * c + channel) * h_in + ih) * w_in + iw];
        }
    }
    output[linear] = sum / static_cast<float>(k_h * k_w);
}

__global__ void global_avgpool2d_nchw_kernel(
    const float* input,
    float* output,
    const std::int64_t planes,
    const std::int64_t spatial) {
    __shared__ float warp_scratch[reduce_detail::kBlockSize / reduce_detail::kWarpSize];
    const float inv_spatial = 1.0f / static_cast<float>(spatial);

    for (std::int64_t plane = blockIdx.x; plane < planes; plane += gridDim.x) {
        const float* plane_in = input + plane * spatial;
        float local_sum = 0.0f;
        for (std::int64_t idx = threadIdx.x; idx < spatial; idx += blockDim.x) {
            local_sum += plane_in[idx];
        }
        const float sum = reduce_detail::block_reduce_warp(
            local_sum, warp_scratch, 0.0f, reduce_detail::SumReducer {});
        if (threadIdx.x == 0) {
            output[plane] = sum * inv_spatial;
        }
    }
}

}  // namespace

cudaError_t avgpool2d_nchw(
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
    avgpool2d_nchw_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        input, output, c, h_in, w_in, h_out, w_out, k_h, k_w, stride_h, stride_w, pad_h, pad_w, total);
    return cudaGetLastError();
}

cudaError_t global_avgpool2d_nchw(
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

    const std::int64_t planes = static_cast<std::int64_t>(n) * c;
    const std::int64_t spatial = static_cast<std::int64_t>(h) * w;
    const int blocks = static_cast<int>(std::min<std::int64_t>(planes, 65535));
    global_avgpool2d_nchw_kernel<<<blocks, reduce_detail::kBlockSize, 0, stream>>>(
        input, output, planes, spatial);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
