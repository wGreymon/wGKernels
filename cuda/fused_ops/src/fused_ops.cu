#include "cuda/fused_ops.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>
#include <math.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

constexpr int kWarpSize = 32;
constexpr unsigned kFullMask = 0xffffffffU;
constexpr int kRmsBlockSize = 256;
constexpr float kInvSqrt2 = 0.70710678118654752440F;

__device__ __forceinline__ float silu_scalar(const float x) {
    return x / (1.0F + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

__global__ void fused_swiglu_kernel(
    const float* gate,
    const float* up,
    float* output,
    const std::int64_t numel) {
    const std::int64_t idx = detail::global_thread_id_1d();
    if (idx < numel) {
        output[idx] = silu_scalar(gate[idx]) * up[idx];
    }
}

__global__ void fused_residual_rmsnorm_kernel(
    const float* input,
    const float* residual,
    const float* weight,
    float* output,
    float* updated_residual,
    const std::int64_t hidden_dim,
    const float eps) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWarpSize - 1);
    const int warp_id = tid >> 5;
    constexpr int kNumWarps = kRmsBlockSize / kWarpSize;

    const float* in_row = input + row * hidden_dim;
    const float* res_row = residual + row * hidden_dim;
    float* out_row = output + row * hidden_dim;
    float* upd_row = updated_residual + row * hidden_dim;

    float local_sq = 0.0F;
    for (std::int64_t d = tid; d < hidden_dim; d += kRmsBlockSize) {
        const float r = in_row[d] + res_row[d];
        upd_row[d] = r;
        local_sq += r * r;
    }

    local_sq = warp_reduce_sum(local_sq);
    __shared__ float s_warps[kNumWarps];
    __shared__ float s_inv_rms;
    if (lane == 0) {
        s_warps[warp_id] = local_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float acc = (lane < kNumWarps) ? s_warps[lane] : 0.0F;
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            s_inv_rms = rsqrtf(acc / static_cast<float>(hidden_dim) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    for (std::int64_t d = tid; d < hidden_dim; d += kRmsBlockSize) {
        out_row[d] = upd_row[d] * inv_rms * weight[d];
    }
}

__global__ void fused_bias_relu_kernel(
    const float* input,
    const float* bias,
    float* output,
    const std::int64_t channels,
    const std::int64_t inner_size,
    const std::int64_t total) {
    const std::int64_t idx = detail::global_thread_id_1d();
    if (idx < total) {
        const std::int64_t c = (idx / inner_size) % channels;
        const float x = input[idx] + bias[c];
        output[idx] = fmaxf(x, 0.0F);
    }
}

__global__ void fused_bias_gelu_kernel(
    const float* input,
    const float* bias,
    float* output,
    const std::int64_t channels,
    const std::int64_t inner_size,
    const std::int64_t total) {
    const std::int64_t idx = detail::global_thread_id_1d();
    if (idx < total) {
        const std::int64_t c = (idx / inner_size) % channels;
        const float x = input[idx] + bias[c];
        output[idx] = 0.5F * x * (1.0F + erff(x * kInvSqrt2));
    }
}

__global__ void fused_conv2d_bias_silu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    const std::int64_t in_channels,
    const std::int64_t in_h,
    const std::int64_t in_w,
    const std::int64_t out_channels,
    const std::int64_t kernel_h,
    const std::int64_t kernel_w,
    const std::int64_t out_h,
    const std::int64_t out_w,
    const std::int64_t stride_h,
    const std::int64_t stride_w,
    const std::int64_t pad_h,
    const std::int64_t pad_w,
    const std::int64_t dilation_h,
    const std::int64_t dilation_w,
    const std::int64_t in_channels_per_group,
    const std::int64_t out_channels_per_group,
    const std::int64_t total) {
    const std::int64_t idx = detail::global_thread_id_1d();
    if (idx >= total) {
        return;
    }

    const std::int64_t ow = idx % out_w;
    std::int64_t tmp = idx / out_w;
    const std::int64_t oh = tmp % out_h;
    tmp /= out_h;
    const std::int64_t oc = tmp % out_channels;
    const std::int64_t batch_idx = tmp / out_channels;

    const std::int64_t group = oc / out_channels_per_group;
    const std::int64_t ic_base = group * in_channels_per_group;

    const float* in_batch = input + batch_idx * in_channels * in_h * in_w;
    const float* w_oc = weight + oc * in_channels_per_group * kernel_h * kernel_w;

    float acc = (bias != nullptr) ? bias[oc] : 0.0F;
    for (std::int64_t ic_rel = 0; ic_rel < in_channels_per_group; ++ic_rel) {
        const float* in_plane = in_batch + (ic_base + ic_rel) * in_h * in_w;
        const float* w_plane = w_oc + ic_rel * kernel_h * kernel_w;
        for (std::int64_t kh = 0; kh < kernel_h; ++kh) {
            const std::int64_t ih = oh * stride_h - pad_h + kh * dilation_h;
            if (ih < 0 || ih >= in_h) {
                continue;
            }
            for (std::int64_t kw = 0; kw < kernel_w; ++kw) {
                const std::int64_t iw = ow * stride_w - pad_w + kw * dilation_w;
                if (iw >= 0 && iw < in_w) {
                    acc += in_plane[ih * in_w + iw] * w_plane[kh * kernel_w + kw];
                }
            }
        }
    }

    output[idx] = silu_scalar(acc);
}

}  // namespace

cudaError_t fused_swiglu(
    const float* gate,
    const float* up,
    float* output,
    const std::int64_t numel,
    cudaStream_t stream) {
    if (gate == nullptr || up == nullptr || output == nullptr || numel <= 0) {
        return cudaErrorInvalidValue;
    }
    fused_swiglu_kernel<<<detail::launch_blocks_1d(numel), detail::kDefaultBlockSize, 0, stream>>>(
        gate, up, output, numel);
    return cudaGetLastError();
}

cudaError_t fused_residual_rmsnorm(
    const float* input,
    const float* residual,
    const float* weight,
    float* output,
    float* updated_residual,
    const std::int64_t num_rows,
    const std::int64_t hidden_dim,
    const float eps,
    cudaStream_t stream) {
    if (input == nullptr || residual == nullptr || weight == nullptr || output == nullptr ||
        updated_residual == nullptr || num_rows <= 0 || hidden_dim <= 0 || eps <= 0.0F) {
        return cudaErrorInvalidValue;
    }
    fused_residual_rmsnorm_kernel<<<static_cast<unsigned int>(num_rows), kRmsBlockSize, 0, stream>>>(
        input, residual, weight, output, updated_residual, hidden_dim, eps);
    return cudaGetLastError();
}

cudaError_t fused_bias_relu(
    const float* input,
    const float* bias,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t channels,
    const std::int64_t inner_size,
    cudaStream_t stream) {
    if (input == nullptr || bias == nullptr || output == nullptr || outer_size <= 0 || channels <= 0 ||
        inner_size <= 0) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t total = outer_size * channels * inner_size;
    fused_bias_relu_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        input, bias, output, channels, inner_size, total);
    return cudaGetLastError();
}

cudaError_t fused_bias_gelu(
    const float* input,
    const float* bias,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t channels,
    const std::int64_t inner_size,
    cudaStream_t stream) {
    if (input == nullptr || bias == nullptr || output == nullptr || outer_size <= 0 || channels <= 0 ||
        inner_size <= 0) {
        return cudaErrorInvalidValue;
    }
    const std::int64_t total = outer_size * channels * inner_size;
    fused_bias_gelu_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        input, bias, output, channels, inner_size, total);
    return cudaGetLastError();
}

cudaError_t fused_conv2d_bias_silu(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    const std::int64_t batch,
    const std::int64_t in_channels,
    const std::int64_t in_h,
    const std::int64_t in_w,
    const std::int64_t out_channels,
    const std::int64_t kernel_h,
    const std::int64_t kernel_w,
    const std::int64_t out_h,
    const std::int64_t out_w,
    const std::int64_t stride_h,
    const std::int64_t stride_w,
    const std::int64_t pad_h,
    const std::int64_t pad_w,
    const std::int64_t dilation_h,
    const std::int64_t dilation_w,
    const std::int64_t groups,
    cudaStream_t stream) {
    if (input == nullptr || weight == nullptr || output == nullptr || batch <= 0 || in_channels <= 0 ||
        in_h <= 0 || in_w <= 0 || out_channels <= 0 || kernel_h <= 0 || kernel_w <= 0 || out_h <= 0 ||
        out_w <= 0 || stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 || dilation_h <= 0 ||
        dilation_w <= 0 || groups <= 0 || (in_channels % groups) != 0 || (out_channels % groups) != 0) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t in_cpg = in_channels / groups;
    const std::int64_t out_cpg = out_channels / groups;
    const std::int64_t total = batch * out_channels * out_h * out_w;
    fused_conv2d_bias_silu_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        input,
        weight,
        bias,
        output,
        in_channels,
        in_h,
        in_w,
        out_channels,
        kernel_h,
        kernel_w,
        out_h,
        out_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        in_cpg,
        out_cpg,
        total);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
