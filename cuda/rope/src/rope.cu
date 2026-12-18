#include "cuda/rope.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace wgkernel::cuda {
namespace {

__global__ void rope_1d_kernel(
    const float* x,
    const float* cos,
    const float* sin,
    float* output,
    const std::int64_t seq_len,
    const std::int64_t num_heads,
    const std::int64_t half_dim,
    const std::int64_t total_pairs) {
    const std::int64_t pair_idx = detail::global_thread_id_1d();
    if (pair_idx >= total_pairs) {
        return;
    }

    const std::int64_t q = pair_idx % half_dim;
    std::int64_t tmp = pair_idx / half_dim;
    const std::int64_t h = tmp % num_heads;
    tmp /= num_heads;
    const std::int64_t s = tmp % seq_len;
    const std::int64_t b = tmp / seq_len;

    const std::int64_t head_dim = half_dim * 2;
    const std::int64_t base = ((b * seq_len + s) * num_heads + h) * head_dim;
    const std::int64_t trig_idx = s * half_dim + q;

    const float x0 = x[base + q];
    const float x1 = x[base + half_dim + q];
    const float c = cos[trig_idx];
    const float sn = sin[trig_idx];
    output[base + q] = x0 * c - x1 * sn;
    output[base + half_dim + q] = x0 * sn + x1 * c;
}

__global__ void rope_2d_kernel(
    const float* x,
    const float* cos_h,
    const float* sin_h,
    const float* cos_w,
    const float* sin_w,
    float* output,
    const std::int64_t h_grid,
    const std::int64_t w_grid,
    const std::int64_t num_heads,
    const std::int64_t quarter_dim,
    const std::int64_t total_pairs) {
    const std::int64_t pair_idx = detail::global_thread_id_1d();
    if (pair_idx >= total_pairs) {
        return;
    }

    const std::int64_t half_dim = quarter_dim * 2;
    const std::int64_t head_dim = quarter_dim * 4;

    const std::int64_t p = pair_idx % half_dim;
    std::int64_t tmp = pair_idx / half_dim;
    const std::int64_t h = tmp % num_heads;
    tmp /= num_heads;
    const std::int64_t wg = tmp % w_grid;
    tmp /= w_grid;
    const std::int64_t hg = tmp % h_grid;
    const std::int64_t b = tmp / h_grid;

    const std::int64_t base = (((b * h_grid + hg) * w_grid + wg) * num_heads + h) * head_dim;
    if (p < quarter_dim) {
        const std::int64_t q = p;
        const std::int64_t trig_idx = hg * quarter_dim + q;
        const float x0 = x[base + q];
        const float x1 = x[base + quarter_dim + q];
        const float c = cos_h[trig_idx];
        const float sn = sin_h[trig_idx];
        output[base + q] = x0 * c - x1 * sn;
        output[base + quarter_dim + q] = x0 * sn + x1 * c;
    } else {
        const std::int64_t q = p - quarter_dim;
        const std::int64_t trig_idx = wg * quarter_dim + q;
        const float y0 = x[base + half_dim + q];
        const float y1 = x[base + half_dim + quarter_dim + q];
        const float c = cos_w[trig_idx];
        const float sn = sin_w[trig_idx];
        output[base + half_dim + q] = y0 * c - y1 * sn;
        output[base + half_dim + quarter_dim + q] = y0 * sn + y1 * c;
    }
}

}  // namespace

cudaError_t rope_1d(
    const float* x,
    const float* cos,
    const float* sin,
    float* output,
    const std::int64_t batch,
    const std::int64_t seq_len,
    const std::int64_t num_heads,
    const std::int64_t head_dim,
    cudaStream_t stream) {
    if (x == nullptr || cos == nullptr || sin == nullptr || output == nullptr ||
        batch <= 0 || seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t half_dim = head_dim / 2;
    const std::int64_t total_pairs = batch * seq_len * num_heads * half_dim;
    rope_1d_kernel<<<detail::launch_blocks_1d(total_pairs), detail::kDefaultBlockSize, 0, stream>>>(
        x, cos, sin, output, seq_len, num_heads, half_dim, total_pairs);
    return cudaGetLastError();
}

cudaError_t rope_2d(
    const float* x,
    const float* cos_h,
    const float* sin_h,
    const float* cos_w,
    const float* sin_w,
    float* output,
    const std::int64_t batch,
    const std::int64_t h_grid,
    const std::int64_t w_grid,
    const std::int64_t num_heads,
    const std::int64_t head_dim,
    cudaStream_t stream) {
    if (x == nullptr || cos_h == nullptr || sin_h == nullptr || cos_w == nullptr || sin_w == nullptr ||
        output == nullptr || batch <= 0 || h_grid <= 0 || w_grid <= 0 || num_heads <= 0 ||
        head_dim <= 0 || (head_dim % 4) != 0) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t quarter_dim = head_dim / 4;
    const std::int64_t total_pairs = batch * h_grid * w_grid * num_heads * (quarter_dim * 2);
    rope_2d_kernel<<<detail::launch_blocks_1d(total_pairs), detail::kDefaultBlockSize, 0, stream>>>(
        x, cos_h, sin_h, cos_w, sin_w, output, h_grid, w_grid, num_heads, quarter_dim, total_pairs);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
