#include "cuda/resize.hpp"
#include "wgkernel/cuda/launch.cuh"

#include <cuda_runtime.h>
#include <math.h>

#include <cstddef>
#include <cstdint>

namespace wgkernel::cuda {
namespace {

constexpr int kNmsBlockSize = 256;

std::int64_t next_power_of_two(const std::int64_t n) {
    std::int64_t p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

__global__ void resize2d_nearest_nchw_kernel(
    const float* input,
    float* output,
    const std::int64_t c,
    const std::int64_t in_h,
    const std::int64_t in_w,
    const std::int64_t out_h,
    const std::int64_t out_w,
    const double scale_h,
    const double scale_w,
    const std::int64_t total) {
    const std::int64_t idx = detail::global_thread_id_1d();
    if (idx >= total) {
        return;
    }

    const std::int64_t ow = idx % out_w;
    std::int64_t tmp = idx / out_w;
    const std::int64_t oh = tmp % out_h;
    tmp /= out_h;
    const std::int64_t ch = tmp % c;
    const std::int64_t batch = tmp / c;

    std::int64_t ih = static_cast<std::int64_t>(floor(static_cast<double>(oh) * scale_h));
    if (ih >= in_h) {
        ih = in_h - 1;
    }
    std::int64_t iw = static_cast<std::int64_t>(floor(static_cast<double>(ow) * scale_w));
    if (iw >= in_w) {
        iw = in_w - 1;
    }

    output[idx] = input[((batch * c + ch) * in_h + ih) * in_w + iw];
}

__device__ __forceinline__ double compute_bilinear_source_coord(
    const std::int64_t dst,
    const std::int64_t in_size,
    const std::int64_t out_size,
    const bool align_corners) {
    if (align_corners) {
        const double scale = (out_size > 1) ? (static_cast<double>(in_size - 1) / static_cast<double>(out_size - 1)) : 0.0;
        return static_cast<double>(dst) * scale;
    }
    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    const double val = (static_cast<double>(dst) + 0.5) * scale - 0.5;
    return (val > 0.0) ? val : 0.0;
}

__global__ void resize2d_bilinear_nchw_kernel(
    const float* input,
    float* output,
    const std::int64_t c,
    const std::int64_t in_h,
    const std::int64_t in_w,
    const std::int64_t out_h,
    const std::int64_t out_w,
    const bool align_corners,
    const std::int64_t total) {
    const std::int64_t idx = detail::global_thread_id_1d();
    if (idx >= total) {
        return;
    }

    const std::int64_t ow = idx % out_w;
    std::int64_t tmp = idx / out_w;
    const std::int64_t oh = tmp % out_h;
    tmp /= out_h;
    const std::int64_t ch = tmp % c;
    const std::int64_t batch = tmp / c;

    const double src_y = compute_bilinear_source_coord(oh, in_h, out_h, align_corners);
    const double src_x = compute_bilinear_source_coord(ow, in_w, out_w, align_corners);

    std::int64_t y0 = static_cast<std::int64_t>(floor(src_y));
    if (y0 < 0) {
        y0 = 0;
    } else if (y0 >= in_h) {
        y0 = in_h - 1;
    }
    const std::int64_t y1 = (y0 + 1 < in_h) ? (y0 + 1) : y0;
    const float wy1 = (y0 == y1) ? 0.0F : static_cast<float>(src_y - static_cast<double>(y0));
    const float wy0 = 1.0F - wy1;

    std::int64_t x0 = static_cast<std::int64_t>(floor(src_x));
    if (x0 < 0) {
        x0 = 0;
    } else if (x0 >= in_w) {
        x0 = in_w - 1;
    }
    const std::int64_t x1 = (x0 + 1 < in_w) ? (x0 + 1) : x0;
    const float wx1 = (x0 == x1) ? 0.0F : static_cast<float>(src_x - static_cast<double>(x0));
    const float wx0 = 1.0F - wx1;

    const float* in_plane = input + (batch * c + ch) * in_h * in_w;
    const float v00 = in_plane[y0 * in_w + x0];
    const float v01 = in_plane[y0 * in_w + x1];
    const float v10 = in_plane[y1 * in_w + x0];
    const float v11 = in_plane[y1 * in_w + x1];

    output[idx] = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
}

__global__ void grid_sample_nchw_kernel(
    const float* input,
    const float* grid,
    float* output,
    const std::int64_t c,
    const std::int64_t in_h,
    const std::int64_t in_w,
    const std::int64_t out_h,
    const std::int64_t out_w,
    const bool align_corners,
    const std::int64_t total) {
    const std::int64_t idx = detail::global_thread_id_1d();
    if (idx >= total) {
        return;
    }

    const std::int64_t ow = idx % out_w;
    std::int64_t tmp = idx / out_w;
    const std::int64_t oh = tmp % out_h;
    tmp /= out_h;
    const std::int64_t ch = tmp % c;
    const std::int64_t batch = tmp / c;

    const std::int64_t grid_base = ((batch * out_h + oh) * out_w + ow) * 2;
    const float gx = grid[grid_base + 0];
    const float gy = grid[grid_base + 1];

    float ix = 0.0F;
    float iy = 0.0F;
    if (align_corners) {
        ix = ((gx + 1.0F) * 0.5F) * static_cast<float>(in_w - 1);
        iy = ((gy + 1.0F) * 0.5F) * static_cast<float>(in_h - 1);
    } else {
        ix = ((gx + 1.0F) * static_cast<float>(in_w) - 1.0F) * 0.5F;
        iy = ((gy + 1.0F) * static_cast<float>(in_h) - 1.0F) * 0.5F;
    }

    const std::int64_t ix_nw = static_cast<std::int64_t>(floorf(ix));
    const std::int64_t iy_nw = static_cast<std::int64_t>(floorf(iy));
    const std::int64_t ix_ne = ix_nw + 1;
    const std::int64_t iy_ne = iy_nw;
    const std::int64_t ix_sw = ix_nw;
    const std::int64_t iy_sw = iy_nw + 1;
    const std::int64_t ix_se = ix_nw + 1;
    const std::int64_t iy_se = iy_nw + 1;

    const float tx = ix - static_cast<float>(ix_nw);
    const float ty = iy - static_cast<float>(iy_nw);
    const float w_nw = (1.0F - tx) * (1.0F - ty);
    const float w_ne = tx * (1.0F - ty);
    const float w_sw = (1.0F - tx) * ty;
    const float w_se = tx * ty;

    const float* in_plane = input + (batch * c + ch) * in_h * in_w;
    float out_val = 0.0F;
    if (iy_nw >= 0 && iy_nw < in_h && ix_nw >= 0 && ix_nw < in_w) {
        out_val += w_nw * in_plane[iy_nw * in_w + ix_nw];
    }
    if (iy_ne >= 0 && iy_ne < in_h && ix_ne >= 0 && ix_ne < in_w) {
        out_val += w_ne * in_plane[iy_ne * in_w + ix_ne];
    }
    if (iy_sw >= 0 && iy_sw < in_h && ix_sw >= 0 && ix_sw < in_w) {
        out_val += w_sw * in_plane[iy_sw * in_w + ix_sw];
    }
    if (iy_se >= 0 && iy_se < in_h && ix_se >= 0 && ix_se < in_w) {
        out_val += w_se * in_plane[iy_se * in_w + ix_se];
    }

    output[idx] = out_val;
}

__global__ void init_nms_workspace_kernel(
    std::int64_t* sorted_indices,
    std::uint8_t* suppressed,
    const std::int64_t num_boxes,
    const std::int64_t padded_n) {
    const std::int64_t i = detail::global_thread_id_1d();
    if (i >= padded_n) {
        return;
    }
    sorted_indices[i] = (i < num_boxes) ? i : -1;
    if (i < num_boxes) {
        suppressed[i] = 0;
    }
}

__global__ void bitonic_sort_indices_step_kernel(
    const float* scores,
    std::int64_t* sorted_indices,
    const std::int64_t padded_n,
    const std::int64_t k,
    const std::int64_t j) {
    const std::int64_t idx = detail::global_thread_id_1d();
    if (idx >= padded_n) {
        return;
    }
    const std::int64_t ixj = idx ^ j;
    if (ixj <= idx) {
        return;
    }

    const std::int64_t a = sorted_indices[idx];
    const std::int64_t b = sorted_indices[ixj];
    const float sa = (a >= 0) ? scores[a] : -INFINITY;
    const float sb = (b >= 0) ? scores[b] : -INFINITY;

    bool a_first = false;
    if (sa > sb) {
        a_first = true;
    } else if (sa == sb) {
        if (a >= 0 && b >= 0) {
            a_first = (a < b);
        } else {
            a_first = (a >= 0);
        }
    }

    const bool ascending_pair = ((idx & k) == 0);
    if (ascending_pair ? (!a_first) : a_first) {
        sorted_indices[idx] = b;
        sorted_indices[ixj] = a;
    }
}

__global__ void nms_greedy_suppress_kernel(
    const float* boxes,
    const std::int64_t* sorted_indices,
    std::uint8_t* suppressed,
    std::int64_t* kept_indices,
    std::int64_t* num_kept,
    const std::int64_t num_boxes,
    const float iou_threshold) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ std::int64_t s_kept_count;
    if (tid == 0) {
        s_kept_count = 0;
    }
    __syncthreads();

    for (std::int64_t i = 0; i < num_boxes; ++i) {
        if (!suppressed[i]) {
            const std::int64_t idx_i = sorted_indices[i];
            if (tid == 0) {
                kept_indices[s_kept_count] = idx_i;
                ++s_kept_count;
            }
            const float x1_i = boxes[idx_i * 4 + 0];
            const float y1_i = boxes[idx_i * 4 + 1];
            const float x2_i = boxes[idx_i * 4 + 2];
            const float y2_i = boxes[idx_i * 4 + 3];
            const float area_i = fmaxf(0.0F, x2_i - x1_i) * fmaxf(0.0F, y2_i - y1_i);

            for (std::int64_t j = i + 1 + tid; j < num_boxes; j += kNmsBlockSize) {
                if (!suppressed[j]) {
                    const std::int64_t idx_j = sorted_indices[j];
                    const float x1_j = boxes[idx_j * 4 + 0];
                    const float y1_j = boxes[idx_j * 4 + 1];
                    const float x2_j = boxes[idx_j * 4 + 2];
                    const float y2_j = boxes[idx_j * 4 + 3];
                    const float xx1 = fmaxf(x1_i, x1_j);
                    const float yy1 = fmaxf(y1_i, y1_j);
                    const float xx2 = fminf(x2_i, x2_j);
                    const float yy2 = fminf(y2_i, y2_j);
                    const float inter = fmaxf(0.0F, xx2 - xx1) * fmaxf(0.0F, yy2 - yy1);
                    const float area_j = fmaxf(0.0F, x2_j - x1_j) * fmaxf(0.0F, y2_j - y1_j);
                    const float uni = area_i + area_j - inter;
                    const float iou = (uni > 0.0F) ? (inter / uni) : 0.0F;
                    if (iou > iou_threshold) {
                        suppressed[j] = 1;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        *num_kept = s_kept_count;
    }
}

}  // namespace

cudaError_t resize2d_nearest_nchw(
    const float* input,
    float* output,
    const std::int64_t n,
    const std::int64_t c,
    const std::int64_t in_h,
    const std::int64_t in_w,
    const std::int64_t out_h,
    const std::int64_t out_w,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || n <= 0 || c <= 0 || in_h <= 0 || in_w <= 0 ||
        out_h <= 0 || out_w <= 0) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t total = n * c * out_h * out_w;
    const double scale_h = static_cast<double>(in_h) / static_cast<double>(out_h);
    const double scale_w = static_cast<double>(in_w) / static_cast<double>(out_w);
    resize2d_nearest_nchw_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        input, output, c, in_h, in_w, out_h, out_w, scale_h, scale_w, total);
    return cudaGetLastError();
}

cudaError_t resize2d_bilinear_nchw(
    const float* input,
    float* output,
    const std::int64_t n,
    const std::int64_t c,
    const std::int64_t in_h,
    const std::int64_t in_w,
    const std::int64_t out_h,
    const std::int64_t out_w,
    const bool align_corners,
    cudaStream_t stream) {
    if (input == nullptr || output == nullptr || n <= 0 || c <= 0 || in_h <= 0 || in_w <= 0 ||
        out_h <= 0 || out_w <= 0) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t total = n * c * out_h * out_w;
    resize2d_bilinear_nchw_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        input, output, c, in_h, in_w, out_h, out_w, align_corners, total);
    return cudaGetLastError();
}

cudaError_t grid_sample_nchw(
    const float* input,
    const float* grid,
    float* output,
    const std::int64_t n,
    const std::int64_t c,
    const std::int64_t in_h,
    const std::int64_t in_w,
    const std::int64_t out_h,
    const std::int64_t out_w,
    const bool align_corners,
    cudaStream_t stream) {
    if (input == nullptr || grid == nullptr || output == nullptr || n <= 0 || c <= 0 || in_h <= 0 || in_w <= 0 ||
        out_h <= 0 || out_w <= 0) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t total = n * c * out_h * out_w;
    grid_sample_nchw_kernel<<<detail::launch_blocks_1d(total), detail::kDefaultBlockSize, 0, stream>>>(
        input, grid, output, c, in_h, in_w, out_h, out_w, align_corners, total);
    return cudaGetLastError();
}

std::size_t nms_2d_workspace_size(const std::int64_t num_boxes) {
    if (num_boxes <= 0) {
        return 0;
    }
    const std::int64_t padded_n = next_power_of_two(num_boxes);
    return static_cast<std::size_t>(padded_n) * sizeof(std::int64_t) +
        static_cast<std::size_t>(num_boxes) * sizeof(std::uint8_t);
}

cudaError_t nms_2d(
    const float* boxes,
    const float* scores,
    std::int64_t* kept_indices,
    std::int64_t* num_kept,
    void* workspace,
    const std::size_t workspace_bytes,
    const std::int64_t num_boxes,
    const float iou_threshold,
    cudaStream_t stream) {
    if (num_kept == nullptr || num_boxes < 0 || iou_threshold < 0.0F) {
        return cudaErrorInvalidValue;
    }
    if (num_boxes == 0) {
        return cudaMemsetAsync(num_kept, 0, sizeof(std::int64_t), stream);
    }
    if (boxes == nullptr || scores == nullptr || kept_indices == nullptr || workspace == nullptr ||
        workspace_bytes < nms_2d_workspace_size(num_boxes)) {
        return cudaErrorInvalidValue;
    }

    const std::int64_t padded_n = next_power_of_two(num_boxes);
    auto* sorted_indices = static_cast<std::int64_t*>(workspace);
    auto* suppressed = reinterpret_cast<std::uint8_t*>(sorted_indices + padded_n);

    init_nms_workspace_kernel<<<detail::launch_blocks_1d(padded_n), detail::kDefaultBlockSize, 0, stream>>>(
        sorted_indices, suppressed, num_boxes, padded_n);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }

    for (std::int64_t k = 2; k <= padded_n; k <<= 1) {
        for (std::int64_t j = k >> 1; j > 0; j >>= 1) {
            bitonic_sort_indices_step_kernel<<<detail::launch_blocks_1d(padded_n), detail::kDefaultBlockSize, 0, stream>>>(
                scores, sorted_indices, padded_n, k, j);
            status = cudaGetLastError();
            if (status != cudaSuccess) {
                return status;
            }
        }
    }

    nms_greedy_suppress_kernel<<<1, kNmsBlockSize, 0, stream>>>(
        boxes, sorted_indices, suppressed, kept_indices, num_kept, num_boxes, iou_threshold);
    return cudaGetLastError();
}

}  // namespace wgkernel::cuda
