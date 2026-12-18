#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace wgkernel::cuda {

cudaError_t resize2d_nearest_nchw(
    const float* input,
    float* output,
    std::int64_t n,
    std::int64_t c,
    std::int64_t in_h,
    std::int64_t in_w,
    std::int64_t out_h,
    std::int64_t out_w,
    cudaStream_t stream = nullptr);

cudaError_t resize2d_bilinear_nchw(
    const float* input,
    float* output,
    std::int64_t n,
    std::int64_t c,
    std::int64_t in_h,
    std::int64_t in_w,
    std::int64_t out_h,
    std::int64_t out_w,
    bool align_corners = false,
    cudaStream_t stream = nullptr);

cudaError_t grid_sample_nchw(
    const float* input,
    const float* grid,
    float* output,
    std::int64_t n,
    std::int64_t c,
    std::int64_t in_h,
    std::int64_t in_w,
    std::int64_t out_h,
    std::int64_t out_w,
    bool align_corners = false,
    cudaStream_t stream = nullptr);

std::size_t nms_2d_workspace_size(std::int64_t num_boxes);

cudaError_t nms_2d(
    const float* boxes,
    const float* scores,
    std::int64_t* kept_indices,
    std::int64_t* num_kept,
    void* workspace,
    std::size_t workspace_bytes,
    std::int64_t num_boxes,
    float iou_threshold,
    cudaStream_t stream = nullptr);

}  // namespace wgkernel::cuda
