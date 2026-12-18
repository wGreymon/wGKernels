#pragma once

#include <cstdint>

namespace wgkernel::cpu {

void concat_nchw_axis1(
    const float* a,
    const float* b,
    float* output,
    int n,
    int c_a,
    int c_b,
    int h,
    int w);

void permute_nchw_to_nhwc(
    const float* input,
    float* output,
    int n,
    int c,
    int h,
    int w);

void permute_nhwc_to_nchw(
    const float* input,
    float* output,
    int n,
    int c,
    int h,
    int w);

void copy_1d(const float* input, float* output, std::int64_t numel);

void transpose_2d(
    const float* input,
    float* output,
    std::int64_t rows,
    std::int64_t cols);

}  // namespace wgkernel::cpu
