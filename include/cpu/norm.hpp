#pragma once

#include <cstdint>

namespace wgkernel::cpu {

void batchnorm2d_inference_nchw(
    const float* input,
    const float* scale,
    const float* bias,
    float* output,
    std::int64_t n,
    std::int64_t c,
    std::int64_t h,
    std::int64_t w);

void rmsnorm(
    const float* input,
    const float* weight,
    float* output,
    std::int64_t outer_size,
    std::int64_t hidden_size,
    float eps);

void layernorm(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    std::int64_t outer_size,
    std::int64_t hidden_size,
    float eps);

void groupnorm(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int n,
    int c,
    int h,
    int w,
    int num_groups,
    float eps);

}  // namespace wgkernel::cpu
