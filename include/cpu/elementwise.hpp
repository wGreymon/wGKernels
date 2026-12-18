#pragma once

#include <cstdint>

namespace wgkernel::cpu {

void add(const float* lhs, const float* rhs, float* output, std::int64_t numel);
void sub(const float* lhs, const float* rhs, float* output, std::int64_t numel);
void mul(const float* lhs, const float* rhs, float* output, std::int64_t numel);
void div(const float* lhs, const float* rhs, float* output, std::int64_t numel);
void bias_add(
    const float* input,
    const float* bias,
    float* output,
    std::int64_t outer_size,
    std::int64_t inner_size);

}  // namespace wgkernel::cpu
