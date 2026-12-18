#pragma once

#include <cstdint>

namespace wgkernel::cpu {

void sgemv(
    const float* mat,
    const float* vec,
    float* output,
    std::int64_t m,
    std::int64_t k);

void batched_sgemv(
    const float* mat,
    const float* vec,
    float* output,
    std::int64_t batch,
    std::int64_t m,
    std::int64_t k);

}  // namespace wgkernel::cpu
