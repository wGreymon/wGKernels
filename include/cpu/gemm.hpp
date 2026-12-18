#pragma once

#include <cstdint>

namespace wgkernel::cpu {

void sgemm(
    const float* lhs,
    const float* rhs,
    float* output,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k);

void batched_sgemm(
    const float* lhs,
    const float* rhs,
    float* output,
    std::int64_t batch,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k);

void hgemm(
    const std::uint16_t* lhs,
    const std::uint16_t* rhs,
    std::uint16_t* output,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k);

}  // namespace wgkernel::cpu
