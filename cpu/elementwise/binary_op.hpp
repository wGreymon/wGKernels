#pragma once

#include <cstdint>
#include <stdexcept>

namespace wgkernel::cpu::detail {

template <typename Op>
void apply_binary(
    const float* lhs,
    const float* rhs,
    float* output,
    const std::int64_t numel,
    Op op) {
    if (lhs == nullptr || rhs == nullptr || output == nullptr) {
        throw std::invalid_argument("lhs, rhs and output must not be null");
    }
    if (numel <= 0) {
        throw std::invalid_argument("numel must be positive");
    }

    for (std::int64_t index = 0; index < numel; ++index) {
        output[index] = op(lhs[index], rhs[index]);
    }
}

}  // namespace wgkernel::cpu::detail
