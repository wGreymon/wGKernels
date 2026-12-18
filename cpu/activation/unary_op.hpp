#pragma once

#include <cstdint>
#include <stdexcept>

namespace wgkernel::cpu::detail {

template <typename Op>
void apply_unary(
    const float* input,
    float* output,
    const std::int64_t numel,
    Op op) {
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("input and output must not be null");
    }
    if (numel <= 0) {
        throw std::invalid_argument("numel must be positive");
    }

    for (std::int64_t index = 0; index < numel; ++index) {
        output[index] = op(input[index]);
    }
}

}  // namespace wgkernel::cpu::detail
