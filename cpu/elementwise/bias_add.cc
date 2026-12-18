#include "cpu/elementwise.hpp"

#include <cstdint>
#include <stdexcept>

namespace wgkernel::cpu {

void bias_add(
    const float* input,
    const float* bias,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t inner_size) {
    if (input == nullptr || bias == nullptr || output == nullptr) {
        throw std::invalid_argument("input, bias and output must not be null");
    }
    if (outer_size <= 0 || inner_size <= 0) {
        throw std::invalid_argument("bias_add dimensions must be positive");
    }

    for (std::int64_t outer = 0; outer < outer_size; ++outer) {
        const std::int64_t offset = outer * inner_size;
        for (std::int64_t inner = 0; inner < inner_size; ++inner) {
            output[offset + inner] = input[offset + inner] + bias[inner];
        }
    }
}

}  // namespace wgkernel::cpu
