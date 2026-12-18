#include "cpu/reduce.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace wgkernel::cpu {

void row_softmax(
    const float* input,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t inner_size) {
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("input and output must not be null");
    }
    if (outer_size <= 0 || inner_size <= 0) {
        throw std::invalid_argument("row_softmax dimensions must be positive");
    }

    for (std::int64_t row = 0; row < outer_size; ++row) {
        softmax(input + row * inner_size, output + row * inner_size, inner_size);
    }
}

}  // namespace wgkernel::cpu
