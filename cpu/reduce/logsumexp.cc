#include "cpu/reduce.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace wgkernel::cpu {

void logsumexp(
    const float* input,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t inner_size) {
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("input and output must not be null");
    }
    if (outer_size <= 0 || inner_size <= 0) {
        throw std::invalid_argument("logsumexp dimensions must be positive");
    }

    for (std::int64_t row = 0; row < outer_size; ++row) {
        const float* row_in = input + row * inner_size;
        float max_val = -std::numeric_limits<float>::infinity();
        for (std::int64_t col = 0; col < inner_size; ++col) {
            max_val = row_in[col] > max_val ? row_in[col] : max_val;
        }
        float exp_sum = 0.0F;
        for (std::int64_t col = 0; col < inner_size; ++col) {
            exp_sum += std::exp(row_in[col] - max_val);
        }
        output[row] = max_val + std::log(exp_sum);
    }
}

}  // namespace wgkernel::cpu
