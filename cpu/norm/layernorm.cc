#include "cpu/norm.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace wgkernel::cpu {

void layernorm(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    const std::int64_t outer_size,
    const std::int64_t hidden_size,
    const float eps) {
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("input and output must not be null");
    }
    if (outer_size <= 0 || hidden_size <= 0 || eps < 0.0F) {
        throw std::invalid_argument("layernorm dimensions must be positive and eps non-negative");
    }

    for (std::int64_t outer = 0; outer < outer_size; ++outer) {
        const std::int64_t row_offset = outer * hidden_size;
        double sum = 0.0;
        for (std::int64_t col = 0; col < hidden_size; ++col) {
            sum += static_cast<double>(input[row_offset + col]);
        }
        const double mean = sum / static_cast<double>(hidden_size);

        double var_sum = 0.0;
        for (std::int64_t col = 0; col < hidden_size; ++col) {
            const double diff = static_cast<double>(input[row_offset + col]) - mean;
            var_sum += diff * diff;
        }
        const float mean_f = static_cast<float>(mean);
        const float inv_std = static_cast<float>(1.0 / std::sqrt(var_sum / static_cast<double>(hidden_size) + static_cast<double>(eps)));

        for (std::int64_t col = 0; col < hidden_size; ++col) {
            float val = (input[row_offset + col] - mean_f) * inv_std;
            if (weight != nullptr) {
                val *= weight[col];
            }
            if (bias != nullptr) {
                val += bias[col];
            }
            output[row_offset + col] = val;
        }
    }
}

}  // namespace wgkernel::cpu
