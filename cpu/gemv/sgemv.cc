#include "cpu/gemv.hpp"

#include <cstdint>
#include <stdexcept>

namespace wgkernel::cpu {

void sgemv(
    const float* mat,
    const float* vec,
    float* output,
    const std::int64_t m,
    const std::int64_t k) {
    if (mat == nullptr || vec == nullptr || output == nullptr) {
        throw std::invalid_argument("mat, vec and output must not be null");
    }
    if (m <= 0 || k <= 0) {
        throw std::invalid_argument("m and k must be positive");
    }

    for (std::int64_t row = 0; row < m; ++row) {
        const float* row_ptr = mat + row * k;
        float acc = 0.0F;
        for (std::int64_t col = 0; col < k; ++col) {
            acc += row_ptr[col] * vec[col];
        }
        output[row] = acc;
    }
}

void batched_sgemv(
    const float* mat,
    const float* vec,
    float* output,
    const std::int64_t batch,
    const std::int64_t m,
    const std::int64_t k) {
    if (mat == nullptr || vec == nullptr || output == nullptr) {
        throw std::invalid_argument("mat, vec and output must not be null");
    }
    if (batch <= 0 || m <= 0 || k <= 0) {
        throw std::invalid_argument("batch, m and k must be positive");
    }

    const std::int64_t mat_stride = m * k;
    for (std::int64_t b = 0; b < batch; ++b) {
        sgemv(mat + b * mat_stride, vec + b * k, output + b * m, m, k);
    }
}

}  // namespace wgkernel::cpu
