#include "cpu/gemm.hpp"

#include <cstdint>
#include <stdexcept>

namespace wgkernel::cpu {

void batched_sgemm(
    const float* lhs,
    const float* rhs,
    float* output,
    const std::int64_t batch,
    const std::int64_t m,
    const std::int64_t n,
    const std::int64_t k) {
    if (lhs == nullptr || rhs == nullptr || output == nullptr) {
        throw std::invalid_argument("lhs, rhs and output must not be null");
    }
    if (batch <= 0 || m <= 0 || n <= 0 || k <= 0) {
        throw std::invalid_argument("batch, m, n and k must be positive");
    }

    const std::int64_t lhs_stride = m * k;
    const std::int64_t rhs_stride = k * n;
    const std::int64_t out_stride = m * n;
    for (std::int64_t b = 0; b < batch; ++b) {
        sgemm(lhs + b * lhs_stride, rhs + b * rhs_stride, output + b * out_stride, m, n, k);
    }
}

}  // namespace wgkernel::cpu
