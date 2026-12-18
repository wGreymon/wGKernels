#include "cpu/activation.hpp"
#include "unary_op.hpp"

#include <cmath>

namespace wgkernel::cpu {

void gelu(const float* input, float* output, const std::int64_t numel) {
    constexpr float kInvSqrt2 = 0.70710678118654752440F;
    detail::apply_unary(input, output, numel, [](const float x) {
        return 0.5F * x * (1.0F + std::erff(x * kInvSqrt2));
    });
}

}  // namespace wgkernel::cpu
