#include "cpu/elementwise.hpp"
#include "binary_op.hpp"

namespace wgkernel::cpu {

void div(const float* lhs, const float* rhs, float* output, const std::int64_t numel) {
    detail::apply_binary(lhs, rhs, output, numel, [](const float a, const float b) { return a / b; });
}

}  // namespace wgkernel::cpu
