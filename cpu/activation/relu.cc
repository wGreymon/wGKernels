#include "cpu/activation.hpp"
#include "unary_op.hpp"

namespace wgkernel::cpu {

void relu(const float* input, float* output, const std::int64_t numel) {
    detail::apply_unary(input, output, numel, [](const float x) { return x > 0.0F ? x : 0.0F; });
}

}  // namespace wgkernel::cpu
