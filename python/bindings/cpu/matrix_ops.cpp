#include "register_ops.hpp"
#include "torch_utils.hpp"

#include "cpu/gemm.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace wgkernel::py_bindings {
namespace {

using namespace wgkernel::py_utils;

py::object py_sgemm(const py::object& lhs_obj, const py::object& rhs_obj) {
    const py::object lhs = require_tensor(lhs_obj, "lhs", false, "float32", 2);
    const py::object rhs = require_tensor(rhs_obj, "rhs", false, "float32", 2);
    require_same_device(lhs, rhs, "sgemm");

    const std::int64_t m = lhs.attr("size")(0).cast<std::int64_t>();
    const std::int64_t k = lhs.attr("size")(1).cast<std::int64_t>();
    const std::int64_t rhs_k = rhs.attr("size")(0).cast<std::int64_t>();
    const std::int64_t n = rhs.attr("size")(1).cast<std::int64_t>();
    if (k != rhs_k) {
        throw std::invalid_argument("sgemm: lhs.shape[1] must equal rhs.shape[0]");
    }

    py::object output = make_empty_tensor({m, n}, lhs.attr("device"), "float32");
    wgkernel::cpu::sgemm(
        tensor_data_ptr<float>(lhs),
        tensor_data_ptr<float>(rhs),
        tensor_data_ptr<float>(output),
        m,
        n,
        k);
    return output;
}

}  // namespace

void register_matrix_ops(py::module_& m, std::vector<std::string>& ops) {
    m.def("sgemm", &py_sgemm, "lhs"_a, "rhs"_a, "Row-major float32 matrix multiply: lhs[M,K] @ rhs[K,N]");
    ops.push_back("sgemm");
}

}  // namespace wgkernel::py_bindings
