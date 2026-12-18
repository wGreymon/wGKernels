#include "register_ops.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>
#include <vector>

namespace py = pybind11;

PYBIND11_MODULE(wgkernel_cpu, m) {
    m.doc() = "wGKernels CPU baseline operator library";
    m.attr("__backend__") = "cpu";

    std::vector<std::string> ops;
    wgkernel::py_bindings::register_basic_ops(m, ops);
    wgkernel::py_bindings::register_matrix_ops(m, ops);
    wgkernel::py_bindings::register_llm_ops(m, ops);
    wgkernel::py_bindings::register_cv_and_ext_ops(m, ops);

    m.def("supported_ops", [ops]() { return ops; }, "Return list of operators exported by wgkernel_cpu");
}
