#pragma once

#include <pybind11/pybind11.h>

#include <string>
#include <vector>

namespace wgkernel::py_bindings {

void register_basic_ops(pybind11::module_& m, std::vector<std::string>& ops);
void register_matrix_ops(pybind11::module_& m, std::vector<std::string>& ops);
void register_llm_ops(pybind11::module_& m, std::vector<std::string>& ops);
void register_cv_and_ext_ops(pybind11::module_& m, std::vector<std::string>& ops);

}  // namespace wgkernel::py_bindings
