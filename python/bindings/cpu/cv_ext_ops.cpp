#include "register_ops.hpp"
#include "torch_utils.hpp"

#include "cpu/convolution.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace wgkernel::py_bindings {
namespace {

using namespace wgkernel::py_utils;

py::object py_conv2d_nchw(
    const py::object& input_obj,
    const py::object& weight_obj,
    const py::object& bias_obj,
    const int stride_h,
    const int stride_w,
    const int pad_h,
    const int pad_w,
    const int dilation_h,
    const int dilation_w,
    const int groups,
    const std::string& algo) {
    if (algo != "naive") {
        throw std::invalid_argument("Unsupported conv2d_nchw algo on CPU backend: " + algo);
    }

    const Conv2dParams p = validate_conv2d(
        input_obj, weight_obj, bias_obj, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups, false);
    py::object output = make_empty_tensor({p.n, p.c_out, p.h_out, p.w_out}, p.input.attr("device"), "float32");

    const float* bias_ptr = p.bias.is_none() ? nullptr : tensor_data_ptr<float>(p.bias);
    wgkernel::cpu::conv2d_nchw(
        tensor_data_ptr<float>(p.input),
        tensor_data_ptr<float>(p.weight),
        bias_ptr,
        tensor_data_ptr<float>(output),
        p.n, p.c_in, p.h_in, p.w_in, p.c_out, p.k_h, p.k_w, p.h_out, p.w_out,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups);
    return output;
}

}  // namespace

void register_cv_and_ext_ops(py::module_& m, std::vector<std::string>& ops) {
    m.def(
        "conv2d_nchw",
        &py_conv2d_nchw,
        "input"_a,
        "weight"_a,
        "bias"_a = py::none(),
        "stride_h"_a = 1,
        "stride_w"_a = 1,
        "pad_h"_a = 0,
        "pad_w"_a = 0,
        "dilation_h"_a = 1,
        "dilation_w"_a = 1,
        "groups"_a = 1,
        "algo"_a = "naive",
        "Conv2d NCHW over CPU float32 tensors");
    ops.push_back("conv2d_nchw");
}

}  // namespace wgkernel::py_bindings
