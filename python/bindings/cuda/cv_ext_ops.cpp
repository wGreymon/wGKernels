#include "cuda_torch_utils.hpp"
#include "register_ops.hpp"

#include "cuda/convolution.hpp"

#include <cuda_runtime.h>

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
    const Conv2dParams p = validate_conv2d(
        input_obj, weight_obj, bias_obj, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups, true);
    py::object output = make_empty_tensor({p.n, p.c_out, p.h_out, p.w_out}, p.input.attr("device"), "float32");

    const float* in_ptr = tensor_data_ptr<float>(p.input);
    const float* w_ptr = tensor_data_ptr<float>(p.weight);
    const float* b_ptr = p.bias.is_none() ? nullptr : tensor_data_ptr<float>(p.bias);
    float* out_ptr = tensor_data_ptr<float>(output);
    cudaStream_t stream = current_cuda_stream(p.input);

    cudaError_t status = cudaSuccess;
    if (algo == "naive") {
        status = wgkernel::cuda::conv2d_nchw(
            in_ptr, w_ptr, b_ptr, out_ptr, p.n, p.c_in, p.h_in, p.w_in, p.c_out, p.k_h, p.k_w, p.h_out, p.w_out,
            stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups, stream);
    } else if (algo == "im2col_gemm") {
        status = wgkernel::cuda::conv2d_nchw_im2col_gemm(
            in_ptr, w_ptr, b_ptr, out_ptr, p.n, p.c_in, p.h_in, p.w_in, p.c_out, p.k_h, p.k_w, p.h_out, p.w_out,
            stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups, stream);
    } else if (algo == "direct_tiled") {
        status = wgkernel::cuda::conv2d_nchw_direct_tiled(
            in_ptr, w_ptr, b_ptr, out_ptr, p.n, p.c_in, p.h_in, p.w_in, p.c_out, p.k_h, p.k_w, p.h_out, p.w_out,
            stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups, stream);
    } else if (algo == "implicit_gemm") {
        status = wgkernel::cuda::conv2d_nchw_implicit_gemm(
            in_ptr, w_ptr, b_ptr, out_ptr, p.n, p.c_in, p.h_in, p.w_in, p.c_out, p.k_h, p.k_w, p.h_out, p.w_out,
            stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups, stream);
    } else {
        throw std::invalid_argument("Unsupported conv2d_nchw algo on CUDA backend: " + algo);
    }

    check_cuda_status(status, ("conv2d_nchw(" + algo + ")").c_str());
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
        "Conv2d NCHW over CUDA float32 tensors");
    ops.push_back("conv2d_nchw");
}

}  // namespace wgkernel::py_bindings
