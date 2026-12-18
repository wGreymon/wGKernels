#define WGKERNEL_WITH_CUDA 1

#include "torch_utils.hpp"

#include "cuda/activation.hpp"
#include "cuda/convolution.hpp"
#include "cuda/elementwise.hpp"
#include "cuda/embedding_indexing.hpp"
#include "cuda/layout.hpp"
#include "cuda/norm.hpp"
#include "cuda/pooling.hpp"
#include "cuda/reduce.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace wgkernel::py_utils;

// ─────────────────────────────────────────────────────────────────────────────
// Activation
// ─────────────────────────────────────────────────────────────────────────────

template <cudaError_t (*Fn)(const float*, float*, std::int64_t, cudaStream_t)>
py::object run_unary(const py::object& input_obj, const char* op_name) {
    const py::object input = require_tensor(input_obj, "input", true, "float32");
    py::object output = make_empty_like(input);
    const cudaError_t status = Fn(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(output),
        tensor_numel(input),
        current_cuda_stream(input));
    check_cuda_status(status, op_name);
    return output;
}

// ─────────────────────────────────────────────────────────────────────────────
// Elementwise
// ─────────────────────────────────────────────────────────────────────────────

template <cudaError_t (*Fn)(const float*, const float*, float*, std::int64_t, cudaStream_t)>
py::object run_binary(const py::object& lhs_obj, const py::object& rhs_obj, const char* op_name) {
    const py::object lhs = require_tensor(lhs_obj, "lhs", true, "float32");
    const py::object rhs = require_tensor(rhs_obj, "rhs", true, "float32");
    require_same_device(lhs, rhs, op_name);
    require_same_shape(lhs, rhs, op_name);

    py::object output = make_empty_like(lhs);
    const cudaError_t status = Fn(
        tensor_data_ptr<float>(lhs),
        tensor_data_ptr<float>(rhs),
        tensor_data_ptr<float>(output),
        tensor_numel(lhs),
        current_cuda_stream(lhs));
    check_cuda_status(status, op_name);
    return output;
}

// ─────────────────────────────────────────────────────────────────────────────
// Reduce
// ─────────────────────────────────────────────────────────────────────────────

template <typename ScalarT,
          std::size_t (*WsFn)(std::int64_t),
          cudaError_t (*Fn)(const float*, ScalarT*, std::int64_t, void*, std::size_t, cudaStream_t)>
ScalarT run_scalar_reduce(
    const py::object& input_obj,
    const char* dtype_name,
    const char* op_name) {
    const py::object input = require_tensor(input_obj, "input", true, "float32");
    const std::int64_t numel = tensor_numel(input);
    py::object output = make_empty_tensor({1}, input.attr("device"), dtype_name);

    const std::size_t ws_bytes = WsFn(numel);
    py::object ws = make_cuda_workspace(ws_bytes, input);
    void* ws_ptr = ws.is_none() ? nullptr : tensor_data_ptr<void>(ws);

    const cudaError_t status = Fn(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<ScalarT>(output),
        numel,
        ws_ptr,
        ws_bytes,
        current_cuda_stream(input));
    check_cuda_status(status, op_name);
    return output.attr("item")().cast<ScalarT>();
}

py::object py_softmax(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", true, "float32");
    const std::int64_t numel = tensor_numel(input);
    py::object output = make_empty_like(input);

    const std::size_t ws_bytes = wgkernel::cuda::softmax_workspace_size(numel);
    py::object ws = make_cuda_workspace(ws_bytes, input);
    void* ws_ptr = ws.is_none() ? nullptr : tensor_data_ptr<void>(ws);

    const cudaError_t status = wgkernel::cuda::softmax(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(output),
        numel,
        ws_ptr,
        ws_bytes,
        current_cuda_stream(input));
    check_cuda_status(status, "softmax");
    return output;
}

// ─────────────────────────────────────────────────────────────────────────────
// Embedding / Indexing
// ─────────────────────────────────────────────────────────────────────────────

py::object py_embedding(const py::object& weight_obj, const py::object& indices_obj) {
    const py::object weight = require_tensor(weight_obj, "weight", true, "float32", 2);
    const py::object indices = require_tensor(indices_obj, "indices", true, "int64");
    require_same_device(weight, indices, "embedding");

    const std::int64_t num_embeddings = weight.attr("size")(0).cast<std::int64_t>();
    const std::int64_t embedding_dim = weight.attr("size")(1).cast<std::int64_t>();
    const std::int64_t num_indices = tensor_numel(indices);

    std::vector<std::int64_t> out_shape = tensor_shape(indices);
    out_shape.push_back(embedding_dim);
    py::object output = make_empty_tensor(out_shape, weight.attr("device"), "float32");

    const cudaError_t status = wgkernel::cuda::embedding(
        tensor_data_ptr<float>(weight),
        tensor_data_ptr<std::int64_t>(indices),
        tensor_data_ptr<float>(output),
        num_indices,
        num_embeddings,
        embedding_dim,
        current_cuda_stream(weight));
    check_cuda_status(status, "embedding");
    return output;
}

py::object py_slice_1d(
    const py::object& input_obj,
    const std::int64_t start,
    const std::int64_t step,
    const std::int64_t output_numel) {
    const py::object input = require_tensor(input_obj, "input", true, "float32", 1);
    if (step == 0 || output_numel <= 0) {
        throw std::invalid_argument("slice_1d requires step != 0 and output_numel > 0");
    }

    py::object output = make_empty_tensor({output_numel}, input.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::slice_1d(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(output),
        tensor_numel(input),
        start,
        step,
        output_numel,
        current_cuda_stream(input));
    check_cuda_status(status, "slice_1d");
    return output;
}

py::object py_gather_1d(const py::object& input_obj, const py::object& indices_obj) {
    const py::object input = require_tensor(input_obj, "input", true, "float32", 1);
    const py::object indices = require_tensor(indices_obj, "indices", true, "int64", 1);
    require_same_device(input, indices, "gather_1d");

    const std::int64_t output_numel = tensor_numel(indices);
    py::object output = make_empty_tensor({output_numel}, input.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::gather_1d(
        tensor_data_ptr<float>(input),
        tensor_numel(input),
        tensor_data_ptr<std::int64_t>(indices),
        tensor_data_ptr<float>(output),
        output_numel,
        current_cuda_stream(input));
    check_cuda_status(status, "gather_1d");
    return output;
}

std::tuple<py::object, py::object> py_topk_1d(const py::object& input_obj, const int k) {
    const py::object input = require_tensor(input_obj, "input", true, "float32", 1);
    const std::int64_t numel = tensor_numel(input);
    if (k <= 0 || k > numel) {
        throw std::invalid_argument("topk_1d requires 0 < k <= input.numel()");
    }

    py::object values = make_empty_tensor({k}, input.attr("device"), "float32");
    py::object indices = make_empty_tensor({k}, input.attr("device"), "int64");
    const cudaError_t status = wgkernel::cuda::topk_1d(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(values),
        tensor_data_ptr<std::int64_t>(indices),
        numel,
        k,
        current_cuda_stream(input));
    check_cuda_status(status, "topk_1d");
    return std::make_tuple(values, indices);
}

std::tuple<py::object, py::object> py_sort_1d(const py::object& input_obj, const bool descending) {
    const py::object input = require_tensor(input_obj, "input", true, "float32", 1);
    const std::int64_t numel = tensor_numel(input);

    py::object values = make_empty_tensor({numel}, input.attr("device"), "float32");
    py::object indices = make_empty_tensor({numel}, input.attr("device"), "int64");
    const cudaError_t status = wgkernel::cuda::sort_1d(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(values),
        tensor_data_ptr<std::int64_t>(indices),
        numel,
        descending,
        current_cuda_stream(input));
    check_cuda_status(status, "sort_1d");
    return std::make_tuple(values, indices);
}

// ─────────────────────────────────────────────────────────────────────────────
// Layout
// ─────────────────────────────────────────────────────────────────────────────

py::object py_concat_nchw_axis1(const py::object& a_obj, const py::object& b_obj) {
    const py::object a = require_tensor(a_obj, "a", true, "float32", 4);
    const py::object b = require_tensor(b_obj, "b", true, "float32", 4);
    require_same_device(a, b, "concat_nchw_axis1");

    const int n = a.attr("size")(0).cast<int>();
    const int c_a = a.attr("size")(1).cast<int>();
    const int h = a.attr("size")(2).cast<int>();
    const int w = a.attr("size")(3).cast<int>();

    if (b.attr("size")(0).cast<int>() != n || b.attr("size")(2).cast<int>() != h ||
        b.attr("size")(3).cast<int>() != w) {
        throw std::invalid_argument("concat_nchw_axis1 requires matching n, h, w dimensions");
    }
    const int c_b = b.attr("size")(1).cast<int>();

    py::object output = make_empty_tensor({n, c_a + c_b, h, w}, a.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::concat_nchw_axis1(
        tensor_data_ptr<float>(a),
        tensor_data_ptr<float>(b),
        tensor_data_ptr<float>(output),
        n,
        c_a,
        c_b,
        h,
        w,
        current_cuda_stream(a));
    check_cuda_status(status, "concat_nchw_axis1");
    return output;
}

py::object py_permute_nchw_to_nhwc(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", true, "float32", 4);
    const int n = input.attr("size")(0).cast<int>();
    const int c = input.attr("size")(1).cast<int>();
    const int h = input.attr("size")(2).cast<int>();
    const int w = input.attr("size")(3).cast<int>();

    py::object output = make_empty_tensor({n, h, w, c}, input.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::permute_nchw_to_nhwc(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(output),
        n,
        c,
        h,
        w,
        current_cuda_stream(input));
    check_cuda_status(status, "permute_nchw_to_nhwc");
    return output;
}

py::object py_permute_nhwc_to_nchw(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", true, "float32", 4);
    const int n = input.attr("size")(0).cast<int>();
    const int h = input.attr("size")(1).cast<int>();
    const int w = input.attr("size")(2).cast<int>();
    const int c = input.attr("size")(3).cast<int>();

    py::object output = make_empty_tensor({n, c, h, w}, input.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::permute_nhwc_to_nchw(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(output),
        n,
        c,
        h,
        w,
        current_cuda_stream(input));
    check_cuda_status(status, "permute_nhwc_to_nchw");
    return output;
}

py::object py_copy_1d(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", true, "float32");
    py::object output = make_empty_like(input);
    const cudaError_t status = wgkernel::cuda::copy_1d(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(output),
        tensor_numel(input),
        current_cuda_stream(input));
    check_cuda_status(status, "copy_1d");
    return output;
}

// ─────────────────────────────────────────────────────────────────────────────
// Norm
// ─────────────────────────────────────────────────────────────────────────────

py::object py_batchnorm2d_inference_nchw(
    const py::object& input_obj,
    const py::object& scale_obj,
    const py::object& bias_obj) {
    const BatchNormParams p = validate_batchnorm(input_obj, scale_obj, bias_obj, true);
    py::object output = make_empty_like(p.input);
    const cudaError_t status = wgkernel::cuda::batchnorm2d_inference_nchw(
        tensor_data_ptr<float>(p.input),
        tensor_data_ptr<float>(p.scale),
        tensor_data_ptr<float>(p.bias),
        tensor_data_ptr<float>(output),
        p.n,
        p.c,
        p.h,
        p.w,
        current_cuda_stream(p.input));
    check_cuda_status(status, "batchnorm2d_inference_nchw");
    return output;
}

py::object py_rmsnorm(
    const py::object& input_obj,
    const py::object& weight_obj,
    const float eps) {
    const RmsNormParams p = validate_rmsnorm(input_obj, weight_obj, eps, true);
    py::object output = make_empty_like(p.input);
    const cudaError_t status = wgkernel::cuda::rmsnorm(
        tensor_data_ptr<float>(p.input),
        tensor_data_ptr<float>(p.weight),
        tensor_data_ptr<float>(output),
        p.outer_size,
        p.hidden_size,
        eps,
        current_cuda_stream(p.input));
    check_cuda_status(status, "rmsnorm");
    return output;
}

// ─────────────────────────────────────────────────────────────────────────────
// Pooling
// ─────────────────────────────────────────────────────────────────────────────

py::object py_maxpool2d_nchw(
    const py::object& input_obj,
    const int k_h,
    const int k_w,
    const int stride_h,
    const int stride_w,
    const int pad_h,
    const int pad_w) {
    const MaxPool2dParams p = validate_maxpool2d(input_obj, k_h, k_w, stride_h, stride_w, pad_h, pad_w, true);
    py::object output = make_empty_tensor({p.n, p.c, p.h_out, p.w_out}, p.input.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::maxpool2d_nchw(
        tensor_data_ptr<float>(p.input),
        tensor_data_ptr<float>(output),
        p.n,
        p.c,
        p.h_in,
        p.w_in,
        p.h_out,
        p.w_out,
        k_h,
        k_w,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        current_cuda_stream(p.input));
    check_cuda_status(status, "maxpool2d_nchw");
    return output;
}

// ─────────────────────────────────────────────────────────────────────────────
// Convolution
// ─────────────────────────────────────────────────────────────────────────────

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

std::vector<std::string> supported_ops() {
    return {
        "silu",
        "sigmoid",
        "exp",
        "add",
        "sub",
        "mul",
        "reduce_sum",
        "reduce_max",
        "reduce_argmax",
        "softmax",
        "embedding",
        "slice_1d",
        "gather_1d",
        "topk_1d",
        "sort_1d",
        "concat_nchw_axis1",
        "permute_nchw_to_nhwc",
        "permute_nhwc_to_nchw",
        "copy_1d",
        "batchnorm2d_inference_nchw",
        "rmsnorm",
        "maxpool2d_nchw",
        "conv2d_nchw",
    };
}

}  // namespace

PYBIND11_MODULE(wgkernel_cuda, m) {
    m.doc() = "wGKernels CUDA operator library";
    m.attr("__backend__") = "cuda";
    m.def("supported_ops", &supported_ops, "Return list of operators exported by wgkernel_cuda");

    // Activation
    m.def(
        "silu",
        [](const py::object& input) { return run_unary<wgkernel::cuda::silu>(input, "silu"); },
        "input"_a,
        "SiLU activation over a CUDA float32 tensor");
    m.def(
        "sigmoid",
        [](const py::object& input) { return run_unary<wgkernel::cuda::sigmoid>(input, "sigmoid"); },
        "input"_a,
        "Sigmoid activation over a CUDA float32 tensor");
    m.def(
        "exp",
        [](const py::object& input) { return run_unary<wgkernel::cuda::exp>(input, "exp"); },
        "input"_a,
        "Elementwise exp over a CUDA float32 tensor");

    // Elementwise
    m.def(
        "add",
        [](const py::object& lhs, const py::object& rhs) {
            return run_binary<wgkernel::cuda::add>(lhs, rhs, "add");
        },
        "lhs"_a,
        "rhs"_a,
        "Elementwise add over CUDA float32 tensors");
    m.def(
        "sub",
        [](const py::object& lhs, const py::object& rhs) {
            return run_binary<wgkernel::cuda::sub>(lhs, rhs, "sub");
        },
        "lhs"_a,
        "rhs"_a,
        "Elementwise sub over CUDA float32 tensors");
    m.def(
        "mul",
        [](const py::object& lhs, const py::object& rhs) {
            return run_binary<wgkernel::cuda::mul>(lhs, rhs, "mul");
        },
        "lhs"_a,
        "rhs"_a,
        "Elementwise mul over CUDA float32 tensors");

    // Reduce
    m.def(
        "reduce_sum",
        [](const py::object& input) {
            return run_scalar_reduce<
                float,
                wgkernel::cuda::reduce_sum_workspace_size,
                wgkernel::cuda::reduce_sum>(input, "float32", "reduce_sum");
        },
        "input"_a,
        "Reduce sum over a CUDA float32 tensor");
    m.def(
        "reduce_max",
        [](const py::object& input) {
            return run_scalar_reduce<
                float,
                wgkernel::cuda::reduce_max_workspace_size,
                wgkernel::cuda::reduce_max>(input, "float32", "reduce_max");
        },
        "input"_a,
        "Reduce max over a CUDA float32 tensor");
    m.def(
        "reduce_argmax",
        [](const py::object& input) {
            return run_scalar_reduce<
                std::int64_t,
                wgkernel::cuda::reduce_argmax_workspace_size,
                wgkernel::cuda::reduce_argmax>(input, "int64", "reduce_argmax");
        },
        "input"_a,
        "Reduce argmax over a CUDA float32 tensor");
    m.def("softmax", &py_softmax, "input"_a, "1D Softmax over a CUDA float32 tensor");

    // Embedding / Indexing
    m.def("embedding", &py_embedding, "weight"_a, "indices"_a, "Embedding lookup over CUDA tensors");
    m.def(
        "slice_1d",
        &py_slice_1d,
        "input"_a,
        "start"_a,
        "step"_a,
        "output_numel"_a,
        "1D slice over a CUDA float32 tensor");
    m.def("gather_1d", &py_gather_1d, "input"_a, "indices"_a, "1D gather over CUDA tensors");
    m.def("topk_1d", &py_topk_1d, "input"_a, "k"_a, "1D topk over a CUDA float32 tensor");
    m.def(
        "sort_1d",
        &py_sort_1d,
        "input"_a,
        "descending"_a = false,
        "1D sort over a CUDA float32 tensor");

    // Layout
    m.def(
        "concat_nchw_axis1",
        &py_concat_nchw_axis1,
        "a"_a,
        "b"_a,
        "Concat NCHW CUDA tensors along channel axis");
    m.def(
        "permute_nchw_to_nhwc",
        &py_permute_nchw_to_nhwc,
        "input"_a,
        "Permute CUDA tensor from NCHW to NHWC");
    m.def(
        "permute_nhwc_to_nchw",
        &py_permute_nhwc_to_nchw,
        "input"_a,
        "Permute CUDA tensor from NHWC to NCHW");
    m.def("copy_1d", &py_copy_1d, "input"_a, "Copy CUDA float32 tensor");

    // Norm
    m.def(
        "batchnorm2d_inference_nchw",
        &py_batchnorm2d_inference_nchw,
        "input"_a,
        "scale"_a,
        "bias"_a,
        "BatchNorm2d inference over NCHW CUDA float32 tensors");
    m.def(
        "rmsnorm",
        &py_rmsnorm,
        "input"_a,
        "weight"_a,
        "eps"_a = 1.0e-6F,
        "RMSNorm over the last dimension of a CUDA float32 tensor");

    // Pooling
    m.def(
        "maxpool2d_nchw",
        &py_maxpool2d_nchw,
        "input"_a,
        "k_h"_a,
        "k_w"_a,
        "stride_h"_a = 1,
        "stride_w"_a = 1,
        "pad_h"_a = 0,
        "pad_w"_a = 0,
        "MaxPool2d over NCHW CUDA float32 tensors");

    // Convolution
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
}
