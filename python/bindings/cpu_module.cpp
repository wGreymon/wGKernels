#include "torch_utils.hpp"

#include "cpu/activation.hpp"
#include "cpu/attention.hpp"
#include "cpu/convolution.hpp"
#include "cpu/elementwise.hpp"
#include "cpu/embedding_indexing.hpp"
#include "cpu/gemm.hpp"
#include "cpu/layout.hpp"
#include "cpu/norm.hpp"
#include "cpu/pooling.hpp"
#include "cpu/reduce.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace wgkernel::py_utils;

// ─────────────────────────────────────────────────────────────────────────────
// Activation / Elementwise
// ─────────────────────────────────────────────────────────────────────────────

template <void (*Fn)(const float*, float*, std::int64_t)>
py::object run_unary(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", false, "float32");
    py::object output = make_empty_like(input);
    Fn(tensor_data_ptr<float>(input), tensor_data_ptr<float>(output), tensor_numel(input));
    return output;
}

template <void (*Fn)(const float*, const float*, float*, std::int64_t)>
py::object run_binary(const py::object& lhs_obj, const py::object& rhs_obj, const char* op_name) {
    const py::object lhs = require_tensor(lhs_obj, "lhs", false, "float32");
    const py::object rhs = require_tensor(rhs_obj, "rhs", false, "float32");
    require_same_device(lhs, rhs, op_name);
    require_same_shape(lhs, rhs, op_name);

    py::object output = make_empty_like(lhs);
    Fn(
        tensor_data_ptr<float>(lhs),
        tensor_data_ptr<float>(rhs),
        tensor_data_ptr<float>(output),
        tensor_numel(lhs));
    return output;
}

// ─────────────────────────────────────────────────────────────────────────────
// Reduce
// ─────────────────────────────────────────────────────────────────────────────

float py_reduce_sum(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", false, "float32");
    return wgkernel::cpu::reduce_sum(tensor_data_ptr<float>(input), tensor_numel(input));
}

float py_reduce_max(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", false, "float32");
    return wgkernel::cpu::reduce_max(tensor_data_ptr<float>(input), tensor_numel(input));
}

std::int64_t py_reduce_argmax(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", false, "float32");
    return wgkernel::cpu::reduce_argmax(tensor_data_ptr<float>(input), tensor_numel(input));
}

py::object py_softmax(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", false, "float32");
    py::object output = make_empty_like(input);
    wgkernel::cpu::softmax(tensor_data_ptr<float>(input), tensor_data_ptr<float>(output), tensor_numel(input));
    return output;
}

// ─────────────────────────────────────────────────────────────────────────────
// Embedding / Indexing
// ─────────────────────────────────────────────────────────────────────────────

py::object py_embedding(const py::object& weight_obj, const py::object& indices_obj) {
    const py::object weight = require_tensor(weight_obj, "weight", false, "float32", 2);
    const py::object indices = require_tensor(indices_obj, "indices", false, "int64");
    require_same_device(weight, indices, "embedding");

    const std::int64_t num_embeddings = weight.attr("size")(0).cast<std::int64_t>();
    const std::int64_t embedding_dim = weight.attr("size")(1).cast<std::int64_t>();
    const std::int64_t num_indices = tensor_numel(indices);

    std::vector<std::int64_t> out_shape = tensor_shape(indices);
    out_shape.push_back(embedding_dim);
    py::object output = make_empty_tensor(out_shape, weight.attr("device"), "float32");

    wgkernel::cpu::embedding(
        tensor_data_ptr<float>(weight),
        tensor_data_ptr<std::int64_t>(indices),
        tensor_data_ptr<float>(output),
        num_indices,
        num_embeddings,
        embedding_dim);
    return output;
}

py::object py_slice_1d(
    const py::object& input_obj,
    const std::int64_t start,
    const std::int64_t step,
    const std::int64_t output_numel) {
    const py::object input = require_tensor(input_obj, "input", false, "float32", 1);
    if (step == 0 || output_numel <= 0) {
        throw std::invalid_argument("slice_1d requires step != 0 and output_numel > 0");
    }

    py::object output = make_empty_tensor({output_numel}, input.attr("device"), "float32");
    wgkernel::cpu::slice_1d(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(output),
        tensor_numel(input),
        start,
        step,
        output_numel);
    return output;
}

py::object py_gather_1d(const py::object& input_obj, const py::object& indices_obj) {
    const py::object input = require_tensor(input_obj, "input", false, "float32", 1);
    const py::object indices = require_tensor(indices_obj, "indices", false, "int64", 1);
    require_same_device(input, indices, "gather_1d");

    const std::int64_t output_numel = tensor_numel(indices);
    py::object output = make_empty_tensor({output_numel}, input.attr("device"), "float32");
    wgkernel::cpu::gather_1d(
        tensor_data_ptr<float>(input),
        tensor_numel(input),
        tensor_data_ptr<std::int64_t>(indices),
        tensor_data_ptr<float>(output),
        output_numel);
    return output;
}

std::tuple<py::object, py::object> py_topk_1d(const py::object& input_obj, const int k) {
    const py::object input = require_tensor(input_obj, "input", false, "float32", 1);
    const std::int64_t numel = tensor_numel(input);
    if (k <= 0 || k > numel) {
        throw std::invalid_argument("topk_1d requires 0 < k <= input.numel()");
    }

    py::object values = make_empty_tensor({k}, input.attr("device"), "float32");
    py::object indices = make_empty_tensor({k}, input.attr("device"), "int64");
    wgkernel::cpu::topk_1d(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(values),
        tensor_data_ptr<std::int64_t>(indices),
        numel,
        k);
    return std::make_tuple(values, indices);
}

std::tuple<py::object, py::object> py_sort_1d(const py::object& input_obj, const bool descending) {
    const py::object input = require_tensor(input_obj, "input", false, "float32", 1);
    const std::int64_t numel = tensor_numel(input);

    py::object values = make_empty_tensor({numel}, input.attr("device"), "float32");
    py::object indices = make_empty_tensor({numel}, input.attr("device"), "int64");
    wgkernel::cpu::sort_1d(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(values),
        tensor_data_ptr<std::int64_t>(indices),
        numel,
        descending);
    return std::make_tuple(values, indices);
}

// ─────────────────────────────────────────────────────────────────────────────
// Layout
// ─────────────────────────────────────────────────────────────────────────────

py::object py_concat_nchw_axis1(const py::object& a_obj, const py::object& b_obj) {
    const py::object a = require_tensor(a_obj, "a", false, "float32", 4);
    const py::object b = require_tensor(b_obj, "b", false, "float32", 4);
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
    wgkernel::cpu::concat_nchw_axis1(
        tensor_data_ptr<float>(a),
        tensor_data_ptr<float>(b),
        tensor_data_ptr<float>(output),
        n,
        c_a,
        c_b,
        h,
        w);
    return output;
}

py::object py_permute_nchw_to_nhwc(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", false, "float32", 4);
    const int n = input.attr("size")(0).cast<int>();
    const int c = input.attr("size")(1).cast<int>();
    const int h = input.attr("size")(2).cast<int>();
    const int w = input.attr("size")(3).cast<int>();

    py::object output = make_empty_tensor({n, h, w, c}, input.attr("device"), "float32");
    wgkernel::cpu::permute_nchw_to_nhwc(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(output),
        n,
        c,
        h,
        w);
    return output;
}

py::object py_permute_nhwc_to_nchw(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", false, "float32", 4);
    const int n = input.attr("size")(0).cast<int>();
    const int h = input.attr("size")(1).cast<int>();
    const int w = input.attr("size")(2).cast<int>();
    const int c = input.attr("size")(3).cast<int>();

    py::object output = make_empty_tensor({n, c, h, w}, input.attr("device"), "float32");
    wgkernel::cpu::permute_nhwc_to_nchw(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(output),
        n,
        c,
        h,
        w);
    return output;
}

py::object py_copy_1d(const py::object& input_obj) {
    const py::object input = require_tensor(input_obj, "input", false, "float32");
    py::object output = make_empty_like(input);
    wgkernel::cpu::copy_1d(tensor_data_ptr<float>(input), tensor_data_ptr<float>(output), tensor_numel(input));
    return output;
}

// ─────────────────────────────────────────────────────────────────────────────
// Norm / Pooling / Convolution / GEMM / Attention
// ─────────────────────────────────────────────────────────────────────────────

py::object py_batchnorm2d_inference_nchw(
    const py::object& input_obj,
    const py::object& scale_obj,
    const py::object& bias_obj) {
    const BatchNormParams p = validate_batchnorm(input_obj, scale_obj, bias_obj, false);
    py::object output = make_empty_like(p.input);
    wgkernel::cpu::batchnorm2d_inference_nchw(
        tensor_data_ptr<float>(p.input),
        tensor_data_ptr<float>(p.scale),
        tensor_data_ptr<float>(p.bias),
        tensor_data_ptr<float>(output),
        p.n,
        p.c,
        p.h,
        p.w);
    return output;
}

py::object py_rmsnorm(
    const py::object& input_obj,
    const py::object& weight_obj,
    const float eps) {
    const RmsNormParams p = validate_rmsnorm(input_obj, weight_obj, eps, false);
    py::object output = make_empty_like(p.input);
    wgkernel::cpu::rmsnorm(
        tensor_data_ptr<float>(p.input),
        tensor_data_ptr<float>(p.weight),
        tensor_data_ptr<float>(output),
        p.outer_size,
        p.hidden_size,
        eps);
    return output;
}

py::object py_maxpool2d_nchw(
    const py::object& input_obj,
    const int k_h,
    const int k_w,
    const int stride_h,
    const int stride_w,
    const int pad_h,
    const int pad_w) {
    const MaxPool2dParams p = validate_maxpool2d(input_obj, k_h, k_w, stride_h, stride_w, pad_h, pad_w, false);
    py::object output = make_empty_tensor({p.n, p.c, p.h_out, p.w_out}, p.input.attr("device"), "float32");
    wgkernel::cpu::maxpool2d_nchw(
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
        pad_w);
    return output;
}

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
        p.n,
        p.c_in,
        p.h_in,
        p.w_in,
        p.c_out,
        p.k_h,
        p.k_w,
        p.h_out,
        p.w_out,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dilation_h,
        dilation_w,
        groups);
    return output;
}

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

py::object py_self_attention(
    const py::object& query_obj,
    const py::object& key_obj,
    const py::object& value_obj,
    const bool causal) {
    const py::object query = require_tensor(query_obj, "query", false, "float32", 3);
    const py::object key = require_tensor(key_obj, "key", false, "float32", 3);
    const py::object value = require_tensor(value_obj, "value", false, "float32", 3);
    require_same_device(query, key, "self_attention");
    require_same_device(query, value, "self_attention");

    const std::int64_t batch = query.attr("size")(0).cast<std::int64_t>();
    const std::int64_t query_length = query.attr("size")(1).cast<std::int64_t>();
    const std::int64_t head_dim = query.attr("size")(2).cast<std::int64_t>();
    const std::int64_t key_value_length = key.attr("size")(1).cast<std::int64_t>();
    const std::int64_t value_dim = value.attr("size")(2).cast<std::int64_t>();

    if (key.attr("size")(0).cast<std::int64_t>() != batch ||
        value.attr("size")(0).cast<std::int64_t>() != batch) {
        throw std::invalid_argument("self_attention: query, key and value must have the same batch size");
    }
    if (key.attr("size")(2).cast<std::int64_t>() != head_dim) {
        throw std::invalid_argument("self_attention: query and key must have the same head_dim");
    }
    if (value.attr("size")(1).cast<std::int64_t>() != key_value_length) {
        throw std::invalid_argument("self_attention: value length must match key length");
    }

    py::object output = make_empty_tensor({batch, query_length, value_dim}, query.attr("device"), "float32");
    wgkernel::cpu::self_attention(
        tensor_data_ptr<float>(query),
        tensor_data_ptr<float>(key),
        tensor_data_ptr<float>(value),
        tensor_data_ptr<float>(output),
        batch,
        query_length,
        key_value_length,
        head_dim,
        value_dim,
        causal);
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
        "sgemm",
        "self_attention",
    };
}

}  // namespace

PYBIND11_MODULE(wgkernel_cpu, m) {
    m.doc() = "wGKernels CPU baseline operator library";
    m.attr("__backend__") = "cpu";
    m.def("supported_ops", &supported_ops, "Return list of operators exported by wgkernel_cpu");

    // Activation
    m.def("silu", &run_unary<wgkernel::cpu::silu>, "input"_a, "SiLU activation over a CPU float32 tensor");
    m.def("sigmoid", &run_unary<wgkernel::cpu::sigmoid>, "input"_a, "Sigmoid activation over a CPU float32 tensor");
    m.def("exp", &run_unary<wgkernel::cpu::exp>, "input"_a, "Elementwise exp over a CPU float32 tensor");

    // Elementwise
    m.def(
        "add",
        [](const py::object& lhs, const py::object& rhs) {
            return run_binary<wgkernel::cpu::add>(lhs, rhs, "add");
        },
        "lhs"_a,
        "rhs"_a,
        "Elementwise add over same-shape CPU float32 tensors");
    m.def(
        "sub",
        [](const py::object& lhs, const py::object& rhs) {
            return run_binary<wgkernel::cpu::sub>(lhs, rhs, "sub");
        },
        "lhs"_a,
        "rhs"_a,
        "Elementwise sub over same-shape CPU float32 tensors");
    m.def(
        "mul",
        [](const py::object& lhs, const py::object& rhs) {
            return run_binary<wgkernel::cpu::mul>(lhs, rhs, "mul");
        },
        "lhs"_a,
        "rhs"_a,
        "Elementwise mul over same-shape CPU float32 tensors");

    // Reduce
    m.def("reduce_sum", &py_reduce_sum, "input"_a, "Reduce sum over a CPU float32 tensor");
    m.def("reduce_max", &py_reduce_max, "input"_a, "Reduce max over a CPU float32 tensor");
    m.def("reduce_argmax", &py_reduce_argmax, "input"_a, "Reduce argmax over a CPU float32 tensor");
    m.def("softmax", &py_softmax, "input"_a, "1D Softmax over a CPU float32 tensor");

    // Embedding / Indexing
    m.def("embedding", &py_embedding, "weight"_a, "indices"_a, "Embedding lookup over CPU tensors");
    m.def(
        "slice_1d",
        &py_slice_1d,
        "input"_a,
        "start"_a,
        "step"_a,
        "output_numel"_a,
        "1D slice over a CPU float32 tensor");
    m.def("gather_1d", &py_gather_1d, "input"_a, "indices"_a, "1D gather over CPU tensors");
    m.def("topk_1d", &py_topk_1d, "input"_a, "k"_a, "1D topk over a CPU float32 tensor");
    m.def("sort_1d", &py_sort_1d, "input"_a, "descending"_a = false, "1D sort over a CPU float32 tensor");

    // Layout
    m.def(
        "concat_nchw_axis1",
        &py_concat_nchw_axis1,
        "a"_a,
        "b"_a,
        "Concat NCHW CPU tensors along channel axis");
    m.def(
        "permute_nchw_to_nhwc",
        &py_permute_nchw_to_nhwc,
        "input"_a,
        "Permute CPU tensor from NCHW to NHWC");
    m.def(
        "permute_nhwc_to_nchw",
        &py_permute_nhwc_to_nchw,
        "input"_a,
        "Permute CPU tensor from NHWC to NCHW");
    m.def("copy_1d", &py_copy_1d, "input"_a, "Copy CPU float32 tensor");

    // Norm / Pooling / Convolution / GEMM / Attention
    m.def(
        "batchnorm2d_inference_nchw",
        &py_batchnorm2d_inference_nchw,
        "input"_a,
        "scale"_a,
        "bias"_a,
        "BatchNorm2d inference over NCHW CPU float32 tensors");
    m.def(
        "rmsnorm",
        &py_rmsnorm,
        "input"_a,
        "weight"_a,
        "eps"_a = 1.0e-6F,
        "RMSNorm over the last dimension of a CPU float32 tensor");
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
        "MaxPool2d over NCHW CPU float32 tensors");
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
    m.def("sgemm", &py_sgemm, "lhs"_a, "rhs"_a, "Row-major float32 matrix multiply: lhs[M,K] @ rhs[K,N]");
    m.def(
        "self_attention",
        &py_self_attention,
        "query"_a,
        "key"_a,
        "value"_a,
        "causal"_a = false,
        "Scaled dot-product attention over CPU float32 tensors");
}
