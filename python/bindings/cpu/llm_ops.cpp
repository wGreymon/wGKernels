#include "register_ops.hpp"
#include "torch_utils.hpp"

#include "cpu/attention.hpp"
#include "cpu/rope.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace wgkernel::py_bindings {
namespace {

using namespace wgkernel::py_utils;

py::object py_self_attention(
    const py::object& query_obj,
    const py::object& key_obj,
    const py::object& value_obj,
    const bool causal,
    const std::string& algo) {
    if (algo != "standard") {
        throw std::invalid_argument("self_attention (cpu): unsupported algo '" + algo + "', expected 'standard'");
    }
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

py::object py_rope_1d(const py::object& x_obj, const py::object& cos_obj, const py::object& sin_obj) {
    const py::object x = require_tensor(x_obj, "x", false, "float32", 4);
    const py::object cos = require_tensor(cos_obj, "cos", false, "float32", 2);
    const py::object sin = require_tensor(sin_obj, "sin", false, "float32", 2);
    require_same_device(x, cos, "rope_1d");
    require_same_device(x, sin, "rope_1d");

    const std::int64_t batch = x.attr("size")(0).cast<std::int64_t>();
    const std::int64_t seq_len = x.attr("size")(1).cast<std::int64_t>();
    const std::int64_t num_heads = x.attr("size")(2).cast<std::int64_t>();
    const std::int64_t head_dim = x.attr("size")(3).cast<std::int64_t>();
    if ((head_dim % 2) != 0) {
        throw std::invalid_argument("rope_1d: head_dim must be even");
    }
    const std::int64_t half_dim = head_dim / 2;
    if (cos.attr("size")(0).cast<std::int64_t>() != seq_len || cos.attr("size")(1).cast<std::int64_t>() != half_dim ||
        sin.attr("size")(0).cast<std::int64_t>() != seq_len || sin.attr("size")(1).cast<std::int64_t>() != half_dim) {
        throw std::invalid_argument("rope_1d: cos and sin must have shape [seq_len, head_dim // 2]");
    }

    py::object output = make_empty_like(x);
    wgkernel::cpu::rope_1d(
        tensor_data_ptr<float>(x),
        tensor_data_ptr<float>(cos),
        tensor_data_ptr<float>(sin),
        tensor_data_ptr<float>(output),
        batch, seq_len, num_heads, head_dim);
    return output;
}

py::object py_rope_2d(
    const py::object& x_obj,
    const py::object& cos_h_obj,
    const py::object& sin_h_obj,
    const py::object& cos_w_obj,
    const py::object& sin_w_obj) {
    const py::object x = require_tensor(x_obj, "x", false, "float32", 5);
    const py::object cos_h = require_tensor(cos_h_obj, "cos_h", false, "float32", 2);
    const py::object sin_h = require_tensor(sin_h_obj, "sin_h", false, "float32", 2);
    const py::object cos_w = require_tensor(cos_w_obj, "cos_w", false, "float32", 2);
    const py::object sin_w = require_tensor(sin_w_obj, "sin_w", false, "float32", 2);
    require_same_device(x, cos_h, "rope_2d");
    require_same_device(x, sin_h, "rope_2d");
    require_same_device(x, cos_w, "rope_2d");
    require_same_device(x, sin_w, "rope_2d");

    const std::int64_t batch = x.attr("size")(0).cast<std::int64_t>();
    const std::int64_t h_grid = x.attr("size")(1).cast<std::int64_t>();
    const std::int64_t w_grid = x.attr("size")(2).cast<std::int64_t>();
    const std::int64_t num_heads = x.attr("size")(3).cast<std::int64_t>();
    const std::int64_t head_dim = x.attr("size")(4).cast<std::int64_t>();
    if ((head_dim % 4) != 0) {
        throw std::invalid_argument("rope_2d: head_dim must be divisible by 4");
    }
    const std::int64_t quarter_dim = head_dim / 4;
    if (cos_h.attr("size")(0).cast<std::int64_t>() != h_grid || cos_h.attr("size")(1).cast<std::int64_t>() != quarter_dim ||
        sin_h.attr("size")(0).cast<std::int64_t>() != h_grid || sin_h.attr("size")(1).cast<std::int64_t>() != quarter_dim ||
        cos_w.attr("size")(0).cast<std::int64_t>() != w_grid || cos_w.attr("size")(1).cast<std::int64_t>() != quarter_dim ||
        sin_w.attr("size")(0).cast<std::int64_t>() != w_grid || sin_w.attr("size")(1).cast<std::int64_t>() != quarter_dim) {
        throw std::invalid_argument("rope_2d: trig table shapes mismatch");
    }

    py::object output = make_empty_like(x);
    wgkernel::cpu::rope_2d(
        tensor_data_ptr<float>(x),
        tensor_data_ptr<float>(cos_h),
        tensor_data_ptr<float>(sin_h),
        tensor_data_ptr<float>(cos_w),
        tensor_data_ptr<float>(sin_w),
        tensor_data_ptr<float>(output),
        batch, h_grid, w_grid, num_heads, head_dim);
    return output;
}

}  // namespace

void register_llm_ops(py::module_& m, std::vector<std::string>& ops) {
    m.def(
        "self_attention",
        &py_self_attention,
        "query"_a,
        "key"_a,
        "value"_a,
        "causal"_a = false,
        "algo"_a = "standard",
        "Scaled dot-product attention over CPU float32 tensors");
    m.def("rope_1d", &py_rope_1d, "x"_a, "cos"_a, "sin"_a, "1D Rotary Position Embedding");
    m.def("rope_2d", &py_rope_2d, "x"_a, "cos_h"_a, "sin_h"_a, "cos_w"_a, "sin_w"_a, "2D Vision Rotary Position Embedding");
    ops.insert(ops.end(), {"self_attention", "rope_1d", "rope_2d"});
}

}  // namespace wgkernel::py_bindings
