#include "register_ops.hpp"
#include "torch_utils.hpp"

#include "cpu/attention.hpp"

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

}  // namespace

void register_llm_ops(py::module_& m, std::vector<std::string>& ops) {
    m.def(
        "self_attention",
        &py_self_attention,
        "query"_a,
        "key"_a,
        "value"_a,
        "causal"_a = false,
        "Scaled dot-product attention over CPU float32 tensors");
    ops.push_back("self_attention");
}

}  // namespace wgkernel::py_bindings
