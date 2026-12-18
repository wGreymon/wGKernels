#include "cuda_torch_utils.hpp"
#include "register_ops.hpp"

#include "cuda/kv_cache.hpp"
#include "cuda/rope.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace wgkernel::py_bindings {
namespace {

using namespace wgkernel::py_utils;

py::object py_rope_1d(const py::object& x_obj, const py::object& cos_obj, const py::object& sin_obj) {
    const py::object x = require_tensor(x_obj, "x", true, "float32", 4);
    const py::object cos = require_tensor(cos_obj, "cos", true, "float32", 2);
    const py::object sin = require_tensor(sin_obj, "sin", true, "float32", 2);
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
    const cudaError_t status = wgkernel::cuda::rope_1d(
        tensor_data_ptr<float>(x),
        tensor_data_ptr<float>(cos),
        tensor_data_ptr<float>(sin),
        tensor_data_ptr<float>(output),
        batch, seq_len, num_heads, head_dim,
        current_cuda_stream(x));
    check_cuda_status(status, "rope_1d");
    return output;
}

py::object py_rope_2d(
    const py::object& x_obj,
    const py::object& cos_h_obj,
    const py::object& sin_h_obj,
    const py::object& cos_w_obj,
    const py::object& sin_w_obj) {
    const py::object x = require_tensor(x_obj, "x", true, "float32", 5);
    const py::object cos_h = require_tensor(cos_h_obj, "cos_h", true, "float32", 2);
    const py::object sin_h = require_tensor(sin_h_obj, "sin_h", true, "float32", 2);
    const py::object cos_w = require_tensor(cos_w_obj, "cos_w", true, "float32", 2);
    const py::object sin_w = require_tensor(sin_w_obj, "sin_w", true, "float32", 2);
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
    const cudaError_t status = wgkernel::cuda::rope_2d(
        tensor_data_ptr<float>(x),
        tensor_data_ptr<float>(cos_h),
        tensor_data_ptr<float>(sin_h),
        tensor_data_ptr<float>(cos_w),
        tensor_data_ptr<float>(sin_w),
        tensor_data_ptr<float>(output),
        batch, h_grid, w_grid, num_heads, head_dim,
        current_cuda_stream(x));
    check_cuda_status(status, "rope_2d");
    return output;
}

void py_reshape_and_cache(
    const py::object& key_obj,
    const py::object& value_obj,
    const py::object& key_cache_obj,
    const py::object& value_cache_obj,
    const py::object& slot_mapping_obj) {
    const py::object key = require_tensor(key_obj, "key", true, "float32", 3);
    const py::object value = require_tensor(value_obj, "value", true, "float32", 3);
    const py::object key_cache = require_tensor(key_cache_obj, "key_cache", true, "float32", 4);
    const py::object value_cache = require_tensor(value_cache_obj, "value_cache", true, "float32", 4);
    const py::object slot_mapping = require_tensor(slot_mapping_obj, "slot_mapping", true, "int64", 1);

    require_same_device(key, value, "reshape_and_cache");
    require_same_device(key, key_cache, "reshape_and_cache");
    require_same_device(key, value_cache, "reshape_and_cache");
    require_same_device(key, slot_mapping, "reshape_and_cache");
    require_same_shape(key, value, "reshape_and_cache");
    require_same_shape(key_cache, value_cache, "reshape_and_cache");

    const std::int64_t num_tokens = key.attr("size")(0).cast<std::int64_t>();
    const std::int64_t num_kv_heads = key.attr("size")(1).cast<std::int64_t>();
    const std::int64_t head_dim = key.attr("size")(2).cast<std::int64_t>();
    const std::int64_t num_blocks = key_cache.attr("size")(0).cast<std::int64_t>();
    const std::int64_t block_size = key_cache.attr("size")(1).cast<std::int64_t>();

    if (num_kv_heads <= 0 || head_dim <= 0 || num_blocks <= 0 || block_size <= 0) {
        throw std::invalid_argument("reshape_and_cache: num_blocks, block_size, num_kv_heads, head_dim must be positive");
    }
    if (key_cache.attr("size")(2).cast<std::int64_t>() != num_kv_heads ||
        key_cache.attr("size")(3).cast<std::int64_t>() != head_dim) {
        throw std::invalid_argument("reshape_and_cache: key_cache head dimensions must match key");
    }
    if (slot_mapping.attr("size")(0).cast<std::int64_t>() != num_tokens) {
        throw std::invalid_argument("reshape_and_cache: slot_mapping length must equal num_tokens");
    }

    const cudaError_t status = wgkernel::cuda::reshape_and_cache(
        tensor_data_ptr<float>(key),
        tensor_data_ptr<float>(value),
        tensor_data_ptr<float>(key_cache),
        tensor_data_ptr<float>(value_cache),
        tensor_data_ptr<std::int64_t>(slot_mapping),
        num_tokens,
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        current_cuda_stream(key));
    check_cuda_status(status, "reshape_and_cache");
}

}  // namespace

void register_llm_ops(py::module_& m, std::vector<std::string>& ops) {
    m.def("rope_1d", &py_rope_1d, "x"_a, "cos"_a, "sin"_a, "1D Rotary Position Embedding");
    m.def("rope_2d", &py_rope_2d, "x"_a, "cos_h"_a, "sin_h"_a, "cos_w"_a, "sin_w"_a, "2D Vision Rotary Position Embedding");
    m.def(
        "reshape_and_cache",
        &py_reshape_and_cache,
        "key"_a,
        "value"_a,
        "key_cache"_a,
        "value_cache"_a,
        "slot_mapping"_a,
        "Write key/value tokens into paged KV cache blocks in-place");
    ops.insert(ops.end(), {"rope_1d", "rope_2d", "reshape_and_cache"});
}

}  // namespace wgkernel::py_bindings
