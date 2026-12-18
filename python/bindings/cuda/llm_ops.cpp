#include "cuda_torch_utils.hpp"
#include "register_ops.hpp"

#include "cuda/attention.hpp"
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

py::object py_self_attention(
    const py::object& query_obj,
    const py::object& key_obj,
    const py::object& value_obj,
    const bool causal,
    const std::string& algo) {
    const py::object query = require_tensor(query_obj, "query", true, "float32", 3);
    const py::object key = require_tensor(key_obj, "key", true, "float32", 3);
    const py::object value = require_tensor(value_obj, "value", true, "float32", 3);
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
    cudaError_t status = cudaSuccess;
    if (algo == "standard") {
        status = wgkernel::cuda::self_attention(
            tensor_data_ptr<float>(query),
            tensor_data_ptr<float>(key),
            tensor_data_ptr<float>(value),
            tensor_data_ptr<float>(output),
            batch,
            query_length,
            key_value_length,
            head_dim,
            value_dim,
            causal,
            current_cuda_stream(query));
    } else if (algo == "flash_like") {
        status = wgkernel::cuda::self_attention_flash(
            tensor_data_ptr<float>(query),
            tensor_data_ptr<float>(key),
            tensor_data_ptr<float>(value),
            tensor_data_ptr<float>(output),
            batch,
            query_length,
            key_value_length,
            head_dim,
            value_dim,
            causal,
            current_cuda_stream(query));
    } else {
        throw std::invalid_argument("self_attention (cuda): unsupported algo '" + algo + "', expected 'standard' or 'flash_like'");
    }
    check_cuda_status(status, "self_attention");
    return output;
}

py::object py_paged_attention_decode(
    const py::object& query_obj,
    const py::object& key_cache_obj,
    const py::object& value_cache_obj,
    const py::object& block_tables_obj,
    const py::object& context_lens_obj) {
    const py::object query = require_tensor(query_obj, "query", true, "float32", 3);
    const py::object key_cache = require_tensor(key_cache_obj, "key_cache", true, "float32", 4);
    const py::object value_cache = require_tensor(value_cache_obj, "value_cache", true, "float32", 4);
    const py::object block_tables = require_tensor(block_tables_obj, "block_tables", true, "int32", 2);
    const py::object context_lens = require_tensor(context_lens_obj, "context_lens", true, "int32", 1);

    require_same_device(query, key_cache, "paged_attention_decode");
    require_same_device(query, value_cache, "paged_attention_decode");
    require_same_device(query, block_tables, "paged_attention_decode");
    require_same_device(query, context_lens, "paged_attention_decode");
    require_same_shape(key_cache, value_cache, "paged_attention_decode");

    const std::int64_t batch = query.attr("size")(0).cast<std::int64_t>();
    const std::int64_t num_heads = query.attr("size")(1).cast<std::int64_t>();
    const std::int64_t head_dim = query.attr("size")(2).cast<std::int64_t>();
    const std::int64_t num_blocks = key_cache.attr("size")(0).cast<std::int64_t>();
    const std::int64_t block_size = key_cache.attr("size")(1).cast<std::int64_t>();
    const std::int64_t num_kv_heads = key_cache.attr("size")(2).cast<std::int64_t>();
    const std::int64_t max_num_blocks_per_seq = block_tables.attr("size")(1).cast<std::int64_t>();

    if (batch <= 0 || num_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || num_blocks <= 0 ||
        block_size <= 0 || max_num_blocks_per_seq <= 0 || (num_heads % num_kv_heads) != 0) {
        throw std::invalid_argument("paged_attention_decode: invalid dimensions or GQA head divisibility");
    }
    if (key_cache.attr("size")(3).cast<std::int64_t>() != head_dim) {
        throw std::invalid_argument("paged_attention_decode: key_cache head_dim must match query");
    }
    if (block_tables.attr("size")(0).cast<std::int64_t>() != batch ||
        context_lens.attr("size")(0).cast<std::int64_t>() != batch) {
        throw std::invalid_argument("paged_attention_decode: block_tables and context_lens batch must match query");
    }

    py::object output = make_empty_like(query);
    const cudaError_t status = wgkernel::cuda::paged_attention_decode(
        tensor_data_ptr<float>(query),
        tensor_data_ptr<float>(key_cache),
        tensor_data_ptr<float>(value_cache),
        tensor_data_ptr<std::int32_t>(block_tables),
        tensor_data_ptr<std::int32_t>(context_lens),
        tensor_data_ptr<float>(output),
        batch,
        num_heads,
        num_kv_heads,
        head_dim,
        num_blocks,
        block_size,
        max_num_blocks_per_seq,
        current_cuda_stream(query));
    check_cuda_status(status, "paged_attention_decode");
    return output;
}

py::object py_linear_attention(
    const py::object& query_obj,
    const py::object& key_obj,
    const py::object& value_obj,
    const double eps) {
    const py::object query = require_tensor(query_obj, "query", true, "float32", 3);
    const py::object key = require_tensor(key_obj, "key", true, "float32", 3);
    const py::object value = require_tensor(value_obj, "value", true, "float32", 3);
    require_same_device(query, key, "linear_attention");
    require_same_device(query, value, "linear_attention");
    require_same_shape(query, key, "linear_attention");

    const std::int64_t batch = query.attr("size")(0).cast<std::int64_t>();
    const std::int64_t seq_len = query.attr("size")(1).cast<std::int64_t>();
    const std::int64_t head_dim = query.attr("size")(2).cast<std::int64_t>();
    const std::int64_t value_dim = value.attr("size")(2).cast<std::int64_t>();

    if (value.attr("size")(0).cast<std::int64_t>() != batch ||
        value.attr("size")(1).cast<std::int64_t>() != seq_len) {
        throw std::invalid_argument("linear_attention: value batch and seq_len must match query");
    }
    if (head_dim <= 0 || head_dim > 1024 || eps <= 0.0) {
        throw std::invalid_argument("linear_attention: head_dim must be in [1, 1024] and eps > 0");
    }

    py::object output = make_empty_tensor({batch, seq_len, value_dim}, query.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::linear_attention(
        tensor_data_ptr<float>(query),
        tensor_data_ptr<float>(key),
        tensor_data_ptr<float>(value),
        tensor_data_ptr<float>(output),
        batch,
        seq_len,
        head_dim,
        value_dim,
        static_cast<float>(eps),
        current_cuda_stream(query));
    check_cuda_status(status, "linear_attention");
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
        "Scaled dot-product attention over CUDA float32 tensors ('standard' or 'flash_like')");
    m.def(
        "paged_attention_decode",
        &py_paged_attention_decode,
        "query"_a,
        "key_cache"_a,
        "value_cache"_a,
        "block_tables"_a,
        "context_lens"_a,
        "Paged KV Cache decode attention (with GQA support)");
    m.def(
        "linear_attention",
        &py_linear_attention,
        "query"_a,
        "key"_a,
        "value"_a,
        "eps"_a = 1e-6,
        "Causal linear attention with elu+1 feature map");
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
    ops.insert(
        ops.end(),
        {"self_attention", "paged_attention_decode", "linear_attention", "rope_1d", "rope_2d", "reshape_and_cache"});
}

}  // namespace wgkernel::py_bindings
