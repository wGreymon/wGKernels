#include "cuda_torch_utils.hpp"
#include "register_ops.hpp"

#include "cuda/attention.hpp"
#include "cuda/kv_cache.hpp"
#include "cuda/moe.hpp"
#include "cuda/rope.hpp"
#include "cuda/sampling.hpp"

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

py::tuple py_moe_topk_router(
    const py::object& logits_obj,
    const std::int64_t top_k,
    const bool renormalize) {
    const py::object logits = require_tensor(logits_obj, "logits", true, "float32", 2);
    const std::int64_t num_tokens = logits.attr("size")(0).cast<std::int64_t>();
    const std::int64_t num_experts = logits.attr("size")(1).cast<std::int64_t>();
    if (num_experts <= 0 || top_k <= 0 || top_k > num_experts) {
        throw std::invalid_argument("moe_topk_router: top_k must satisfy 1 <= top_k <= num_experts");
    }

    py::object topk_weights = make_empty_tensor({num_tokens, top_k}, logits.attr("device"), "float32");
    py::object topk_ids = make_empty_tensor({num_tokens, top_k}, logits.attr("device"), "int64");
    const cudaError_t status = wgkernel::cuda::moe_topk_router(
        tensor_data_ptr<float>(logits),
        tensor_data_ptr<float>(topk_weights),
        tensor_data_ptr<std::int64_t>(topk_ids),
        num_tokens,
        num_experts,
        top_k,
        renormalize,
        current_cuda_stream(logits));
    check_cuda_status(status, "moe_topk_router");
    return py::make_tuple(topk_weights, topk_ids);
}

py::tuple py_moe_token_permute(
    const py::object& hidden_states_obj,
    const py::object& topk_ids_obj,
    const std::int64_t num_experts) {
    const py::object hidden_states = require_tensor(hidden_states_obj, "hidden_states", true, "float32", 2);
    const py::object topk_ids = require_tensor(topk_ids_obj, "topk_ids", true, "int64", 2);
    require_same_device(hidden_states, topk_ids, "moe_token_permute");

    const std::int64_t num_tokens = hidden_states.attr("size")(0).cast<std::int64_t>();
    const std::int64_t hidden_dim = hidden_states.attr("size")(1).cast<std::int64_t>();
    const std::int64_t top_k = topk_ids.attr("size")(1).cast<std::int64_t>();
    if (topk_ids.attr("size")(0).cast<std::int64_t>() != num_tokens) {
        throw std::invalid_argument("moe_token_permute: topk_ids batch dimension must match hidden_states");
    }
    if (hidden_dim <= 0 || top_k <= 0 || num_experts <= 0 || num_experts > 2048) {
        throw std::invalid_argument("moe_token_permute: invalid hidden_dim, top_k, or num_experts (must be <= 2048)");
    }

    const std::int64_t total_routed = num_tokens * top_k;
    py::object permuted_hidden = make_empty_tensor({total_routed, hidden_dim}, hidden_states.attr("device"), "float32");
    py::object sorted_token_indices = make_empty_tensor({total_routed}, hidden_states.attr("device"), "int64");
    py::object expert_offsets = make_empty_tensor({num_experts + 1}, hidden_states.attr("device"), "int64");

    const cudaError_t status = wgkernel::cuda::moe_token_permute(
        tensor_data_ptr<float>(hidden_states),
        tensor_data_ptr<std::int64_t>(topk_ids),
        tensor_data_ptr<float>(permuted_hidden),
        tensor_data_ptr<std::int64_t>(sorted_token_indices),
        tensor_data_ptr<std::int64_t>(expert_offsets),
        num_tokens,
        hidden_dim,
        top_k,
        num_experts,
        current_cuda_stream(hidden_states));
    check_cuda_status(status, "moe_token_permute");
    return py::make_tuple(permuted_hidden, sorted_token_indices, expert_offsets);
}

py::object py_moe_token_unpermute(
    const py::object& permuted_outputs_obj,
    const py::object& sorted_token_indices_obj,
    const py::object& topk_weights_obj) {
    const py::object permuted_outputs = require_tensor(permuted_outputs_obj, "permuted_outputs", true, "float32", 2);
    const py::object sorted_token_indices = require_tensor(sorted_token_indices_obj, "sorted_token_indices", true, "int64", 1);
    const py::object topk_weights = require_tensor(topk_weights_obj, "topk_weights", true, "float32", 2);
    require_same_device(permuted_outputs, sorted_token_indices, "moe_token_unpermute");
    require_same_device(permuted_outputs, topk_weights, "moe_token_unpermute");

    const std::int64_t total_routed = permuted_outputs.attr("size")(0).cast<std::int64_t>();
    const std::int64_t out_dim = permuted_outputs.attr("size")(1).cast<std::int64_t>();
    const std::int64_t num_tokens = topk_weights.attr("size")(0).cast<std::int64_t>();
    const std::int64_t top_k = topk_weights.attr("size")(1).cast<std::int64_t>();

    if (out_dim <= 0 || top_k <= 0 || sorted_token_indices.attr("size")(0).cast<std::int64_t>() != total_routed ||
        num_tokens * top_k != total_routed) {
        throw std::invalid_argument("moe_token_unpermute: tensor shape mismatch");
    }

    py::object output = make_empty_tensor({num_tokens, out_dim}, permuted_outputs.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::moe_token_unpermute(
        tensor_data_ptr<float>(permuted_outputs),
        tensor_data_ptr<std::int64_t>(sorted_token_indices),
        tensor_data_ptr<float>(topk_weights),
        tensor_data_ptr<float>(output),
        num_tokens,
        out_dim,
        top_k,
        current_cuda_stream(permuted_outputs));
    check_cuda_status(status, "moe_token_unpermute");
    return output;
}

py::object py_grouped_sgemm(
    const py::object& inputs_obj,
    const py::object& weights_obj,
    const py::object& expert_offsets_obj) {
    const py::object inputs = require_tensor(inputs_obj, "inputs", true, "float32", 2);
    const py::object weights = require_tensor(weights_obj, "weights", true, "float32", 3);
    const py::object expert_offsets = require_tensor(expert_offsets_obj, "expert_offsets", true, "int64", 1);
    require_same_device(inputs, weights, "grouped_sgemm");
    require_same_device(inputs, expert_offsets, "grouped_sgemm");

    const std::int64_t total_tokens = inputs.attr("size")(0).cast<std::int64_t>();
    const std::int64_t k_dim = inputs.attr("size")(1).cast<std::int64_t>();
    const std::int64_t num_experts = weights.attr("size")(0).cast<std::int64_t>();
    const std::int64_t weight_k = weights.attr("size")(1).cast<std::int64_t>();
    const std::int64_t n_dim = weights.attr("size")(2).cast<std::int64_t>();

    if (k_dim <= 0 || num_experts <= 0 || n_dim <= 0 || weight_k != k_dim) {
        throw std::invalid_argument("grouped_sgemm: weights must have shape [num_experts, K, N] matching inputs [T, K]");
    }
    if (expert_offsets.attr("size")(0).cast<std::int64_t>() != num_experts + 1) {
        throw std::invalid_argument("grouped_sgemm: expert_offsets length must equal num_experts + 1");
    }

    py::object outputs = make_empty_tensor({total_tokens, n_dim}, inputs.attr("device"), "float32");
    const cudaError_t status = wgkernel::cuda::grouped_sgemm(
        tensor_data_ptr<float>(inputs),
        tensor_data_ptr<float>(weights),
        tensor_data_ptr<std::int64_t>(expert_offsets),
        tensor_data_ptr<float>(outputs),
        total_tokens,
        num_experts,
        k_dim,
        n_dim,
        current_cuda_stream(inputs));
    check_cuda_status(status, "grouped_sgemm");
    return outputs;
}

py::object py_prefix_sum_1d(const py::object& input_obj, const bool exclusive) {
    const py::object input = require_tensor(input_obj, "input", true, "float32", 1);
    const std::int64_t numel = tensor_numel(input);
    py::object output = make_empty_like(input);

    const std::size_t ws_bytes = wgkernel::cuda::prefix_sum_1d_workspace_size(numel);
    py::object workspace = make_cuda_workspace(ws_bytes, input);
    void* ws_ptr = ws_bytes > 0 ? static_cast<void*>(tensor_data_ptr<std::uint8_t>(workspace)) : nullptr;

    const cudaError_t status = wgkernel::cuda::prefix_sum_1d(
        tensor_data_ptr<float>(input),
        tensor_data_ptr<float>(output),
        numel,
        ws_ptr,
        ws_bytes,
        exclusive,
        current_cuda_stream(input));
    check_cuda_status(status, "prefix_sum_1d");
    return output;
}

py::object py_topk_topp_sampling(
    const py::object& probs_obj,
    const py::object& uniform_samples_obj,
    const std::int64_t top_k,
    const double top_p) {
    const py::object probs = require_tensor(probs_obj, "probs", true, "float32", 2);
    const py::object uniform_samples = require_tensor(uniform_samples_obj, "uniform_samples", true, "float32", 1);
    require_same_device(probs, uniform_samples, "topk_topp_sampling");

    const std::int64_t batch = probs.attr("size")(0).cast<std::int64_t>();
    const std::int64_t vocab_size = probs.attr("size")(1).cast<std::int64_t>();
    if (uniform_samples.attr("size")(0).cast<std::int64_t>() != batch) {
        throw std::invalid_argument("topk_topp_sampling: uniform_samples length must equal batch size");
    }
    if (vocab_size <= 0 || vocab_size > 4096 || top_k < 0 || top_p <= 0.0 || top_p > 1.0) {
        throw std::invalid_argument("topk_topp_sampling: invalid vocab_size (<= 4096), top_k (>= 0), or top_p in (0, 1]");
    }

    py::object output_ids = make_empty_tensor({batch}, probs.attr("device"), "int64");
    const cudaError_t status = wgkernel::cuda::topk_topp_sampling(
        tensor_data_ptr<float>(probs),
        tensor_data_ptr<float>(uniform_samples),
        tensor_data_ptr<std::int64_t>(output_ids),
        batch,
        vocab_size,
        top_k,
        static_cast<float>(top_p),
        current_cuda_stream(probs));
    check_cuda_status(status, "topk_topp_sampling");
    return output_ids;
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
        {"self_attention", "paged_attention_decode", "linear_attention", "rope_1d", "rope_2d", "reshape_and_cache",
         "moe_topk_router", "moe_token_permute", "moe_token_unpermute", "grouped_sgemm",
         "prefix_sum_1d", "topk_topp_sampling"});
    m.def(
        "prefix_sum_1d",
        &py_prefix_sum_1d,
        "input"_a,
        "exclusive"_a = false,
        "1D inclusive/exclusive prefix sum (Blelloch/Hillis-Steele multi-level scan)");
    m.def(
        "topk_topp_sampling",
        &py_topk_topp_sampling,
        "probs"_a,
        "uniform_samples"_a,
        "top_k"_a = 0,
        "top_p"_a = 1.0,
        "Combined Top-K and Top-P (nucleus) sampling on CUDA float32 probabilities");
    m.def(
        "moe_topk_router",
        &py_moe_topk_router,
        "logits"_a,
        "top_k"_a,
        "renormalize"_a = true,
        "MoE Softmax + Top-K gating router returning (topk_weights, topk_ids)");
    m.def(
        "moe_token_permute",
        &py_moe_token_permute,
        "hidden_states"_a,
        "topk_ids"_a,
        "num_experts"_a,
        "Group and permute tokens by expert assignment");
    m.def(
        "moe_token_unpermute",
        &py_moe_token_unpermute,
        "permuted_outputs"_a,
        "sorted_token_indices"_a,
        "topk_weights"_a,
        "Weighted unpermute of expert outputs back to original token order");
    m.def(
        "grouped_sgemm",
        &py_grouped_sgemm,
        "inputs"_a,
        "weights"_a,
        "expert_offsets"_a,
        "Grouped FP32 GEMM across expert token ranges");
}

}  // namespace wgkernel::py_bindings
