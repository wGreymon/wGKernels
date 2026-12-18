#include "cpu/embedding_indexing.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace wgkernel::cpu {
namespace {

struct ValueIndex {
    float value;
    std::int64_t index;
};

std::vector<ValueIndex> make_indexed_values(const float* input, const std::int64_t numel) {
    std::vector<ValueIndex> items(static_cast<std::size_t>(numel));
    for (std::int64_t index = 0; index < numel; ++index) {
        items[static_cast<std::size_t>(index)] = ValueIndex { input[index], index };
    }
    return items;
}

bool compare_desc(const ValueIndex& lhs, const ValueIndex& rhs) {
    if (lhs.value != rhs.value) {
        return lhs.value > rhs.value;
    }
    return lhs.index < rhs.index;
}

bool compare_asc(const ValueIndex& lhs, const ValueIndex& rhs) {
    if (lhs.value != rhs.value) {
        return lhs.value < rhs.value;
    }
    return lhs.index < rhs.index;
}

}  // namespace

void slice_1d(
    const float* input,
    float* output,
    const std::int64_t input_numel,
    const std::int64_t start,
    const std::int64_t step,
    const std::int64_t output_numel) {
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("input and output must not be null");
    }
    if (input_numel <= 0 || output_numel <= 0 || step == 0) {
        throw std::invalid_argument("slice_1d dimensions must be positive and step must be non-zero");
    }

    for (std::int64_t index = 0; index < output_numel; ++index) {
        const std::int64_t input_index = start + index * step;
        output[index] = (input_index >= 0 && input_index < input_numel) ? input[input_index] : 0.0F;
    }
}

void gather_1d(
    const float* input,
    const std::int64_t input_numel,
    const std::int64_t* indices,
    float* output,
    const std::int64_t output_numel) {
    if (input == nullptr || indices == nullptr || output == nullptr) {
        throw std::invalid_argument("input, indices and output must not be null");
    }
    if (input_numel <= 0 || output_numel <= 0) {
        throw std::invalid_argument("gather_1d sizes must be positive");
    }

    for (std::int64_t index = 0; index < output_numel; ++index) {
        const std::int64_t src_index = indices[index];
        if (src_index < 0 || src_index >= input_numel) {
            throw std::out_of_range("gather_1d index is out of range");
        }
        output[index] = input[src_index];
    }
}

void topk_1d(
    const float* input,
    float* values,
    std::int64_t* indices,
    const std::int64_t numel,
    const int k) {
    if (input == nullptr || values == nullptr || indices == nullptr) {
        throw std::invalid_argument("input, values and indices must not be null");
    }
    if (numel <= 0 || k <= 0 || k > numel) {
        throw std::invalid_argument("topk_1d requires 0 < k <= numel");
    }

    std::vector<ValueIndex> items = make_indexed_values(input, numel);
    std::partial_sort(items.begin(), items.begin() + k, items.end(), compare_desc);

    for (int out = 0; out < k; ++out) {
        values[out] = items[static_cast<std::size_t>(out)].value;
        indices[out] = items[static_cast<std::size_t>(out)].index;
    }
}

void sort_1d(
    const float* input,
    float* values,
    std::int64_t* indices,
    const std::int64_t numel,
    const bool descending) {
    if (input == nullptr || values == nullptr || indices == nullptr) {
        throw std::invalid_argument("input, values and indices must not be null");
    }
    if (numel <= 0) {
        throw std::invalid_argument("sort_1d numel must be positive");
    }

    std::vector<ValueIndex> items = make_indexed_values(input, numel);
    std::sort(items.begin(), items.end(), descending ? compare_desc : compare_asc);

    for (std::int64_t out = 0; out < numel; ++out) {
        values[out] = items[static_cast<std::size_t>(out)].value;
        indices[out] = items[static_cast<std::size_t>(out)].index;
    }
}

void scatter_1d(
    const float* dst,
    const std::int64_t dst_numel,
    const std::int64_t* indices,
    const float* src,
    float* output,
    const std::int64_t src_numel) {
    if (dst == nullptr || indices == nullptr || src == nullptr || output == nullptr) {
        throw std::invalid_argument("dst, indices, src and output must not be null");
    }
    if (dst_numel <= 0 || src_numel <= 0) {
        throw std::invalid_argument("scatter_1d sizes must be positive");
    }

    std::copy_n(dst, dst_numel, output);
    for (std::int64_t i = 0; i < src_numel; ++i) {
        const std::int64_t dst_idx = indices[i];
        if (dst_idx < 0 || dst_idx >= dst_numel) {
            throw std::out_of_range("scatter_1d index is out of range");
        }
        output[dst_idx] = src[i];
    }
}

}  // namespace wgkernel::cpu
