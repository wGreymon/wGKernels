#pragma once

#include <cstdint>

namespace wgkernel::cpu {

void embedding(
    const float* weight,
    const std::int64_t* indices,
    float* output,
    std::int64_t num_indices,
    std::int64_t num_embeddings,
    std::int64_t embedding_dim);

void slice_1d(
    const float* input,
    float* output,
    std::int64_t input_numel,
    std::int64_t start,
    std::int64_t step,
    std::int64_t output_numel);

void gather_1d(
    const float* input,
    std::int64_t input_numel,
    const std::int64_t* indices,
    float* output,
    std::int64_t output_numel);

void topk_1d(
    const float* input,
    float* values,
    std::int64_t* indices,
    std::int64_t numel,
    int k);

void sort_1d(
    const float* input,
    float* values,
    std::int64_t* indices,
    std::int64_t numel,
    bool descending);

void scatter_1d(
    const float* dst,
    std::int64_t dst_numel,
    const std::int64_t* indices,
    const float* src,
    float* output,
    std::int64_t src_numel);

}  // namespace wgkernel::cpu
