#include "cpu/layout.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace wgkernel::cpu {

void concat_nchw_axis1(
    const float* a,
    const float* b,
    float* output,
    const int n,
    const int c_a,
    const int c_b,
    const int h,
    const int w) {
    if (a == nullptr || b == nullptr || output == nullptr) {
        throw std::invalid_argument("a, b and output must not be null");
    }
    if (n <= 0 || c_a <= 0 || c_b <= 0 || h <= 0 || w <= 0) {
        throw std::invalid_argument("concat_nchw_axis1 dimensions must be positive");
    }

    const std::int64_t plane_a = static_cast<std::int64_t>(c_a) * h * w;
    const std::int64_t plane_b = static_cast<std::int64_t>(c_b) * h * w;
    const std::int64_t plane_out = static_cast<std::int64_t>(c_a + c_b) * h * w;

    for (int batch = 0; batch < n; ++batch) {
        const float* a_batch = a + static_cast<std::int64_t>(batch) * plane_a;
        const float* b_batch = b + static_cast<std::int64_t>(batch) * plane_b;
        float* out_batch = output + static_cast<std::int64_t>(batch) * plane_out;
        std::copy_n(a_batch, plane_a, out_batch);
        std::copy_n(b_batch, plane_b, out_batch + plane_a);
    }
}

void permute_nchw_to_nhwc(
    const float* input,
    float* output,
    const int n,
    const int c,
    const int h,
    const int w) {
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("input and output must not be null");
    }
    if (n <= 0 || c <= 0 || h <= 0 || w <= 0) {
        throw std::invalid_argument("permute_nchw_to_nhwc dimensions must be positive");
    }

    const std::int64_t hw = static_cast<std::int64_t>(h) * w;
    for (int batch = 0; batch < n; ++batch) {
        for (int oh = 0; oh < h; ++oh) {
            for (int ow = 0; ow < w; ++ow) {
                const std::int64_t out_base = ((static_cast<std::int64_t>(batch) * h + oh) * w + ow) * c;
                const std::int64_t spatial = static_cast<std::int64_t>(oh) * w + ow;
                for (int channel = 0; channel < c; ++channel) {
                    const std::int64_t in_index =
                        (static_cast<std::int64_t>(batch) * c + channel) * hw + spatial;
                    output[out_base + channel] = input[in_index];
                }
            }
        }
    }
}

void permute_nhwc_to_nchw(
    const float* input,
    float* output,
    const int n,
    const int c,
    const int h,
    const int w) {
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("input and output must not be null");
    }
    if (n <= 0 || c <= 0 || h <= 0 || w <= 0) {
        throw std::invalid_argument("permute_nhwc_to_nchw dimensions must be positive");
    }

    const std::int64_t hw = static_cast<std::int64_t>(h) * w;
    for (int batch = 0; batch < n; ++batch) {
        for (int channel = 0; channel < c; ++channel) {
            const std::int64_t out_base = (static_cast<std::int64_t>(batch) * c + channel) * hw;
            for (int oh = 0; oh < h; ++oh) {
                for (int ow = 0; ow < w; ++ow) {
                    const std::int64_t in_index =
                        (((static_cast<std::int64_t>(batch) * h + oh) * w + ow) * c) + channel;
                    output[out_base + static_cast<std::int64_t>(oh) * w + ow] = input[in_index];
                }
            }
        }
    }
}

void copy_1d(const float* input, float* output, const std::int64_t numel) {
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("input and output must not be null");
    }
    if (numel <= 0) {
        throw std::invalid_argument("copy_1d numel must be positive");
    }
    std::copy_n(input, numel, output);
}

void transpose_2d(
    const float* input,
    float* output,
    const std::int64_t rows,
    const std::int64_t cols) {
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("input and output must not be null");
    }
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument("transpose_2d dimensions must be positive");
    }
    for (std::int64_t row = 0; row < rows; ++row) {
        for (std::int64_t col = 0; col < cols; ++col) {
            output[col * rows + row] = input[row * cols + col];
        }
    }
}

}  // namespace wgkernel::cpu
