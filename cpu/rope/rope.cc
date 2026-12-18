#include "cpu/rope.hpp"

#include <cstdint>
#include <stdexcept>

namespace wgkernel::cpu {

void rope_1d(
    const float* x,
    const float* cos,
    const float* sin,
    float* output,
    const std::int64_t batch,
    const std::int64_t seq_len,
    const std::int64_t num_heads,
    const std::int64_t head_dim) {
    if (x == nullptr || cos == nullptr || sin == nullptr || output == nullptr) {
        throw std::invalid_argument("x, cos, sin and output must not be null");
    }
    if (batch <= 0 || seq_len <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) {
        throw std::invalid_argument("rope_1d requires positive dims and even head_dim");
    }

    const std::int64_t half_dim = head_dim / 2;
    for (std::int64_t b = 0; b < batch; ++b) {
        for (std::int64_t s = 0; s < seq_len; ++s) {
            const float* cos_row = cos + s * half_dim;
            const float* sin_row = sin + s * half_dim;
            for (std::int64_t h = 0; h < num_heads; ++h) {
                const std::int64_t base = ((b * seq_len + s) * num_heads + h) * head_dim;
                for (std::int64_t q = 0; q < half_dim; ++q) {
                    const float x0 = x[base + q];
                    const float x1 = x[base + half_dim + q];
                    const float c = cos_row[q];
                    const float sn = sin_row[q];
                    output[base + q] = x0 * c - x1 * sn;
                    output[base + half_dim + q] = x0 * sn + x1 * c;
                }
            }
        }
    }
}

void rope_2d(
    const float* x,
    const float* cos_h,
    const float* sin_h,
    const float* cos_w,
    const float* sin_w,
    float* output,
    const std::int64_t batch,
    const std::int64_t h_grid,
    const std::int64_t w_grid,
    const std::int64_t num_heads,
    const std::int64_t head_dim) {
    if (x == nullptr || cos_h == nullptr || sin_h == nullptr || cos_w == nullptr || sin_w == nullptr ||
        output == nullptr) {
        throw std::invalid_argument("rope_2d pointers must not be null");
    }
    if (batch <= 0 || h_grid <= 0 || w_grid <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim % 4) != 0) {
        throw std::invalid_argument("rope_2d requires positive dims and head_dim divisible by 4");
    }

    const std::int64_t quarter_dim = head_dim / 4;
    const std::int64_t half_dim = head_dim / 2;
    for (std::int64_t b = 0; b < batch; ++b) {
        for (std::int64_t hg = 0; hg < h_grid; ++hg) {
            const float* ch_row = cos_h + hg * quarter_dim;
            const float* sh_row = sin_h + hg * quarter_dim;
            for (std::int64_t wg = 0; wg < w_grid; ++wg) {
                const float* cw_row = cos_w + wg * quarter_dim;
                const float* sw_row = sin_w + wg * quarter_dim;
                for (std::int64_t h = 0; h < num_heads; ++h) {
                    const std::int64_t base = (((b * h_grid + hg) * w_grid + wg) * num_heads + h) * head_dim;
                    for (std::int64_t q = 0; q < quarter_dim; ++q) {
                        const float x0 = x[base + q];
                        const float x1 = x[base + quarter_dim + q];
                        output[base + q] = x0 * ch_row[q] - x1 * sh_row[q];
                        output[base + quarter_dim + q] = x0 * sh_row[q] + x1 * ch_row[q];

                        const float y0 = x[base + half_dim + q];
                        const float y1 = x[base + half_dim + quarter_dim + q];
                        output[base + half_dim + q] = y0 * cw_row[q] - y1 * sw_row[q];
                        output[base + half_dim + quarter_dim + q] = y0 * sw_row[q] + y1 * cw_row[q];
                    }
                }
            }
        }
    }
}

}  // namespace wgkernel::cpu
