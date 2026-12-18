#include "cpu/pooling.hpp"

#include <cstdint>
#include <stdexcept>

namespace wgkernel::cpu {

void avgpool2d_nchw(
    const float* input,
    float* output,
    const int n,
    const int c,
    const int h_in,
    const int w_in,
    const int h_out,
    const int w_out,
    const int k_h,
    const int k_w,
    const int stride_h,
    const int stride_w,
    const int pad_h,
    const int pad_w) {
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("input and output must not be null");
    }
    if (n <= 0 || c <= 0 || h_in <= 0 || w_in <= 0 || h_out <= 0 || w_out <= 0 ||
        k_h <= 0 || k_w <= 0 || stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0) {
        throw std::invalid_argument("invalid avgpool2d dimensions");
    }

    const float denom = static_cast<float>(k_h * k_w);
    for (int batch = 0; batch < n; ++batch) {
        for (int channel = 0; channel < c; ++channel) {
            for (int oh = 0; oh < h_out; ++oh) {
                for (int ow = 0; ow < w_out; ++ow) {
                    float sum = 0.0F;
                    for (int kh = 0; kh < k_h; ++kh) {
                        const int ih = oh * stride_h - pad_h + kh;
                        if (ih < 0 || ih >= h_in) {
                            continue;
                        }
                        for (int kw = 0; kw < k_w; ++kw) {
                            const int iw = ow * stride_w - pad_w + kw;
                            if (iw < 0 || iw >= w_in) {
                                continue;
                            }
                            const std::int64_t in_idx =
                                ((static_cast<std::int64_t>(batch) * c + channel) * h_in + ih) * w_in + iw;
                            sum += input[in_idx];
                        }
                    }
                    const std::int64_t out_idx =
                        ((static_cast<std::int64_t>(batch) * c + channel) * h_out + oh) * w_out + ow;
                    output[out_idx] = sum / denom;
                }
            }
        }
    }
}

void global_avgpool2d_nchw(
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
        throw std::invalid_argument("invalid global_avgpool2d dimensions");
    }

    const std::int64_t spatial = static_cast<std::int64_t>(h) * w;
    const std::int64_t planes = static_cast<std::int64_t>(n) * c;
    const float inv_spatial = 1.0F / static_cast<float>(spatial);

    for (std::int64_t plane = 0; plane < planes; ++plane) {
        const float* plane_in = input + plane * spatial;
        float sum = 0.0F;
        for (std::int64_t idx = 0; idx < spatial; ++idx) {
            sum += plane_in[idx];
        }
        output[plane] = sum * inv_spatial;
    }
}

}  // namespace wgkernel::cpu
