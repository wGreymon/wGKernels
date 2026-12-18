#include "cpu/norm.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace wgkernel::cpu {

void groupnorm(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    const int n,
    const int c,
    const int h,
    const int w,
    const int num_groups,
    const float eps) {
    if (input == nullptr || output == nullptr) {
        throw std::invalid_argument("input and output must not be null");
    }
    if (n <= 0 || c <= 0 || h <= 0 || w <= 0 || num_groups <= 0 || c % num_groups != 0 || eps < 0.0F) {
        throw std::invalid_argument("invalid groupnorm dimensions or eps");
    }

    const int group_channels = c / num_groups;
    const std::int64_t spatial = static_cast<std::int64_t>(h) * w;
    const std::int64_t group_size = static_cast<std::int64_t>(group_channels) * spatial;

    for (int batch = 0; batch < n; ++batch) {
        for (int group = 0; group < num_groups; ++group) {
            const std::int64_t base = (static_cast<std::int64_t>(batch) * num_groups + group) * group_size;

            double sum = 0.0;
            for (std::int64_t idx = 0; idx < group_size; ++idx) {
                sum += static_cast<double>(input[base + idx]);
            }
            const double mean = sum / static_cast<double>(group_size);

            double var_sum = 0.0;
            for (std::int64_t idx = 0; idx < group_size; ++idx) {
                const double diff = static_cast<double>(input[base + idx]) - mean;
                var_sum += diff * diff;
            }
            const float mean_f = static_cast<float>(mean);
            const float inv_std = static_cast<float>(1.0 / std::sqrt(var_sum / static_cast<double>(group_size) + static_cast<double>(eps)));

            for (std::int64_t idx = 0; idx < group_size; ++idx) {
                const int channel = group * group_channels + static_cast<int>(idx / spatial);
                float val = (input[base + idx] - mean_f) * inv_std;
                if (weight != nullptr) {
                    val *= weight[channel];
                }
                if (bias != nullptr) {
                    val += bias[channel];
                }
                output[base + idx] = val;
            }
        }
    }
}

}  // namespace wgkernel::cpu
