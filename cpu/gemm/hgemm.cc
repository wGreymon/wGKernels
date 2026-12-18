#include "cpu/gemm.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace wgkernel::cpu {
namespace {

float half_to_float(const std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;

    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Normalize subnormal half
            std::uint32_t m = mant;
            std::uint32_t e = 127 - 15 + 1;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float out = 0.0F;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

std::uint16_t float_to_half(const float f) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(float));

    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        if (mant == 0) {
            return static_cast<std::uint16_t>(sign | 0x7C00u);
        }
        return static_cast<std::uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mant = (mant | 0x00800000u) >> (1 - exp);
        if ((mant & 0x00001000u) != 0) {
            mant += 0x00002000u;
        }
        return static_cast<std::uint16_t>(sign | (mant >> 13));
    }
    if (exp >= 0x1F) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }

    std::uint32_t half_exp = static_cast<std::uint32_t>(exp);
    std::uint32_t half_mant = mant >> 13;
    const std::uint32_t round_bits = mant & 0x1FFFu;
    if (round_bits > 0x1000u || (round_bits == 0x1000u && (half_mant & 1u) != 0)) {
        ++half_mant;
        if ((half_mant & 0x0400u) != 0) {
            half_mant = 0;
            ++half_exp;
            if (half_exp >= 0x1Fu) {
                return static_cast<std::uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<std::uint16_t>(sign | (half_exp << 10) | half_mant);
}

}  // namespace

void hgemm(
    const std::uint16_t* lhs,
    const std::uint16_t* rhs,
    std::uint16_t* output,
    const std::int64_t m,
    const std::int64_t n,
    const std::int64_t k) {
    if (lhs == nullptr || rhs == nullptr || output == nullptr) {
        throw std::invalid_argument("lhs, rhs and output must not be null");
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        throw std::invalid_argument("m, n and k must be positive");
    }

    for (std::int64_t row = 0; row < m; ++row) {
        for (std::int64_t col = 0; col < n; ++col) {
            float acc = 0.0F;
            for (std::int64_t inner = 0; inner < k; ++inner) {
                acc += half_to_float(lhs[row * k + inner]) * half_to_float(rhs[inner * n + col]);
            }
            output[row * n + col] = float_to_half(acc);
        }
    }
}

}  // namespace wgkernel::cpu
