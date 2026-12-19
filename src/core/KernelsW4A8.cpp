// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — core
// Role: W4A8 integer products of the routed experts: MXFP4 weights as int8 and int8 activations, reduced per group of 32 with integer dot products.
// Thread: worker-safe (no shared state) | Alloc: none
// LLM: The order of the float accumulation (eight lanes of four weights, fused) is the contract every version keeps, bit for bit (docs/adr/0016)

module;
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define LM_AVX2 1
#endif
module lm.kernels;

namespace lm::kernels {

namespace {

    /// Twice the E2M1 value of each code (sign in bit 3).
    alignas(16) constexpr std::int8_t doubled[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    constexpr float                   smallestPeak = 127e-12F;   // scales stay at 1e-12 or above

    /// 2^(e - 127) / 2 for the E8M0 exponent e of a group of weights: the scale, and the factor two of `doubled` undone.
    inline float weightScale(std::uint8_t exponent) {
        return exponent == 0 ? 0.0F : std::bit_cast<float>(static_cast<std::uint32_t>(exponent - 1) << 23);
    }

    /// The sum of eight accumulators, in the order matvecMxfp4 adds its own.
    inline float reduce(const float (&lane)[8]) {
        float four[4];
        for (int j = 0; j < 4; ++j) four[j] = lane[j] + lane[j + 4];
        return (four[0] + four[2]) + (four[1] + four[3]);
    }

#if defined(LM_AVX2)
    /// The 32 weights of a group as int8, in order, from their 16 bytes of codes: each byte is spread over 16 bits, low
    /// nibble first, and the 32 nibbles go through the table at once.
    inline __m256i decodeGroup(const std::uint8_t* codes) {
        const __m256i table  = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(doubled)));
        const __m256i bytes  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes)));
        const __m256i spread = _mm256_and_si256(_mm256_or_si256(bytes, _mm256_slli_epi16(bytes, 4)), _mm256_set1_epi8(0x0F));
        return _mm256_shuffle_epi8(table, spread);
    }

    /// Eight sums of four products weight * activation. maddubs multiplies unsigned by signed: the sign of each weight is
    /// moved to the activation, whose range [-127, 127] is symmetric; a pair of products is at most 3048, far below int16.
    inline __m256i dotGroup(__m256i weights, const std::int8_t* x) {
        const __m256i activation = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
        const __m256i pairs      = _mm256_maddubs_epi16(_mm256_abs_epi8(weights), _mm256_sign_epi8(activation, weights));
        return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    }

    inline float reduce(__m256 acc) {
        alignas(32) float lane[8];
        _mm256_store_ps(lane, acc);
        return reduce(lane);
    }
#endif

    /// One row of weights against N activations (N known at compile time, so that the accumulators stay in registers).
    /// `stride` is the number of rows: the place of the next activation's result.
    template <std::size_t N>
    void rowW4A8(const std::uint8_t* rowCodes, const std::uint8_t* rowScales, std::size_t columns, const std::int8_t* x, const float* xScales, float* y, std::size_t stride) {
        const std::size_t groups = columns / 32;
#if defined(LM_AVX2)
        __m256 acc[N];
        for (std::size_t t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (std::size_t g = 0; g < groups; ++g) {
            const __m256i weights = decodeGroup(rowCodes + g * 16);
            const float   scale   = weightScale(rowScales[g]);
            for (std::size_t t = 0; t < N; ++t)
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dotGroup(weights, x + t * columns + g * 32)), _mm256_set1_ps(scale * xScales[t * groups + g]), acc[t]);
        }
        for (std::size_t t = 0; t < N; ++t) y[t * stride] = reduce(acc[t]);
#else
        float acc[N][8] = {};
        for (std::size_t g = 0; g < groups; ++g) {
            std::int8_t weights[32];
            for (int i = 0; i < 16; ++i) {
                weights[2 * i]     = doubled[rowCodes[g * 16 + i] & 0x0F];
                weights[2 * i + 1] = doubled[rowCodes[g * 16 + i] >> 4];
            }
            const float scale = weightScale(rowScales[g]);
            for (std::size_t t = 0; t < N; ++t) {
                const std::int8_t* activation = x + t * columns + g * 32;
                const float        both       = scale * xScales[t * groups + g];
                for (int j = 0; j < 8; ++j) {
                    int sum = 0;
                    for (int k = 4 * j; k < 4 * j + 4; ++k) sum += weights[k] * activation[k];
                    acc[t][j] = std::fma(static_cast<float>(sum), both, acc[t][j]);
                }
            }
        }
        for (std::size_t t = 0; t < N; ++t) y[t * stride] = reduce(acc[t]);
#endif
    }

}   // namespace

void quantizeInt8(const float* x, std::size_t count, std::int8_t* values, float* scales) {
    for (std::size_t g = 0; g < count / 32; ++g) {
        const float* block = x + g * 32;
#if defined(LM_AVX2)
        const __m256 sign = _mm256_set1_ps(-0.0F);
        __m256       peak = _mm256_setzero_ps();
        __m256       part[4];
        for (int i = 0; i < 4; ++i) {
            part[i] = _mm256_loadu_ps(block + i * 8);
            peak    = _mm256_max_ps(_mm256_andnot_ps(sign, part[i]), peak);   // a NaN leaves the peak as it is
        }
        __m128 half = _mm_max_ps(_mm256_castps256_ps128(peak), _mm256_extractf128_ps(peak, 1));
        half        = _mm_max_ps(half, _mm_movehl_ps(half, half));
        const float amax  = _mm_cvtss_f32(_mm_max_ss(half, _mm_shuffle_ps(half, half, 1)));
        const float divisor = std::max(amax, smallestPeak), scale = divisor / 127.0F;
        __m256i     words[4];
        for (int i = 0; i < 4; ++i) {
            const __m256 t = _mm256_div_ps(_mm256_mul_ps(part[i], _mm256_set1_ps(127.0F)), _mm256_set1_ps(divisor));
            const __m256 q = _mm256_max_ps(_mm256_min_ps(t, _mm256_set1_ps(127.0F)), _mm256_set1_ps(-127.0F));
            words[i]       = _mm256_cvtps_epi32(q);   // nearest, ties to even
        }
        // The packs work within each half of a register: the permutation puts the 32 bytes back in order.
        const __m256i packed = _mm256_packs_epi16(_mm256_packs_epi32(words[0], words[1]), _mm256_packs_epi32(words[2], words[3]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(values + g * 32), _mm256_permutevar8x32_epi32(packed, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
#else
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(block[i]));
        const float divisor = std::max(amax, smallestPeak), scale = divisor / 127.0F;
        for (int i = 0; i < 32; ++i)
            values[g * 32 + i] = static_cast<std::int8_t>(std::nearbyint(std::fmax(-127.0F, std::fmin(127.0F, block[i] * 127.0F / divisor))));
#endif
        scales[g] = scale;
    }
}

void matvecW4A8(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t columns, const std::int8_t* x, const float* xScales, float* y) {
    for (std::size_t r = 0; r < rows; ++r) rowW4A8<1>(codes + r * (columns / 2), scales + r * (columns / 32), columns, x, xScales, y + r, rows);
}

void matmulW4A8(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t columns, const std::int8_t* x, const float* xScales, std::size_t count, float* y) {
    const std::size_t groups = columns / 32;
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* rowCodes  = codes + r * (columns / 2);
        const std::uint8_t* rowScales = scales + r * groups;
        std::size_t         t         = 0;
        for (; t + 4 <= count; t += 4) rowW4A8<4>(rowCodes, rowScales, columns, x + t * columns, xScales + t * groups, y + t * rows + r, rows);
        for (; t < count; ++t) rowW4A8<1>(rowCodes, rowScales, columns, x + t * columns, xScales + t * groups, y + t * rows + r, rows);
    }
}

}   // namespace lm::kernels
