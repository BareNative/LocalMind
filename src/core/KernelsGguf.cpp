// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — core
// Role: Products with the weights of GGUF files in Q8_0, Q6_K and Q4_K: the blocks are decoded to floats, then reduced against the activation (AVX2, AVX-512, NEON, or plain C++).
// Thread: worker-safe (the chosen path is atomic) | Alloc: none (stack)
// LLM: Every path gives the same bits (docs/adr/0004): a weight is decoded to the float the format defines, and a row is reduced in sixteen fused lanes, summed by one fixed tree. Decoding to the reference of llama.cpp
//      is checked in tests/KernelTests.cpp. Instructions are enabled per function, never for the file: it must run on a processor without them

module;
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#define LM_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#define LM_ARM64 1
#endif
// The instructions of one path are allowed in its functions only. MSVC accepts the intrinsics anywhere.
#if defined(_MSC_VER) && !defined(__clang__)
#define LM_TARGET(features)
#else
#define LM_TARGET(features) __attribute__((target(features)))
#endif
#define LM_AVX2_TARGET LM_TARGET("avx2,fma")
#define LM_AVX512_TARGET LM_TARGET("avx2,fma,avx512f")
module lm.kernels;

namespace lm::kernels {

namespace {

    constexpr std::size_t lanes = 16;   // accumulators of a row: the order of the sums is part of the result

    inline std::uint16_t le16(const std::uint8_t* p) {
        return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
    }

    /// The float of an IEEE half, exactly.
    inline float halfToFloat(std::uint16_t h) {
        const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16, exponent = (h >> 10) & 0x1FU, mantissa = h & 0x3FFU;
        if (exponent == 0) {   // zero or subnormal: mantissa * 2^-24
            const float magnitude = static_cast<float>(mantissa) * 5.9604644775390625e-08F;
            return sign != 0 ? -magnitude : magnitude;
        }
        if (exponent == 31) return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13));
        return std::bit_cast<float>(sign | ((exponent + 112) << 23) | (mantissa << 13));
    }

    /// The sum of the sixteen accumulators, by a fixed tree.
    inline float reduce(const float (&lane)[lanes]) {
        float eight[8], four[4];
        for (int j = 0; j < 8; ++j) eight[j] = lane[j] + lane[j + 8];
        for (int j = 0; j < 4; ++j) four[j] = eight[j] + eight[j + 4];
        return (four[0] + four[2]) + (four[1] + four[3]);
    }

    // --- Decoding a block to floats: the definitions of the formats ----------------------------------------------------
    // Q8_0: 32 weights d * q.  Q4_K: 256 weights in four groups of 64, each half a group with its scale and minimum:
    // d * scale * q - dmin * minimum.  Q6_K: 256 weights of 6 bits, sixteen scales: d * scale * (q - 32).

    inline void scaleAndMinimum(int j, const std::uint8_t* q, std::uint8_t& scale, std::uint8_t& minimum) {
        if (j < 4) {
            scale   = q[j] & 63;
            minimum = q[j + 4] & 63;
        }
        else {
            scale   = static_cast<std::uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
            minimum = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
    }

    void decodeQ8Scalar(const std::uint8_t* block, float* out) {
        const float d = halfToFloat(le16(block));
        for (int i = 0; i < 32; ++i) out[i] = d * static_cast<float>(static_cast<std::int8_t>(block[2 + i]));
    }

    void decodeQ4Scalar(const std::uint8_t* block, float* out) {
        const float          d = halfToFloat(le16(block)), dmin = halfToFloat(le16(block + 2));
        const std::uint8_t * scales = block + 4, *q = block + 16;
        for (int j = 0; j < 4; ++j) {
            std::uint8_t s0, m0, s1, m1;
            scaleAndMinimum(2 * j, scales, s0, m0);
            scaleAndMinimum(2 * j + 1, scales, s1, m1);
            const float d0 = d * static_cast<float>(s0), min0 = dmin * static_cast<float>(m0), d1 = d * static_cast<float>(s1), min1 = dmin * static_cast<float>(m1);
            for (int l = 0; l < 32; ++l) {
                out[j * 64 + l]      = d0 * static_cast<float>(q[j * 32 + l] & 0x0F) - min0;
                out[j * 64 + 32 + l] = d1 * static_cast<float>(q[j * 32 + l] >> 4) - min1;
            }
        }
    }

    void decodeQ6Scalar(const std::uint8_t* block, float* out) {
        const std::uint8_t* ql = block;
        const std::uint8_t* qh = block + 128;
        const std::int8_t*  sc = reinterpret_cast<const std::int8_t*>(block + 192);
        const float         d  = halfToFloat(le16(block + 208));
        for (int n = 0; n < 2; ++n) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                out[l]       = (d * static_cast<float>(sc[is])) * static_cast<float>(q1);
                out[l + 32]  = (d * static_cast<float>(sc[is + 2])) * static_cast<float>(q2);
                out[l + 64]  = (d * static_cast<float>(sc[is + 4])) * static_cast<float>(q3);
                out[l + 96]  = (d * static_cast<float>(sc[is + 6])) * static_cast<float>(q4);
            }
            out += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }

    /// acc[l] += w[i] * x[i] for i = l mod 16, in order of i, each step fused.
    void accumulateScalar(const float* w, const float* x, std::size_t count, float (&acc)[lanes]) {
        for (std::size_t i = 0; i < count; i += lanes)
            for (std::size_t l = 0; l < lanes; ++l) acc[l] = std::fma(w[i + l], x[i + l], acc[l]);
    }

#if defined(LM_X86)
    // --- AVX2 --------------------------------------------------------------------------------------------------------

    LM_AVX2_TARGET inline __m256 widenU8(__m128i bytes) { return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)); }

    LM_AVX2_TARGET void decodeQ8Avx2(const std::uint8_t* block, float* out) {
        const __m256 d = _mm256_set1_ps(halfToFloat(le16(block)));
        for (int i = 0; i < 4; ++i) {
            const __m256 q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(block + 2 + 8 * i))));
            _mm256_storeu_ps(out + 8 * i, _mm256_mul_ps(q, d));
        }
    }

    LM_AVX2_TARGET void decodeQ4Avx2(const std::uint8_t* block, float* out) {
        const float          d = halfToFloat(le16(block)), dmin = halfToFloat(le16(block + 2));
        const std::uint8_t * scales = block + 4, *q = block + 16;
        const __m128i        mask = _mm_set1_epi8(0x0F);
        for (int j = 0; j < 4; ++j) {
            std::uint8_t s0, m0, s1, m1;
            scaleAndMinimum(2 * j, scales, s0, m0);
            scaleAndMinimum(2 * j + 1, scales, s1, m1);
            const __m256 d0 = _mm256_set1_ps(d * static_cast<float>(s0)), min0 = _mm256_set1_ps(dmin * static_cast<float>(m0));
            const __m256 d1 = _mm256_set1_ps(d * static_cast<float>(s1)), min1 = _mm256_set1_ps(dmin * static_cast<float>(m1));
            for (int h = 0; h < 2; ++h) {
                const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + j * 32 + 16 * h));
                const __m128i low = _mm_and_si128(bytes, mask), high = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
                float*        low_out = out + j * 64 + 16 * h;
                float*        high_out = out + j * 64 + 32 + 16 * h;
                _mm256_storeu_ps(low_out, _mm256_sub_ps(_mm256_mul_ps(widenU8(low), d0), min0));
                _mm256_storeu_ps(low_out + 8, _mm256_sub_ps(_mm256_mul_ps(widenU8(_mm_srli_si128(low, 8)), d0), min0));
                _mm256_storeu_ps(high_out, _mm256_sub_ps(_mm256_mul_ps(widenU8(high), d1), min1));
                _mm256_storeu_ps(high_out + 8, _mm256_sub_ps(_mm256_mul_ps(widenU8(_mm_srli_si128(high, 8)), d1), min1));
            }
        }
    }

    LM_AVX2_TARGET void decodeQ6Avx2(const std::uint8_t* block, float* out) {
        const std::uint8_t* ql = block;
        const std::uint8_t* qh = block + 128;
        const std::int8_t*  sc = reinterpret_cast<const std::int8_t*>(block + 192);
        const float         d  = halfToFloat(le16(block + 208));
        const __m128i       mask = _mm_set1_epi8(0x0F), three = _mm_set1_epi8(3);
        const __m256        offset = _mm256_set1_ps(32.0F);
        for (int n = 0; n < 2; ++n) {
            for (int l = 0; l < 32; l += 8) {
                const int     is = l / 16;
                const __m128i a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + l)), b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + l + 32));
                const __m128i h = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh + l));
                const __m128i q1 = _mm_or_si128(_mm_and_si128(a, mask), _mm_slli_epi16(_mm_and_si128(h, three), 4));
                const __m128i q2 = _mm_or_si128(_mm_and_si128(b, mask), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 2), three), 4));
                const __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(a, 4), mask), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 4), three), 4));
                const __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(b, 4), mask), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(h, 6), three), 4));
                const __m128i codes[4] = {q1, q2, q3, q4};
                for (int k = 0; k < 4; ++k) {
                    const __m256 scale = _mm256_set1_ps(d * static_cast<float>(sc[is + 2 * k]));
                    _mm256_storeu_ps(out + l + 32 * k, _mm256_mul_ps(scale, _mm256_sub_ps(widenU8(codes[k]), offset)));
                }
            }
            out += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }

    LM_AVX2_TARGET void accumulateAvx2(const float* w, const float* x, std::size_t count, float (&acc)[lanes]) {
        __m256 low = _mm256_loadu_ps(acc), high = _mm256_loadu_ps(acc + 8);
        for (std::size_t i = 0; i < count; i += lanes) {
            low  = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), low);
            high = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), high);
        }
        _mm256_storeu_ps(acc, low);
        _mm256_storeu_ps(acc + 8, high);
    }

    LM_AVX512_TARGET void accumulateAvx512(const float* w, const float* x, std::size_t count, float (&acc)[lanes]) {
        __m512 sum = _mm512_loadu_ps(acc);
        for (std::size_t i = 0; i < count; i += lanes) sum = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_loadu_ps(x + i), sum);
        _mm512_storeu_ps(acc, sum);
    }

    bool hasAvx2() {
#if defined(_MSC_VER) && !defined(__clang__)
        int info[4];
        __cpuid(info, 1);
        const bool fma = (info[2] & (1 << 12)) != 0, osxsave = (info[2] & (1 << 27)) != 0;
        if (!fma || !osxsave || (_xgetbv(0) & 0x6) != 0x6) return false;   // the system saves the 256-bit registers
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;
#else
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    }

    bool hasAvx512() {
#if defined(_MSC_VER) && !defined(__clang__)
        if (!hasAvx2() || (_xgetbv(0) & 0xE6) != 0xE6) return false;   // and the 512-bit and mask registers
        int info[4];
        __cpuidex(info, 7, 0);
        return (static_cast<unsigned>(info[1]) & (1U << 16)) != 0;   // F
#else
        return hasAvx2() && __builtin_cpu_supports("avx512f");
#endif
    }
#endif   // LM_X86

#if defined(LM_ARM64)
    // --- NEON --------------------------------------------------------------------------------------------------------

    inline void storeBytes(const uint8x16_t bytes, float32x4_t scale, float32x4_t minimum, float* out) {
        const uint16x8_t low = vmovl_u8(vget_low_u8(bytes)), high = vmovl_u8(vget_high_u8(bytes));
        vst1q_f32(out, vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(low))), scale), minimum));
        vst1q_f32(out + 4, vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(low))), scale), minimum));
        vst1q_f32(out + 8, vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(high))), scale), minimum));
        vst1q_f32(out + 12, vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(high))), scale), minimum));
    }

    void decodeQ8Neon(const std::uint8_t* block, float* out) {
        const float32x4_t d = vdupq_n_f32(halfToFloat(le16(block)));
        for (int i = 0; i < 2; ++i) {
            const int8x16_t   q   = vld1q_s8(reinterpret_cast<const std::int8_t*>(block + 2 + 16 * i));
            const int16x8_t   lo  = vmovl_s8(vget_low_s8(q)), hi = vmovl_s8(vget_high_s8(q));
            float*            dst = out + 16 * i;
            vst1q_f32(dst, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), d));
            vst1q_f32(dst + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), d));
            vst1q_f32(dst + 8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), d));
            vst1q_f32(dst + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), d));
        }
    }

    void decodeQ4Neon(const std::uint8_t* block, float* out) {
        const float          d = halfToFloat(le16(block)), dmin = halfToFloat(le16(block + 2));
        const std::uint8_t * scales = block + 4, *q = block + 16;
        for (int j = 0; j < 4; ++j) {
            std::uint8_t s0, m0, s1, m1;
            scaleAndMinimum(2 * j, scales, s0, m0);
            scaleAndMinimum(2 * j + 1, scales, s1, m1);
            const float32x4_t d0 = vdupq_n_f32(d * static_cast<float>(s0)), min0 = vdupq_n_f32(dmin * static_cast<float>(m0));
            const float32x4_t d1 = vdupq_n_f32(d * static_cast<float>(s1)), min1 = vdupq_n_f32(dmin * static_cast<float>(m1));
            for (int h = 0; h < 2; ++h) {
                const uint8x16_t bytes = vld1q_u8(q + j * 32 + 16 * h);
                storeBytes(vandq_u8(bytes, vdupq_n_u8(0x0F)), d0, min0, out + j * 64 + 16 * h);
                storeBytes(vshrq_n_u8(bytes, 4), d1, min1, out + j * 64 + 32 + 16 * h);
            }
        }
    }

    void decodeQ6Neon(const std::uint8_t* block, float* out) {
        const std::uint8_t* ql = block;
        const std::uint8_t* qh = block + 128;
        const std::int8_t*  sc = reinterpret_cast<const std::int8_t*>(block + 192);
        const float         d  = halfToFloat(le16(block + 208));
        const uint8x16_t    mask = vdupq_n_u8(0x0F), three = vdupq_n_u8(3);
        for (int n = 0; n < 2; ++n) {
            for (int l = 0; l < 32; l += 16) {
                const int        is = l / 16;
                const uint8x16_t a = vld1q_u8(ql + l), b = vld1q_u8(ql + l + 32), h = vld1q_u8(qh + l);
                const uint8x16_t q1 = vorrq_u8(vandq_u8(a, mask), vshlq_n_u8(vandq_u8(h, three), 4));
                const uint8x16_t q2 = vorrq_u8(vandq_u8(b, mask), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 2), three), 4));
                const uint8x16_t q3 = vorrq_u8(vshrq_n_u8(a, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h, 4), three), 4));
                const uint8x16_t q4 = vorrq_u8(vshrq_n_u8(b, 4), vshlq_n_u8(vshrq_n_u8(h, 6), 4));
                const uint8x16_t codes[4] = {q1, q2, q3, q4};
                for (int k = 0; k < 4; ++k) {
                    // (d * scale) * (q - 32): the subtraction is exact, as is the conversion.
                    const float32x4_t scale = vdupq_n_f32(d * static_cast<float>(sc[is + 2 * k])), thirtyTwo = vdupq_n_f32(32.0F);
                    const uint16x8_t  lo = vmovl_u8(vget_low_u8(codes[k])), hi = vmovl_u8(vget_high_u8(codes[k]));
                    float*            dst = out + l + 32 * k;
                    vst1q_f32(dst, vmulq_f32(scale, vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), thirtyTwo)));
                    vst1q_f32(dst + 4, vmulq_f32(scale, vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), thirtyTwo)));
                    vst1q_f32(dst + 8, vmulq_f32(scale, vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), thirtyTwo)));
                    vst1q_f32(dst + 12, vmulq_f32(scale, vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), thirtyTwo)));
                }
            }
            out += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }

    void accumulateNeon(const float* w, const float* x, std::size_t count, float (&acc)[lanes]) {
        float32x4_t a0 = vld1q_f32(acc), a1 = vld1q_f32(acc + 4), a2 = vld1q_f32(acc + 8), a3 = vld1q_f32(acc + 12);
        for (std::size_t i = 0; i < count; i += lanes) {
            a0 = vfmaq_f32(a0, vld1q_f32(w + i), vld1q_f32(x + i));
            a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
            a2 = vfmaq_f32(a2, vld1q_f32(w + i + 8), vld1q_f32(x + i + 8));
            a3 = vfmaq_f32(a3, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
        }
        vst1q_f32(acc, a0);
        vst1q_f32(acc + 4, a1);
        vst1q_f32(acc + 8, a2);
        vst1q_f32(acc + 12, a3);
    }
#endif   // LM_ARM64

    using DecodeBlock = void (*)(const std::uint8_t* block, float* out);
    using Accumulate  = void (*)(const float* w, const float* x, std::size_t count, float (&acc)[lanes]);
    struct Functions {
        DecodeBlock decode[3];   // by QuantFormat
        Accumulate  accumulate;
    };

    Functions functions(QuantPath path) {
        switch (path) {
#if defined(LM_X86)
            case QuantPath::avx2: return {{decodeQ8Avx2, decodeQ6Avx2, decodeQ4Avx2}, accumulateAvx2};
            case QuantPath::avx512: return {{decodeQ8Avx2, decodeQ6Avx2, decodeQ4Avx2}, accumulateAvx512};
#endif
#if defined(LM_ARM64)
            case QuantPath::neon: return {{decodeQ8Neon, decodeQ6Neon, decodeQ4Neon}, accumulateNeon};
#endif
            default: return {{decodeQ8Scalar, decodeQ6Scalar, decodeQ4Scalar}, accumulateScalar};
        }
    }

    constexpr std::size_t index(QuantFormat format) {
        return format == QuantFormat::q8_0 ? 0 : format == QuantFormat::q6_k ? 1 : 2;
    }

    std::atomic<QuantPath>& chosen() {
        static std::atomic<QuantPath> path{quantPaths().back()};
        return path;
    }

    /// Weights decoded at a time: a whole number of blocks of every format.
    constexpr std::size_t chunk = 1024;
    /// Activations whose accumulators stay on the stack together; a longer batch reads the weights again.
    constexpr std::size_t tile = 32;

    /// Rows [begin, end) against `count` activations.
    void rows(const Functions& path, QuantFormat format, const std::uint8_t* weights, std::size_t columns, std::size_t total, const float* x, std::size_t count, float* y, std::size_t begin,
              std::size_t end) {
        const std::size_t blockWeights = quantBlockWeights(format), blockBytes = quantBlockBytes(format), rowBytes = columns / blockWeights * blockBytes;
        const DecodeBlock decode = path.decode[index(format)];
        alignas(64) float decoded[chunk];
        for (std::size_t r = begin; r < end; ++r) {
            const std::uint8_t* row = weights + r * rowBytes;
            for (std::size_t first = 0; first < count; first += tile) {
                const std::size_t n = std::min(tile, count - first);
                float             acc[tile][lanes] = {};
                for (std::size_t at = 0; at < columns; at += chunk) {
                    const std::size_t part = std::min(chunk, columns - at);
                    for (std::size_t b = 0; b < part / blockWeights; ++b) decode(row + (at / blockWeights + b) * blockBytes, decoded + b * blockWeights);
                    for (std::size_t t = 0; t < n; ++t) path.accumulate(decoded, x + (first + t) * columns + at, part, acc[t]);
                }
                for (std::size_t t = 0; t < n; ++t) y[(first + t) * total + r] = reduce(acc[t]);
            }
        }
    }

}   // namespace

std::vector<QuantPath> quantPaths() {
    std::vector<QuantPath> paths{QuantPath::scalar};
#if defined(LM_X86)
    if (hasAvx2()) paths.push_back(QuantPath::avx2);
    if (hasAvx512()) paths.push_back(QuantPath::avx512);
#elif defined(LM_ARM64)
    paths.push_back(QuantPath::neon);   // NEON is part of every 64-bit ARM processor
#endif
    return paths;
}

QuantPath quantPath() {
    return chosen().load(std::memory_order_relaxed);
}

void setQuantPath(QuantPath path) {
    const auto paths = quantPaths();
    if (std::find(paths.begin(), paths.end(), path) == paths.end()) throw std::invalid_argument("this processor cannot run that path of the quantised products");
    chosen().store(path, std::memory_order_relaxed);
}

const char* quantPathName(QuantPath path) {
    switch (path) {
        case QuantPath::avx2: return "avx2";
        case QuantPath::avx512: return "avx512";
        case QuantPath::neon: return "neon";
        default: return "scalar";
    }
}

void dequantizeRow(QuantFormat format, const std::uint8_t* row, std::size_t columns, float* out) {
    const std::size_t blockWeights = quantBlockWeights(format), blockBytes = quantBlockBytes(format);
    const DecodeBlock decode = functions(quantPath()).decode[index(format)];
    for (std::size_t b = 0; b < columns / blockWeights; ++b) decode(row + b * blockBytes, out + b * blockWeights);
}

void matvecQuant(QuantFormat format, const std::uint8_t* weights, std::size_t rowCount, std::size_t columns, const float* x, float* y) {
    matmulQuant(format, weights, rowCount, columns, x, 1, y);
}

void matmulQuant(QuantFormat format, const std::uint8_t* weights, std::size_t rowCount, std::size_t columns, const float* x, std::size_t count, float* y) {
    const Functions path = functions(quantPath());
    // About 64k weights per task: enough work to amortise the wake-up of a thread.
    parallelFor(rowCount, std::max<std::size_t>(1, 65536 / std::max<std::size_t>(1, columns)), [&](std::size_t begin, std::size_t end) {
        rows(path, format, weights, columns, rowCount, x, count, y, begin, end);
    });
}

}   // namespace lm::kernels
