// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — core
// Role: W4A8 integer products of the routed experts: MXFP4 weights on a byte (raised to unsigned on x86: docs/adr/0069) and int8 activations, reduced per group of 32 with integer dot products (AVX2, AVX-512 VNNI, NEON, or plain C++).
// Thread: worker-safe (the chosen path is atomic) | Alloc: heap (on x86, one buffer per product: a 32-bit integer for four activations)
// LLM: Every path gives the same bits: eight float accumulators of four weights each, fused (docs/adr/0016). Instructions are enabled per function, never for the file: it must run on a processor without them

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
#define NOMINMAX
#include <windows.h>
#else
#include <arm_neon.h>
#if defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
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
#define LM_VNNI_TARGET LM_TARGET("avx2,fma,avx512f,avx512bw,avx512vl,avx512vnni")
#if defined(__clang__)
#define LM_DOTPROD_TARGET LM_TARGET("dotprod")
#else
#define LM_DOTPROD_TARGET LM_TARGET("+dotprod")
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

    /// quantizeInt8, and one row of weights against one activation or four: what a path provides. `stride` is the number
    /// of rows of the matrix: the place of the next activation's result. `lift`, for the paths that ask for it, holds per
    /// activation what the raised weights add to each of its columns / 4 sums of four products, negated.
    using Quantize = void (*)(const float* x, std::size_t count, std::int8_t* values, float* scales);
    using Row      = void (*)(const std::uint8_t* rowCodes, const std::uint8_t* rowScales, std::size_t columns, const std::int8_t* x, const float* xScales, const std::int32_t* lift, float* y, std::size_t stride);
    using Lift = void (*)(const std::int8_t* x, std::size_t count, std::int32_t* lift);
    struct Functions {
        Quantize quantize;
        Row      one, four;
        Lift     lift = nullptr;   // null: the rows take the weights as they are
    };

    // --- Plain C++ ---------------------------------------------------------------------------------------------------

    void quantizeScalar(const float* x, std::size_t count, std::int8_t* values, float* scales) {
        for (std::size_t g = 0; g < count / 32; ++g) {
            const float* block = x + g * 32;
            float        amax  = 0;
            for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(block[i]));
            const float divisor = std::max(amax, smallestPeak), scale = divisor / 127.0F;
            for (int i = 0; i < 32; ++i)
                values[g * 32 + i] = static_cast<std::int8_t>(std::nearbyint(std::fmax(-127.0F, std::fmin(127.0F, block[i] * 127.0F / divisor))));
            scales[g] = scale;
        }
    }

    template <std::size_t N>
    void rowScalar(const std::uint8_t* rowCodes, const std::uint8_t* rowScales, std::size_t columns, const std::int8_t* x, const float* xScales, const std::int32_t* /*lift*/, float* y, std::size_t stride) {
        const std::size_t groups  = columns / 32;
        float             acc[N][8] = {};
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
    }

#if defined(LM_X86)
    // --- AVX2 --------------------------------------------------------------------------------------------------------

    /// The weights of `doubled` moved up by 12, from 0 to 24: what the products of x86, unsigned by signed, take without moving a sign.
    alignas(16) constexpr std::uint8_t raised[16] = {12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0};

    LM_AVX2_TARGET void quantizeAvx2(const float* x, std::size_t count, std::int8_t* values, float* scales) {
        for (std::size_t g = 0; g < count / 32; ++g) {
            const float* block = x + g * 32;
            const __m256 sign  = _mm256_set1_ps(-0.0F);
            __m256       peak  = _mm256_setzero_ps();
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
            scales[g] = scale;
        }
    }

    /// -12 times each sum of four activations.
    LM_AVX2_TARGET void liftAvx2(const std::int8_t* x, std::size_t count, std::int32_t* lift) {
        for (std::size_t g = 0; g < count / 32; ++g) {
            const __m256i pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(12), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + g * 32)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(lift + g * 8), _mm256_madd_epi16(pairs, _mm256_set1_epi16(-1)));
        }
    }

    /// The 32 raised weights of a group, in order, from their 16 bytes of codes: each byte is spread over 16 bits, low
    /// nibble first, and the 32 nibbles go through the table at once.
    LM_AVX2_TARGET inline __m256i decodeAvx2(const std::uint8_t* codes) {
        const __m256i table  = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(raised)));
        const __m256i bytes  = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes)));
        const __m256i spread = _mm256_and_si256(_mm256_or_si256(bytes, _mm256_slli_epi16(bytes, 4)), _mm256_set1_epi8(0x0F));
        return _mm256_shuffle_epi8(table, spread);
    }

    LM_AVX2_TARGET inline float reduceAvx2(__m256 acc) {
        alignas(32) float lane[8];
        _mm256_store_ps(lane, acc);
        return reduce(lane);
    }

    /// maddubs multiplies unsigned by signed: the raised weights are unsigned as they are. A pair of products is at most 6096, far
    /// below int16, and the lift brings back the exact sum before it becomes a float.
    template <std::size_t N>
    LM_AVX2_TARGET void rowAvx2(const std::uint8_t* rowCodes, const std::uint8_t* rowScales, std::size_t columns, const std::int8_t* x, const float* xScales, const std::int32_t* lift, float* y, std::size_t stride) {
        const std::size_t groups = columns / 32;
        __m256            acc[N];
        for (std::size_t t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        for (std::size_t g = 0; g < groups; ++g) {
            const __m256i weights = decodeAvx2(rowCodes + g * 16);
            const float   scale   = weightScale(rowScales[g]);
            for (std::size_t t = 0; t < N; ++t) {
                const __m256i pairs = _mm256_maddubs_epi16(weights, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + t * columns + g * 32)));
                const __m256i sums  = _mm256_add_epi32(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lift + t * columns / 4 + g * 8)));
                acc[t]              = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums), _mm256_set1_ps(scale * xScales[t * groups + g]), acc[t]);
            }
        }
        for (std::size_t t = 0; t < N; ++t) y[t * stride] = reduceAvx2(acc[t]);
    }

    // --- AVX-512 VNNI ------------------------------------------------------------------------------------------------

    /// Two groups per 512-bit dot product, which starts from their lift; their sixteen sums then enter the same eight accumulators
    /// one group after the other, as with AVX2.
    template <std::size_t N>
    LM_VNNI_TARGET void rowVnni(const std::uint8_t* rowCodes, const std::uint8_t* rowScales, std::size_t columns, const std::int8_t* x, const float* xScales, const std::int32_t* lift, float* y, std::size_t stride) {
        const std::size_t groups = columns / 32;
        __m256            acc[N];
        for (std::size_t t = 0; t < N; ++t) acc[t] = _mm256_setzero_ps();
        std::size_t g = 0;
        for (; g + 2 <= groups; g += 2) {
            const __m512i weights = _mm512_inserti64x4(_mm512_castsi256_si512(decodeAvx2(rowCodes + g * 16)), decodeAvx2(rowCodes + g * 16 + 16), 1);
            const float   first = weightScale(rowScales[g]), second = weightScale(rowScales[g + 1]);
            for (std::size_t t = 0; t < N; ++t) {
                const __m512i sums = _mm512_dpbusd_epi32(_mm512_loadu_si512(lift + t * columns / 4 + g * 8), weights, _mm512_loadu_si512(x + t * columns + g * 32));
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_castsi512_si256(sums)), _mm256_set1_ps(first * xScales[t * groups + g]), acc[t]);
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm512_extracti64x4_epi64(sums, 1)), _mm256_set1_ps(second * xScales[t * groups + g + 1]), acc[t]);
            }
        }
        if (g < groups) {   // an odd number of groups
            const __m256i weights = decodeAvx2(rowCodes + g * 16);
            const float   scale   = weightScale(rowScales[g]);
            for (std::size_t t = 0; t < N; ++t) {
                const __m256i sums = _mm256_dpbusd_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(lift + t * columns / 4 + g * 8)), weights,
                                                         _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + t * columns + g * 32)));
                acc[t]             = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums), _mm256_set1_ps(scale * xScales[t * groups + g]), acc[t]);
            }
        }
        for (std::size_t t = 0; t < N; ++t) y[t * stride] = reduceAvx2(acc[t]);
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

    bool hasVnni() {
#if defined(_MSC_VER) && !defined(__clang__)
        if (!hasAvx2() || (_xgetbv(0) & 0xE6) != 0xE6) return false;   // and the 512-bit and mask registers
        int info[4];
        __cpuidex(info, 7, 0);
        const unsigned b = static_cast<unsigned>(info[1]), c = static_cast<unsigned>(info[2]);
        return (b & (1U << 16)) != 0 && (b & (1U << 30)) != 0 && (b & (1U << 31)) != 0 && (c & (1U << 11)) != 0;   // F, BW, VL, VNNI
#else
        return hasAvx2() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512vnni");
#endif
    }
#endif   // LM_X86

#if defined(LM_ARM64)
    // --- NEON --------------------------------------------------------------------------------------------------------

    void quantizeNeon(const float* x, std::size_t count, std::int8_t* values, float* scales) {
        for (std::size_t g = 0; g < count / 32; ++g) {
            const float* block = x + g * 32;
            float32x4_t  part[8];
            float32x4_t  peak = vdupq_n_f32(0.0F);
            for (int i = 0; i < 8; ++i) {
                part[i] = vld1q_f32(block + i * 4);
                peak    = vmaxnmq_f32(peak, vabsq_f32(part[i]));   // a NaN leaves the peak as it is
            }
            const float divisor = std::max(vmaxvq_f32(peak), smallestPeak), scale = divisor / 127.0F;
            int16x4_t   narrow[8];
            for (int i = 0; i < 8; ++i) {
                const float32x4_t t = vdivq_f32(vmulq_n_f32(part[i], 127.0F), vdupq_n_f32(divisor));
                const float32x4_t q = vmaxnmq_f32(vminnmq_f32(t, vdupq_n_f32(127.0F)), vdupq_n_f32(-127.0F));
                narrow[i]           = vqmovn_s32(vcvtnq_s32_f32(q));   // nearest, ties to even
            }
            for (int i = 0; i < 4; ++i)
                vst1_s8(values + g * 32 + i * 8, vqmovn_s16(vcombine_s16(narrow[2 * i], narrow[2 * i + 1])));
            scales[g] = scale;
        }
    }

    template <std::size_t N>
    LM_DOTPROD_TARGET void rowNeon(const std::uint8_t* rowCodes, const std::uint8_t* rowScales, std::size_t columns, const std::int8_t* x, const float* xScales, const std::int32_t* /*lift*/, float* y, std::size_t stride) {
        const std::size_t groups = columns / 32;
        const int8x16_t   table  = vld1q_s8(doubled);
        float32x4_t       low[N], high[N];   // accumulators 0 to 3 and 4 to 7
        for (std::size_t t = 0; t < N; ++t) low[t] = high[t] = vdupq_n_f32(0.0F);
        for (std::size_t g = 0; g < groups; ++g) {
            const uint8x16_t bytes  = vld1q_u8(rowCodes + g * 16);
            const uint8x16_t first  = vandq_u8(bytes, vdupq_n_u8(0x0F));
            const uint8x16_t second = vshrq_n_u8(bytes, 4);
            const int8x16_t  w0     = vqtbl1q_s8(table, vzip1q_u8(first, second));   // weights 0..15 of the group, in order
            const int8x16_t  w1     = vqtbl1q_s8(table, vzip2q_u8(first, second));   // weights 16..31
            const float      scale  = weightScale(rowScales[g]);
            for (std::size_t t = 0; t < N; ++t) {
                const std::int8_t* activation = x + t * columns + g * 32;
                const float32x4_t  both       = vdupq_n_f32(scale * xScales[t * groups + g]);
                low[t]  = vfmaq_f32(low[t], vcvtq_f32_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(activation))), both);
                high[t] = vfmaq_f32(high[t], vcvtq_f32_s32(vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(activation + 16))), both);
            }
        }
        for (std::size_t t = 0; t < N; ++t) {
            float lane[8];
            vst1q_f32(lane, low[t]);
            vst1q_f32(lane + 4, high[t]);
            y[t * stride] = reduce(lane);
        }
    }

    bool hasDotProduct() {
#if defined(_MSC_VER) && !defined(__clang__)
        return IsProcessorFeaturePresent(43) != 0;   // PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
#elif defined(__linux__)
        return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#elif defined(__APPLE__)
        int         has  = 0;
        std::size_t size = sizeof has;
        return sysctlbyname("hw.optional.arm.FEAT_DotProd", &has, &size, nullptr, 0) == 0 && has != 0;
#else
        return false;
#endif
    }
#endif   // LM_ARM64

    Functions functions(IntegerPath path) {
        switch (path) {
#if defined(LM_X86)
            case IntegerPath::avx2: return {quantizeAvx2, rowAvx2<1>, rowAvx2<4>, liftAvx2};
            case IntegerPath::avx512Vnni: return {quantizeAvx2, rowVnni<1>, rowVnni<4>, liftAvx2};
#endif
#if defined(LM_ARM64)
            case IntegerPath::neonDotProduct: return {quantizeNeon, rowNeon<1>, rowNeon<4>};
#endif
            default: return {quantizeScalar, rowScalar<1>, rowScalar<4>};
        }
    }

    std::atomic<IntegerPath>& chosen() {
        static std::atomic<IntegerPath> path{integerPaths().back()};
        return path;
    }

}   // namespace

std::vector<IntegerPath> integerPaths() {
    std::vector<IntegerPath> paths{IntegerPath::scalar};
#if defined(LM_X86)
    if (hasAvx2()) paths.push_back(IntegerPath::avx2);
    if (hasVnni()) paths.push_back(IntegerPath::avx512Vnni);
#elif defined(LM_ARM64)
    if (hasDotProduct()) paths.push_back(IntegerPath::neonDotProduct);
#endif
    return paths;
}

IntegerPath integerPath() {
    return chosen().load(std::memory_order_relaxed);
}

void setIntegerPath(IntegerPath path) {
    const auto paths = integerPaths();
    if (std::find(paths.begin(), paths.end(), path) == paths.end()) throw std::invalid_argument("this processor cannot run that integer path");
    chosen().store(path, std::memory_order_relaxed);
}

const char* integerPathName(IntegerPath path) {
    switch (path) {
        case IntegerPath::avx2: return "avx2";
        case IntegerPath::avx512Vnni: return "avx512-vnni";
        case IntegerPath::neonDotProduct: return "neon-dotprod";
        default: return "scalar";
    }
}

void quantizeInt8(const float* x, std::size_t count, std::int8_t* values, float* scales) {
    functions(integerPath()).quantize(x, count, values, scales);
}

void matvecW4A8(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t columns, const std::int8_t* x, const float* xScales, float* y) {
    matmulW4A8(codes, scales, rows, columns, x, xScales, 1, y);
}

void matmulW4A8(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t columns, const std::int8_t* x, const float* xScales, std::size_t count, float* y) {
    const Functions   path   = functions(integerPath());
    const std::size_t groups = columns / 32;
    std::vector<std::int32_t> lift;   // of the activations, once for all the rows
    if (path.lift != nullptr) {
        lift.resize(count * columns / 4);
        path.lift(x, count * columns, lift.data());
    }
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* rowCodes  = codes + r * (columns / 2);
        const std::uint8_t* rowScales = scales + r * groups;
        std::size_t         t         = 0;
        for (; t + 4 <= count; t += 4) path.four(rowCodes, rowScales, columns, x + t * columns, xScales + t * groups, lift.empty() ? nullptr : lift.data() + t * columns / 4, y + t * rows + r, rows);
        for (; t < count; ++t) path.one(rowCodes, rowScales, columns, x + t * columns, xScales + t * groups, lift.empty() ? nullptr : lift.data() + t * columns / 4, y + t * rows + r, rows);
    }
}

}   // namespace lm::kernels
