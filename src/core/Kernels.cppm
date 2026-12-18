// LocalMind - CPU kernels: number formats of the Mistral 5 checkpoints (BF16, FP8 E4M3, MXFP4) and the products
// built on them. Portable C++ with AVX2/FMA paths; the reference the GPU backend is checked against.
module;
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define LM_AVX2 1
#endif
export module lm.kernels;

export namespace lm::kernels {

// --- Threads ---------------------------------------------------------------------------------------------------------

/// Runs fn(begin, end) over [0, count) split between the worker threads; returns when every part is done.
/// `grain`: smallest range worth a thread.
void parallelFor(std::size_t count, std::size_t grain, const std::function<void(std::size_t, std::size_t)>& fn);
/// Number of threads parallelFor uses (the physical cores by default); 0 restores the default.
void     setThreads(unsigned count);
unsigned threads();

// --- Number formats --------------------------------------------------------------------------------------------------

inline float bf16ToFloat(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

/// Rounds to the nearest bfloat16 (ties to even), kept in a float: where the reference stores an intermediate in BF16.
inline float roundBf16(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    if ((bits & 0x7F800000U) == 0x7F800000U) return value;   // infinities and NaN pass through
    bits += 0x7FFFU + ((bits >> 16) & 1U);
    return std::bit_cast<float>(bits & 0xFFFF0000U);
}

/// Rounds to the nearest FP8 E4M3 value (OCP "fn": 3 mantissa bits, largest 448, subnormal step 2^-9, no infinity).
inline float roundE4M3(float value) {
    const float magnitude = std::fabs(value);
    float       rounded;
    if (!(magnitude < 448.0F)) rounded = 448.0F;
    else if (magnitude < 0.015625F) rounded = std::nearbyint(magnitude * 512.0F) * (1.0F / 512.0F);
    else {
        int exponent = 0;
        (void)std::frexp(magnitude, &exponent);                       // magnitude = m * 2^exponent, m in [0.5, 1)
        const float step = std::ldexp(1.0F, exponent - 4);         // 8 steps per binade
        rounded          = std::min(448.0F, std::nearbyint(magnitude / step) * step);
    }
    return std::copysign(rounded, value);
}

/// Smallest power of two `s` with amax / s <= 448 (the exponent is rounded up); 0 for amax == 0.
inline float pow2Scale(float amax) {
    const std::uint32_t bits = (std::bit_cast<std::uint32_t>(amax * (1.0F / 448.0F)) + 0x007FFFFFU) & 0x7F800000U;
    return std::bit_cast<float>(bits);
}

/// Replaces x by what an FP8 tensor with one power-of-two scale per `block` values holds of it: the dynamic
/// activation quantisation of the MXFP8 layers (block 32), the KV cache and the indexer (block 128).
void fakeQuantFp8(float* x, std::size_t count, std::size_t block);

// --- Vector operations ---------------------------------------------------------------------------------------------

float dot(const float* a, const float* b, std::size_t count);
/// y = bf16(W) x for a row-major BF16 matrix (rows x columns); FP32 accumulation; multi-threaded.
void matvecBf16(const std::uint16_t* weights, std::size_t rows, std::size_t columns, const float* x, float* y);
/// Same, for the rows listed in `rowIndices` only (y has one entry per listed row).
void matvecBf16Rows(const std::uint16_t* weights, std::size_t columns, const std::uint32_t* rowIndices, std::size_t count, const float* x, float* y);

/// y = W x for a packed MXFP4 matrix: `codes` holds two E2M1 codes per byte (low nibble first), rows x columns/2
/// bytes; `scales` one E8M0 exponent per 32 weights, rows x columns/32 bytes. Single-threaded: callers run experts
/// in parallel.
void matvecMxfp4(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t columns, const float* x, float* y);

/// out = rmsNorm(in) * gain, FP32 with a BF16 gain; the result is rounded to BF16 as the reference stores it.
void rmsNorm(const float* in, const std::uint16_t* gain, std::size_t count, float epsilon, float* out);

/// relu(scale * tanh(x / scale))^2, rounded to BF16: the activation of every feed-forward of Mistral 5.
void clampedRelu2(float* x, std::size_t count, float scale);

inline float sigmoid(float x) {
    return 1.0F / (1.0F + std::exp(-x));
}
inline float silu(float x) {
    return x / (1.0F + std::exp(-x));
}

}   // namespace lm::kernels

// --- Implementation --------------------------------------------------------------------------------------------------

namespace lm::kernels {

// Not an unnamed namespace: GCC 16 refuses an unnamed namespace in a module interface unit whose entities are reachable from it.
namespace detail {
    class Pool {
    public:
        static Pool& instance() {
            static Pool pool;
            return pool;
        }
        void resize(unsigned count) {
            stop();
            wanted = count == 0 ? defaultThreads() : count;
        }
        unsigned size() const { return wanted; }

        void run(std::size_t count, std::size_t grain, const std::function<void(std::size_t, std::size_t)>& fn) {
            const std::size_t parts = std::min<std::size_t>(wanted, grain == 0 ? count : (count + grain - 1) / grain);
            if (parts <= 1) {
                if (count > 0) fn(0, count);
                return;
            }
            start();
            const std::scoped_lock serial(callers);   // one parallel region at a time
            {
                const std::scoped_lock lock(mutex);
                job       = &fn;
                jobCount  = count;
                jobParts  = parts;
                nextPart  = 0;
                remaining = parts;
                ++generation;
            }
            wake.notify_all();
            work();
            std::unique_lock lock(mutex);
            done.wait(lock, [&] { return remaining == 0; });
            job = nullptr;
        }

    private:
        static unsigned defaultThreads() {
            const unsigned logical = std::max(1U, std::thread::hardware_concurrency());
            return logical > 8 ? logical / 2 : logical;   // SMT siblings add nothing to bandwidth-bound products
        }
        void start() {
            if (!workers.empty()) return;
            stopping = false;
            for (unsigned i = 1; i < wanted; ++i)
                workers.emplace_back([this] {
                    std::uint64_t seen = 0;
                    while (true) {
                        {
                            std::unique_lock lock(mutex);
                            wake.wait(lock, [&] { return stopping || generation != seen; });
                            if (stopping) return;
                            seen = generation;
                        }
                        work();
                    }
                });
        }
        void stop() {
            {
                const std::scoped_lock lock(mutex);
                stopping = true;
            }
            wake.notify_all();
            for (auto& w : workers) w.join();
            workers.clear();
        }
        void work() {
            while (true) {
                std::size_t                                             part;
                const std::function<void(std::size_t, std::size_t)>* fn;
                std::size_t                                             count, parts;
                {
                    const std::scoped_lock lock(mutex);
                    if (job == nullptr || nextPart >= jobParts) return;
                    part  = nextPart++;
                    fn    = job;
                    count = jobCount;
                    parts = jobParts;
                }
                (*fn)(count * part / parts, count * (part + 1) / parts);
                const std::scoped_lock lock(mutex);
                if (--remaining == 0) done.notify_all();
            }
        }
        ~Pool() { stop(); }

        unsigned                 wanted = defaultThreads();
        std::vector<std::thread> workers;
        std::mutex               mutex, callers;
        std::condition_variable  wake, done;
        const std::function<void(std::size_t, std::size_t)>* job = nullptr;
        std::size_t              jobCount = 0, jobParts = 0, nextPart = 0, remaining = 0;
        std::uint64_t            generation = 0;
        bool                     stopping = false;
    };

    inline float dotBf16(const std::uint16_t* w, const float* x, std::size_t count) {
#if defined(LM_AVX2)
        __m256      acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        std::size_t i = 0;
        const auto  load = [](const std::uint16_t* p) {
            return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
        };
        for (; i + 32 <= count; i += 32) {
            acc0 = _mm256_fmadd_ps(load(w + i), _mm256_loadu_ps(x + i), acc0);
            acc1 = _mm256_fmadd_ps(load(w + i + 8), _mm256_loadu_ps(x + i + 8), acc1);
            acc2 = _mm256_fmadd_ps(load(w + i + 16), _mm256_loadu_ps(x + i + 16), acc2);
            acc3 = _mm256_fmadd_ps(load(w + i + 24), _mm256_loadu_ps(x + i + 24), acc3);
        }
        for (; i + 8 <= count; i += 8) acc0 = _mm256_fmadd_ps(load(w + i), _mm256_loadu_ps(x + i), acc0);
        __m256 acc  = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        __m128 low  = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        low         = _mm_add_ps(low, _mm_movehl_ps(low, low));
        float total = _mm_cvtss_f32(_mm_add_ss(low, _mm_shuffle_ps(low, low, 1)));
        for (; i < count; ++i) total += bf16ToFloat(w[i]) * x[i];
        return total;
#else
        float total = 0;
        for (std::size_t i = 0; i < count; ++i) total += bf16ToFloat(w[i]) * x[i];
        return total;
#endif
    }
}   // namespace detail

using namespace detail;

void parallelFor(std::size_t count, std::size_t grain, const std::function<void(std::size_t, std::size_t)>& fn) {
    Pool::instance().run(count, grain, fn);
}
void setThreads(unsigned count) {
    Pool::instance().resize(count);
}
unsigned threads() {
    return Pool::instance().size();
}

void fakeQuantFp8(float* x, std::size_t count, std::size_t block) {
    for (std::size_t start = 0; start < count; start += block) {
        const std::size_t end  = std::min(count, start + block);
        float             amax = 0;
        for (std::size_t i = start; i < end; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float scale = pow2Scale(amax);
        if (scale == 0.0F) {
            std::fill(x + start, x + end, 0.0F);
            continue;
        }
        const float inverse = 1.0F / scale;
        for (std::size_t i = start; i < end; ++i) x[i] = roundE4M3(x[i] * inverse) * scale;
    }
}

float dot(const float* a, const float* b, std::size_t count) {
#if defined(LM_AVX2)
    __m256      acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    __m256 acc  = _mm256_add_ps(acc0, acc1);
    __m128 low  = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    low         = _mm_add_ps(low, _mm_movehl_ps(low, low));
    float total = _mm_cvtss_f32(_mm_add_ss(low, _mm_shuffle_ps(low, low, 1)));
    for (; i < count; ++i) total += a[i] * b[i];
    return total;
#else
    float total = 0;
    for (std::size_t i = 0; i < count; ++i) total += a[i] * b[i];
    return total;
#endif
}

void matvecBf16(const std::uint16_t* weights, std::size_t rows, std::size_t columns, const float* x, float* y) {
    // About 64k weights per task: enough work to amortise the wake-up of a thread.
    parallelFor(rows, std::max<std::size_t>(1, 65536 / std::max<std::size_t>(1, columns)), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) y[r] = dotBf16(weights + r * columns, x, columns);
    });
}

void matvecBf16Rows(const std::uint16_t* weights, std::size_t columns, const std::uint32_t* rowIndices, std::size_t count, const float* x, float* y) {
    for (std::size_t i = 0; i < count; ++i) y[i] = dotBf16(weights + static_cast<std::size_t>(rowIndices[i]) * columns, x, columns);
}

void matvecMxfp4(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t columns, const float* x, float* y) {
    // Twice the E2M1 value of each code, exact in int8 (sign in bit 3); the factor two is undone with the scale.
    alignas(16) static const std::int8_t doubled[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const std::size_t                    groups      = columns / 32;
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* rowCodes  = codes + r * (columns / 2);
        const std::uint8_t* rowScales = scales + r * groups;
        float               total     = 0;
#if defined(LM_AVX2)
        const __m128i table = _mm_load_si128(reinterpret_cast<const __m128i*>(doubled));
        const __m128i mask  = _mm_set1_epi8(0x0F);
        __m256        acc   = _mm256_setzero_ps();
        for (std::size_t g = 0; g < groups; ++g) {
            const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rowCodes + g * 16));
            const __m128i low   = _mm_shuffle_epi8(table, _mm_and_si128(bytes, mask));
            const __m128i high  = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask));
            const __m128i first = _mm_unpacklo_epi8(low, high);    // weights 0..15 of the group, in order
            const __m128i last  = _mm_unpackhi_epi8(low, high);    // weights 16..31
            const float*  xg    = x + g * 32;
            __m256        sum   = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(first)), _mm256_loadu_ps(xg));
            sum                 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(first, 8))), _mm256_loadu_ps(xg + 8), sum);
            sum                 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(last)), _mm256_loadu_ps(xg + 16), sum);
            sum                 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(last, 8))), _mm256_loadu_ps(xg + 24), sum);
            // 2^(e - 127) / 2 as a float: exponent field e - 1.
            const float scale = rowScales[g] == 0 ? 0.0F : std::bit_cast<float>(static_cast<std::uint32_t>(rowScales[g] - 1) << 23);
            acc               = _mm256_fmadd_ps(sum, _mm256_set1_ps(scale), acc);
        }
        __m128 half = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        half        = _mm_add_ps(half, _mm_movehl_ps(half, half));
        total       = _mm_cvtss_f32(_mm_add_ss(half, _mm_shuffle_ps(half, half, 1)));
#else
        for (std::size_t g = 0; g < groups; ++g) {
            float sum = 0;
            for (std::size_t i = 0; i < 16; ++i) {
                const std::uint8_t byte = rowCodes[g * 16 + i];
                sum += static_cast<float>(doubled[byte & 0x0F]) * x[g * 32 + 2 * i] + static_cast<float>(doubled[byte >> 4]) * x[g * 32 + 2 * i + 1];
            }
            const float scale = rowScales[g] == 0 ? 0.0F : std::bit_cast<float>(static_cast<std::uint32_t>(rowScales[g] - 1) << 23);
            total += sum * scale;
        }
#endif
        y[r] = total;
    }
}

void rmsNorm(const float* in, const std::uint16_t* gain, std::size_t count, float epsilon, float* out) {
    double sum = 0;
    for (std::size_t i = 0; i < count; ++i) sum += static_cast<double>(in[i]) * in[i];
    const float inverse = 1.0F / std::sqrt(static_cast<float>(sum / static_cast<double>(count)) + epsilon);
    for (std::size_t i = 0; i < count; ++i) out[i] = roundBf16(in[i] * inverse * bf16ToFloat(gain[i]));
}

void clampedRelu2(float* x, std::size_t count, float scale) {
    const float inverse = 1.0F / scale;
    for (std::size_t i = 0; i < count; ++i) {
        const float clamped = std::max(0.0F, scale * std::tanh(x[i] * inverse));
        x[i]                = roundBf16(clamped * clamped);
    }
}

}   // namespace lm::kernels
