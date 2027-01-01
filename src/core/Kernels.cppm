// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: CPU kernels: the number formats of the Mistral 5 checkpoints (BF16, FP8 E4M3 and its one-byte matrices, BF16 rounded to whole numbers, MXFP4), those of GGUF files (Q8_0, Q6_K, Q4_K) and the products built on them; the reference the GPU is checked against.
// Thread: worker-safe (a shared pool of worker threads) | Alloc: heap-init (the pool, at first use)
// LLM: Portable C++ with AVX2/FMA paths (and NEON for MXFP4, in the order of AVX2: docs/adr/0057); the order of the arithmetic is part of the contract (docs/adr/0004)

module;
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>
// MSVC never defines __FMA__: its /arch:AVX2 includes FMA.
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define LM_AVX2 1
#endif
// NEON is part of every 64-bit ARM processor: no run-time choice is needed.
#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER) && !defined(__clang__)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#define LM_NEON 1
#endif
export module lm.kernels;

export namespace lm::kernels {

// --- Threads ---------------------------------------------------------------------------------------------------------

/// Runs fn(begin, end) over [0, count) split between the worker threads; returns when every part is done.
/// `grain`: smallest range worth a thread.
void parallelFor(std::size_t count, std::size_t grain, const std::function<void(std::size_t, std::size_t)>& fn);
/// memcpy of `count` floats, by several threads when they are many: what a prompt exchanges with a device takes one core for long.
void copyFloats(float* to, const float* from, std::size_t count);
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
/// dot() for the sparse attention: what does not go through the registers of AVX2 rounds each product before it adds it, where dot()
/// leaves the compiler to fuse the two or not. Several of these can be computed side by side with the same bits (docs/adr/0071).
/// It is in KernelsAttention.cpp, which is compiled without fusion.
float dotApart(const float* a, const float* b, std::size_t count);
/// The product of one BF16 row with x, on the calling thread: for callers that already run on the workers.
float dotBf16(const std::uint16_t* weights, const float* x, std::size_t count);
/// y += factor * bf16(row), on the calling thread.
void addScaledBf16(const std::uint16_t* row, float factor, float* y, std::size_t count);
/// y = bf16(W) x for a row-major BF16 matrix (rows x columns); FP32 accumulation; multi-threaded.
void matvecBf16(const std::uint16_t* weights, std::size_t rows, std::size_t columns, const float* x, float* y);
/// The same product for `count` vectors (x: count x columns, y: count x rows, contiguous): every weight is decoded once for
/// several of them. Each vector gets exactly what matvecBf16 gives it.
void matmulBf16(const std::uint16_t* weights, std::size_t rows, std::size_t columns, const float* x, std::size_t count, float* y);
/// Same, for the rows listed in `rowIndices` only (y has one entry per listed row).
void matvecBf16Rows(const std::uint16_t* weights, std::size_t columns, const std::uint32_t* rowIndices, std::size_t count, const float* x, float* y);

// --- Trunk matrices in FP8: one byte per weight ----------------------------------------------------------------------
// A weight is an E4M3 code, and 32 consecutive weights of a row share a power-of-two scale, kept as the exponent field of
// that float (0: the block is zero). Rows of `columns` codes (a multiple of 32) and of columns / 32 scales.

/// Packs the latent weights a checkpoint keeps in BF16 into the FP8 weights the model runs with: each is rounded to E4M3
/// under the scale of its block (`scales`: rows x columns / 32 floats). Returns false, leaving the output unusable, when a
/// positive scale is not a power of two one byte can hold.
bool packFp8(const std::uint16_t* latent, const float* scales, std::size_t rows, std::size_t columns, std::uint8_t* codes, std::uint8_t* exponents);
/// Rounds BF16 weights to whole numbers from -127 to 127, 32 consecutive ones of a row sharing the smallest power of two that holds them,
/// kept as packFp8 keeps it. BF16 holds every value these stand for. Returns false, leaving the output unusable, when a weight is not
/// finite or a scale does not fit.
bool packWhole8(const std::uint16_t* weights, std::size_t rows, std::size_t columns, std::int8_t* codes, std::uint8_t* exponents);
/// Rounds BF16 weights to whole numbers from -31 to 31, their low four bits in `low`, two weights per byte, and their high two in `high`, four per
/// byte, from the low bits on, with one scale per 32 weights of a row: the one of the scales tried that loses least. False when a weight is no
/// finite number or too large for the scales.
bool packWhole6(const std::uint16_t* weights, std::size_t rows, std::size_t columns, std::uint8_t* low, std::uint8_t* high, std::uint8_t* scales);
/// What a scale byte of packWhole6 stands for: 0, or 4 to 7 times a power of two, so that BF16 holds every weight.
float scaleOfWhole6(std::uint8_t code);
/// y = W x. The same bits as matvecBf16 gives on the same weights held in BF16: the arithmetic and its order are its own.
void matvecFp8(const std::uint8_t* codes, const std::uint8_t* exponents, std::size_t rows, std::size_t columns, const float* x, float* y);
/// The same for `count` vectors, as matmulBf16.
void matmulFp8(const std::uint8_t* codes, const std::uint8_t* exponents, std::size_t rows, std::size_t columns, const float* x, std::size_t count, float* y);

/// y = W x for a packed MXFP4 matrix: `codes` holds two E2M1 codes per byte (low nibble first), rows x columns/2
/// bytes; `scales` one E8M0 exponent per 32 weights, rows x columns/32 bytes. Single-threaded: callers run experts
/// in parallel.
void matvecMxfp4(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t columns, const float* x, float* y);
/// The same product for `count` vectors at once (x: count x columns, y: count x rows, both contiguous): every weight is decoded once for
/// all of them. Each vector gets exactly what matvecMxfp4 gives it.
void matmulMxfp4(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t columns, const float* x, std::size_t count, float* y);
/// The instructions the two products above were built with: "avx2", "neon" or "plain". The first two add in the same
/// order and give the same bits; plain C++ adds one weight after the other, and may differ in the last bits.
const char* mxfp4KernelName();

// --- W4A8: the integer path of the experts (docs/adr/0016) ------------------------------------------------------------
// MXFP4 weights as int8 (twice their E2M1 value) and int8 activations, both in groups of 32. The float products above
// stay the reference; every version of these gives the same result, bit for bit.

/// The instructions the integer products can use. The best one the processor has is chosen at run time, whatever the
/// build was tuned for.
enum class IntegerPath { scalar, avx2, avx512Vnni, neonDotProduct };
/// Those this build and this processor can run, the fastest last.
std::vector<IntegerPath> integerPaths();
IntegerPath              integerPath();
/// For tests and measurements; throws std::invalid_argument for a path that integerPaths() does not list.
void        setIntegerPath(IntegerPath path);
const char* integerPathName(IntegerPath path);

/// The int8 form of an activation: per 32 values, with m = max(amax, 127e-12), scales[g] = m / 127 and values[i] =
/// 127 x[i] / m rounded to nearest (ties to even), in [-127, 127]. For BF16 activations, as the experts read, 127 x is
/// exact and a quotient is either a tie or far from one: a device whose division is not correctly rounded can give the
/// same values. `count` is a multiple of 32; `scales` holds count / 32 floats.
void quantizeInt8(const float* x, std::size_t count, std::int8_t* values, float* scales);
/// y = W x for a packed MXFP4 matrix (as matvecMxfp4) and an activation in the form quantizeInt8 gives. Single-threaded.
void matvecW4A8(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t columns, const std::int8_t* x, const float* xScales, float* y);
/// The same product for `count` activations (x: count x columns, xScales: count x columns/32, y: count x rows, all
/// contiguous): every weight is decoded once for all of them. Each gets exactly what matvecW4A8 gives it.
void matmulW4A8(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t columns, const std::int8_t* x, const float* xScales, std::size_t count, float* y);

// --- Quantised weights of GGUF files (docs/adr/0019) ---------------------------------------------------------------------
// A row of a matrix is a whole number of blocks. A weight is the float its format defines (the same as the reference of llama.cpp),
// and a product is the float product of those weights with the activation: sixteen fused accumulators per row, one fixed tree to
// sum them. Every path gives the same bits; the activation stays in floats.

enum class QuantFormat { q8_0, q6_k, q4_k };
/// Weights in a block of the format (32, 256, 256) and the bytes the block takes (34, 210, 144).
constexpr std::size_t quantBlockWeights(QuantFormat format) { return format == QuantFormat::q8_0 ? 32 : 256; }
constexpr std::size_t quantBlockBytes(QuantFormat format) { return format == QuantFormat::q8_0 ? 34 : format == QuantFormat::q6_k ? 210 : 144; }

/// The instructions the products can use. The best one the processor has is chosen at run time, whatever the build was tuned for.
enum class QuantPath { scalar, avx2, avx512, neon };
/// Those this build and this processor can run, the fastest last.
std::vector<QuantPath> quantPaths();
QuantPath              quantPath();
/// For tests and measurements; throws std::invalid_argument for a path that quantPaths() does not list.
void        setQuantPath(QuantPath path);
const char* quantPathName(QuantPath path);

/// One row of `columns` weights (a multiple of the block) as floats.
void dequantizeRow(QuantFormat format, const std::uint8_t* row, std::size_t columns, float* out);
/// y = W x for a row-major matrix of rows x columns weights; multi-threaded.
void matvecQuant(QuantFormat format, const std::uint8_t* weights, std::size_t rows, std::size_t columns, const float* x, float* y);
/// The same product for `count` vectors (x: count x columns, y: count x rows, contiguous): the weights are decoded once for all of
/// them. Each vector gets exactly what matvecQuant gives it.
void matmulQuant(QuantFormat format, const std::uint8_t* weights, std::size_t rows, std::size_t columns, const float* x, std::size_t count, float* y);

/// out = rmsNorm(in) * gain, FP32 with a BF16 gain; the result is rounded to BF16 as the reference stores it.
void rmsNorm(const float* in, const std::uint16_t* gain, std::size_t count, float epsilon, float* out);

/// The residual streams a sublayer reads and writes: `streams` holds residualStreams vectors of `dim` values, one after the other.
constexpr std::size_t residualStreams = 3;
/// out = the streams weighted by `factors`, rounded to BF16: what a sublayer's RMSNorm reads.
void mixStreams(const float* factors, const float* streams, std::size_t dim, float* out);
/// What a sublayer writes back: stream s becomes BF16(update * write[s] + stream s * retention[s]).
void writeStreams(const float* update, const float* write, const float* retention, std::size_t dim, float* streams);

/// out = BF16((in - mean) / sqrt(variance + epsilon) * gain + bias): the LayerNorms of the indexer, with BF16 gain and bias.
void layerNorm(const float* in, const std::uint16_t* gain, const std::uint16_t* bias, std::size_t count, float epsilon, float* out);
/// The sparse attention of one query head over `count` decoded key and value rows of `width` values: scaled dot products,
/// softmax with its weights rounded to BF16, and the weighted values, rounded to BF16.
void attendHead(const float* query, const float* keys, const float* values, std::size_t count, std::size_t width, float* out);
/// Its second half: `weight` holds the scaled dot products, and is left with their exponentials.
void attendWeighted(float* weight, const float* values, std::size_t count, std::size_t width, float* out);

/// The router of a mixture of experts: into `order` the k experts of highest biased score (the bias added to the sigmoid of
/// the logit in the score space, to the logit otherwise), best first, ties to the lowest index; into `weights` the sigmoids of
/// their logits, normalised to sum to `scale`.
void routeExperts(const float* logits, const float* bias, std::size_t experts, std::size_t k, bool scoreSpace, float scale, std::uint32_t* order, float* weights);
/// The weights routeExperts() gives the k experts of `order`, whoever chose them.
void expertWeights(const float* logits, const std::uint32_t* order, std::size_t k, float scale, float* weights);
/// out = BF16(sum over k of weights[k] * outputs[k]), each output `count` values, one after the other.
void mixOutputs(const float* weights, const float* outputs, std::size_t k, std::size_t count, float* out);

/// relu(scale * tanh(x / scale))^2, rounded to BF16: the activation of every feed-forward of Mistral 5.
void clampedRelu2(float* x, std::size_t count, float scale);
/// The same activation read from a table: clampedRelu2() of every non-negative BF16 value, made by that very function (as the
/// devices do, docs/adr/0067). The model gives it nothing but BF16 values, and every negative one gives zero.
class ActivationTable {
public:
    ActivationTable() = default;
    explicit ActivationTable(float scale);
    /// Rounds each value to BF16, then replaces it by its activation: the bits of roundBf16() followed by clampedRelu2().
    void apply(float* x, std::size_t count) const;

private:
    std::vector<std::uint16_t> entries;   // BF16, by the upper half of the float: 64 KiB, of which a model touches a few
};

/// The FP8 E4M3 code of a value (sign, four exponent bits with bias 7, three mantissa bits), rounded to nearest.
std::uint8_t encodeE4M3(float value);
/// The value of an E4M3 code; 0x7F and 0xFF (NaN) are never produced here and decode to 0.
float decodeE4M3(std::uint8_t code);

/// Rows of a cache that grows by one row per token: stored as FP8 E4M3 with one power-of-two scale per `block` values
/// (one byte per value plus one byte of scale per block), or as BF16 when the model runs without the FP8 emulation.
/// Reading a row back gives exactly what fakeQuantFp8() makes of it, which is what the model was trained against.
class QuantizedRows {
public:
    QuantizedRows() = default;
    /// `width` values per row; `block` values share a scale (FP8 only; `width` must be a multiple of it).
    QuantizedRows(std::size_t width, std::size_t block, bool fp8) : rowWidth(width), blockSize(block), isFp8(fp8) {}

    std::size_t   rows() const { return rowWidth == 0 ? 0 : count; }
    std::size_t   width() const { return rowWidth; }
    bool          fp8() const { return isFp8; }
    std::size_t   block() const { return blockSize; }
    std::uint64_t bytes() const { return codes.size() + scales.size() + halves.size() * 2; }
    /// Bytes one more row takes.
    std::uint64_t bytesPerRow() const { return isFp8 ? rowWidth + rowWidth / blockSize : rowWidth * 2; }
    void          clear();
    /// Keeps the first `number` rows.
    void          truncate(std::size_t number);
    /// Appends a row. In BF16 mode the values must already be on the BF16 grid.
    void push(const float* row);
    /// The same row as another memory holds it (FP8 only): `width` codes and `width / block` scale exponents.
    void                pushEncoded(const std::uint8_t* rowCodes, const std::uint8_t* rowScales);
    const std::uint8_t* codesOf(std::size_t j) const { return codes.data() + j * rowWidth; }
    const std::uint8_t* scalesOf(std::size_t j) const { return scales.data() + j * (rowWidth / blockSize); }
    /// Writes row `j` as floats.
    void decode(std::size_t j, float* out) const;
    /// Writes the rows listed in `which`, one after the other.
    void gather(const std::uint32_t* which, std::size_t number, float* out) const;

private:
    std::size_t                rowWidth = 0, blockSize = 1, count = 0;
    bool                       isFp8 = true;
    std::vector<std::uint8_t>  codes, scales;   // FP8: `width` codes and `width / block` scale exponents per row
    std::vector<std::uint16_t> halves;          // BF16
};

/// The attention of every head of `queries` (heads x the width of a row) over the cached rows listed in `selected`: each gets the
/// bits attendHead() gives it from the same rows decoded. `room`: count x (width + heads) floats to work in. Multi-threaded.
void attendHeads(const float* queries, std::size_t heads, const QuantizedRows& keys, const QuantizedRows& values, const std::uint32_t* selected, std::size_t count, float* room, float* out);

/// The scores of the indexer, below, for every row of `keys`: what indexerScoresPlain(), their definition, gives. Multi-threaded.
void indexerScores(const float* queries, const float* weights, std::size_t heads, const QuantizedRows& keys, float* scores);
void indexerScoresPlain(const float* queries, const float* weights, std::size_t heads, const QuantizedRows& keys, float* scores);

/// The lightning indexer of the sparse attention layers: the score of every cached key for one query is
/// sum over heads of weights[h] * max(0, query[h] . key), and the `topK` best positions are kept (ties go to the
/// earlier position), returned in increasing order. Only cached positions are scored, so the selection is causal by
/// construction; with at most `topK` keys it is all of them. `queries`: heads x width, `weights`: one per head.
std::vector<std::uint32_t> indexerSelect(const float* queries, const float* weights, std::size_t heads, const QuantizedRows& keys, std::size_t topK);
/// Its selection: the `topK` best of `positions` finite scores, ties to the earlier position, in increasing order. A histogram finds
/// the score where the selection stops, and only the scores around it are ranked. selectTopPlain() ranks them all: the definition.
std::vector<std::uint32_t> selectTop(const float* scores, std::size_t positions, std::size_t topK);
std::vector<std::uint32_t> selectTopPlain(const float* scores, std::size_t positions, std::size_t topK);

inline float sigmoid(float x) {
    return 1.0F / (1.0F + std::exp(-x));
}
inline float silu(float x) {
    return x / (1.0F + std::exp(-x));
}

// --- The Gated DeltaProduct mixer (docs/spec/gdp.md) ------------------------------------------------------------------
// What follows the projections of one token. The GPU shaders gdp_*.comp do the same: change them together.

/// Causal depthwise convolution over the last four raw projections, then SiLU, rounded to BF16. `filter`: channels x 4
/// (the last column is for the current token); `state`: channels x 3, the three raw values before this token, oldest
/// first, moved on by one.
void gdpConvolve(const std::uint16_t* filter, const float* raw, float* state, float* out, std::size_t channels);

/// The sizes of one head's associative memory.
struct GdpShape {
    std::size_t keyDim = 0, valueDim = 0, updates = 0;
};
/// One token of one head: `memory` (valueDim x keyDim) decays once, takes `updates` (key, value) pairs by the delta rule,
/// then is read by the query. `keys`: updates x keyDim; `values`: updates x valueDim; `query`: keyDim; `read`: valueDim,
/// rounded to BF16. `aLog`, `dtBias` are the decay parameters of the head, `decayLogit` and `betaLogits` what the token gives.
void gdpRecur(const GdpShape& shape, float* memory, const float* keys, const float* values, const float* query, float aLog, float dtBias, float decayLogit, const float* betaLogits, float* read);

/// The output gate of one head (SiLU of its own projection), then its RMSNorm with the BF16 gain, rounded to BF16.
void gdpGate(const float* read, const float* gateLogits, const std::uint16_t* gain, std::size_t count, float epsilon, float* out);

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
            const unsigned         next = count == 0 ? defaultThreads() : count;
            const std::scoped_lock serial(callers);   // not while a parallel region runs
            if (next == wanted) return;
            stop();
            wanted = next;
        }
        unsigned size() const { return wanted; }

        void run(std::size_t count, std::size_t grain, const std::function<void(std::size_t, std::size_t)>& fn) {
            const std::size_t parts = std::min<std::size_t>(wanted, grain == 0 ? count : (count + grain - 1) / grain);
            if (parts <= 1) {
                if (count > 0) fn(0, count);
                return;
            }
            const std::scoped_lock serial(callers);   // one parallel region at a time
            start();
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

        std::atomic<unsigned>    wanted = defaultThreads();
        std::vector<std::thread> workers;
        std::mutex               mutex, callers;
        std::condition_variable  wake, done;
        const std::function<void(std::size_t, std::size_t)>* job = nullptr;
        std::size_t              jobCount = 0, jobParts = 0, nextPart = 0, remaining = 0;
        std::uint64_t            generation = 0;
        bool                     stopping = false;
    };

    /// The dot product of every trunk matrix, whatever holds its weights: `row.eight(i)` gives the weights i to i + 7
    /// (with AVX2 only), `row.one(i)` the weight i. One order of the arithmetic, so that two formats of the same weights give the same bits.
    /// Outside the vector registers of AVX2 a product is rounded before it is added, in a statement of its own: in one expression
    /// a compiler may fuse the two or not, and Clang chooses by how it vectorises the loop around them.
    template <class Row>
    inline float dotWeights(const Row& row, const float* x, std::size_t count) {
#if defined(LM_AVX2)
        __m256      acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
        std::size_t i = 0;
        for (; i + 32 <= count; i += 32) {
            acc0 = _mm256_fmadd_ps(row.eight(i), _mm256_loadu_ps(x + i), acc0);
            acc1 = _mm256_fmadd_ps(row.eight(i + 8), _mm256_loadu_ps(x + i + 8), acc1);
            acc2 = _mm256_fmadd_ps(row.eight(i + 16), _mm256_loadu_ps(x + i + 16), acc2);
            acc3 = _mm256_fmadd_ps(row.eight(i + 24), _mm256_loadu_ps(x + i + 24), acc3);
        }
        for (; i + 8 <= count; i += 8) acc0 = _mm256_fmadd_ps(row.eight(i), _mm256_loadu_ps(x + i), acc0);
        __m256 acc  = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        __m128 low  = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        low         = _mm_add_ps(low, _mm_movehl_ps(low, low));
        float total = _mm_cvtss_f32(_mm_add_ss(low, _mm_shuffle_ps(low, low, 1)));
        for (; i < count; ++i) {
            const float product = row.one(i) * x[i];
            total += product;
        }
        return total;
#else
        float total = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const float product = row.one(i) * x[i];
            total += product;
        }
        return total;
#endif
    }

    /// dotWeights() of one row with N vectors: a weight is decoded once for all of them, and each sum is made in the order of
    /// dotWeights(), whose bits it has. `x` holds the vectors as Together lays them out; the sum of vector t goes to y[t * stride].
    template <std::size_t N, class Row>
    inline void dotWeightsTogether(const Row& row, const float* x, std::size_t count, float* y, std::size_t stride) {
        float total[N];
#if defined(LM_AVX2)
        std::size_t i = 0;
        __m256      acc[N][4];
        for (auto& lanes : acc)
            for (auto& a : lanes) a = _mm256_setzero_ps();
        for (; i + 32 <= count; i += 32)
            for (std::size_t k = 0; k < 4; ++k) {
                const __m256 w = row.eight(i + 8 * k);
                for (std::size_t t = 0; t < N; ++t) acc[t][k] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + t * count + i + 8 * k), acc[t][k]);
            }
        for (; i + 8 <= count; i += 8) {
            const __m256 w = row.eight(i);
            for (std::size_t t = 0; t < N; ++t) acc[t][0] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x + t * count + i), acc[t][0]);
        }
        for (std::size_t t = 0; t < N; ++t) {
            const __m256 sum = _mm256_add_ps(_mm256_add_ps(acc[t][0], acc[t][1]), _mm256_add_ps(acc[t][2], acc[t][3]));
            __m128       low = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
            low              = _mm_add_ps(low, _mm_movehl_ps(low, low));
            total[t]         = _mm_cvtss_f32(_mm_add_ss(low, _mm_shuffle_ps(low, low, 1)));
            for (std::size_t j = i; j < count; ++j) {
                const float product = row.one(j) * x[t * count + j];
                total[t] += product;
            }
        }
#else
        for (auto& sum : total) sum = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const float w = row.one(i);
            for (std::size_t t = 0; t < N; ++t) {
                const float product = w * x[i * N + t];
                total[t] += product;
            }
        }
#endif
        for (std::size_t t = 0; t < N; ++t) y[t * stride] = total[t];
    }

    /// The vectors of a product, in the groups the rows take them by. With AVX2 a vector has its four accumulators, and the
    /// twelve of three vectors fit in the sixteen registers with a weight. Without it a sum is one chain of additions, which only
    /// several vectors can fill the processor with: a group holds its vectors interleaved, one value of each after the other.
    class Together {
    public:
        /// `room`: roomFor() floats, which it reads as long as it is used. They are the caller's: GCC 16 mistakes the comparisons of
        /// vector iterators it finds in an importer for others when a class of this interface holds a vector.
        Together(const float* x, std::size_t vectors, std::size_t columns, [[maybe_unused]] float* room) : given(x), laid(x), vectors(vectors), columns(columns) {
#if !defined(LM_AVX2)
            if (vectors < 2) return;
            laid = room;
            each([&]<std::size_t N>(std::size_t first) {
                float* const to = room + first * columns;
                for (std::size_t t = 0; t < N; ++t)
                    for (std::size_t i = 0; i < columns; ++i) to[i * N + t] = x[(first + t) * columns + i];
            });
#endif
        }
        static std::size_t roomFor([[maybe_unused]] std::size_t vectors, [[maybe_unused]] std::size_t columns) {
#if defined(LM_AVX2)
            return 0;
#else
            return vectors < 2 ? 0 : vectors * columns;
#endif
        }
        /// The products of one row, as dotWeights() takes it: that of vector t in y[t * stride].
        template <class Row>
        void apply(const Row& row, float* y, std::size_t stride) const {
            each([&]<std::size_t N>(std::size_t first) {
                if constexpr (N == 1) y[first * stride] = dotWeights(row, given + first * columns, columns);
                else dotWeightsTogether<N>(row, laid + first * columns, columns, y + first * stride, stride);
            });
        }

    private:
        /// fn<N>(first) for each group of N vectors.
        template <class Fn>
        void each(const Fn& fn) const {
            std::size_t first = 0;
            const auto  by    = [&]<std::size_t N>() {
                for (; first + N <= vectors; first += N) fn.template operator()<N>(first);
            };
#if defined(LM_AVX2)
            by.template operator()<3>();
            by.template operator()<2>();
#else
            by.template operator()<16>();
            by.template operator()<8>();
            by.template operator()<4>();
            by.template operator()<2>();
#endif
            by.template operator()<1>();
        }

        const float *given, *laid;   // as they came, and as dotWeightsTogether() reads them
        std::size_t vectors, columns;
    };

    /// A BF16 row, as dotWeights() takes it.
    struct RowBf16 {
        const std::uint16_t* weights;
#if defined(LM_AVX2)
        __m256 eight(std::size_t i) const {
            return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(weights + i))), 16));
        }
#endif
        float one(std::size_t i) const { return bf16ToFloat(weights[i]); }
    };

    /// The value of an E4M3 code, without a table: the SIMD path below does the same eight at a time.
    inline float e4m3Value(std::uint8_t code) {
        const std::uint32_t magnitude = code & 0x7FU;
        // Below 8, a subnormal: a multiple of 2^-9. Above, the exponent and mantissa only move, the bias from 7 to 127.
        const float value = magnitude < 8 ? static_cast<float>(magnitude) * 0.001953125F : std::bit_cast<float>((magnitude << 20) + (120U << 23));
        return (code & 0x80U) != 0 ? -value : value;
    }

    /// An FP8 row, as dotWeights() takes it.
    struct RowFp8 {
        const std::uint8_t *codes, *exponents;
        float               scale(std::size_t i) const { return std::bit_cast<float>(static_cast<std::uint32_t>(exponents[i / 32]) << 23); }
#if defined(LM_AVX2)
        __m256 eight(std::size_t i) const {
            const __m256i code      = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + i)));
            const __m256i magnitude = _mm256_and_si256(code, _mm256_set1_epi32(0x7F));
            const __m256  normal    = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(magnitude, 20), _mm256_set1_epi32(120 << 23)));
            const __m256  subnormal = _mm256_mul_ps(_mm256_cvtepi32_ps(magnitude), _mm256_set1_ps(0.001953125F));
            const __m256  value     = _mm256_blendv_ps(normal, subnormal, _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(8), magnitude)));
            const __m256  sign      = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(code, _mm256_set1_epi32(0x80)), 24));
            return _mm256_mul_ps(_mm256_xor_ps(value, sign), _mm256_set1_ps(scale(i)));
        }
#endif
        float one(std::size_t i) const { return e4m3Value(codes[i]) * scale(i); }
    };

#if defined(LM_NEON)
    /// y[t x stride] = one row of an MXFP4 matrix times the activation t, for N activations: each group is decoded once.
    /// The order of the AVX2 path: eight lanes, each summing the four weights 8 apart of a group (the first product
    /// rounded, the others fused), then fused with the scale of the group into one of eight accumulators.
    template <std::size_t N>
    void mxfp4RowNeon(const std::uint8_t* rowCodes, const std::uint8_t* rowScales, std::size_t columns, const float* x, float* y, std::size_t stride) {
        // Twice the E2M1 value of each code (sign in bit 3), as matvecMxfp4.
        alignas(16) static const std::int8_t doubled[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        const int8x16_t                      table       = vld1q_s8(doubled);
        float32x4_t                          low[N], high[N];   // accumulators 0 to 3 and 4 to 7
        for (std::size_t t = 0; t < N; ++t) low[t] = high[t] = vdupq_n_f32(0.0F);
        for (std::size_t g = 0; g < columns / 32; ++g) {
            const uint8x16_t bytes = vld1q_u8(rowCodes + g * 16);
            const uint8x16_t even  = vandq_u8(bytes, vdupq_n_u8(0x0F));
            const uint8x16_t odd   = vshrq_n_u8(bytes, 4);
            const int8x16_t  head  = vqtbl1q_s8(table, vzip1q_u8(even, odd));   // weights 0..15 of the group, in order
            const int8x16_t  tail  = vqtbl1q_s8(table, vzip2q_u8(even, odd));   // weights 16..31
            float32x4_t      w[8];
            const int16x8_t  wide[4] = {vmovl_s8(vget_low_s8(head)), vmovl_s8(vget_high_s8(head)), vmovl_s8(vget_low_s8(tail)), vmovl_s8(vget_high_s8(tail))};
            for (int i = 0; i < 4; ++i) {
                w[2 * i]     = vcvtq_f32_s32(vmovl_s16(vget_low_s16(wide[i])));
                w[2 * i + 1] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(wide[i])));
            }
            const float scale = rowScales[g] == 0 ? 0.0F : std::bit_cast<float>(static_cast<std::uint32_t>(rowScales[g] - 1) << 23);
            for (std::size_t t = 0; t < N; ++t) {
                const float* xg    = x + t * columns + g * 32;
                float32x4_t  first = vmulq_f32(w[0], vld1q_f32(xg));
                float32x4_t  last  = vmulq_f32(w[1], vld1q_f32(xg + 4));
                for (int i = 1; i < 4; ++i) {
                    first = vfmaq_f32(first, w[2 * i], vld1q_f32(xg + 8 * i));
                    last  = vfmaq_f32(last, w[2 * i + 1], vld1q_f32(xg + 8 * i + 4));
                }
                low[t]  = vfmaq_n_f32(low[t], first, scale);
                high[t] = vfmaq_n_f32(high[t], last, scale);
            }
        }
        for (std::size_t t = 0; t < N; ++t) {
            const float32x4_t half = vaddq_f32(low[t], high[t]);
            const float32x2_t pair = vadd_f32(vget_low_f32(half), vget_high_f32(half));
            y[t * stride]          = vget_lane_f32(pair, 0) + vget_lane_f32(pair, 1);
        }
    }
#endif
}   // namespace detail

using namespace detail;

void parallelFor(std::size_t count, std::size_t grain, const std::function<void(std::size_t, std::size_t)>& fn) {
    Pool::instance().run(count, grain, fn);
}
void copyFloats(float* to, const float* from, std::size_t count) {
    constexpr std::size_t grain = 65536;   // 256 KiB
    if (count < 4 * grain) std::memcpy(to, from, count * sizeof(float));
    else parallelFor(count, grain, [&](std::size_t begin, std::size_t end) { std::memcpy(to + begin, from + begin, (end - begin) * sizeof(float)); });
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

float dotBf16(const std::uint16_t* weights, const float* x, std::size_t count) {
    return dotWeights(RowBf16{weights}, x, count);
}

void addScaledBf16(const std::uint16_t* row, float factor, float* y, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) y[i] += factor * bf16ToFloat(row[i]);
}

void matvecBf16(const std::uint16_t* weights, std::size_t rows, std::size_t columns, const float* x, float* y) {
    // About 64k weights per task: enough work to amortise the wake-up of a thread.
    parallelFor(rows, std::max<std::size_t>(1, 65536 / std::max<std::size_t>(1, columns)), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) y[r] = dotWeights(RowBf16{weights + r * columns}, x, columns);
    });
}

void matmulBf16(const std::uint16_t* weights, std::size_t rows, std::size_t columns, const float* x, std::size_t count, float* y) {
    std::vector<float> room(Together::roomFor(count, columns));
    const Together     vectors(x, count, columns, room.data());
    parallelFor(rows, std::max<std::size_t>(1, 65536 / std::max<std::size_t>(1, columns)), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) vectors.apply(RowBf16{weights + r * columns}, y + r, rows);
    });
}

bool packWhole8(const std::uint16_t* weights, std::size_t rows, std::size_t columns, std::int8_t* codes, std::uint8_t* exponents) {
    const std::size_t blocks = columns / 32;
    std::atomic<bool> fits{true};
    parallelFor(rows, 8, [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r)
            for (std::size_t block = 0; block < blocks; ++block) {
                const std::uint16_t* const from = weights + r * columns + block * 32;
                std::int8_t* const         to   = codes + r * columns + block * 32;
                std::uint32_t              most = 0;   // of the magnitudes: the bits of floats without their sign are in their order
                for (std::size_t i = 0; i < 32; ++i) most = std::max<std::uint32_t>(most, from[i] & 0x7FFFU);
                // The largest one, 1.m x 2^e, takes the scale 2^(e - 6), or twice that when it would then round to 128.
                std::uint32_t exponent = (most >> 7) + ((most & 0x7FU) == 0x7FU ? 1U : 0U);
                if (exponent > 240 + 6) {   // an infinity, a NaN, or too large for the bounds of packFp8
                    fits.store(false, std::memory_order_relaxed);
                    exponent = 0;
                }
                exponent                      = exponent >= 16 + 6 ? exponent - 6 : 0;   // a block of numbers this small is kept as zeros
                exponents[r * blocks + block] = static_cast<std::uint8_t>(exponent);
                const float inverse = exponent == 0 ? 0.0F : std::bit_cast<float>((254U - exponent) << 23);
                for (std::size_t i = 0; i < 32; ++i) to[i] = exponent == 0 ? std::int8_t{0} : static_cast<std::int8_t>(std::nearbyint(bf16ToFloat(from[i]) * inverse));
            }
    });
    return fits.load(std::memory_order_relaxed);
}

float scaleOfWhole6(std::uint8_t code) { return code == 0 ? 0.0F : std::bit_cast<float>((std::uint32_t{code} << 21) + (65U << 23)); }

bool packWhole6(const std::uint16_t* weights, std::size_t rows, std::size_t columns, std::uint8_t* low, std::uint8_t* high, std::uint8_t* scales) {
    // The scales tried go from one that holds the largest weight, however it is rounded, down to about half of it: clipping a few weights may round
    // the others better. A scale has two bits of mantissa: no more than seven stand in that range. They go side by side, one a lane, and the
    // losses of each add up in the order of the weights: the scale kept does not depend on how many lanes the processor has.
    constexpr std::size_t   tried = 8;
    constexpr std::uint32_t bias  = 65U << 2;   // of the exponents, that start at 2^-62
    // 1.5 x 2^23: a number added to it is rounded to the nearest whole one, whose last bits are those of the sum. std::nearbyint is a call, a number at a
    // time, on the targets without an instruction for it.
    constexpr float         whole = 12582912.0F;
    const std::size_t blocks = columns / 32;
    std::atomic<bool> fits{true};
    parallelFor(rows, 8, [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r)
            for (std::size_t block = 0; block < blocks; ++block) {
                std::array<float, 32>         x;
                std::array<std::uint32_t, 32> q{};
                std::uint32_t                 magnitude = 0;   // the bits of floats without their sign are in their order, an infinity and a NaN above all
                for (std::size_t i = 0; i < 32; ++i) {
                    const std::uint32_t weight = weights[r * columns + block * 32 + i];
                    x[i]                       = std::bit_cast<float>(weight << 16);
                    magnitude                  = std::max(magnitude, weight & 0x7FFFU);
                }
                const float most = std::bit_cast<float>(magnitude << 16);
                if (!(most < 16.0F)) fits.store(false, std::memory_order_relaxed);
                std::uint8_t* const four = low + (r * columns + block * 32) / 2;
                std::uint8_t* const two  = high + (r * columns + block * 32) / 4;
                float               best = std::numeric_limits<float>::max();
                std::uint8_t        kept = 0;
                if (most < 16.0F) {
                    const auto nearest = [&](float part) { return (std::bit_cast<std::uint32_t>(most / 31.0F * part) + (1U << 20)) >> 21; };
                    const auto largest = std::min(nearest(1.125F), bias + 255U), smallest = std::max(nearest(1.125F - 0.05F * 13.0F), bias + 1U);
                    if (largest >= smallest) {
                        std::array<float, tried> scale, inverse, lost{};
                        for (std::uint32_t k = 0; k < tried; ++k) {   // past the smallest, that one again
                            scale[k]   = scaleOfWhole6(static_cast<std::uint8_t>(std::max(largest - k, smallest) - bias));
                            inverse[k] = 1.0F / scale[k];
                        }
                        for (const float v : x)
                            for (std::size_t k = 0; k < tried; ++k) {
                                // Bounded before the sum, not after: a compiler may not then make one operation, rounded once, of the product and the sum.
                                const float near = std::min(std::max(v * inverse[k], -31.0F), 31.0F) + whole - whole, d = v - near * scale[k];
                                lost[k] += d * d;
                            }
                        for (std::uint32_t k = 0; k < tried; ++k)
                            if (lost[k] < best) best = lost[k], kept = static_cast<std::uint8_t>(std::max(largest - k, smallest) - bias);
                    }
                }
                scales[r * blocks + block] = kept;
                if (kept != 0) {
                    const float inverse = 1.0F / scaleOfWhole6(kept);
                    for (std::size_t i = 0; i < 32; ++i) q[i] = std::bit_cast<std::uint32_t>(std::min(std::max(x[i] * inverse, -31.0F), 31.0F) + whole) & 0x3FU;
                }
                for (std::size_t i = 0; i < 16; ++i) four[i] = static_cast<std::uint8_t>((q[2 * i] & 0xFU) | ((q[2 * i + 1] & 0xFU) << 4));
                for (std::size_t i = 0; i < 8; ++i) two[i] = static_cast<std::uint8_t>((q[4 * i] >> 4) | ((q[4 * i + 1] >> 4) << 2) | ((q[4 * i + 2] >> 4) << 4) | ((q[4 * i + 3] >> 4) << 6));
            }
    });
    return fits.load(std::memory_order_relaxed);
}

bool packFp8(const std::uint16_t* latent, const float* scales, std::size_t rows, std::size_t columns, std::uint8_t* codes, std::uint8_t* exponents) {
    const std::size_t blocks = columns / 32;
    std::atomic<bool> exact{true};
    parallelFor(rows, 8, [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r)
            for (std::size_t block = 0; block < blocks; ++block) {
                const float         scale    = scales[r * blocks + block];
                const std::uint32_t bits     = std::bit_cast<std::uint32_t>(scale);
                std::uint32_t       exponent = 0;   // a scale that is not positive: the block is zero
                if (scale > 0) {
                    exponent = bits >> 23;
                    // Within these bounds every weight, 2^-9 to 448 times the scale, is a finite normal float.
                    if ((bits & 0x007FFFFFU) != 0 || exponent < 16 || exponent > 240) {
                        exact.store(false, std::memory_order_relaxed);
                        exponent = 0;
                    }
                }
                const float inverse = exponent == 0 ? 0.0F : 1.0F / scale;
                exponents[r * blocks + block] = static_cast<std::uint8_t>(exponent);
                for (std::size_t i = block * 32; i < block * 32 + 32; ++i)
                    codes[r * columns + i] = exponent == 0 ? std::uint8_t{0} : encodeE4M3(bf16ToFloat(latent[r * columns + i]) * inverse);
            }
    });
    return exact.load(std::memory_order_relaxed);
}

void matvecFp8(const std::uint8_t* codes, const std::uint8_t* exponents, std::size_t rows, std::size_t columns, const float* x, float* y) {
    parallelFor(rows, std::max<std::size_t>(1, 65536 / std::max<std::size_t>(1, columns)), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) y[r] = dotWeights(RowFp8{codes + r * columns, exponents + r * (columns / 32)}, x, columns);
    });
}

void matmulFp8(const std::uint8_t* codes, const std::uint8_t* exponents, std::size_t rows, std::size_t columns, const float* x, std::size_t count, float* y) {
    std::vector<float> room(Together::roomFor(count, columns));
    const Together     vectors(x, count, columns, room.data());
    parallelFor(rows, std::max<std::size_t>(1, 65536 / std::max<std::size_t>(1, columns)), [&](std::size_t begin, std::size_t end) {
        for (std::size_t r = begin; r < end; ++r) vectors.apply(RowFp8{codes + r * columns, exponents + r * (columns / 32)}, y + r, rows);
    });
}

void matvecBf16Rows(const std::uint16_t* weights, std::size_t columns, const std::uint32_t* rowIndices, std::size_t count, const float* x, float* y) {
    for (std::size_t i = 0; i < count; ++i) y[i] = dotWeights(RowBf16{weights + static_cast<std::size_t>(rowIndices[i]) * columns}, x, columns);
}

const char* mxfp4KernelName() {
#if defined(LM_AVX2)
    return "avx2";
#elif defined(LM_NEON)
    return "neon";
#else
    return "plain";
#endif
}

void matvecMxfp4(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t columns, const float* x, float* y) {
#if defined(LM_NEON)
    for (std::size_t r = 0; r < rows; ++r) mxfp4RowNeon<1>(codes + r * (columns / 2), scales + r * (columns / 32), columns, x, y + r, rows);
#else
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
#endif
}

void matmulMxfp4(const std::uint8_t* codes, const std::uint8_t* scales, std::size_t rows, std::size_t columns, const float* x, std::size_t count, float* y) {
#if defined(LM_AVX2)
    alignas(16) static const std::int8_t doubled[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const std::size_t                    groups      = columns / 32;
    constexpr std::size_t                lanes       = 8;   // vectors whose accumulators live in registers together
    const __m128i                        table       = _mm_load_si128(reinterpret_cast<const __m128i*>(doubled));
    const __m128i                        mask        = _mm_set1_epi8(0x0F);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* rowCodes  = codes + r * (columns / 2);
        const std::uint8_t* rowScales = scales + r * groups;
        for (std::size_t first = 0; first < count; first += lanes) {
            const std::size_t n = std::min(lanes, count - first);
            __m256            acc[lanes];
            for (std::size_t t = 0; t < n; ++t) acc[t] = _mm256_setzero_ps();
            for (std::size_t g = 0; g < groups; ++g) {
                const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rowCodes + g * 16));
                const __m128i low   = _mm_shuffle_epi8(table, _mm_and_si128(bytes, mask));
                const __m128i high  = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask));
                const __m128i head  = _mm_unpacklo_epi8(low, high);
                const __m128i tail  = _mm_unpackhi_epi8(low, high);
                const __m256  w0    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(head));
                const __m256  w1    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(head, 8)));
                const __m256  w2    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(tail));
                const __m256  w3    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(tail, 8)));
                const float   scale = rowScales[g] == 0 ? 0.0F : std::bit_cast<float>(static_cast<std::uint32_t>(rowScales[g] - 1) << 23);
                const __m256  scaleVector = _mm256_set1_ps(scale);
                for (std::size_t t = 0; t < n; ++t) {
                    const float* xg  = x + (first + t) * columns + g * 32;
                    __m256       sum = _mm256_mul_ps(w0, _mm256_loadu_ps(xg));
                    sum              = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xg + 8), sum);
                    sum              = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xg + 16), sum);
                    sum              = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xg + 24), sum);
                    acc[t]           = _mm256_fmadd_ps(sum, scaleVector, acc[t]);
                }
            }
            for (std::size_t t = 0; t < n; ++t) {
                __m128 half = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
                half        = _mm_add_ps(half, _mm_movehl_ps(half, half));
                y[(first + t) * rows + r] = _mm_cvtss_f32(_mm_add_ss(half, _mm_shuffle_ps(half, half, 1)));
            }
        }
    }
#elif defined(LM_NEON)
    for (std::size_t r = 0; r < rows; ++r) {
        const std::uint8_t* rowCodes  = codes + r * (columns / 2);
        const std::uint8_t* rowScales = scales + r * (columns / 32);
        std::size_t         t         = 0;
        for (; t + 4 <= count; t += 4) mxfp4RowNeon<4>(rowCodes, rowScales, columns, x + t * columns, y + t * rows + r, rows);
        for (; t < count; ++t) mxfp4RowNeon<1>(rowCodes, rowScales, columns, x + t * columns, y + t * rows + r, rows);
    }
#else
    for (std::size_t t = 0; t < count; ++t) matvecMxfp4(codes, scales, rows, columns, x + t * columns, y + t * rows);
#endif
}

void rmsNorm(const float* in, const std::uint16_t* gain, std::size_t count, float epsilon, float* out) {
    double sum = 0;
    for (std::size_t i = 0; i < count; ++i) sum += static_cast<double>(in[i]) * in[i];
    const float inverse = 1.0F / std::sqrt(static_cast<float>(sum / static_cast<double>(count)) + epsilon);
    for (std::size_t i = 0; i < count; ++i) out[i] = roundBf16(in[i] * inverse * bf16ToFloat(gain[i]));
}

void mixStreams(const float* factors, const float* streams, std::size_t dim, float* out) {
    for (std::size_t i = 0; i < dim; ++i) {
        float mix = 0;
        for (std::size_t s = 0; s < residualStreams; ++s) mix = std::fma(factors[s], streams[s * dim + i], mix);
        out[i] = roundBf16(mix);
    }
}

void writeStreams(const float* update, const float* write, const float* retention, std::size_t dim, float* streams) {
    for (std::size_t s = 0; s < residualStreams; ++s) {
        float* stream = streams + s * dim;
        for (std::size_t i = 0; i < dim; ++i) stream[i] = roundBf16(std::fma(update[i], write[s], stream[i] * retention[s]));
    }
}

void layerNorm(const float* in, const std::uint16_t* gain, const std::uint16_t* bias, std::size_t count, float epsilon, float* out) {
    double mean = 0, variance = 0;
    for (std::size_t i = 0; i < count; ++i) mean += in[i];
    mean /= static_cast<double>(count);
    for (std::size_t i = 0; i < count; ++i) variance += (in[i] - mean) * (in[i] - mean);
    const float inverse = 1.0F / std::sqrt(static_cast<float>(variance / static_cast<double>(count)) + epsilon);
    for (std::size_t i = 0; i < count; ++i) out[i] = roundBf16((in[i] - static_cast<float>(mean)) * inverse * bf16ToFloat(gain[i]) + bf16ToFloat(bias[i]));
}

void attendHead(const float* query, const float* keys, const float* values, std::size_t count, std::size_t width, float* out) {
    const float        scale = 1.0F / std::sqrt(static_cast<float>(width));
    std::vector<float> weight(count);
    for (std::size_t n = 0; n < count; ++n) weight[n] = dotApart(query, keys + n * width, width) * scale;
    attendWeighted(weight.data(), values, count, width, out);
}

void attendWeighted(float* weight, const float* values, std::size_t count, std::size_t width, float* out) {
    float maximum = -INFINITY;
    for (std::size_t n = 0; n < count; ++n) maximum = std::max(maximum, weight[n]);
    double total = 0;
    for (std::size_t n = 0; n < count; ++n) {
        weight[n] = std::exp(weight[n] - maximum);
        total += weight[n];
    }
    std::fill(out, out + width, 0.0F);
    // Four rows per pass over `out`, one after the other in the sum: what is read and written of it is divided by four.
    std::size_t n = 0;
    for (; n + 4 <= count; n += 4) {
        const float  p0 = roundBf16(weight[n]), p1 = roundBf16(weight[n + 1]), p2 = roundBf16(weight[n + 2]), p3 = roundBf16(weight[n + 3]);
        const float *v0 = values + n * width, *v1 = v0 + width, *v2 = v1 + width, *v3 = v2 + width;
        for (std::size_t i = 0; i < width; ++i) {
            float sum = out[i];
            sum += p0 * v0[i];
            sum += p1 * v1[i];
            sum += p2 * v2[i];
            sum += p3 * v3[i];
            out[i] = sum;
        }
    }
    for (; n < count; ++n) {
        const float  p = roundBf16(weight[n]);
        const float* v = values + n * width;
        for (std::size_t i = 0; i < width; ++i) out[i] += p * v[i];
    }
    const float inverse = static_cast<float>(1.0 / total);
    for (std::size_t i = 0; i < width; ++i) out[i] = roundBf16(out[i] * inverse);
}

void routeExperts(const float* logits, const float* bias, std::size_t experts, std::size_t k, bool scoreSpace, float scale, std::uint32_t* order, float* weights) {
    std::vector<float>         key(experts);
    std::vector<std::uint32_t> all(experts);
    for (std::size_t e = 0; e < experts; ++e) key[e] = scoreSpace ? sigmoid(logits[e]) + bias[e] : logits[e] + bias[e];
    std::iota(all.begin(), all.end(), 0U);
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k), all.end(), [&](std::uint32_t l, std::uint32_t r) { return key[l] != key[r] ? key[l] > key[r] : l < r; });
    std::copy_n(all.begin(), k, order);
    expertWeights(logits, order, k, scale, weights);
}

void expertWeights(const float* logits, const std::uint32_t* order, std::size_t k, float scale, float* weights) {
    float total = 0;
    for (std::size_t j = 0; j < k; ++j) total += weights[j] = sigmoid(logits[order[j]]);
    for (std::size_t j = 0; j < k; ++j) weights[j] = weights[j] / total * scale;
}

void mixOutputs(const float* weights, const float* outputs, std::size_t k, std::size_t count, float* out) {
    std::fill(out, out + count, 0.0F);
    for (std::size_t j = 0; j < k; ++j)
        for (std::size_t i = 0; i < count; ++i) out[i] += weights[j] * outputs[j * count + i];
    for (std::size_t i = 0; i < count; ++i) out[i] = roundBf16(out[i]);
}

void clampedRelu2(float* x, std::size_t count, float scale) {
    const float inverse = 1.0F / scale;
    for (std::size_t i = 0; i < count; ++i) {
        const float clamped = std::max(0.0F, scale * std::tanh(x[i] * inverse));
        x[i]                = roundBf16(clamped * clamped);
    }
}

ActivationTable::ActivationTable(float scale) : entries(std::size_t{1} << 15) {
    std::vector<float> values(entries.size());
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = bf16ToFloat(static_cast<std::uint16_t>(i));
    clampedRelu2(values.data(), values.size(), scale);
    for (std::size_t i = 0; i < values.size(); ++i) entries[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(values[i]) >> 16);
}

void ActivationTable::apply(float* x, std::size_t count) const {
    const std::uint16_t* const table = entries.data();
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t half = std::bit_cast<std::uint32_t>(roundBf16(x[i])) >> 16;
        x[i]                     = bf16ToFloat(table[x[i] > 0.0F ? half : 0]);   // zero, as entry 0, for a negative value or a NaN
    }
}

// On the bits of the number, with neither a branch nor a call: a trunk has billions of weights to convert at load. The code is that of roundE4M3().
std::uint8_t encodeE4M3(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value), magnitude = bits & 0x7FFFFFFFU;
    // To three bits of mantissa, ties to even; an infinity, a NaN and what is above 448 give 448. The exponent of a code starts at 2^-7.
    const std::uint32_t normal = ((std::min(magnitude, 0x43E00000U) + 0x7FFFFU + ((magnitude >> 20) & 1U)) >> 20) - (120U << 3);
    // Below 2^-6, a multiple of 2^-9: added to 1.5 x 2^23, its nearest whole number is in the last bits. The eighth is the first normal code.
    const std::uint32_t subnormal = std::bit_cast<std::uint32_t>(std::min(std::bit_cast<float>(magnitude), 0.015625F) * 512.0F + 12582912.0F) & 0xFU;
    return static_cast<std::uint8_t>(((bits >> 24) & 0x80U) | (magnitude < 0x3C800000U ? subnormal : normal));
}

namespace detail {
    struct E4M3Table {
        float value[256];
        E4M3Table() {
            for (int code = 0; code < 256; ++code) {
                const int exponent = (code >> 3) & 15, mantissa = code & 7;
                float     v;
                if (exponent == 15 && mantissa == 7) v = 0.0F;
                else if (exponent == 0) v = static_cast<float>(mantissa) * (1.0F / 512.0F);
                else v = std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F, exponent - 7);
                value[code] = code & 0x80 ? -v : v;
            }
        }
    };
    const E4M3Table& e4m3Table() {
        static const E4M3Table table;
        return table;
    }
}   // namespace detail

void gdpConvolve(const std::uint16_t* filter, const float* raw, float* state, float* out, std::size_t channels) {
    for (std::size_t c = 0; c < channels; ++c) {
        float*      kept  = state + c * 3;
        const float value = raw[c];
        float       acc   = kept[0] * bf16ToFloat(filter[c * 4]);
        acc += kept[1] * bf16ToFloat(filter[c * 4 + 1]);
        acc += kept[2] * bf16ToFloat(filter[c * 4 + 2]);
        acc += value * bf16ToFloat(filter[c * 4 + 3]);
        out[c]  = roundBf16(silu(acc));
        kept[0] = kept[1];
        kept[1] = kept[2];
        kept[2] = value;
    }
}

void gdpRecur(const GdpShape& s, float* memory, const float* keys, const float* values, const float* query, float aLog, float dtBias, float decayLogit, const float* betaLogits, float* read) {
    std::vector<float> unit(s.keyDim);
    const auto         normalize = [&](const float* v) {
        const float inverse = 1.0F / std::sqrt(dot(v, v, s.keyDim) + 1e-6F);
        for (std::size_t i = 0; i < s.keyDim; ++i) unit[i] = v[i] * inverse;
    };
    const float t     = decayLogit + dtBias;
    const float decay = std::exp(-std::exp(aLog) * (t <= 20.0F ? std::log1p(std::exp(t)) : t));
    for (std::size_t i = 0; i < s.valueDim * s.keyDim; ++i) memory[i] *= decay;
    for (std::size_t j = 0; j < s.updates; ++j) {
        normalize(keys + j * s.keyDim);
        const float* value = values + j * s.valueDim;
        const float  beta  = sigmoid(betaLogits[j]);
        for (std::size_t v = 0; v < s.valueDim; ++v) {
            float*      row     = memory + v * s.keyDim;
            const float residue = beta * (value[v] - dot(row, unit.data(), s.keyDim));
            for (std::size_t k = 0; k < s.keyDim; ++k) row[k] += residue * unit[k];
        }
    }
    normalize(query);
    const float readScale = 1.0F / std::sqrt(static_cast<float>(s.keyDim));
    for (std::size_t v = 0; v < s.valueDim; ++v) read[v] = roundBf16(dot(memory + v * s.keyDim, unit.data(), s.keyDim) * readScale);
}

void gdpGate(const float* read, const float* gateLogits, const std::uint16_t* gain, std::size_t count, float epsilon, float* out) {
    double sum = 0;
    for (std::size_t v = 0; v < count; ++v) {
        out[v] = read[v] * silu(gateLogits[v]);
        sum += static_cast<double>(out[v]) * out[v];
    }
    const float inverse = 1.0F / std::sqrt(static_cast<float>(sum / static_cast<double>(count)) + epsilon);
    for (std::size_t v = 0; v < count; ++v) out[v] = roundBf16(out[v] * inverse * bf16ToFloat(gain[v]));
}

float decodeE4M3(std::uint8_t code) {
    return e4m3Table().value[code];
}

void QuantizedRows::clear() {
    count = 0;
    codes.clear();
    scales.clear();
    halves.clear();
}

void QuantizedRows::truncate(std::size_t number) {
    if (number >= count) return;
    count = number;
    if (isFp8) {
        codes.resize(number * rowWidth);
        scales.resize(number * (rowWidth / blockSize));
    }
    else
        halves.resize(number * rowWidth);
}

void QuantizedRows::pushEncoded(const std::uint8_t* rowCodes, const std::uint8_t* rowScales) {
    codes.insert(codes.end(), rowCodes, rowCodes + rowWidth);
    scales.insert(scales.end(), rowScales, rowScales + rowWidth / blockSize);
    ++count;
}

void QuantizedRows::push(const float* row) {
    if (!isFp8) {
        for (std::size_t i = 0; i < rowWidth; ++i) halves.push_back(static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(row[i]) >> 16));
        ++count;
        return;
    }
    for (std::size_t start = 0; start < rowWidth; start += blockSize) {
        float amax = 0;
        for (std::size_t i = start; i < start + blockSize; ++i) amax = std::max(amax, std::fabs(row[i]));
        const float scale   = pow2Scale(amax);
        const float inverse = scale == 0.0F ? 0.0F : 1.0F / scale;
        for (std::size_t i = start; i < start + blockSize; ++i) codes.push_back(scale == 0.0F ? 0 : encodeE4M3(row[i] * inverse));
        scales.push_back(static_cast<std::uint8_t>(std::bit_cast<std::uint32_t>(scale) >> 23));   // a power of two: its exponent field says it all
    }
    ++count;
}

void QuantizedRows::decode(std::size_t j, float* out) const {
    if (!isFp8) {
        for (std::size_t i = 0; i < rowWidth; ++i) out[i] = bf16ToFloat(halves[j * rowWidth + i]);
        return;
    }
    const std::size_t   blocks = rowWidth / blockSize;
    const std::uint8_t* code   = codes.data() + j * rowWidth;
    for (std::size_t b = 0; b < blocks; ++b) {
        const float scale = std::bit_cast<float>(static_cast<std::uint32_t>(scales[j * blocks + b]) << 23);
        for (std::size_t i = b * blockSize; i < (b + 1) * blockSize; ++i) {   // e4m3Value(), which no code of a cache takes to a NaN, as vectors
            const std::uint32_t magnitude = code[i] & 0x7FU;
            const float         normal    = std::bit_cast<float>((magnitude << 20) + (120U << 23));
            const float         subnormal = static_cast<float>(static_cast<std::int32_t>(magnitude)) * 0.001953125F;
            out[i] = std::bit_cast<float>(std::bit_cast<std::uint32_t>(magnitude < 8 ? subnormal : normal) | (code[i] & 0x80U) << 24) * scale;
        }
    }
}

void QuantizedRows::gather(const std::uint32_t* which, std::size_t number, float* out) const {
    for (std::size_t n = 0; n < number; ++n) decode(which[n], out + n * rowWidth);
}

}   // namespace lm::kernels
