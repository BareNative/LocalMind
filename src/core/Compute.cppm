// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: GPU compute device: weight matrices kept in VRAM, the products the engine runs on them, the two operations of the vision encoder, and the programs that chain those products with
// the steps between them without coming back to the host, Vulkan for every vendor, HIP for AMD, CUDA for NVIDIA or Metal for Apple.
// Thread: single (the engine serialises its calls) | Alloc: heap-init (arenas at load)
// LLM: Implemented by ComputeVulkan.cpp and ComputeStreams.cpp, and ComputeProgram.cpp for what needs no device; a step declares in footprint() all it touches, which the Vulkan backend checks as it records it; every product and every step of a program must match the CPU kernels of Kernels.cppm (the products of GGUF blocks: up to the order of the sums) (tests/KernelTests.cpp, tests/GpuStepTests.cpp)

module;
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
export module lm.compute;
import lm.hw;
import lm.segment;
import lm.execution;
import lm.timeline;

export namespace lm::compute {

/// The buffers of a device that hold neither weights nor states, allocated whatever the model: the staging of the uploads
/// and the floats that go to the products and come back. The planner charges them to the device (lm.plan).
inline constexpr std::uint64_t stagingBytes = std::uint64_t{64} << 20;
inline constexpr std::uint32_t ioFloats     = 1U << 20;
inline constexpr std::uint64_t transferBytes = stagingBytes + 2 * std::uint64_t{ioFloats} * sizeof(float);

struct MatrixId {
    std::uint32_t value = UINT32_MAX;
    bool          valid() const { return value != UINT32_MAX; }
};

/// y = W x. Several operations of one run() may share their input (same pointer): it is sent once.
struct Operation {
    MatrixId     matrix;
    const float* x = nullptr;
    float*       y = nullptr;
};

/// An offset, in floats, in the working memory of the device.
using Address = std::uint32_t;

/// A buffer of the device that keeps a copy of a part of the working memory (Program::save and restore).
struct StoreId {
    std::uint32_t value = UINT32_MAX;
    bool          valid() const { return value != UINT32_MAX; }
};

/// The sizes of a GDP mixer: `heads` memories of valueDim x keyDim, `updates` writes per token.
/// Where an FP8 cache keeps a column of rows in the working memory: the codes, a quarter of a word per value, and the scales,
/// one float per block.
struct CacheAt {
    Address codes = 0, scales = 0;
};

struct GdpSizes {
    std::uint32_t heads = 0, keyDim = 0, valueDim = 0, updates = 0;
};

/// What the device does in one submission (Device::run): transfers, products and the steps between them, in order. A step
/// sees what the steps before it wrote; those that share nothing may run at once. A step must not write over what it reads,
/// apart from the rounding steps, which may work in place (run() refuses it). Addresses are in the working memory
/// (Device::reserveWorkingMemory). The pointers given to upload() and download() must stay valid until run() returns.
class Program {
public:
    enum class Kind { upload, download, zero, copy, save, restore, matvec, roundBf16, fakeQuantFp8, gdpConvolve, gdpRecur, gdpGate, mixStreams, writeStreams, rmsNorm, clampedRelu2, add, fp8Rows, layerNorm, indexerScores, topK, shortlist, sparseAttend, route, routedProducts, mixExperts, mark, matmat, groupedProducts, milestone };
    /// For the reports.
    static constexpr const char* name(Kind kind) {
        constexpr const char* names[] = {"upload", "download", "zero", "copy", "save", "restore", "matvec", "roundBf16", "fakeQuantFp8", "gdpConvolve", "gdpRecur", "gdpGate", "mixStreams", "writeStreams", "rmsNorm", "clampedRelu2",
                                         "add", "fp8Rows", "layerNorm", "indexerScores", "topK", "shortlist", "sparseAttend", "route", "routedProducts", "mixExperts", "mark", "matmat", "groupedProducts", "milestone"};
        static_assert(std::size(names) == static_cast<std::size_t>(Kind::milestone) + 1);
        return names[static_cast<std::size_t>(kind)];
    }
    struct Step {
        Kind          kind{};
        MatrixId      matrix{};   // of a product, or the constants of a step
        StoreId       store{};
        Address       at[8]{};
        std::uint32_t count = 0;
        std::uint32_t tokens = 1;   // of the steps of a GDP mixer and of a router, and the rows of a copy: alone() is the step of one of them
        GdpSizes      gdp{};
        float         epsilon = 0;    // or the scale of an activation
        float         factors[6]{};   // of the residual streams
        const float*  from    = nullptr;
        float*        to      = nullptr;
        bool          exact   = false;   // of a norm: the bits of the host
        bool          reordered = false;   // of grouped experts: groupedProducts()
        std::uint32_t abreast = 1;   // of the first of as many steps of one kind that share nothing: abreast()
    };

    /// `count` floats of the host into the working memory, and back.
    void upload(const float* from, Address to, std::uint32_t count) { add({.kind = Kind::upload, .at = {to}, .count = count, .from = from}); }
    void download(Address from, float* to, std::uint32_t count) { add({.kind = Kind::download, .at = {from}, .count = count, .to = to}); }
    void zero(Address at, std::uint32_t count) { add({.kind = Kind::zero, .at = {at}, .count = count}); }
    void copy(Address from, Address to, std::uint32_t count) { add({.kind = Kind::copy, .at = {from, to}, .count = count}); }
    /// `rows` copies of `count` floats, from one every `fromStride` floats to one every `toStride`.
    void copyRows(Address from, Address to, std::uint32_t count, std::uint32_t rows, std::uint32_t fromStride, std::uint32_t toStride) {
        add({.kind = Kind::copy, .at = {from, to, fromStride, toStride}, .count = count, .tokens = rows});
    }
    void save(Address from, StoreId store, std::uint32_t offset, std::uint32_t count) { add({.kind = Kind::save, .store = store, .at = {from, offset}, .count = count}); }
    void restore(StoreId store, std::uint32_t offset, Address to, std::uint32_t count) { add({.kind = Kind::restore, .store = store, .at = {offset, to}, .count = count}); }
    /// y = W x, both in the working memory. `rounded`: each result to BF16, the bits of a roundBf16 step that would follow, without
    /// its dispatch and the barrier before it. `rows`, when not zero: only the first ones, of a matrix in BF16 or in whole numbers.
    void matvec(MatrixId matrix, Address x, Address y, bool rounded = false, std::uint32_t rows = 0) {
        add({.kind = Kind::matvec, .matrix = matrix, .at = {x, y, rounded ? 1U : 0U}, .count = rows});
    }
    /// The product of `tokens` inputs from x, `inputStride` floats apart (0: columns), into as many outputs from y, `stride` floats
    /// apart (0: rows): the bits that as many matvec steps give, the weights read once for 32 tokens where the device can
    /// (Device::productTiles(), docs/adr/0076). It needs room for that: wovenFloats() floats at `woven`, which the step writes over
    /// (0: none, and a product per token). `rounded`: as for matvec.
    /// `reordered`: the device may order the sums its own way, when it has faster products that do (Device::reorderedProducts(),
    /// docs/adr/0099). The inputs are then taken in BF16, and the bits of a token still depend neither on its place nor on the tokens
    /// beside it, one alone included. It needs the same room; without it, or on another device, nothing changes.
    void matmat(MatrixId matrix, Address x, Address y, std::uint32_t tokens, std::uint32_t stride = 0, std::uint32_t inputStride = 0, Address woven = 0, bool rounded = false, bool reordered = false) {
        add({.kind = Kind::matmat, .matrix = matrix, .at = {x, y, stride, inputStride, woven, rounded ? 1U : 0U, reordered ? 1U : 0U}, .count = tokens});
    }
    /// The room a matmat of `tokens` inputs of `columns` floats asks for: its inputs by groups of 32 tokens, column after column.
    static constexpr std::uint32_t wovenFloats(std::uint32_t tokens, std::uint32_t columns) { return (tokens + 31) / 32 * 32 * columns; }
    /// The fewest tokens for which a device takes a tile, and so for which room is worth giving: a tile computes 32 sums whatever it
    /// is given, and a device starts later where its products per token are faster.
    static constexpr std::uint32_t tilesFrom = 8;
    /// lm::kernels::roundBf16 on each value, in place.
    void roundBf16(Address at, std::uint32_t count) { add({.kind = Kind::roundBf16, .at = {at}, .count = count}); }
    /// lm::kernels::fakeQuantFp8 by blocks of `block` values: `count` is a multiple of it.
    void fakeQuantFp8(Address from, Address to, std::uint32_t count, std::uint32_t block = 32) { add({.kind = Kind::fakeQuantFp8, .at = {from, to, block}, .count = count}); }
    // The three steps of a GDP mixer take `tokens` tokens in turn, and give the bits of as many steps of one token.
    /// lm::kernels::gdpConvolve: `filter` holds channels x 4 BF16 values (Device::addData). `raw` and `out` hold a row of `channels` per token.
    void gdpConvolve(MatrixId filter, Address raw, Address state, Address out, std::uint32_t channels, std::uint32_t tokens = 1) {
        add({.kind = Kind::gdpConvolve, .matrix = filter, .at = {raw, state, out}, .count = channels, .tokens = tokens});
    }
    /// lm::kernels::gdpRecur on every head: `parameters` holds aLog then dtBias, one float per head; `memory` is
    /// heads x valueDim x keyDim; keys, values, decay and beta logits and the read are laid out head after head.
    /// The query, keys and values of a token are `stride` floats after those of the one before, its logits `logitStride`, its read a row.
    void gdpRecur(MatrixId parameters, const GdpSizes& sizes, Address memory, Address query, Address keys, Address values, Address decayAndBeta, Address read, std::uint32_t tokens = 1, std::uint32_t stride = 0,
                  std::uint32_t logitStride = 0) {
        add({.kind = Kind::gdpRecur, .matrix = parameters, .at = {memory, query, keys, values, decayAndBeta, read, stride, logitStride}, .tokens = tokens, .gdp = sizes});
    }
    /// lm::kernels::gdpGate on every head: `gain` holds heads x valueDim BF16 values.
    void gdpGate(MatrixId gain, const GdpSizes& sizes, float epsilon, Address read, Address gate, Address out, std::uint32_t tokens = 1) {
        add({.kind = Kind::gdpGate, .matrix = gain, .at = {read, gate, out}, .tokens = tokens, .gdp = sizes, .epsilon = epsilon});
    }
    /// The step of token `t` of a step of several, for a device whose kernels take one.
    static Step alone(Step step, std::uint32_t t) {
        const std::uint32_t values = step.gdp.heads * step.gdp.valueDim;   // of a GDP step
        const auto          move   = [&](std::initializer_list<int> places, std::uint32_t floats) {
            for (const int i : places) step.at[i] += t * floats;
        };
        switch (step.kind) {
        case Kind::copy:
            move({0}, step.at[2]);
            move({1}, step.at[3]);
            break;
        case Kind::gdpConvolve: move({0, 2}, step.count); break;
        case Kind::gdpRecur:
            move({1, 2, 3}, step.at[6]);
            move({4}, step.at[7]);
            move({5}, values);
            break;
        case Kind::gdpGate: move({0, 1, 2}, values); break;
        case Kind::route:
            move({0}, step.count);
            move({2}, 3 * step.gdp.heads);
            if (step.gdp.valueDim != 0) step.gdp.valueDim += t;
            break;
        default: break;
        }
        step.tokens = 1;
        return step;
    }

    /// lm::kernels::mixStreams: three streams of `dim` floats from `streams` on.
    void mixStreams(Address streams, const float* factors, Address out, std::uint32_t dim) {
        add({.kind = Kind::mixStreams, .at = {streams, out}, .count = dim, .factors = {factors[0], factors[1], factors[2]}});
    }
    /// lm::kernels::writeStreams.
    void writeStreams(Address update, const float* write, const float* retention, Address streams, std::uint32_t dim) {
        add({.kind = Kind::writeStreams, .at = {update, streams}, .count = dim, .factors = {write[0], write[1], write[2], retention[0], retention[1], retention[2]}});
    }
    /// lm::kernels::rmsNorm, its sum of squares in floats: `gain` holds `count` BF16 values, `partials` is room for one float
    /// per 64 values. `out` may be `in`. `exact`: the bits of the kernel, on a device with exactNorms(); two floats per 64 values then.
    void rmsNorm(MatrixId gain, Address in, Address out, Address partials, std::uint32_t count, float epsilon, bool exact = false) {
        add({.kind = Kind::rmsNorm, .matrix = gain, .at = {in, out, partials}, .count = count, .epsilon = epsilon, .exact = exact});
    }
    /// lm::kernels::clampedRelu2, in place, on BF16 values (what a product and roundBf16() leave): the bits of the CPU.
    void clampedRelu2(Address at, std::uint32_t count, float scale) { add({.kind = Kind::clampedRelu2, .at = {at}, .count = count, .epsilon = scale}); }
    /// to[i] += from[i].
    void add(Address from, Address to, std::uint32_t count) { add({.kind = Kind::add, .at = {from, to}, .count = count}); }

    /// lm::kernels::QuantizedRows::push of `blocks` blocks of `block` values (a multiple of 4).
    void fp8Rows(Address from, const CacheAt& to, std::uint32_t blocks, std::uint32_t block) {
        add({.kind = Kind::fp8Rows, .at = {from, to.codes, to.scales, block}, .count = blocks});
    }
    /// lm::kernels::layerNorm, its sums in floats: `constants` holds `count` BF16 gains then `count` BF16 biases, `partials`
    /// is room for two floats per 64 values.
    void layerNorm(MatrixId constants, Address in, Address out, Address partials, std::uint32_t count, float epsilon) {
        add({.kind = Kind::layerNorm, .matrix = constants, .at = {in, out, partials}, .count = count, .epsilon = epsilon});
    }
    /// The scores lm::kernels::indexerSelect gives `positions` cached keys of `width` values, its head weights multiplied by
    /// `headScale`.
    void indexerScores(const CacheAt& keys, std::uint32_t positions, Address queries, Address weights, std::uint32_t heads, std::uint32_t width, float headScale, Address out) {
        add({.kind = Kind::indexerScores, .at = {keys.codes, keys.scales, queries, weights, out, heads, width}, .count = positions, .epsilon = headScale});
    }
    /// The indices lm::kernels::indexerSelect keeps of `count` scores, k <= count, in increasing order. `scratch` is room for
    /// topKScratch(count) floats.
    void topK(Address scores, std::uint32_t count, std::uint32_t k, Address scratch, Address out) { add({.kind = Kind::topK, .at = {scores, scratch, out, k}, .count = count}); }
    /// Lists in `out`, which has shortlistFloats(most) floats, those of `count` values that are at most `reach` below the largest, and maybe
    /// a few just below them: a word of its own, how many there are, then pairs of an index and a value, in no order. When there are more than
    /// `most`, or a value is not finite, that number is larger than `most` and the list is worth nothing. Only on a device with shortlists().
    void shortlist(Address values, std::uint32_t count, float reach, std::uint32_t most, Address out) { add({.kind = Kind::shortlist, .at = {values, out, most}, .count = count, .epsilon = reach}); }
    static constexpr std::uint32_t shortlistFloats(std::uint32_t most) { return 2 + 2 * most; }
    static std::uint32_t topKScratch(std::uint32_t count) { return 259 + 2 * ((count + 63) / 64); }
    /// lm::kernels::attendHead for every head over `count` of the `cached` rows: those listed in `selected`, or the first
    /// ones when `selected` is everyPosition (then `count` is `cached`). `width` is a multiple of 8; `scratch` is room for heads x (count + 1) floats.
    void sparseAttend(Address queries, const CacheAt& keys, const CacheAt& values, Address selected, std::uint32_t count, std::uint32_t cached, std::uint32_t heads, std::uint32_t width, Address scratch, Address out) {
        add({.kind = Kind::sparseAttend, .at = {queries, keys.codes, keys.scales, values.codes, values.scales, selected, scratch, out}, .count = count, .gdp = {.heads = heads, .valueDim = width, .updates = cached}});
    }
    static constexpr Address everyPosition = 0xFFFFFFFF;

    /// lm::kernels::routeExperts: `bias` holds one float per expert, `table` their slot in the cache of experts as 32-bit
    /// integers (0xFFFFFFFF: absent). `chosen` receives 3 k words: the k experts, their slots, their weights. A chosen expert
    /// that is absent writes `halt`, when not zero, in the flag of the program (stopAtFlag). `imposed`: the k experts are already in
    /// `chosen`, and only get their slots and weights (Device::imposesRoutes).
    /// `tokens`: as many routers, their logits and choices one after the other. Token t that lacks an expert writes `halt` + t, and the flag
    /// keeps the lowest; those after that one may have chosen or not.
    void route(MatrixId bias, Address logits, std::uint32_t experts, std::uint32_t k, bool scoreSpace, float scale, Address table, Address chosen, std::uint32_t halt, bool imposed = false, std::uint32_t tokens = 1) {
        add({.kind = Kind::route, .matrix = bias, .at = {logits, table, chosen}, .count = experts, .tokens = tokens, .gdp = {.heads = k, .keyDim = (scoreSpace ? 1U : 0U) | (imposed ? routeImposed : 0U), .valueDim = halt}, .epsilon = scale});
    }
    static constexpr std::uint32_t routeImposed = 2;   // of the keyDim of a route step
    /// The k experts that route() chose, on `latent` values from `latent`, as Device::submitExperts computes them: hidden
    /// activations in `hidden` (k x the hidden size), outputs in `outputs` (k x latent). `scratch`: routedScratch(k) words, for the
    /// dispatches of the arenas that hold the chosen experts. Float experts only.
    /// `kept`, when not zero: for each expert read in the host, the slot of Device::keepExperts() that received it on the way, or
    /// Device::noSlot; `next` is the first one free, which the program sets before its first use, and `end` where they stop (0: at the last
    /// one, Device::keptExperts()); a `next` of noSlot keeps none. Steps that share a `next` run one after the other: tokens computed together each have their own.
    void routedProducts(Address chosen, std::uint32_t k, Address latent, Address hidden, Address outputs, Address scratch, Address kept = 0, Address next = 0, std::uint32_t end = 0) {
        add({.kind = Kind::routedProducts, .at = {chosen, latent, hidden, outputs, scratch, kept, next, end}, .count = k});
    }
    /// Experts over the tokens that chose them, the weights of each read once for all the uses of a job (Device::groupedExperts); a use
    /// gets the bits routedProducts gives, whatever it is grouped with. `jobs`: three words each, the slot of the expert, its first use
    /// and their number, at most usesPerJob; they stay in the host until the program is sent, in the order of their slots, and are also at
    /// `jobsAt`. `usesAt`: for each use the row of `latents` it reads, then for each the row of `outputs` it writes. `hidden` is
    /// room for the hidden values of every use; `latents` and `hidden` are multiples of 4.
    /// `reordered`: as for matmat, the device may order the sums its own way (docs/adr/0128). The bits of a use are then others, which
    /// still depend on nothing it is grouped with. Nothing changes on a device without such products, nor for experts whose activations
    /// are not rounded to FP8 (Device::configureExperts): the others also expect `latents` so rounded.
    void groupedProducts(const float* jobs, std::uint32_t jobCount, Address jobsAt, Address usesAt, std::uint32_t uses, Address latents, std::uint32_t tokens, Address hidden, Address outputs,
                         std::uint32_t places, bool reordered = false) {
        add({.kind = Kind::groupedProducts, .at = {jobsAt, usesAt, latents, hidden, outputs, jobCount, tokens, places}, .count = uses, .from = jobs, .reordered = reordered});
    }
    static constexpr std::uint32_t usesPerJob = 16;
    static constexpr std::uint32_t maxExpertArenas = 256;
    static constexpr std::uint32_t routedScratch(std::uint32_t k) { return maxExpertArenas * (6 + k); }
    /// lm::kernels::mixOutputs of the k outputs of `count` values, with the weights of `chosen`.
    void mixExperts(Address chosen, Address outputs, std::uint32_t k, std::uint32_t count, Address out) { add({.kind = Kind::mixExperts, .at = {chosen, outputs, out, k}, .count = count}); }
    /// The time the device spends from here to the next mark is `part`'s (below parts): Device::partSeconds().
    void mark(std::uint32_t part) { add({.kind = Kind::mark, .count = part}); }
    static constexpr std::uint32_t parts = 8;
    /// The host may have the downloads added so far while the device computes the steps that follow: Device::waitMilestone(). Once in a program.
    void milestone() { add({.kind = Kind::milestone}); }
    /// Float 0 of the working memory becomes a flag: once it is not zero, the steps that follow compute nothing (their
    /// copies, saves and transfers still happen). The program must not write it otherwise, and the host clears it.
    void stopAtFlag() { stopping = true; }
    bool stops() const { return stopping; }

    /// The last `count` steps, all of one kind, share nothing they write: those that go in several passes may then go pass by pass
    /// together, with a wait between two passes rather than between two passes of each. What they compute does not change.
    /// With addresses that move by as much from one to the next, a device may take them all in one dispatch (docs/adr/0167).
    void abreast(std::uint32_t count) {
        if (count > 1) list.at(list.size() - count).abreast = count;
    }

    const std::vector<Step>& steps() const { return list; }
    bool                     empty() const { return list.empty(); }
    void                     clear() {
        list.clear();
        stopping = false;
    }

private:
    void              add(const Step& step) { list.push_back(step); }
    std::vector<Step> list;
    bool              stopping = false;
};

// --- What a program touches ----------------------------------------------------------------------------------------------

/// Floats [begin, end) of the working memory, of a store or of a buffer of the host.
struct Place {
    enum class Space { work, store, host };
    Space         space = Space::work;
    StoreId       store{};
    const float*  host  = nullptr;
    std::uint64_t begin = 0, end = 0;
};

/// What one step reads and writes. What a step writes and then reads for its own use (the partial sums of a norm, the scratch
/// of a selection) is only in `writes`. The weights and constants are not listed: no step writes them.
struct Footprint {
    static constexpr std::size_t most = 8;
    std::array<Place, most>      reads{}, writes{};
    std::size_t                  readCount = 0, writeCount = 0;
    bool                         inPlace = false;   // a range it writes is one it reads

    std::span<const Place> read() const { return std::span(reads).first(readCount); }
    std::span<const Place> written() const { return std::span(writes).first(writeCount); }
};

/// What footprint() needs to know of a device to size the steps of its programs.
struct Geometry {
    struct Matrix {
        std::uint32_t rows = 0, columns = 0;
        bool          sumsMayReorder = false;   // blocks of a GGUF file
    };
    std::function<Matrix(MatrixId)> matrix;
    std::vector<std::uint64_t>      stores;   // floats of each
    std::uint64_t                   workFloats = 0;
    std::uint32_t                   latent = 0, hidden = 0;   // of the experts
};

/// `stopping`: of a program that stops at its flag, whose computing steps all read float 0.
Footprint footprint(const Program::Step& step, const Geometry& geometry, bool stopping);

/// Throws std::runtime_error with the reason when a step cannot run: sizes it does not take, a place outside its buffer, an output over
/// what it reads (but for a step that works in place) or over another of its outputs. For a backend that starts the steps as it goes
/// through them, and so has to refuse a program before its first one.
void verify(const Program::Step& step, const Geometry& geometry, bool stopping);

/// The program as a segment, one node per step: the working memory below `sessionFloats` and the stores are the state of the
/// session, the rest is scratch, and each pointer of an upload or a download is a buffer of the host.
segment::Segment segmentOf(const Program& program, const Geometry& geometry, std::uint64_t sessionFloats);

/// The block formats of a GGUF file that the device multiplies by (lm::kernels::QuantFormat, which this module does not import).
enum class BlockFormat { q8_0, q6_k, q4_k };

/// How large the next block of matrices is: whole, until something says how many bytes are still to come.
struct MatrixRoom {
    static constexpr std::uint64_t unknown = std::numeric_limits<std::uint64_t>::max(), besides = std::uint64_t{64} << 20;   // for the data of the programs
    std::uint64_t left = unknown;

    std::uint64_t block(std::uint64_t whole) const { return left >= whole ? whole : std::min(whole, left + besides); }
    void          add(std::uint64_t bytes) {
        if (left != unknown) left -= std::min(left, bytes);
    }
};

class Device {
protected:
    MatrixRoom expected;

public:
    virtual ~Device() = default;

    /// Bytes of the matrices about to be added. They are kept in blocks of up to 1 GiB: the last one is then no larger than what is left to
    /// add, and a little for the data of the programs. Without this, it is a whole block. More may be added than was said.
    void expectMatrices(std::uint64_t bytes) { expected = {bytes}; }
    /// Copies a row-major BF16 matrix to the device memory. `columns` must be a multiple of 8. A matrix larger than one binding
    /// takes is kept in runs of rows, and its products are the same: only one row has to fit.
    /// Throws std::runtime_error when the device memory is exhausted.
    virtual MatrixId addMatrix(const std::uint16_t* weights, std::size_t rows, std::size_t columns) = 0;
    /// The same for a matrix held as FP8 (lm::kernels::packFp8): rows x columns codes and rows x columns / 32 scale
    /// exponents. `columns` must be a multiple of 32. Its products give the bits of those of the same weights in BF16.
    virtual MatrixId addMatrixFp8(const std::uint8_t* codes, const std::uint8_t* exponents, std::size_t rows, std::size_t columns) = 0;
    /// The same for a matrix held as whole numbers on one byte (lm::kernels::packWhole8), laid out as FP8 is. Its products give the bits of
    /// those of the same numbers in BF16, which holds them all. Only a device that takesWhole8() has them.
    virtual bool     takesWhole8() const { return false; }
    /// Whether Program::rmsNorm() may be `exact`.
    virtual bool     exactNorms() const { return false; }
    /// Whether it has Program::shortlist().
    virtual bool     shortlists() const { return false; }
    virtual MatrixId addMatrixWhole8(const std::int8_t*, const std::uint8_t*, std::size_t, std::size_t) { throw std::runtime_error("this device has no products of whole numbers"); }
    /// The same for a matrix of GGUF blocks, as the file holds them (rows one after the other, `columns` a whole number of blocks). Its
    /// products are those of lm::kernels::matvecQuant up to the order of the sums.
    /// The same with six bits per weight (lm::kernels::packWhole6): a quarter less to read, for other weights than the published ones.
    virtual bool     takesWhole6() const { return false; }
    /// Whether the trunk takes six bits when nobody chose: by default, where a prompt is read with them by matrix units too. It depends on what the
    /// device declares, never on a time, since the answers depend on it (docs/adr/0175, 0204).
    virtual bool     prefersWhole6() const { return takesWhole6() && productRows(3) != 0; }
    virtual MatrixId addMatrixWhole6(const std::uint8_t* /*low*/, const std::uint8_t* /*high*/, const std::uint8_t* /*scales*/, std::size_t, std::size_t) { throw std::runtime_error("this device has no products of whole numbers on six bits"); }
    virtual MatrixId addMatrixBlocks(BlockFormat format, const std::uint8_t* blocks, std::size_t rows, std::size_t columns) = 0;
    /// Runs the products in one submission and waits for their results.
    virtual void run(std::span<const Operation> operations) = 0;

    // --- Programs: steps chained in device memory -------------------------------------------------------------------

    /// Copies constants of the steps of a program (filters, gains, parameters) into the device memory, among the matrices.
    virtual MatrixId addData(const void* data, std::size_t bytes) = 0;
    /// Allocates the working memory of the programs, `floats` floats; once, before the first run(Program). Its content is
    /// whatever the programs write, and stays from one to the next.
    virtual void reserveWorkingMemory(std::size_t floats) = 0;
    /// The most floats that takes.
    virtual std::size_t mostWorkingFloats() const { return UINT32_MAX; }
    /// Allocates a buffer of `floats` floats that save() and restore() use.
    virtual StoreId addStore(std::size_t floats) = 0;
    /// Runs the steps in one submission and waits; the downloads are then in the host: wait(submit(program)).
    virtual void run(const Program& program) = 0;

    /// The same without waiting. The program and what it uploads are read before this returns. The downloads are written by
    /// wait() and by nothing else, so their pointers only have to be valid then. At most four programs with downloads may be left
    /// unwaited: submit() throws beyond, until one is waited for or cancelled.
    virtual execution::Ticket submit(const Program& program) = 0;
    /// Gets a program ready while another one runs, so that submitPrepared() has little left to do before the device starts
    /// (docs/adr/0093). The device keeps the program in `place`, below preparedPlaces, one in each: another prepare() there replaces it, and
    /// submit() leaves it alone.
    /// What it uploads is only read by submitPrepared(): the pointers have to be valid then, and the values written.
    /// A step the device refuses throws in one or the other.
    virtual void prepare(Program program, std::uint32_t place = 0) = 0;
    /// submit() of the program prepare() was given for this place, once. Throws when there is none.
    virtual execution::Ticket submitPrepared(std::uint32_t place = 0) = 0;
    static constexpr std::uint32_t preparedPlaces = 11;
    /// Whether the work of a ticket is over, without waiting. Throws when it failed or was cancelled.
    virtual bool complete(const execution::Ticket& ticket) = 0;
    virtual void wait(const execution::Ticket& ticket)     = 0;
    /// Waits until the program has passed its Program::milestone(), then writes the downloads before it; wait() is still due, and writes the
    /// others. A device that cannot tell waits for the whole program, as for one without a milestone (docs/adr/0159).
    virtual void waitMilestone(const execution::Ticket& ticket) { wait(ticket); }
    /// The results are no longer wanted: they are never written. The work, once started, goes on.
    virtual void cancel(const execution::Ticket& ticket) = 0;

    // --- The vision encoder: matrices that stay in the host, many vectors at a time -----------------------------------
    // Their buffers have fixed sizes, are allocated at the first call and hold until releaseEncoder(). Vectors and queries are cut
    // to fit them, however many; a matrix is not, nor a head: a matrix is at most 64 MiB, and the queries, keys and values of one
    // head 32 MiB together, about twice what the tower of Mistral 5 asks at most. Both throw std::runtime_error beyond, and
    // when the device cannot, its memory being full among other reasons.

    /// y[n] = W x[n] for `count` vectors, as lm::kernels::matmulBf16 up to the order of the sums. `columns` is a multiple of 4.
    virtual void matmul(const std::uint16_t* weights, std::size_t rows, std::size_t columns, const float* x, std::size_t count, float* y) = 0;
    /// Full attention over `count` positions, head by head: q, k, v and out hold count x width floats, a head `headDim` of the
    /// width (a multiple of 4, at most 256). out[i] = sum over j of softmax_j(q_i . k_j / sqrt(headDim)) v_j.
    virtual void attend(const float* q, const float* k, const float* v, std::size_t count, std::size_t width, std::size_t headDim, float* out) = 0;
    /// Gives the buffers of the encoder back to the device.
    virtual void releaseEncoder() = 0;

    // --- Routed experts: a cache of MXFP4 experts in device memory --------------------------------------------------

    /// Reserves `slots` expert slots (fewer when the memory runs out; see expertSlots()). An expert is two MXFP4
    /// matrices: hidden x latent then latent x hidden, with the clamped squared-ReLU activation in between.
    /// `quantize`: round the activation entering the second matrix to FP8, as the model was trained.
    /// `integer`: W4A8 products (both activations quantised to int8 on the device, `quantize` then plays no part); only
    /// when integerDotProduct() is true.
    virtual void          configureExperts(std::size_t latent, std::size_t hidden, float clampScale, bool quantize, std::uint32_t slots, bool integer = false) = 0;
    /// True when the driver exposes packed integer dot products in compute shaders, accelerated or not.
    virtual bool          integerDotProduct() const = 0;
    /// True when a matmat step of several tokens reads the weights once for all of them. The bits are those of matvec either way.
    virtual bool          productTiles() const = 0;
    /// The fewest tokens of a matmat that this device computes on tiles, for BF16 or FP8 rows; 0: never. A device measures it or
    /// knows it, and it is at least Program::tilesFrom for the room to be there.
    virtual std::uint32_t tilesFrom(bool /*fp8*/) const { return 0; }
    /// True when the products of a matmat step that asks for `reordered` have an arithmetic of their own on this device, so that every
    /// token of a prompt has to go through them for its answer not to depend on how it was cut.
    virtual bool          reorderedProducts() const { return false; }
    /// What decided of them where they are cooperative matrices: the seconds of the same products by them and by the faster of the other ways
    /// (docs/adr/0182). 0: not timed.
    virtual std::pair<double, double> matricesMeasured() const { return {}; }
    /// Whether a program can compute a float expert of these sizes for several tokens at once (Program::groupedProducts).
    virtual bool          groupedExperts(std::size_t, std::size_t) const { return false; }
    /// Whether the reordered groupedProducts() can also decode the weights several at a time: the same bits, faster or slower with the device
    /// (docs/adr/0164; the name is of the time of pairs, docs/adr/0140). Known after configureExperts().
    virtual bool          canPairExperts() const { return false; }
    /// Has them do so, where they can, in the programs recorded from now on. They do until told not to.
    virtual void          pairExperts(bool) {}
    virtual bool          pairsExperts() const { return false; }
    /// Whether the recurrence of a GDP mixer (Program::gdpRecur) can be spread over whole subgroups: other bits, much faster where a card is large
    /// (docs/adr/0108). It is, where the shapes allow it, until told not to.
    virtual bool          canSpreadRecurrence() const { return false; }
    /// Has the programs recorded from now on do so or not. The choice holds for the states it computes: never between two tokens of a text.
    virtual void          spreadRecurrence(bool) {}
    virtual bool          spreadsRecurrence() const { return false; }
    /// The rows that a workgroup of the reordered matmat() computes together, for a matrix of BF16 (0), of FP8 (1) of whole numbers on a byte (2)
    /// or on six bits (3) that has as many: what the device was measured to do faster, the same bits either way (docs/adr/0162). 0: no such products.
    virtual std::uint32_t productRows(int) const { return 0; }
    /// Has them take the most rows, or the fewest, in the programs recorded from now on, whatever was measured.
    virtual void          tallProducts(bool) {}
    /// The most tokens that such a workgroup takes together, 32 or 64, for the formats of productRows(): measured and identical in the same way
    /// (docs/adr/0196). 0: no such products.
    virtual std::uint32_t productTokens(int) const { return 0; }
    /// Has them take the most tokens, or the fewest, in the programs recorded from now on, whatever was measured.
    virtual void          wideProducts(bool) {}
    /// How many attentions side by side (Program::sparseAttend) it takes for the device to weigh their values for four heads at a time: the same bits,
    /// faster when enough of them fill the device (docs/adr/0166). 0: it has no such way.
    virtual std::uint32_t fourHeadsFrom() const { return 0; }
    /// Sets it for the programs recorded from now on; UINT32_MAX: never.
    virtual void          weighFourHeadsFrom(std::uint32_t) {}
    /// Whether its sparse attention can hold fewer registers, or load more at once: the same bits, and the device decides which is faster (docs/adr/0193).
    virtual bool          canHoldFewer() const { return false; }
    /// Sets it for the programs recorded from now on.
    virtual void          holdFewer(bool) {}
    virtual bool          holdsFewer() const { return false; }
    /// How many tokens side by side (Program::indexerScores) it takes for the device to score positions for 64 of them at once, their keys read once:
    /// the same bits, faster when enough tokens share a key (docs/adr/0177). 0: it has no such way.
    virtual std::uint32_t sharedKeysFrom() const { return 0; }
    /// Sets it for the programs recorded from now on; UINT32_MAX: never.
    virtual void          shareKeysFrom(std::uint32_t) {}
    /// Whether a program can compute experts its router did not choose (Program::route, `imposed`).
    virtual bool          imposesRoutes() const { return false; }
    virtual std::uint32_t expertSlots() const = 0;
    /// Copies experts into slots, in one transfer. Each expert is given as its four tensors.
    struct ExpertUpload {
        std::uint32_t       slot;
        const std::uint8_t *w1, *scale1, *w2, *scale2;
    };
    virtual void storeExperts(std::span<const ExpertUpload> uploads) = 0;
    /// `count` blocks of `bytes` each of host memory the driver allocates: storeExperts() sends an expert whose four tensors follow one
    /// another there without the copy into the transfer buffer. The memory cannot be paged out, holds as long as the device, and a
    /// direct read into it may fail. Empty, and nothing held, when the device has none to give; asked for once, after configureExperts().
    virtual std::vector<std::uint8_t*> hostBlocks(std::size_t /*bytes*/, std::size_t /*count*/) { return {}; }
    /// Gives that memory back, with the slots hostSlot() made of it. No program that reads it may be used after.
    virtual void releaseHostBlocks() {}
    /// The slot by which the products of the experts (Program::routedProducts, submitExperts) read an expert from `block`, one of those
    /// hostBlocks() gave, over the link and without a copy in device memory (docs/adr/0101). storeExperts() does not take it.
    /// noSlot when the device cannot. The four tensors must be there, one after the other, before the submission.
    virtual std::uint32_t hostSlot(const std::uint8_t* /*block*/) const { return noSlot; }
    /// Experts that the device can hold for a moment beside its cache, once it reads blocks of the host: room of its own memory.
    static constexpr std::uint32_t passingExperts = 32;
    /// The same beside a cache of `slots`, for a device that also keeps there the experts it reads on their way (keptExperts()).
    virtual std::uint32_t passingBeside(std::uint64_t /*slots*/) const { return passingExperts; }
    static constexpr std::uint32_t noSlot = UINT32_MAX;
    /// The expert of `block` goes to `slot`, and that of the slot to the block, in this order for exchanges that share a slot. Waits for
    /// them. Only for blocks that have a hostSlot().
    struct ExpertExchange {
        std::uint32_t slot;
        std::uint8_t* block;
    };
    virtual void exchangeExperts(std::span<const ExpertExchange> /*exchanges*/) { throw std::runtime_error("this device exchanges no expert with the host"); }
    /// An expert that the last programs read in the host and kept at `kept` goes to `slot`; what the slot held goes to `block`, if any.
    struct KeptExpert {
        std::uint32_t kept, slot;
        std::uint8_t* block;
    };
    /// Does not wait for the copies: whatever the device does next comes after them, and the host calls awaitKept() before it touches a block.
    virtual void keepExperts(std::span<const KeptExpert> /*experts*/) { throw std::runtime_error("this device keeps no expert it reads in the host"); }
    virtual void awaitKept() {}
    /// Copies the experts of blocks that have a hostSlot() into slots, beside the programs that run: no program may use those slots until
    /// awaitExperts(), nor anything write the blocks. Only for a device with bringsExperts(), which says whether it has queues for that.
    struct ExpertBrought {
        std::uint32_t       slot;
        const std::uint8_t* block;
    };
    virtual bool bringsExperts() const { return false; }
    /// Those queues are engines that only copy: they fill the link while the programs compute (docs/adr/0134).
    virtual bool copyEngines() const { return false; }
    /// Whether threads of the processor may write experts into the slots beside those queues, as shareCopies() will tell (docs/adr/0220).
    virtual bool mayShareCopies() const { return false; }
    /// The slots bringExperts() is going to take, once hostBlocks() gave the blocks and while no program runs: whether threads take half of its copies
    /// from now on, which they do where that is faster while the device computes.
    virtual bool shareCopies(std::uint32_t /*first*/, std::uint32_t /*count*/) { return false; }
    virtual bool sharesCopies() const { return false; }
    /// `more`: beside those of the call before, which the host does not wait for; a third call does (docs/adr/0168).
    virtual void bringExperts(std::span<const ExpertBrought> /*experts*/, bool /*more*/ = false) { throw std::runtime_error("this device copies no expert beside its programs"); }
    virtual void awaitExperts() {}
    /// How many experts of the host a token may keep on its way (Program::routedProducts); 0: the device cannot.
    virtual std::uint32_t keptExperts() const { return 0; }
    /// Whether threads of the processor copy those there while the device computes something else, rather than the device reading them.
    virtual bool carriesExperts() const { return false; }
    /// Where the four tensors of a slot can be written by the processor, or read from a file, one after the other as ExpertUpload gives
    /// them; empty when only storeExperts() reaches the slot. Nothing submitted may use the slot until they are.
    /// Slots follow one another without padding: they start on a page when their size is a whole number of pages, as that of Mistral 5 is. A
    /// reader that needs an alignment checks the address.
    virtual std::span<std::uint8_t> expertDestination(std::uint32_t /*slot*/) { return {}; }
    /// Starts the evaluation of the experts in `slots` on `latent` (already quantised when the model asks for it)
    /// and returns at once; collectExperts() waits and gives one output of `latent` floats per slot, in order.
    /// Between the two, run() may be called: the experts share nothing with the products.
    virtual execution::Ticket submitExperts(std::span<const std::uint32_t> slots, const float* latent) = 0;
    virtual void collectExperts(float* outputs) = 0;

    /// Seconds the last program spent in each part it marked, from the clock of the device (zeros without one).
    virtual std::array<double, Program::parts> partSeconds() const = 0;
    /// What the submissions of this device have cost the host since it was opened. The idle time that precedes the next
    /// submission is not counted, so that what two calls differ by holds none from before the first.
    virtual timeline::DeviceActivity activity() = 0;

    /// The sizes of what the programs run on, as they are now.
    virtual Geometry geometry() const = 0;

    virtual std::uint64_t allocatedBytes() const = 0;
    /// In how many pieces of memory the experts it reaches are, those of the host included: a program goes through them all at each layer
    /// (docs/adr/0141). 0: it does not say.
    virtual std::uint32_t expertPieces() const { return 0; }
    /// Rows of a BF16, FP8 or MXFP4 matrix that one workgroup computes, one after the other.
    virtual std::uint32_t rowsPerGroup() const = 0;
    /// Pipelines it has made so far: all that it may run from its opening, or those that ran when LOCALMIND_LATE_PIPELINES is set
    /// (docs/adr/0185). 0: it does not say.
    virtual std::size_t pipelinesMade() const { return 0; }
    virtual std::string   name() const           = 0;
};

/// How the mapped memory shared with the device is kept in step: by the memory itself where it is coherent, or by an explicit
/// flush and invalidate of whole atoms, which memory that is not coherent needs. `flushed` does them even on coherent memory, so
/// that the path is tested on adapters that only offer that.
enum class HostMemory { asFound, flushed };

/// The partial sums of that many rows fill the 16 KiB of shared memory every Vulkan device has.
inline constexpr std::uint32_t maxRowsPerGroup = 64;

/// Opens the adapter of that Vulkan index (see lm.hw); throws std::runtime_error with the reason when it cannot.
/// `bindingRange`, when not zero, lowers the bytes one binding of the weights or of the working memory may take below what the
/// adapter reports, for the tests of adapters that bind little. `rowsPerGroup`, from 1 to maxRowsPerGroup, is the rows of a matrix one
/// workgroup computes (0: what LocalMind chooses): few keep more of a large card busy, many read less memory at a time. Every
/// count below 64 gives the same bits; at 64 the invocations share the columns another way, and the last bits differ (docs/adr/0083).
/// `showCopyEngines` asks the driver for the engines that only copy where it hides them (hw::hidesCopyEngines()).
std::unique_ptr<Device> open(int vulkanIndex, std::uint64_t bindingRange = 0, HostMemory hostMemory = HostMemory::asFound, std::uint32_t rowsPerGroup = 0, bool showCopyEngines = false);
/// Opens the device of that index of lm::hip::runtime(); throws std::runtime_error with the reason when it cannot. The host memory it
/// shares is always coherent, and an address has 64 bits there: neither HostMemory nor a binding range applies.
std::unique_ptr<Device> openHip(int hipIndex);
/// The same with the device of that index of lm::cuda::runtime().
std::unique_ptr<Device> openCuda(int cudaIndex);
/// The same with the device of that index of lm::metal::runtime().
/// `shareExperts`: the processor writes the experts in place, where the device computes them, rather than staging a copy for the device
/// (docs/adr/0074).
std::unique_ptr<Device> openMetal(int metalIndex, bool shareExperts = true);
/// The same with the adapter of that index of lm::d3d12::runtime().
std::unique_ptr<Device> openD3d12(int d3d12Index);
/// The API a device is driven by.
enum class Api { vulkan, hip, metal, cuda, d3d12 };
/// "vulkan", "hip", "metal", "cuda" or "d3d12", as the settings, the engines and the reports write it.
std::string_view nameOf(Api api);
/// The API of that name; Vulkan for any other.
Api apiNamed(std::string_view name);
/// The APIs beside Vulkan whose runtime, on this machine, shows the adapter of that Vulkan index to kernels LocalMind has. It opens the
/// runtimes LocalMind was built with, which takes up to a second the first time.
std::vector<Api> nativeApis(int vulkanIndex);
/// What drives this adapter when nobody chose: Metal where its kernels support the chip (docs/adr/0192), CUDA where its driver shows the card
/// (docs/adr/0206), otherwise Vulkan. `drafts`: the plan has the device judge the drafter's tokens, which Vulkan alone does.
Api preferredApi(int vulkanIndex, bool drafts = false);
/// Products of a matrix on this adapter, one submission after the other, to measure its links beside (hw::benchGpuTransfer). It has its own
/// logical device and its own matrix of 32 MiB. Without a device to open, it gives up and nothing is measured beside it.
hw::BackgroundLoad deviceLoad(int vulkanIndex);

/// What openWith() gave: the device, the API it runs on, and why it is not the one asked for (in French; empty when it is).
struct Opened {
    std::unique_ptr<Device> device;
    Api                     api = Api::vulkan;
    std::string             instead;
};
/// Opens the adapter of that Vulkan index through the API asked for. HIP and CUDA drive the card at the same place of the machine, Metal the
/// device of the same name, Direct3D 12 the adapter of the same LUID and node; when they cannot (LocalMind built without them, no runtime, a card they do not take, kernels that do not
/// compile), Vulkan does, and `instead` says why. `rowsPerGroup` and `showCopyEngines` are those of open(): the others have their own (lm::streams::Traits).
Opened openWith(Api wanted, int vulkanIndex, HostMemory hostMemory = HostMemory::asFound, std::uint32_t rowsPerGroup = 0, bool showCopyEngines = false);

/// True when LocalMind was built with the GPU engine.
bool available();

}   // namespace lm::compute
