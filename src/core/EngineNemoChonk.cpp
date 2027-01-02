// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Mistral 5 (NemoChonk) engine: the reference forward pass on the CPU, with the GPU products, the expert cache and the drafter of multi-token prediction.
// Thread: single (one generation at a time, several conversations held), with a helper thread for the experts started ahead of a mixer; the kernels use their own pool | Alloc: heap-init (state, caches and arenas at load)
// LLM: The CPU, token-by-token path is the reference (docs/adr/0004): change the arithmetic only with the bit-for-bit scenarios; the model is described in docs/spec

// The model, as its checkpoint and Mistral's reference implementation define it (docs/spec):
//   - three residual streams; every sublayer reads a learned mix of them through an RMSNorm and writes its output
//     back with a learned gain and retention per stream;
//   - 40 blocks, each a mixer followed by at most one feed-forward. 32 mixers are "GDP" linear attention (a
//     recurrent associative memory per head, three delta-rule writes per token), 8 are sparse attention (16 query
//     heads over one shared key/value head, restricted to the 2048 positions an indexer scores highest);
//   - 28 feed-forwards are latent mixtures of experts: the router and the 10 routed experts (of 512, MXFP4) read
//     the block input - before the mixer - projected to 768 dimensions; a shared expert reads the mixer output;
//   - a drafter (one sparse attention block with its own experts, one residual stream) proposes the next tokens from the
//     trunk's last hidden states, for multi-token prediction;
//   - FP8 (E4M3) is part of the model: the activations entering the matrices that carry scales, the attention
//     cache and the indexer are rounded to it, as during training.
module;
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <optional>
#include <thread>
#include <mutex>
#include <exception>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <span>
#include <memory>
#include <numeric>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
module lm.engine;
import lm.compute;
import lm.execution;
import lm.expertcache;
import lm.insight;
import lm.routes;
import lm.experts;
import lm.reads;
import lm.io;
import lm.json;
import lm.kernels;
import lm.layout;
import lm.hw;
import lm.model;
import lm.scratch;
import lm.tokenizer;
import lm.image;
import lm.timeline;
import lm.vision;
import lm.trials;
import lm.util;

namespace lm::engine {

namespace {

    using kernels::bf16ToFloat;
    using kernels::roundBf16;
    using io::MappedFile;

    struct Timer {
        explicit Timer(double& total) : total(total), start(std::chrono::steady_clock::now()) {}
        ~Timer() { total += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); }
        double&                               total;
        std::chrono::steady_clock::time_point start;
    };

    // --- Model description ------------------------------------------------------------------------------------------

    constexpr std::size_t streams = kernels::residualStreams;

    /// A matrix of the trunk, row-major. `scaled`: the checkpoint carries FP8 block scales for it, so its input
    /// activation is quantised (MXFP8) and its weights are held rounded to FP8: `codes` and `exponents`, one byte per
    /// weight (kernels::packFp8), or `data` in BF16 without LoadOptions::packedTrunk. Without scales: BF16 in `data`.
    struct Matrix {
        const std::uint16_t* data = nullptr;
        std::size_t          rows = 0, columns = 0;
        bool                 scaled = false;
        compute::MatrixId    onDevice;   // valid when the device holds a copy
        const std::uint8_t * codes = nullptr, *exponents = nullptr;
        bool                 packed() const { return codes != nullptr; }
        /// Bytes its weights take, in memory or on the device.
        std::uint64_t bytes() const { return packed() ? std::uint64_t{rows} * (columns + columns / 32) : std::uint64_t{rows} * columns * 2; }
    };

    /// One product y = W x of a batch.
    struct Product {
        const Matrix* matrix;
        const float*  x;
        float*        y;
    };

    /// What a sublayer reads of the residual: its streams mixed by these factors, then the RMSNorm of this gain.
    struct Read {
        float                factors[streams]{};
        const std::uint16_t* gain = nullptr;
        compute::MatrixId    onDevice;   // the gain, for the programs
    };

    /// What it writes back in each stream: retention x stream + factor x update.
    struct Write {
        float factors[streams]{}, retention[streams]{};
    };

    /// One sublayer of a block, as the checkpoint wires it (docs/adr/0088): made when the model is loaded, then only read. The paths
    /// through a block (NemoChonk::runBlock on the host) follow the list and leave what is particular to a kind to its kernel.
    struct Sublayer {
        enum class Kind : std::uint8_t { linearAttention, sparseAttention, routedExperts, feedForward };
        enum class State : std::uint8_t { none, recurrent, cache };   // what it keeps from a token to the next
        Kind                 kind  = Kind::feedForward;
        State                state = State::none;
        std::size_t          after = 0;   // the writes of its block that its read sees: it can start as soon as they are done
        Read                 read;
        std::optional<Write> write;   // none: its output joins the update of the sublayer that follows
    };

    struct Expert {
        const std::uint8_t *w1 = nullptr, *s1 = nullptr, *w2 = nullptr, *s2 = nullptr;
    };

    /// What a program does for a block, one move after the other: read the residual for a sublayer, run its kernel, add an output to the
    /// update of the sublayer that follows, write an update back. Made from the list of the sublayers (movesOf()).
    struct Move {
        enum class Kind : std::uint8_t { read, compute, join, write };
        Kind        kind     = Kind::read;
        std::size_t sublayer = 0;   // its place in the list
        std::size_t into     = 0;   // of a join: the sublayer whose update receives the output
    };

    struct Block {
        static constexpr std::size_t mostSublayers = 3;
        std::vector<Sublayer> sublayers;   // the mixer, then the routed experts if any, then the feed-forward or the shared expert if any
        int  moeIndex        = -1;   // of a mixture of experts of the trunk; -1: none, or the drafter's (whose experts are apart from those of the trunk)
        bool drafter         = false;

        const Sublayer* find(Sublayer::Kind kind) const {
            const auto at = std::ranges::find(sublayers, kind, &Sublayer::kind);
            return at == sublayers.end() ? nullptr : &*at;
        }
        Sublayer*       find(Sublayer::Kind kind) { return const_cast<Sublayer*>(std::as_const(*this).find(kind)); }
        bool            recurrent() const { return sublayers.front().state == Sublayer::State::recurrent; }
        bool            mixture() const { return find(Sublayer::Kind::routedExperts) != nullptr; }

        /// `early`: the experts right after what they read, before the mixer (docs/adr/0080); else each sublayer at its turn.
        std::vector<Move>    movesEarly, movesInTurn;
        compute::MatrixId    latentGain, biases;   // on the device, for tokenOnDevice()
        // GDP
        Matrix               wq, wk, wv, woGate, wo, wDecay, wBeta;
        const std::uint16_t *convQ = nullptr, *convK = nullptr, *convV = nullptr, *outputNorm = nullptr;
        std::vector<float>   aLog, dtBias;
        std::vector<float>   memory;      // S[head][value][key], FP32
        std::vector<float>   convState;   // [channel][3]: the last three raw projections, oldest first
        // GDP on the device (NemoChonk::placeMixers): its state is in the working memory, memory then convState from stateAt, and
        // the two vectors above stay empty.
        bool                 onDevice = false;
        compute::Address     stateAt  = 0;
        compute::MatrixId    convFilters, gains, decayParameters;
        // Feed-forward on the device: the residual streams go there from the mixer's write to the sublayer's.
        bool                 feedForwardOnDevice = false;
        // Sparse attention on the device: its cache there mirrors the host's, the first `deviceRows` rows of which it holds.
        bool                 cacheOnDevice = false;
        std::size_t          deviceRows    = 0;
        compute::CacheAt     keysAt, valuesAt, indexAt;
        compute::MatrixId    indexKeyNorm, indexQueryNorm;   // gains then biases
        // Sparse attention (wq, wk, wv, wo shared with the fields above)
        Matrix               indexQuery, indexKey, indexHeadWeights;
        const std::uint16_t *indexKeyNormGain = nullptr, *indexKeyNormBias = nullptr, *indexQueryNormGain = nullptr, *indexQueryNormBias = nullptr;
        kernels::QuantizedRows keys, values, indexKeys;   // one row per position, FP8 with the scales of the model's cache

        Matrix               w1, w2;   // dense feed-forward, or the shared expert
        const std::uint16_t* latentNorm = nullptr;
        Matrix               gate, down, up;
        const float*         routerBias = nullptr;
        std::vector<Expert>          experts;
        std::vector<experts::Extent> extents;   // where the store reads each one; empty: they cannot be read in one piece
    };

    struct Geometry {
        std::size_t dim = 0, vocabulary = 0;
        // GDP
        std::size_t heads = 0, keyDim = 0, valueDim = 0, updates = 0, convWidth = 0;
        // Sparse attention
        std::size_t queryHeads = 0, headDim = 0, topK = 0, indexHeads = 0, indexDim = 0, maxPositions = 0;
        // Mixture of experts
        std::size_t experts = 0, expertsPerToken = 0, latent = 0, expertHidden = 0;
        float       routedScale = 1, clampScale = 16, normEpsilon = 1e-5F, indexEpsilon = 1e-6F, maxForget = 0.1F;
        bool        biasOnScores = true;
    };

    /// Multi-token prediction (docs/spec, F): one block of the trunk's kind without the wide residual, fed by the embedding of
    /// the token that follows a position and the trunk's hidden state at it. Its attention cache holds one row per position
    /// whose following token is known, one fewer than the tokens fed.
    struct Drafter {
        const std::uint16_t *embeddingNorm = nullptr, *hiddenNorm = nullptr, *norm = nullptr;
        Matrix               input;
        Block                block;
        std::vector<float>   hidden;   // the trunk's at the last token fed, not in the cache yet
        std::optional<std::int32_t> cachedFor;   // the token its last row was written for, ahead of the trunk that has not read it
        /// The inputs of the rows its cache still lacks, after those it has: the next proposal computes them in its program (docs/adr/0158). None while `cachedFor` is set.
        std::vector<float>   waiting;
        // On the device: a proposal is one program, with every expert of the block in slots of its own.
        bool                 onDevice = false;
        std::vector<float>   slots;    // of its experts, as route() reads them
        compute::MatrixId    lastNorm, embeddingGain, hiddenGain, readoutGain;   // the last: of the trunk's hidden state
        std::uint32_t        vocabulary = 0;   // the tokens it proposes there: the first ids, which are those of the most common ones
    };

    class NemoChonk final : public Engine {
    public:
        NemoChonk(const model::ModelInfo& info, const LoadOptions& options, const std::function<void(double, const std::string&)>& progress);

        void                      reset() override {
            clearState();
            snapshots.clear();   // forgets the conversation and what was kept of the others
            left.clear();
        }
        void                      clearState();
        const std::vector<float>* forward(std::int32_t token, bool wantLogits) override;
        std::uint64_t             position() const override { return fed.size(); }
        std::span<const float>    lastLogits() const override { return logits; }
        void                      setTimeline(timeline::Timeline* to) override { probe.attach(to); }
        timeline::DeviceActivity  deviceActivity() override { return device ? device->activity() : timeline::DeviceActivity{}; }
        void                      setRouteRecorder(routes::Recorder* to) override;
        void                      setFixedRoutes(routes::FixedRoutes* to) override;
        void                      setProbe(insight::Probe* to) override;
        std::vector<std::vector<Guess>> readStates(std::span<const float> states, std::size_t top) override;
        void                      restartCaches() override;
        bool                      acceptsImages() const override { return seesImages; }
        std::vector<std::int32_t> draft(std::int32_t next) override;
        std::vector<std::vector<float>> forwardMany(std::span<const std::int32_t> tokens) override;
        void                            rollBack(std::size_t kept) override;
        std::size_t                mostConversations() const override { return 4; }
        std::optional<std::size_t> openConversation() override;
        void                       useConversation(std::size_t number) override;
        void                       closeConversation(std::size_t number) override;
        bool                       forwardTogether(std::span<const Feeding> feedings, std::vector<std::vector<float>>& after) override;
        void                       rollBackOf(std::size_t number, std::size_t kept) override;
        void                      setPromptChunk(std::size_t tokens) override { promptChunk = tokens; }
        /// Tokens of a prompt read together: as asked, or what suits the way its experts are computed.
        std::size_t               chunkOfPrompt(bool byGroups) const { return promptChunk != 0 ? promptChunk : byGroups ? groupedChunk : settings::usualPromptChunk; }
        Stats                     generate(const std::vector<ChatMessage>& messages, const SamplingOptions& options, const std::function<bool(const TokenEvent&)>& onToken) override;
        const Tokenizer&          tokenizer() const override { return *tokens; }
        Stats                     stats() const override { return withMemory(counters); }
        std::uint64_t             contextWindow() const override { return g.maxPositions; }
        Json                      description() const override {
            return Json::object()
                .set("backend", !device ? std::string("cpu") : std::string(compute::nameOf(deviceApi)))
                .set("device", device ? device->name() : std::string("CPU"))
                .set("deviceFallback", deviceFallback)
                .set("rowsPerGroup", device ? device->rowsPerGroup() : 0)
                .set("pairedExperts", device && device->pairsExperts())
                .set("copyEngines", device && device->copyEngines())
                .set("cachePositions", attentionsOnDevice > 0 ? deviceCapacity : 0)
                .set("wholeTrunk", wholeTrunk && device && device->takesWhole8())
                .set("sixBitTrunk", roundsToSixBits())
                .set("promptProductRows", Json::object().set("bf16", device ? device->productRows(0) : 0U).set("fp8", device ? device->productRows(1) : 0U).set("whole", device ? device->productRows(2) : 0U).set("whole6", device && device->takesWhole6() ? device->productRows(3) : 0U))
                .set("promptProductTokens", Json::object().set("bf16", device ? device->productTokens(0) : 0U).set("fp8", device ? device->productTokens(1) : 0U).set("whole", device ? device->productTokens(2) : 0U).set("whole6", device && device->takesWhole6() ? device->productTokens(3) : 0U))
                .set("vramBytes", device ? device->allocatedBytes() : 0)
                .set("matricesOnDevice", matricesOnDevice)
                .set("mixersOnDevice", static_cast<std::uint64_t>(mixersOnDevice))
                .set("feedForwardsOnDevice", static_cast<std::uint64_t>(feedForwardsOnDevice))
                .set("attentionsOnDevice", static_cast<std::uint64_t>(attentionsOnDevice))
                .set("wholeTokenOnDevice", tokenPrograms)
                .set("matrixBytes", matrixBytesOnDevice)
                .set("expertSlots", static_cast<std::uint64_t>(cache.slots()))
                .set("expertPieces", device ? device->expertPieces() : 0)
                .set("expertsTotal", static_cast<std::uint64_t>(usage.size() * g.experts))
                .set("expertArenaSlots", store ? static_cast<std::uint64_t>(store->capacity()) : 0)
                .set("expertArenaFromDriver", store && store->inGivenMemory())
                .set("carriesExperts", device && device->carriesExperts())
                .set("keepsReadExperts", keepsRead)
                .set("placesOfReadExperts", keepsRead ? device->keptExperts() : 0U)
                .set("missingExperts", missingExpertsNames[static_cast<std::size_t>(missingExperts)])
                .set("pairedExpertsMeasured", Json::object().set("pairsSeconds", decodedByPairs).set("oneByOneSeconds", decodedOneByOne))
                .set("fourHeadsFrom", device && device->fourHeadsFrom() != UINT32_MAX ? device->fourHeadsFrom() : 0U)
                .set("sharedKeysFrom", device && device->sharedKeysFrom() != UINT32_MAX ? device->sharedKeysFrom() : 0U)
                .set("attentionHoldsFewer", device && device->holdsFewer())
                .set("attentionMeasured", attentionTimes)
                .set("cooperativeMatrices", device && device->reorderedProducts())
                .set("matricesMeasured", Json::object().set("matrixSeconds", device ? device->matricesMeasured().first : 0.0).set("otherSeconds", device ? device->matricesMeasured().second : 0.0))
                .set("wideRecurrence", device && device->spreadsRecurrence())
                .set("recurrenceMeasured", Json::object().set("wideSeconds", recurredWide).set("rowByRowSeconds", recurredByRow))
                .set("missingExpertsMeasured", Json::object().set("processorSeconds", missedByProcessor).set("linkSeconds", missedOverLink))
                .set("promptChunk", static_cast<std::uint64_t>(chunkOfPrompt(groups())))
                .set("pieceBeside", static_cast<std::uint64_t>(pieceBeside))
                .set("landingExperts", landing.size())
                .set("groupedTokens", static_cast<std::uint64_t>(groups() ? groupedTokens : 0))
                .set("threads", kernels::threads())
                .set("integerExperts", integerExperts)
                .set("integerKernel", integerExperts ? kernels::integerPathName(kernels::integerPath()) : "")
                .set("drafter", drafter != nullptr)
                .set("drafterOnDevice", drafter != nullptr && !drafter->slots.empty());
        }
        const std::vector<std::vector<std::uint32_t>>& expertUsage() const override { return usage; }
        bool                                           warm(std::size_t experts) override;

    private:
        const model::Tensor& tensor(const std::string& name) const;
        bool                 has(const std::string& name) const { return byName.contains(name); }
        const std::uint8_t*  bytes(const std::string& name) const;
        /// The mapped bytes of a tensor, checked to be all in its file, on an address a multiple of `alignment` (else a copy).
        const std::uint8_t*  view(const model::Tensor& t, std::size_t alignment) const;
        const std::uint16_t* vector16(const std::string& name, std::size_t count) const;
        Matrix               matrix(const std::string& prefix);
        std::vector<float>   floats(const std::string& name) const;
        /// The read and the write that a sublayer is wired with, its norm being `norm`.
        std::pair<Read, Write> connection(const std::string& prefix, const std::string& norm) const;
        void                 loadSparseAttention(Block& b, const std::string& attention, bool fp8Cache);
        void                 loadExperts(Block& b, const std::string& ffn);
        void                 loadDrafter(const Json& parameters);
        /// Puts the routed experts of the trunk behind an arena filled by direct reads.
        void                 openStore(const model::ModelInfo& info, std::uint64_t arenaBytes, bool forDevice, std::uint64_t reachable);
        /// Asks the driver for the blocks where the experts of a prompt land, for an arena of `arenaBytes` still to be opened that the device will
        /// not read, and returns what they take of it. None where the processor computes an expert sooner than the link brings it, or where the
        /// machine has too little memory: they cannot be paged out, as the arena can.
        std::uint64_t        openLanding(MissingExperts asked, std::uint64_t arenaBytes, std::uint64_t reachable);
        void                 closeLanding();
        /// Settles where the experts the device lacks are computed: as asked where it can be, else as measured here.
        void                 settleMissingExperts(MissingExperts asked);
        /// Seconds that `count` experts take, the processor computing them with the stop of a program, and the device reading them in the arena.
        std::pair<double, double> timeMissingExperts(std::size_t count);
        /// Whether the experts of a prompt are decoded by pairs: as asked, or the faster way on this device (docs/adr/0140).
        void                      settlePairedExperts(std::optional<bool> asked);
        /// Times the attention of a prompt with its values weighed for one head and for four, and sets from how many tokens four are faster (docs/adr/0171).
        void                      settleAttention();
        /// Has the device spread the recurrence over its subgroups, or not: where the choice is open, by a measurement.
        void                      settleRecurrence(int adapter);
        /// From how many tokens side by side a way of the device that only pays when they fill it is the faster one, halved from `most` while it wins;
        /// `record` appends their steps, `from` sets the threshold of the device, left at what was found.
        template <class Record, class From>
        std::uint32_t             fewestTokens(std::uint32_t most, std::uint32_t least, const char* step, const Record& record, const From& from);
        /// Seconds the grouped products of many experts take by pairs, then one weight at a time; 0 and 0 without room for them.
        std::pair<double, double> timePairedExperts();
        /// The four tensors of an expert, at `base`: the start of its first one, in the mapped file or in the arena.
        Expert               expertAt(const std::uint8_t* base) const;
        /// Says that the storage failed the engine; called on the thread of the engine, never in a kernel worker.
        static void          checkRead(bool lost) {
            if (lost) throw std::runtime_error("cannot read the routed experts from the weight files");
        }
        experts::Store::Heat heat() const;
        /// How much an expert is worth keeping in a cache: what the saved profile gives it and what this session asked of it.
        std::uint64_t        worth(std::size_t key) const { return (prior.empty() ? 0 : prior[key]) + std::uint64_t{usage[key / g.experts][key % g.experts]} + (recent.empty() ? 0 : recent[key]); }
        /// The saved profile, scaled to the weight of a couple of hundred tokens, so that a new workload soon overtakes it.
        void                 seedProfile(const std::vector<float>& profile);
        /// The experts warm() brings in, the most used of the saved profile first: as many as the caches hold. Those
        /// it does not name come too when the device reads what it lacks in an arena with room for all.
        void                 rankExperts(const std::vector<float>& profile);
        /// Experts of the ranking, and whether each is for the device.
        struct Filling {
            std::vector<std::uint32_t> keys;
            std::vector<bool>          forDevice;
        };
        Filling              nextFilling(std::size_t experts);
        /// Reads them, those that are not there yet, and puts in the cache those that are for the device.
        void                 fill(const Filling& filling);
        /// Whether a request goes on with what warm() has not brought in yet: where every expert has a place, an expert
        /// that is not there yet stops a pass until the storage gives it (docs/adr/0169).
        bool                 fillsForRequests() const;
        /// Before the prompt: what the device holds, all at once rather than one miss after another.
        void                 fillDevice(const std::function<bool()>& cancelled);
        /// Between two passes: up to two times `experts` more, without ever waiting for the storage. False when nothing is left or on its way.
        bool                 fillBeside(std::size_t experts);
        /// Asks the storage for more of what the caches are to hold, by batches of `experts`, until `batches` of them are on their way.
        void                 askAhead(std::size_t experts, std::size_t batches);
        /// Waits for what is on its way: an expert being read keeps its place in the store, whatever is decided meanwhile.
        void                 settleFillings();
        void                 forgetCachedExperts();
        /// Starts the figures of a generation over, those of the store included.
        void                 resetCounters();
        void                 countStorageReads();
        std::uint64_t        bytesPerExpert() const { return g.expertHidden * g.latent + g.expertHidden * g.latent / 16; }
        /// The sparse attention blocks, whose caches grow with the context: those of the trunk, then the drafter's.
        std::vector<Block*>  cachedBlocks();

        /// Runs products together: those whose matrix is on the device go in one submission, the others on the CPU.
        void products(std::initializer_list<Product> batch);
        /// Products of `count` inputs at once: x is count x columns, y count x rows (contiguous).
        struct ProductChunk {
            const Matrix* matrix;
            const float*  x;
            float*        y;
        };
        void productsChunk(std::size_t count, std::initializer_list<ProductChunk> batch);
        void linearChunk(const Matrix& m, std::size_t count, const float* x, float* y, bool round = true);
        void feedForwardChunk(const Matrix& w1, const Matrix& w2, std::size_t count, const float* in, float* out);
        void linearMix(Block& b, const float* mixed, const float* gateLogits, const float* decayLogits, const float* betaLogits, float* gated);
        /// With `journal`: the state of the block after each token but the last is kept there, from `offset` on (on the device for
        /// the blocks that are there).
        void linearAttentionChunk(Block& b, std::size_t count, const float* x, float* out, std::vector<std::vector<float>>* journal, std::size_t offset);
        void cacheAttention(Block& b, const float* key, const float* value, const float* indexed);
        void sparseAttend(Block& b, const float* x, const float* query, const float* key, const float* value, const float* indexed, float* attended);
        void sparseAttentionChunk(Block& b, std::size_t count, const float* x, float* out);
        bool roundsToSixBits() const;   // the matrices of wholeTrunk
        void upload(Matrix& m, std::uint64_t& budget);

        // --- Mixers on the device ------------------------------------------------------------------------------------
        /// Gives the sublayers whose matrices are on the device their place in its working memory, within `budget`.
        /// The attention caches take at most `capacity` positions each.
        std::size_t positionsWithin(std::uint64_t budget) const;   // that the attention caches of the device may hold, when nobody chose
        void        placePrograms(std::uint64_t& budget, std::size_t capacity);
        /// For `count` tokens whose residual streams are `streamsOf` (count x streams x dim): the write of the mixer's output
        /// `mixed` (count x dim), then the feed-forward sublayer, its shared expert added to the routed ones (`routed`, or
        /// null), as programs on the device. `streamsOf` receives the streams written back.
        void        feedForwardSublayerOnDevice(Block& b, std::size_t count, float* streamsOf, const float* mixed, const float* routed);
        /// Where a program keeps `n` tokens: their residual streams, one token after the other, a row per token for what is read of
        /// them, for the input and the update of each sublayer, and room for the partial sums of a norm.
        struct Places {
            std::uint32_t    n       = 1;
            compute::Address streams = 0, read = 0, in[Block::mostSublayers]{}, out[Block::mostSublayers]{}, partials = 0;   // twice the partial sums when `exact`
            bool             exact = false;   // what the mixer and the experts read has the bits of the host
        };
        static std::vector<Move> movesOf(const Block& b, bool early);
        /// The steps of a move; `compute` records those of a kernel, given the place of its sublayer in the list.
        template <class Compute> void appendMove(compute::Program& program, const Block& b, const Move& move, const Places& places, const Compute& compute) const;
        /// The feed-forward of `n` tokens, from the rows at `in` to those at `out`: feedForwardFloats() floats at `scratch`.
        void        appendFeedForward(compute::Program& program, const Block& b, std::uint32_t n, compute::Address in, compute::Address out, compute::Address scratch) const;
        std::size_t feedForwardFloats(const Block& b, std::size_t n) const {
            const std::size_t woven = n >= compute::Program::tilesFrom || readingPrompt ? compute::Program::wovenFloats(static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(std::max(g.dim, b.w1.rows))) : 0;
            return n * (g.dim + 2 * b.w1.rows) + woven;
        }
        /// linear() in a program: the input rounded for a scaled matrix (at `rounded`), the product rounded to BF16.
        void        appendLinear(compute::Program& program, const Matrix& m, compute::Address x, compute::Address rounded, compute::Address y) const;
        /// The steps of a mixer over `count` tokens whose inputs are at `x`; their outputs go to `out`.
        void        appendMixer(compute::Program& program, Block& b, std::size_t count, compute::Address x, compute::Address out, compute::Address scratch,
                                std::optional<std::size_t> keepFrom, std::size_t chunk);
        struct Conversation;
        /// Tokens of a pass that follow each other in one conversation: `count` of them from `first` on.
        struct Group {
            Conversation* of    = nullptr;   // none: the one in use
            std::size_t   first = 0, count = 0;
            std::size_t   kept  = 0;         // the store of the journal that receives the state after the first of them
            bool          operator==(const Group&) const = default;
        };
        /// appendMixer() where each group of tokens goes on from the state of its conversation: that of one not in use is brought from its store,
        /// and taken back there. The state after each token of a group but the last goes to the journal.
        void appendMixer(compute::Program& program, Block& b, std::span<const Group> groups, std::size_t count, compute::Address x, compute::Address out, compute::Address scratch);
        /// The steps around the recurrence: `recur` appends it, given where the projections, the logits, the convolutions, the reads, the gates and the gated reads are, and what is left of the scratch.
        struct Mixing {
            compute::Address mixed, gate, logits, gated, convolved, read, rest;
        };
        template <class Recur> void appendMixing(compute::Program& program, Block& b, std::size_t count, compute::Address x, compute::Address out, compute::Address scratch, const Recur& recur);
        void appendRecurrence(compute::Program& program, const Block& b, const Mixing& at, std::uint32_t t, std::uint32_t tokens, compute::Address state) const;
        /// Floats appendMixing() takes for that many tokens, x included.
        std::size_t mixerFloats(const Block& b, std::size_t tokens) const;
        /// What a program of the sparse attention reads from the host and gives back to it.
        struct Attending {
            std::size_t        base = 0, count = 0, first = 0;   // rows before, tokens, and the first of them that selects
            std::vector<float> stale[6], fresh[6], picked;
        };
        /// The steps of the sparse attention of `count` tokens; `run` lives until finishAttention(), which takes what they gave. `later`:
        /// for a program sent once the cache has that many more rows, which the device will hold too.
        void appendAttention(compute::Program& program, Block& b, std::size_t count, compute::Address x, compute::Address out, compute::Address scratch, Attending& run,
                             std::size_t later = 0) {
            const Group all{.count = count};
            appendAttention(program, b, {&all, 1}, count, x, out, scratch, {&run, 1}, later);
        }
        /// The same where each group of tokens attends the rows of its conversation, with a run each.
        void appendAttention(compute::Program& program, Block& b, std::span<const Group> groups, std::size_t count, compute::Address x, compute::Address out, compute::Address scratch,
                             std::span<Attending> runs, std::size_t later = 0);
        void finishAttention(Block& b, const Attending& run);
        /// A column of an attention cache: the codes (four per float) and the scales (one float each, the host keeping their exponents).
        struct Column {
            kernels::QuantizedRows* host;
            compute::CacheAt        device;
            std::uint32_t           codes, blocks;   // floats of codes and of scales a row takes
        };
        /// Where the rows of the conversation in use start, in a column of the device.
        compute::CacheAt      rowsOf(compute::CacheAt column, std::uint32_t codes, std::uint32_t blocks) const {
            const auto first = static_cast<std::uint32_t>(rowsHere.first);
            return {column.codes + first * codes, column.scales + first * blocks};
        }
        std::array<Column, 3> columnsOf(Block& b) const {
            const auto d = static_cast<std::uint32_t>(g.headDim), indexDim = static_cast<std::uint32_t>(g.indexDim);
            return {{{&b.keys, rowsOf(b.keysAt, d / 4, 2), d / 4, 2}, {&b.values, rowsOf(b.valuesAt, d / 4, 2), d / 4, 2}, {&b.indexKeys, rowsOf(b.indexAt, indexDim / 4, 1), indexDim / 4, 1}}};
        }
        /// Sends the rows of the host's cache that the device has not, or has no longer.
        void appendStaleRows(compute::Program& program, Block& b, Attending& run) const;
        /// Writes the rows of the tokens of `run`, whose key, value and normed indexer key are at `sources`, in the cache of the device.
        void appendRows(compute::Program& program, Block& b, const Attending& run, const compute::Address (&sources)[3]) const;
        /// Has them come back, for finishAttention().
        void downloadRows(compute::Program& program, Block& b, Attending& run) const;
        /// A token computed by one program over all the blocks, the residual streams staying on the device: the host comes in only
        /// where the router asks for an expert the device does not hold. `residual` receives the streams after the last block.
        bool        wholeTokenOnDevice(std::size_t tokens) const;
        bool        deviceHoldsEveryExpert() const;
        /// With `keep`: the state of the mixers after this token, number *keep of a chunk of `chunk`, goes to the journal.
        /// With `wantLogits`, the program of the head may follow at once, computed while the host does the accounts of the token: `headed` is then its ticket.
        void        tokenOnDevice(std::optional<std::size_t> keep, std::size_t chunk, bool wantLogits);
        std::optional<execution::Ticket> headed;
        /// What the programs of a token read from the host and give back to it. Two of them: the program of the next token is
        /// recorded while the device computes this one (docs/adr/0112), with pointers into the other.
        struct TokenRun {
            std::vector<float>     table, chosen, kept, flag, logits, latentIn, mixedHere;
            std::vector<float>     imposed, itsLogits;   // with recorded routes: the experts of each block, and the logits of its router, whose own choice is counted against them
            std::vector<float>     seen;                 // the streams after each block
            std::vector<Attending> attending;
        };
        TokenRun tokenRuns[2];
        bool     nextRecorded = false;   // the device has the program of the token after the last one, over tokenRuns[1]
        /// Whether that program is the one of the token to come: its caches hold what it was recorded for.
        /// Whether a pass of `many` tokens takes no more time for each than those of up to `few`, or hardly, by the passes this machine ran. Now and
        /// then true all the same, to measure again.
        bool longPassPays(std::size_t many, std::size_t few);
        bool nextStands() const;
        bool roomForNext() const;
        /// The body of forward(), its token number *keep of a chunk whose journal is being kept, if any.
        const std::vector<float>* readToken(std::int32_t token, bool wantLogits, std::optional<std::size_t> keep, std::size_t chunk);
        enum Part : std::uint32_t { residualPart, linearPart, sparsePart, routedPart, sharedPart, headPart };   // of a program, whose times are apart
        /// The tokens of a pass of multi-token prediction, whose residual streams are in `state`, through every block in one program that
        /// reads each matrix once for all of them: the bits tokenOnDevice() gives each. The journal receives the state after each.
        /// `computed` is called with the streams after the last block, before the host does its accounts: what it submits is computed meanwhile.
        /// `scores`: receives what the head says after each token, when headInPass().
        /// `groups`: the conversations the tokens belong to.
        void        passOnDevice(std::size_t count, std::span<const Group> groups, float* state, const std::function<void(const float*)>& computed, std::vector<std::vector<float>>& scores);
        /// Whether a pass computes its scores itself, after its milestone, from the streams it leaves on the device (docs/adr/0160).
        bool        headInPass(std::size_t count) const {
            return head.onDevice.valid() && drafter && drafter->onDevice && device->exactNorms() && count * (g.dim + g.vocabulary + 2 * ((g.dim + 63) / 64)) <= deviceScratchFloats;
        }
        /// While an answer is generated: how far below its best score a token may still be drawn. A pass then reads from the device the scores
        /// that near, and no others (docs/adr/0187); none: all of them.
        std::optional<float> reach;
        static constexpr std::uint32_t listedMost = 1024;
        std::vector<std::vector<std::pair<std::int32_t, float>>> listed;   // after each token of the last pass; empty: all its scores are in `scores`
        bool        listsInPass(std::size_t count) const {
            return reach && device->shortlists() && count * (g.dim + g.vocabulary + 2 * ((g.dim + 63) / 64) + compute::Program::shortlistFloats(listedMost)) <= deviceScratchFloats;
        }
        struct PassRun;
        void        readLists(std::size_t count, PassRun& run);
        bool        passOnDevicePossible(std::size_t count) const;
        /// What the program of a pass reads from the host and gives back to it, as a TokenRun.
        struct PassRun {
            std::vector<std::vector<float>> scores;   // of the head after each token, when the pass computes them (headInPass())
            std::vector<std::vector<float>> lists;    // or the best of them only, as Program::shortlist() gives them
            std::optional<float>            reach;    // with `lists`: how far those go
            std::vector<float>     table, chosen, kept, flag, state, firstPlaces;
            std::vector<Group>     groups;      // of its tokens, in order
            std::vector<Attending> attending;   // of each block, one per group
        };
        /// A pass recorded ahead, in a place of the device: what one of `count` tokens needs once the caches have the rows its runs say.
        struct PassAhead {
            PassRun     run;
            std::size_t count = 0;   // 0 tokens: there is none
        };
        std::array<PassRun, 8>                                      passRuns;   // of the programs that run, by their count, less one
        std::array<PassAhead, compute::Device::preparedPlaces - 3>  passesReady;   // each in the place of its number, plus one; the last two are for promptOnDevice()
        std::array<double, 8>                                       recordingSeconds{}, passSeconds{};   // the last time each count took
        std::array<double, 8>                                       passMeans{};                         // of whole passes, the latest weighing most
        std::size_t                                                 longDeclined = 0;
        std::size_t                                                 passesAhead = 0;   // tokens of the largest pass worth recording ahead; 0: none is
        std::size_t                                                 longAhead   = 0;   // of the longer one that follows if the copy of a passage goes on; 0: none does
        compute::Program composePass(std::size_t count, PassRun& run, std::size_t next, std::size_t from, bool first, std::size_t later);
        /// While the pass of `count` tokens of `running` is computed, records those that may follow: if all its tokens are kept, then if the last is refused; the smallest first,
        /// but for that of longAhead tokens, whose recording is the longest to wait for.
        /// (docs/adr/0118).
        void preparePasses(std::size_t count, const execution::Ticket& running, double since);
        /// The number of the pass of `count` tokens recorded ahead for the rows the caches have now, if there is one.
        std::optional<std::size_t> passAhead(std::size_t count, std::span<const Group> groups);
        /// The same as preparePasses() for a pass of one token of each conversation: the next one is the same with a row more, unless one of them stops.
        void                       prepareShared(std::span<const Group> groups);
        /// Floats a token keeps in the working memory across the sublayers.
        std::size_t tokenFloats() const;
        std::size_t passTokens = 1;   // that the working memory has room for
        /// Adds what the program that has just run spent on each part; `waited` is the wait for it, on the timeline.
        void        countProgram(std::uint32_t waited);
        void        countParts(std::uint32_t waited);
        static Part partOf(Sublayer::Kind kind) {
            switch (kind) {
            case Sublayer::Kind::linearAttention: return linearPart;
            case Sublayer::Kind::sparseAttention: return sparsePart;
            case Sublayer::Kind::routedExperts: return routedPart;
            case Sublayer::Kind::feedForward: break;
            }
            return sharedPart;
        }
        /// Where the routed experts of the blocks [begin, end) are, for the programs that look for them while they run: g.experts slots a block.
        void        locateExperts(std::size_t begin, std::size_t end, std::vector<float>& table);
        std::size_t channels(const Block& b) const { return b.wq.rows + b.wk.rows + b.wv.rows; }
        std::size_t memorySize() const { return g.heads * g.valueDim * g.keyDim; }
        /// Floats of the recurrent state of a GDP block: its memory, then its convolution.
        std::size_t stateSize(const Block& b) const { return memorySize() + channels(b) * (g.convWidth - 1); }
        /// A mixer of `count` tokens (at most devicePiece) as one program. With `keepFrom`, the state after each token t but
        /// the last of the whole chunk is kept in journal store keepFrom + t.
        void linearAttentionOnDevice(Block& b, std::size_t count, const float* x, float* out, std::optional<std::size_t> keepFrom, std::size_t chunk);
        /// sparseAttention() of `count` tokens (at most devicePiece) as one program: their rows written in the cache of the
        /// device, then each token attends what comes before it and itself. The host's cache receives the new rows.
        void sparseAttentionOnDevice(Block& b, std::size_t count, const float* x, float* out);
        /// Floats a row of the three caches takes on the device.
        std::size_t                  cacheRowFloats() const { return 2 * (g.headDim / 4 + 2) + g.indexDim / 4 + 1; }
        std::size_t                  attentionPiece(std::size_t capacity, std::size_t tokens) const;
        static constexpr std::size_t aheadShare = 7, aheadShareByEngines = 13;   // sixteenths of the experts of a block that bringAhead() has room for: more where engines that only copy bring them (docs/adr/0134)
        static constexpr std::size_t besideAnswer = 256;  // experts asked for at once beside an answer, twice: the reads a pass waits for go before them (docs/adr/0184)
        static constexpr std::size_t beforePrompt = 256;  // the same while a prompt waits for them
        static constexpr double      longestFilling = 6;  // seconds before the prompt is read all the same: a slow storage would keep it waiting for a minute
        static constexpr std::size_t groupedUses = 4096;  // uses of experts whose hidden values the working memory holds at once
        static constexpr std::size_t leastPiece = 32, mostPiece = 256;
        std::size_t                  devicePiece = leastPiece;   // tokens a sublayer program takes at once: what the working memory holds, chosen at load

        /// Brings the state to the longest usable prefix of `prompt` and returns its length.
        std::size_t resume(const std::vector<std::int32_t>& prompt, std::uint64_t keptBytes);
        struct Snapshot;
        struct Checkpoint;
        using Mark = std::shared_ptr<const Checkpoint>;
        bool        keepConversation(std::uint64_t most, const Snapshot* next);
        void        trimConversations(std::uint64_t most);
        void        saveCheckpoint();
        /// The blocks on the host path, for one token or several: each sublayer for all of them, then the next. `state` holds their
        /// residual streams, one token after the other. One token goes through the kernels of a token, which are the reference
        /// (ADR 0004), and its experts may start before the mixer. With `journaled`, what rollBack() needs is kept.
        bool        layerByLayer(std::size_t count, float* state, bool journaled);
        /// The same for the tokens of a prompt whose streams stay on the device from the first block to the last: the host only chooses the
        /// experts (docs/adr/0123). False when stopPrompt asked to stop.
        /// `rows`: the embedding of each token. `state` receives the streams when a drafter of the host is to read them.
        bool        promptOnDevice(std::span<const std::int32_t> chunk, const float* rows, float* state);
        bool        promptOnDevicePossible(std::size_t count) const { return promptRoom != 0 && groupedPrompt && count <= groupedTokens && !insight && !fixed && wholeTokenOnDevice(count); }
        /// What it keeps of `tokens` tokens beside the scratch of the programs, in floats.
        std::size_t promptFloats(std::size_t tokens) const { return tokens * (streams + 3) * g.dim + devicePiece * (4 * g.dim + 2 * ((g.dim + 63) / 64)) + 32; }   // and what aligns each area
        struct Walk;
        /// The sublayers of a block, in the order of their list.
        void        runBlock(Block& b, std::int32_t layer, Walk& walk);
        /// The kernel of a sublayer on the host, or its program: `in` and `out` hold a row per token.
        void        runSublayer(Block& b, const Sublayer& sublayer, const float* in, float* out, Walk& walk);
        /// Whether its program takes the residual streams: it writes the update before it, reads, computes and writes its own.
        static bool takesStreams(const Block& b, const Sublayer& sublayer) { return sublayer.kind == Sublayer::Kind::feedForward && b.feedForwardOnDevice; }
        /// With `logitsOut`: the logits after each token too, and what rollBack() needs is kept.
        /// False when stopPrompt said to stop: the state is then lost, unless the caller puts one back.
        /// `logitsOut` receives those of each token, and may stay longer than the chunk: its vectors serve again.
        bool        forwardChunk(std::span<const std::int32_t> chunk, std::vector<std::vector<float>>* logitsOut = nullptr);
        std::vector<std::vector<float>> judged;   // the logits of the last pass of generate()
        /// Copies the recurrent state (memory then convState of every GDP block, in order) to `into`.
        void        copyRecurrent(std::vector<float>& into) const;
        /// Puts the states of the sparse attention caches and of the drafter back to `length` tokens of `fed`.
        void        truncateCaches(std::size_t length);
        /// The same and what else the host holds of the conversation, whose drafter had read `hidden`.
        void        takeBackTo(std::size_t length, const std::vector<float>& hidden);
        /// `between`: called before each piece of the prompt but the first, which is then shorter; empty: nothing goes on beside.
        void        feedPrompt(const std::vector<std::int32_t>& prompt, std::size_t from, const SamplingOptions& options, const std::vector<float>*& next, std::size_t& done,
                               const std::function<void()>& between = {});
        void        takeSnapshot(const std::vector<std::int32_t>& prompt, std::size_t length);
        void        restoreRecurrent(const float* from);
        /// Puts back the state kept after token `token` of the last chunk read with its journal.
        void        restoreJournal(std::size_t token);
        void        restoreCheckpoint();
        void        restoreMark(const Mark& mark);
        void        remember(Mark mark);
        void        trimMarks();

        /// y = bf16(W x~): the activation is quantised first when the matrix carries scales.
        void linear(const Matrix& m, const float* x, float* y, bool round = true);
        /// Of the residual streams of one token, at `of` or `to`: the mix a sublayer reads, normed, and what it writes back.
        void readNorm(const float* of, const float* factors, const std::uint16_t* gain, float* out);
        void write(const Write& c, const float* update, float* to);
        /// The same for the one stream of the drafter, a plain sum: rounded to BF16, but for the `last` update of the block, which is
        /// itself rounded (docs/spec, F).
        void addUpdate(const float* update, bool last, float* stream) const;
        void feedForward(const Matrix& w1, const Matrix& w2, const float* in, float* out);
        void linearAttention(Block& b, const float* x, float* out);
        void sparseAttention(Block& b, const float* x, float* out);
        /// A second thread of the engine, for the work that goes on while the mixer of a block runs.
        class Helper {
        public:
            Helper() : thread([this] { loop(); }) {}
            ~Helper() {
                {
                    const std::scoped_lock lock(mutex);
                    stopping = true;
                }
                wake.notify_one();
                thread.join();
            }
            Helper(const Helper&)            = delete;
            Helper& operator=(const Helper&) = delete;

            void start(std::function<void()> work) {
                {
                    const std::scoped_lock lock(mutex);
                    job     = std::move(work);
                    failure = nullptr;
                }
                wake.notify_one();
            }
            void wait() noexcept {
                std::unique_lock lock(mutex);
                done.wait(lock, [this] { return !job; });
            }
            /// What the last job threw, once it has been waited for.
            std::exception_ptr error() const { return failure; }

        private:
            void loop() {
                std::unique_lock lock(mutex);
                while (true) {
                    wake.wait(lock, [this] { return stopping || job; });
                    if (stopping) return;
                    lock.unlock();
                    std::exception_ptr thrown;
                    try {
                        job();
                    }
                    catch (...) {
                        thrown = std::current_exception();
                    }
                    lock.lock();
                    job     = nullptr;
                    failure = thrown;
                    done.notify_all();
                }
            }
            std::mutex              mutex;
            std::condition_variable wake, done;
            std::function<void()>   job;
            std::exception_ptr      failure;
            bool                    stopping = false;
            std::thread             thread;
        };

        /// The routed experts of one token at one layer, between their start and the use of their outputs.
        struct Routed {
            ~Routed() {   // the helper writes here: it is waited for whatever happens
                if (helper != nullptr) helper->wait();
            }
            std::vector<std::uint32_t> order, missing, cached;   // experts; positions in `order` computed here, and on the device
            std::vector<float>         weight, latent, outputs;
            experts::Store::Batch      held;                     // of `missing`, when the experts come through the store
            std::atomic<bool>          lost{false};
            Helper*                    helper = nullptr;         // when it computes `missing`
        };
        /// What goes through the blocks with the tokens of a pass on the host: their residual (`state`, one token after the other), an
        /// input and an output for each sublayer of a block, and how far the journal of the recurrent states is written.
        struct Walk {
            static constexpr std::size_t most = Block::mostSublayers;
            Walk(const NemoChonk& engine, std::size_t count, float* state, bool journaled)
                : count(count), state(state), journaled(journaled), inputs(most * count * engine.g.dim), outputs(most * count * engine.g.dim) {}
            std::size_t           count = 1;
            float*                state = nullptr;
            bool                  journaled = false;
            std::size_t           journalOffset = 0;
            std::vector<float>    inputs, outputs;
            std::optional<Routed> routed;              // of one token, started before their turn
            const float*          joined  = nullptr;   // the output that joins the update of the next sublayer
            const float*          pending = nullptr;   // the update that the program of the next sublayer writes itself
        };
        /// Routes and starts the experts: on the device those it holds, on the CPU the others, here or (`ahead`) on the helper.
        void beginExperts(Block& b, const float* shortcut, Routed& routed, bool ahead);
        /// The same for experts already chosen, their order, weights and latent input in `routed`.
        void startExperts(Block& b, Routed& routed, bool ahead);
        /// Waits for them, admits the missed ones into the device cache and mixes their outputs: `normed` receives what the projection
        /// back to the model width reads (g.latent values).
        void endExperts(Block& b, Routed& routed, float* normed);
        void route(Block& b, const float* in, std::vector<std::uint32_t>& order, std::vector<float>& weight, std::vector<float>& latent);
        /// The choice route() makes from the logits of its product.
        void choose(Block& b, const float* routerLogits, std::vector<std::uint32_t>& order, std::vector<float>& weight);
        /// What the experts read of a latent, wherever they are computed.
        void        roundLatent(std::span<float> latent) const;
        void computeExpert(const Expert& expert, const float* latent, float* hidden, float* out);
        /// Tells the experts of a token that the device cache holds, and their slots, from the others, and counts both.
        std::vector<std::uint32_t> findCached(std::size_t layer, const std::vector<std::uint32_t>& order, std::vector<std::uint32_t>& cached, std::vector<std::uint32_t>& missing);
        void submitCached(std::size_t layer, const std::vector<std::uint32_t>& order, const float* latent, std::vector<std::uint32_t>& cached, std::vector<std::uint32_t>& missing);
        void collectCached(const std::vector<std::uint32_t>& cached, std::vector<float>& outputs);
        /// With `held`: the experts of `missing`, in its order, as the store holds them; else they are asked for again.
        void admit(Block& b, std::size_t layer, const std::vector<std::uint32_t>& order, const std::vector<std::uint32_t>& missing, const experts::Store::Batch* held);
        /// Whether the device computes all the experts of a prompt, each once for the tokens of a chunk that chose it.
        bool groups() const { return groupedTokens != 0 && (missingExperts == MissingExperts::inPlace || !landing.empty()); }
        /// The working memory routedExpertsGrouped() takes for `count` tokens, in floats.
        std::size_t groupedFloats(std::size_t count) const;
        /// The routed experts of `count` tokens of a prompt, those from `first` on in its chunk.
        /// With `there`, neither `in` nor `out`: their rows stay in the working memory. What follows the experts does not depend on
        /// which they are: it is recorded with what `there` adds while the device computes them.
        struct Scored {   // by the router, for `count` tokens
            std::vector<float> logits;
        };
        struct InMemory {
            Scored*                                       scored = nullptr;   // what appendRouting() left, already received
            compute::Address                              out    = 0;
            const std::function<void()>&                  over;               // once they are computed: what they were read from is free
            const std::function<void()>&                  before;             // when the first program is recorded: waits for the one that is still running
            const std::function<void()>&                  begun;              // once the device has something to do, if it can begin: what the program before left to the host
        };
        void        routedExpertsGrouped(Block& b, std::size_t count, const float* in, float* out, std::size_t first, const InMemory* there = nullptr);
        /// Has the experts that `count` tokens will probably ask of a block, and that the cache lacks, copied beside the programs (docs/adr/0125).
        void        bringAhead(const Block& b, std::size_t count);
        /// Has the drive read the experts that a prompt will probably ask of the mixture after that of `layer`, and that no memory holds, while the
        /// device computes what comes before them. `held`: the experts of the arena that this mixture keeps meanwhile (docs/adr/0207).
        void        readAhead(std::size_t layer, std::size_t held);
        /// The router of `layer` has spoken and what it wants is requested: what was read ahead is no longer kept for it. `wanted(expert)`: whether it was right.
        void        endReadAhead(std::size_t layer, const std::function<bool(std::uint32_t)>& wanted);
        static constexpr std::uint32_t promptPlace = compute::Device::preparedPlaces - 1;   // of the next section of a prompt; the one before is for the experts of this one
        /// What bringAhead() takes two fifths of, for the experts it guesses for a chunk of `count` tokens: they follow the time the programs leave.
        std::size_t aheadEven(std::size_t count) const {
            const std::size_t whole = std::max<std::size_t>(groupedChunk, 1);
            return (aheadSlots * std::min(count, whole) + whole - 1) / whole;
        }
        /// And the room for them and for those the router then asks for. A short prompt asks for more of them by token than a long one, whose
        /// tokens share theirs: the room follows the square root of its tokens, up to half of it all (docs/adr/0183).
        std::size_t aheadRoom(std::size_t count) const {
            const double whole = static_cast<double>(std::max<std::size_t>(groupedChunk, 1));
            const auto   root  = static_cast<std::size_t>(std::ceil(aheadSlots * std::min(0.5, std::sqrt(static_cast<double>(count) / whole))));
            return std::max(aheadEven(count), root);
        }
        /// The cache has all the room of bringAhead() but what a chunk of `count` tokens needs; 0: all of it.
        void        lendAhead(std::size_t count);
        /// The scores of the router for `count` rows from `from` on, into the host, and the latents of the experts: to the host as they are, or
        /// without `latentsTo` left at latentsPlace() as the experts read them. `from` is then out of the scratch.
        /// `between`, if any, appends what comes after the scores and before the latents; it may use all of the scratch.
        void        appendRouting(compute::Program& program, const Block& b, std::size_t count, compute::Address from, float* logitsTo, float* latentsTo, const std::function<void()>& between = {}) const;
        compute::Address latentsPlace() const { return (deviceScratch + 3) / 4 * 4; }   // the products of the experts load four values at a time
        /// The experts a prompt missed are offered to the cache once, by what the whole of it asked of them.
        /// `read`: its tokens, since `before`.
        void admitPrompt(const std::vector<std::vector<std::uint32_t>>& before, std::size_t read);
        /// Sends the device those the cache has just taken in, from an arena it does not read.
        void bringFromArena(std::span<const expertcache::Taken> taken);
        /// Takes into the cache those of the missed experts of a layer it admits. The expert whose slot one takes goes to the arena, unless it is
        /// there, in the place of one that the cache holds: the arena and the cache together lose none. The device makes the exchanges at settleExchanges().
        /// `kept`: where the device kept each expert of `order` as it read it (Program::routedProducts); only those are then admitted.
        void admitFromArena(std::size_t layer, const std::vector<std::uint32_t>& order, const std::vector<std::uint32_t>& missing, std::span<const float> kept = {});
        /// Whether the arena holds an expert, or no expert is asked about.
        bool inArena(std::uint32_t key) const;
        /// Counts the experts of a token computed on the device.
        void countUse(std::size_t layer, const std::vector<std::uint32_t>& order);
        /// After `count` generated tokens: what they used counts for less and less (docs/adr/0113).
        void ageUses(std::size_t count);
        void exchangeWithArena(std::span<const expertcache::Taken> taken);
        void settleExchanges();
        /// The experts of a stopped program that the cache lacks are brought into the arena, where the device reads them.
        void fetchMissing(std::size_t block, const std::vector<std::uint32_t>& order);
        /// Store::request(), once the device has written back what left its cache: the host may read or replace any block from then on.
        experts::Store::Batch requestExperts(const std::vector<std::uint32_t>& keys, bool ahead = false);
        /// The weighted sum of the outputs of the experts and its norm: the input of the projection back to the model width.
        void mixExperts(Block& b, const std::vector<std::uint32_t>& order, const std::vector<float>& weight, const std::vector<float>& outputs, float* normed);
        /// Floats of the working memory that a token of a chunk takes for its experts on the device.
        std::size_t expertRow() const { return g.latent + g.expertsPerToken * (3 + g.expertHidden + g.latent) + compute::Program::routedScratch(static_cast<std::uint32_t>(g.expertsPerToken)); }
        void routedExpertsChunk(Block& b, std::size_t count, const float* in, float* out);
        /// The experts the device holds for the tokens of a chunk, one program for up to leastPiece tokens. The last one is not
        /// waited for until collect(), so that the host computes the other experts beside it.
        class DeviceExperts {
        public:
            explicit DeviceExperts(NemoChonk& engine) : engine(engine) {}
            ~DeviceExperts() {   // left before collect(): nobody wants the outputs
                if (sent) engine.device->cancel(ticket);
            }
            DeviceExperts(const DeviceExperts&)            = delete;
            DeviceExperts& operator=(const DeviceExperts&) = delete;

            /// The experts in `slots`, on `latent`; `cached` says where each output goes among those of the token (`outputs`). Both
            /// vectors of the token must stay as they are until collect().
            void add(const std::vector<std::uint32_t>& slots, const std::vector<float>& latent, std::vector<std::uint32_t> cached, std::vector<float>& outputs);
            void send();
            void collect();

        private:
            struct Token {
                std::vector<float>         slots, made;
                std::vector<std::uint32_t> cached;
                const std::vector<float>*  latent  = nullptr;
                std::vector<float>*        outputs = nullptr;
            };
            NemoChonk&         engine;
            std::vector<Token> tokens;
            execution::Ticket  ticket;
            bool               sent = false;
        };
        /// Whether the device can take the experts of a chunk in programs: float experts, with room for a piece of tokens.
        bool expertsInPrograms() const { return cache.enabled() && !integerExperts && deviceScratchFloats >= leastPiece * expertRow(); }
        /// To the probe: the tokens about to be read, then the residual streams of one of them after a layer.
        void showTokens(std::span<const std::int32_t> read);
        void show(std::uint64_t position, std::size_t layer, const float* of);
        /// The hidden state the trunk's head reads, from the residual streams: what the drafter is fed.
        void readOut(const float* of, float* out);
        /// The input of the drafter at a position: what its mixer reads (`normed`) and its residual stream (`stream`).
        void drafterInput(std::int32_t following, const float* hidden, std::vector<float>& stream, std::vector<float>& normed);
        /// What its input projection reads: the embedding of the token and the hidden state, each normalised.
        void drafterJoin(std::int32_t following, const float* hidden, float* joined);
        /// Writes the drafter's attention cache at a position, without computing what it would propose there.
        void drafterCommit(std::int32_t following, const float* hidden);
        /// The rows that wait for the next proposal, and their computation now: before anything but a proposal on the device reads the cache.
        std::size_t drafterWaiting() const { return drafter->waiting.size() / (2 * g.dim); }
        void drafterSettle();
        /// The rows that the tokens of a pass give its cache wait for the next proposal; `read`: what the head read after each.
        void drafterFollows(std::span<const std::int32_t> chunk, const float* read);
        /// The steps that write in the cache of the device the rows from `base` on, of inputs already joined and normed at `joinedAt`; `scratch`: joinedRowFloats() of them.
        void appendJoinedRows(compute::Program& program, std::size_t rows, std::size_t base, compute::Address joinedAt, compute::Address scratch, bool stale, Attending& run);
        std::size_t joinedRowFloats(std::size_t rows) const;
        /// The same at the positions that follow, from what drafterJoin() gives at each.
        void drafterCacheRows(std::size_t count, const float* joined);
        /// The same in the last program of a prompt, from the streams of its `count` tokens at `streamsAt`: a row for each token that another one
        /// follows (`embedded`: the embeddings of those), and the hidden state of the last token to the host. `runs` live until finishAttention().
        void appendDrafterRows(compute::Program& program, std::size_t count, compute::Address streamsAt, const float* embedded, std::deque<std::pair<Block*, Attending>>& runs);
        /// Appends to `chunk` the `count` tokens the drafter proposes after `next`, each drawn as `options` say, and to `from`
        /// what each was drawn from; `likelyOnly`: none, or fewer, when the trunk would probably refuse them. Leaves the state as it was,
        /// but for the drafter's row of `next`, which is kept in case it comes.
        void propose(std::int32_t next, std::size_t count, bool likelyOnly, const SamplingOptions& options, std::mt19937_64& random, std::vector<std::int32_t>& chunk, std::vector<Distribution>& from);
        /// A full pass of the drafter at a position (its cache included): its hidden state there, which the trunk's head reads.
        void drafterPass(std::int32_t following, const float* hidden, float* out);
        /// The same and the logits of the head, in one program of the device.
        void drafterOnDevice(std::int32_t following, const float* hidden, float* out, float* logits);
        /// Its rows past those of the tokens fed go away.
        void drafterForgetsAhead();
        std::size_t                draftDepth = 0, repeatDepth = 0;
        bool                       draftsByProgram = false;   // asked: its cache is then FP8, as the programs read it
        std::vector<std::uint32_t> allowance;   // replacements each token of the chunk may still make in the expert cache

        Geometry                                          g;
        kernels::ActivationTable                          activation;   // of g.clampScale
        bool                                              quantize = true;
        bool                                              integerExperts = false;
        std::vector<std::unique_ptr<MappedFile>>          files;
        mutable layout::AlignedViews                      views;   // of the tensors a file places at odd addresses
        std::uint64_t                                     convertedBytes = 0;   // of the matrices matrix() rebuilt
        double                                            conversionSeconds = 0;
        std::vector<std::vector<std::uint16_t>>           owned;    // FP8-rounded matrices in BF16
        std::vector<std::vector<std::uint8_t>>            owned8;   // ... or on one byte per weight: codes then exponents
        bool                                              packedTrunk = true, wholeTrunk = false;
        std::optional<bool>                               sixBitTrunk = false;
        std::uint64_t                                     matrixBytesOnDevice = 0;
        std::unique_ptr<compute::Device>                  device;
        compute::Api deviceApi = compute::Api::vulkan;   // what drives it
        std::string  deviceFallback;                       // why it is not what was asked for
        bool                                              devicePrograms = true;
        std::size_t                                       mixersOnDevice = 0, feedForwardsOnDevice = 0, attentionsOnDevice = 0, deviceStateSize = 0;
        std::optional<std::size_t>                        deviceCachePositions;   // asked for
        std::size_t                                       deviceCapacity = 0;     // reserved
        compute::Address                                  deviceScratch = 0;   // of the working memory, after the states
        compute::Address                                  deviceToken = 0;     // what tokenOnDevice() keeps there, before the scratch
        bool                                              tokenPrograms = false;
        std::size_t                                       promptRoom = 0;      // floats after the scratch, for promptOnDevice(); 0: none
        std::size_t                                       deviceScratchFloats = 0;   // of the working memory, from deviceScratch on
        std::size_t                                       tokenWindow   = 0;   // blocks a program of tokenOnDevice records ahead; 0: all of them
        std::vector<compute::StoreId>                     journalStores;       // reserved at load: the journal of multi-token prediction
        std::unique_ptr<experts::Store>                   store;   // none: the experts are read from the mapped files
        experts::Store::Batch                             nextRead;            // what readAhead() asked for, kept until the router of that mixture has spoken
        std::vector<std::uint32_t>                        nextKeys;            // which experts they are
        std::size_t                                       readsAhead = 0;      // how many it asks for at most: as many as its guesses deserve
        bool                                              prefetches = true;   // LoadOptions::prefetch
        static constexpr std::size_t                      leastReadsAhead = 4, mostReadsAhead = 128;
        std::uint32_t                                     aheadSlots = 0, aheadFrom = 0;   // of the device, the last ones: for bringAhead() while a prompt is read, else for the cache (docs/adr/0135)
        std::vector<std::uint32_t>                        brought;         // by it: the slot of each expert of its block, or noSlot
        std::size_t                                       broughtCount = 0;
        std::vector<std::uint8_t*>                        arenaBlocks;   // the slots of the arena, when the driver gave them
        std::vector<std::uint32_t>                        arenaSlots;    // and what the device calls them; empty when it cannot read there
        /// Beside an arena in the memory of the process: blocks of the driver where the experts of a prompt are copied on their way to the device (docs/adr/0205).
        static constexpr std::size_t                      mostLanding = 64;
        std::vector<std::uint8_t*>                        landing;
        std::vector<std::uint32_t>                        landingSlots;   // what the device calls them
        MissingExperts                                    missingExperts = MissingExperts::processor;   // never `automatic` once loaded
        double                                            decodedByPairs = 0, decodedOneByOne = 0;       // seconds measured at load; 0: not measured
        double                                            recurredWide = 0, recurredByRow = 0;           // the same, of a token in the recurrences of a layer
        Json                                              attentionTimes = Json::array();                 // seconds measured at load, for each number of tokens
        double                                            missedByProcessor = 0, missedOverLink = 0;    // seconds measured at load; 0: not measured
        std::optional<std::pair<double, double>>          missedTimes;                                 // given instead (LoadOptions::missingExpertsTimes)
        /// An expert of the arena that goes to a slot of the device; `back`: what the slot held takes its block.
        struct Arrival {
            std::uint32_t slot;
            std::uint8_t* block;
            bool          back;
        };
        std::vector<Arrival>                              arrivals;      // decided, not made yet: in their order, one may undo another
        std::vector<compute::Device::KeptExpert>          keptExperts;   // the same, of experts the device kept as it read them
        bool                                              keepsRead = false;   // the arena holds every expert: the device keeps those it reads there
        std::size_t                                       groupedTokens = 0;        // what the working memory holds for routedExpertsGrouped(); 0: none
        std::size_t                                       groupedChunk  = 0;        // the tokens of a prompt taken together, a little fewer: the last chunk takes the few that would be left
        bool                                              groupsAsked   = false;    // at load: whether that room is worth taking
        bool                                              groupedPrompt = false;    // while such a prompt is read, but for its last token
        std::function<bool()>                             stopPrompt;               // asked between two layers of a chunk; empty: it is read to its end
        std::uint32_t                                     matricesOnDevice = 0;
        // Expert cache: which slot of the device memory holds which (layer, expert); filled on demand.
        expertcache::DeviceCache                          cache;   // by (moe layer, expert); disabled without a device
        std::uint32_t                                     replacementsLeft = 0;
        std::uint64_t                                     routing = 0;   // position of the token whose experts are being routed
        std::unordered_map<std::string_view, const model::Tensor*> byName;
        std::vector<model::Tensor>                        tensors;
        timeline::Probe                                   probe;
        experts::Traffic                                  storeSpanned;   // what the timeline already holds of the reads
        routes::Recorder*                                 recorder = nullptr;
        routes::FixedRoutes*                              fixed    = nullptr;
        insight::Probe*                                   insight  = nullptr;   // reads what is computed, for a view
        /// The index of a block of the trunk, or noLayer for the drafter's.
        std::int32_t layerOf(const Block& b) const { return b.drafter ? timeline::noLayer : static_cast<std::int32_t>(&b - blocks.data()); }
        /// A program on the device: the engine waits for it. The id of that wait, for the device's own figures.
        std::uint32_t submit(const compute::Program& program) const;
        std::uint32_t waitFor(const execution::Ticket& ticket) const;
        std::unique_ptr<Tokenizer>                        tokens;
        std::vector<Block>                                blocks;
        std::unique_ptr<Drafter>                          drafter;
        std::vector<float>                                draftLogits;
        const std::uint16_t *                             embedding = nullptr, *finalNorm = nullptr;
        /// The embedding of a token: a row of the vocabulary, or for an id of the gallery what the vision tower made of it.
        const std::uint16_t* embeddingOf(std::int32_t token) const;
        /// Puts in `prompt` the ids of the images it shows, the tower loaded at the first one. False when cancelled.
        bool                          showImages(std::vector<std::int32_t>& prompt, const std::vector<std::shared_ptr<const image::Picture>>& pictures, const std::function<bool()>& cancelled);
        bool                          seesImages = false;
        Json                          visionParameters;
        std::optional<vision::Gallery> gallery;
        Matrix                                            head;
        float                                             readout[streams]{};

        std::vector<float>                      residual;   // streams x dim, BF16 values
        std::vector<float>                      logits;
        std::vector<float>                      normed, shortcut, quantized;
        /// The temporaries of the sublayers, for the thread that runs the trunk. The largest prompt chunk (settings::maxPromptChunk)
        /// asks about a hundred MiB of it for the linear attention of Mistral 5 Nano; the limit grows with the width of the model.
        scratch::Arena                          temporaries{std::size_t{256} << 20};
        Stats                                   withMemory(Stats stats) const {
            const scratch::Usage held = temporaries.usage();
            stats.scratchPeakBytes = held.peakBytes, stats.scratchPaddingBytes = held.paddingBytes, stats.scratchReservedBytes = held.reservedBytes;
            stats.alignmentCopyBytes = views.copiedBytes(), stats.convertedBytes = convertedBytes, stats.conversionSeconds = conversionSeconds;
            return stats;
        }
        std::vector<std::int32_t>               fed;               // the tokens the state has seen
        bool                                    midToken = false;  // a token was left half computed: the state is lost
        /// The recurrent state after `position` tokens. The attention caches only grow: cutting them is enough.
        struct Checkpoint {
            std::size_t        position = 0;   // 0: none
            std::vector<float> recurrent;      // memory then convState of every GDP block
            std::vector<float> hidden;         // the drafter's pending hidden state

            std::uint64_t bytes() const { return (recurrent.size() + hidden.size()) * sizeof(float); }
        };
        Checkpoint                              checkpoint;
        /// The rows of the attention caches of the device that a conversation has: `room` of them from `first` on.
        struct Rows {
            std::size_t first = 0, room = 0;
        };
        Rows                                    rowsHere;   // of the conversation in use: all of them when it is alone
        /// Earlier states of the conversation, by rising position: a prompt that leaves it before its last checkpoint goes on from the last of
        /// them that it shares (docs/adr/0181). Never written once made, so that a conversation left and the live one may share them.
        std::vector<Mark>                       marks;
        std::uint64_t                           markBytes = 0;   // what they may take
        static constexpr std::size_t            leastKept = 256; // tokens: fewer are read again in a few tenths of a second, and titles or suggestions would push the others out
        /// What the last forwardMany() keeps to take back its end: the recurrent state after each of its tokens but the last,
        /// and the drafter's hidden state after each token.
        struct Journal {
            std::size_t                     tokens = 0;   // 0: nothing to take back
            std::vector<std::vector<float>> recurrent;   // of the blocks on the host
            /// Of the blocks on the device, when the chunk is longer than the stores reserved there (journalStores).
            std::vector<std::vector<float>> device;
            bool                            onHost = false;
            std::vector<std::vector<float>> hidden;
        };
        Journal                                 journal;
        /// While tokens of a prompt are read whose logits nobody wants: their products may take the arithmetic the device has for prompts
        /// (compute::Device::reorderedProducts(), docs/adr/0099). Every one of them does, so that an answer does not depend on how its prompt
        /// was cut; the last token of a prompt and those generated keep the order of matvec.
        bool                                    readingPrompt = false;
        bool                                    promptTokens  = false;   // all of a prompt, its last token too: what they use is no recent use of generated ones
        std::size_t                             promptChunk = settings::defaultPromptChunk;   // tokens of the prompt processed together; 0: chunkOfPrompt() chooses
        /// The state after a prefix every conversation of a client starts with (the system prompt, the tools, the settings), kept
        /// to come back to when another conversation, or this one again, starts with it.
        struct Snapshot {
            std::vector<std::int32_t>           tokens;
            Mark                                end;      // the state after all of them
            std::vector<Mark>                   marks;    // and after fewer
            std::vector<kernels::QuantizedRows> caches;   // keys, values, indexer keys of every block of cachedBlocks()
            std::uint64_t                       lastUse = 0;

            std::uint64_t marksBytes() const {
                std::uint64_t all = 0;
                for (const auto& mark : marks) all += mark->bytes();
                return all;
            }
            std::uint64_t bytes() const {   // a state shared with another conversation counts for each
                std::uint64_t all = tokens.size() * sizeof(std::int32_t) + end->bytes() + marksBytes();
                for (const auto& rows : caches) all += rows.bytes();
                return all;
            }
        };
        /// What belongs to one conversation (docs/adr/0197). That of the one in use is in the members and the blocks, and its own entry holds
        /// nothing; exchange() trades the two.
        struct Conversation {
            std::vector<std::int32_t>           fed;
            bool                                midToken = false;
            Checkpoint                          checkpoint;
            std::vector<Mark>                   marks;
            std::vector<float>                  logits;
            Rows                                rows;
            std::vector<kernels::QuantizedRows> caches;       // as in Snapshot
            std::vector<std::size_t>            deviceRows;   // of each block of cachedBlocks()
            std::vector<std::vector<float>>     recurrent;    // memory then convState of each GDP block of the host
            std::vector<float>                  hidden, waiting;   // of the drafter
            std::optional<std::int32_t>         cachedFor;
            // The states of the mixers of the device: in a store taken from the journal, in the memory of the host when none is left, and
            // nowhere before the first token.
            std::optional<compute::StoreId>     store;
            std::vector<float>                  onHost;
        };
        std::vector<std::unique_ptr<Conversation>> conversations;   // by number, null once closed; empty: number 0 is alone
        std::size_t                             inUse = 0;
        std::size_t                             openConversations() const { return std::max<std::size_t>(1, static_cast<std::size_t>(std::ranges::count_if(conversations, [](const auto& c) { return c != nullptr; }))); }
        void                                    exchange(Conversation& with);
        /// Runs `what` with the host's side of a conversation in the members and the blocks; null: the one in use, already there.
        template <class What> decltype(auto)    as(Conversation* of, const What& what) {
            struct Lent {
                NemoChonk&    engine;
                Conversation* of;
                Lent(NemoChonk& to, Conversation* from) : engine(to), of(from) { if (of) engine.exchange(*of); }
                ~Lent() { if (of) engine.exchange(*of); }
                Lent(const Lent&) = delete;
                Lent& operator=(const Lent&) = delete;
            } const lent(*this, of);
            return what();
        }
        /// A request being answered, by generate() or serve().
        struct Answer {
            explicit Answer(Request& asked) : request(&asked) {}
            Request*             request;
            std::size_t          conversation = 0;
            Stats                stats;   // while another answer, or none, has its own in `counters`
            std::optional<Reply> reply;
            std::mt19937_64      random;
            std::int32_t         id = 0;         // the token to hand over and to read next
            bool                 partial = false, byProgram = false;   // as the drafts are judged when it is alone
            std::size_t          depth = 0;
        };
        std::vector<std::unique_ptr<Answer>>    answers;   // of serve()
        /// Exchanges the figures of the engine and those of an answer, for as long as it lives.
        struct Counting {
            Stats &here, &own;
            Counting(Stats& engine, Stats& answer) : here(engine), own(answer) { std::swap(here, own); }
            ~Counting() { std::swap(here, own); }
            Counting(const Counting&)            = delete;
            Counting& operator=(const Counting&) = delete;
        };
        /// Runs `what` with the counters and the conversation of an answer in their places.
        template <class What> decltype(auto)    with(Answer& answer, const What& what) {
            const Counting counting(counters, answer.stats);
            return as(parked(answer.conversation), what);
        }
        /// Reads the prompt of an answer and chooses its first token, in the conversation in use. False when it ends there.
        bool                                    begin(Answer& answer, const std::function<void()>& between);
        /// How the drafts of an answer that is alone are judged.
        void                                    settle(Answer& answer);
        /// Hands over a token of an answer that is alone, and what the pass that reads it accepts. False when it ends.
        bool                                    advance(Answer& answer);
        /// The figures of an answer that ends.
        void                                    conclude(Answer& answer);
        /// One token of each answer, in one pass where the device can.
        void                                    advanceTogether(Desk& desk);
        /// Tells the desk, and gives back the room of the conversation unless it is the last one.
        void                                    end(Desk& desk, std::size_t at, std::exception_ptr failure);
        void                                    admit(Desk& desk);
        bool                                    mayShare(Request& request);
        static bool                             sharable(const Request& request);
        /// Learns from a piece of a prompt, read while others are answered, how long the next one may be.
        void                                    timePiece(std::size_t tokens, double seconds);
        static constexpr std::size_t            leastBeside = 512;    // tokens: below, a piece fetches nearly as many experts, and takes nearly as long
        static constexpr double                 pauseBeside = 1.25;   // seconds that a piece may hold the other answers
        static constexpr int                    passesBeside = 4;     // at least, between two pieces: the first token of an answer often shows no text
        static constexpr double                 shareBeside = 0.5;    // of the time of a piece, what the others then have
        std::size_t                             pieceBeside = 2048;   // tokens of a prompt read at once while others are answered: to start with, then as timed
        bool                                    pieceAsked  = false;  // by LOCALMIND_PIECE_BESIDE: nothing is learnt
        std::array<double, 5>                   secondsPerToken{};    // by how many answers are computed together
        std::size_t                             sharingDeclined = 0;
        void                                    serve(Desk& desk) override;
        std::uint64_t                           roomForLeft(std::uint64_t asked) const;
        Conversation*                           parked(std::size_t number) { return number == inUse ? nullptr : conversations[number].get(); }
        /// The groups of the last forwardTogether() whose end may still be taken back, and the numbers of their conversations.
        std::vector<Group>                      sharing;
        std::vector<std::size_t>                sharingOf;
        /// Shares the rows of the attention caches of the device: to each conversation those it fills and an equal part of the others.
        void                                    shareRows(std::size_t needing = SIZE_MAX, std::size_t tokens = 0);
        /// Shares them again when the conversation in use is about to fill its part.
        void                                    makeRowsFor(std::size_t tokens) { makeRowsFor(inUse, tokens); }
        void                                    makeRowsFor(std::size_t number, std::size_t tokens);
        void                                    nothingToTakeBack() {
            journal.tokens = 0;
            sharing.clear();
            sharingOf.clear();
        }
        void                                    forgetRecorded() {
            nextRecorded = false;
            for (auto& ready : passesReady) ready.count = 0;
        }
        /// The programs recorded ahead are those of a conversation and of its rows.
        void                                    forgetProgramsAhead() {
            forgetRecorded();
            nothingToTakeBack();
        }
        std::vector<Snapshot>                   snapshots;
        /// The same at the last prompt of the conversations that another one replaced, the oldest first to go (docs/adr/0149).
        std::vector<Snapshot>                   left;
        std::uint64_t                           clock = 0;
        Stats                                   counters;
        std::vector<std::vector<std::uint32_t>> usage;
        std::vector<std::uint32_t>              prior;   // [layer * experts + expert], from the saved profile
        std::vector<std::uint32_t>              recent;  // the same, of generated tokens: routes::recentUse for each use, halved every routes::recentTokens
        std::size_t                             aged = 0;   // tokens since they were halved
        std::vector<std::uint32_t>              ranking;   // what warm() has to bring in: keys, most used first
        std::size_t                             warmed = 0;
        std::deque<Filling>                     fillings;   // on their way from the storage, the oldest first; they hold no place of the store, whose experts a pass may exchange
        std::vector<float>                      loadedProfile;   // what rankExperts() was given, for restartCaches()
        std::optional<Helper>                   helper;   // last: it stops before what its jobs use goes
    };

    // --- Loading ----------------------------------------------------------------------------------------------------

    const model::Tensor& NemoChonk::tensor(const std::string& name) const {
        const auto found = byName.find(name);
        if (found == byName.end()) throw std::runtime_error("tensor missing from the checkpoint: " + name);
        return *found->second;
    }
    const std::uint8_t* NemoChonk::view(const model::Tensor& t, std::size_t alignment) const {
        const auto& file  = *files.at(t.shard);
        const auto  whole = layout::slice({file.data, file.bytes}, t.offset, t.size);
        if (!whole) throw std::runtime_error("truncated weight file: " + t.name);
        return views.view(*whole, alignment);
    }
    const std::uint8_t* NemoChonk::bytes(const std::string& name) const { return view(tensor(name), 1); }
    const std::uint16_t* NemoChonk::vector16(const std::string& name, std::size_t count) const {
        const auto& t = tensor(name);
        if (t.dtype != model::DType::bf16 || t.size != count * 2) throw std::runtime_error("unexpected shape or type for " + name);
        return reinterpret_cast<const std::uint16_t*>(view(t, 2));
    }
    Matrix NemoChonk::matrix(const std::string& prefix) {
        const auto& t = tensor(prefix + ".weight");
        if (t.dtype != model::DType::bf16 || t.shape.size() != 2) throw std::runtime_error("expected a BF16 matrix: " + prefix);
        const auto*       stored = reinterpret_cast<const std::uint16_t*>(view(t, 2));
        const std::size_t rows = t.shape[0], columns = t.shape[1];
        if (!has(prefix + ".qscale_weight")) return {stored, rows, columns, false, {}, nullptr, nullptr};

        // The checkpoint keeps the latent weights of quantisation-aware training; the weights the model runs with
        // are their FP8 rounding under the stored block scales (one power of two per 32 inputs of each output).
        // They are computed once here and kept on one byte each, or as BF16, which represents every E4M3 value exactly.
        const auto& scaleTensor = tensor(prefix + ".qscale_weight");
        if (scaleTensor.dtype != model::DType::f32 || scaleTensor.shape.size() != 2 || scaleTensor.shape[0] != rows || scaleTensor.shape[1] * 32 != columns)
            throw std::runtime_error("unexpected FP8 scales for " + prefix);
        const auto* scales = reinterpret_cast<const float*>(view(scaleTensor, 4));
        const double since = util::seconds();   // the conversion alone: the views above are counted as copies
        if (packedTrunk) {
            owned8.emplace_back(rows * columns + rows * (columns / 32));
            std::uint8_t *codes = owned8.back().data(), *exponents = codes + rows * columns;
            // The scales of this family are E8M0 (params.json, use_ue8m0_for_qscales): powers of two, one byte each.
            if (!kernels::packFp8(stored, scales, rows, columns, codes, exponents)) throw std::runtime_error("an FP8 scale of " + prefix + " is not a power of two");
            convertedBytes += owned8.back().size(), conversionSeconds += util::seconds() - since;
            return {nullptr, rows, columns, true, {}, codes, exponents};
        }
        owned.emplace_back(rows * columns);
        std::uint16_t* effective = owned.back().data();
        kernels::parallelFor(rows, 8, [&](std::size_t begin, std::size_t end) {
            for (std::size_t r = begin; r < end; ++r)
                for (std::size_t block = 0; block < columns / 32; ++block) {
                    const float scale = scales[r * (columns / 32) + block], inverse = scale > 0 ? 1.0F / scale : 0.0F;
                    for (std::size_t i = block * 32; i < block * 32 + 32; ++i) {
                        const float value        = kernels::roundE4M3(bf16ToFloat(stored[r * columns + i]) * inverse) * scale;
                        effective[r * columns + i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
                    }
                }
        });
        convertedBytes += owned.back().size() * sizeof(std::uint16_t), conversionSeconds += util::seconds() - since;
        return {effective, rows, columns, true, {}, nullptr, nullptr};
    }
    std::vector<float> NemoChonk::floats(const std::string& name) const {
        const auto&        t = tensor(name);
        std::vector<float> out;
        const auto*        p = view(t, 1);
        if (t.dtype == model::DType::bf16) {
            out.resize(t.size / 2);
            for (std::size_t i = 0; i < out.size(); ++i) {
                std::uint16_t bits;
                std::memcpy(&bits, p + 2 * i, 2);
                out[i] = bf16ToFloat(bits);
            }
        }
        else if (t.dtype == model::DType::f32) {
            out.resize(t.size / 4);
            std::memcpy(out.data(), p, t.size);
        }
        else
            throw std::runtime_error("unexpected type for " + name);
        return out;
    }
    std::pair<Read, Write> NemoChonk::connection(const std::string& prefix, const std::string& norm) const {
        std::pair<Read, Write> wired;
        auto& [read, write]  = wired;
        read.gain            = vector16(norm, g.dim);
        const auto mixing    = floats(prefix + ".reader.read_logit");
        const auto writing   = floats(prefix + ".writer.write_logit");
        const auto retention = floats(prefix + ".writer.discount.retention_logit");
        for (std::size_t s = 0; s < streams; ++s) {
            read.factors[s]    = roundBf16(kernels::sigmoid(mixing[s]));   // the read factor is applied in the model dtype
            write.factors[s]   = 2.0F * kernels::sigmoid(writing[s]);
            write.retention[s] = 1.0F - g.maxForget * kernels::sigmoid(-retention[s]);
        }
        return wired;
    }

    void NemoChonk::loadSparseAttention(Block& b, const std::string& attention, bool fp8Cache) {
        b.indexQuery         = matrix(attention + ".indexer.wq_b");
        b.indexKey           = matrix(attention + ".indexer.wk");
        b.indexHeadWeights   = matrix(attention + ".indexer.weights_proj");
        b.indexKeyNormGain   = vector16(attention + ".indexer.k_norm.weight", g.indexDim);
        b.indexKeyNormBias   = vector16(attention + ".indexer.k_norm.bias", g.indexDim);
        b.indexQueryNormGain = vector16(attention + ".indexer.q_input_norm.weight", g.dim);
        b.indexQueryNormBias = vector16(attention + ".indexer.q_input_norm.bias", g.dim);
        if (b.wq.rows != g.queryHeads * g.headDim || b.wk.rows != g.headDim) throw std::runtime_error("unexpected sparse attention shapes in " + attention);
        // The cache holds FP8 with one scale per half vector for keys and values, one per key for the indexer.
        b.keys      = kernels::QuantizedRows(g.headDim, g.headDim / 2, fp8Cache);
        b.values    = kernels::QuantizedRows(g.headDim, g.headDim / 2, fp8Cache);
        b.indexKeys = kernels::QuantizedRows(g.indexDim, g.indexDim, quantize);
    }

    void NemoChonk::loadExperts(Block& b, const std::string& ffn) {
        b.w1           = matrix(ffn + ".shared_experts.w1");
        b.w2           = matrix(ffn + ".shared_experts.w2");
        b.gate         = matrix(ffn + ".gate");
        b.down         = matrix(ffn + ".routed_expert_down_proj");
        b.up           = matrix(ffn + ".routed_expert_up_proj");
        b.latentNorm   = vector16(ffn + ".routed_expert_norm.weight", g.latent);
        // The routed experts read the input of the block, before its mixer writes, and join the output of the shared one.
        Sublayer routed{.kind = Sublayer::Kind::routedExperts};
        routed.read.gain = vector16(ffn + ".shortcut_moe_pre_norm.weight", g.dim);
        if (!b.drafter) {   // the drafter has one residual stream: nothing to mix
            const auto read = floats(ffn + ".shortcut_moe_reader.read_logit");
            for (std::size_t s = 0; s < streams; ++s) routed.read.factors[s] = roundBf16(kernels::sigmoid(read[s]));
        }
        b.sublayers.push_back(routed);
        const auto& bias = tensor(ffn + ".router_biases");
        if (bias.dtype != model::DType::f32) throw std::runtime_error("router biases are expected in FP32");
        if (bias.size != g.experts * sizeof(float)) throw std::runtime_error("one router bias per expert is expected in " + ffn);
        b.routerBias = reinterpret_cast<const float*>(view(bias, 4));
        b.experts.resize(g.experts);
        bool contiguous = true;
        for (std::size_t e = 0; e < g.experts; ++e) {
            const auto expert = ffn + ".experts." + std::to_string(e);
            const auto& w1    = tensor(expert + ".w1.weight");
            if (w1.dtype != model::DType::u8 || w1.shape.size() != 2 || w1.shape[0] != g.expertHidden || w1.shape[1] * 2 != g.latent)
                throw std::runtime_error("unexpected MXFP4 expert shape in " + expert);
            // The kernels read two matrices and their scales of these sizes, whatever the file says.
            const std::uint64_t codes = g.expertHidden * g.latent / 2, scales = g.expertHidden * g.latent / 32;
            for (const auto& [part, size] : {std::pair{".w1.weight", codes}, std::pair{".w1.weight_scale", scales}, std::pair{".w2.weight", codes}, std::pair{".w2.weight_scale", scales}})
                if (tensor(expert + part).size != size) throw std::runtime_error("unexpected size of " + expert + part);
            b.experts[e] = {bytes(expert + ".w1.weight"), bytes(expert + ".w1.weight_scale"), bytes(expert + ".w2.weight"), bytes(expert + ".w2.weight_scale")};
            // The store reads an expert in one piece: its four tensors must follow each other in one shard.
            const Expert laid = expertAt(b.experts[e].w1);
            contiguous        = contiguous && laid.s1 == b.experts[e].s1 && laid.w2 == b.experts[e].w2 && laid.s2 == b.experts[e].s2;
            b.extents.push_back({w1.shard, w1.offset, g.expertHidden * g.latent + g.expertHidden * g.latent / 16});
        }
        if (!contiguous) b.extents.clear();
    }

    void NemoChonk::loadDrafter(const Json& parameters) {
        const Json& dsa = parameters["mtp"]["dsa"];
        if (static_cast<std::size_t>(dsa["topk"].asInt(static_cast<std::int64_t>(g.topK))) != g.topK || static_cast<std::size_t>(dsa["n_heads"].asInt(static_cast<std::int64_t>(g.indexHeads))) != g.indexHeads ||
            static_cast<std::size_t>(dsa["head_dim"].asInt(static_cast<std::int64_t>(g.indexDim))) != g.indexDim)
            throw std::runtime_error("unsupported drafter indexer geometry");
        draftDepth       = static_cast<std::size_t>(std::clamp<std::int64_t>(parameters["mtp"]["depth"].asInt(3), 1, 3));
        auto d           = std::make_unique<Drafter>();
        d->embeddingNorm = vector16("mtp_norm_e.weight", g.dim);
        d->hiddenNorm    = vector16("mtp_norm_h.weight", g.dim);
        d->norm          = vector16("mtp_norm.weight", g.dim);
        d->input         = matrix("mtp_linear");
        if (d->input.rows != g.dim || d->input.columns != 2 * g.dim) throw std::runtime_error("unexpected drafter input projection");
        const std::string layer = "mtp_layers.0", attention = layer + ".attention";
        Block&            b     = d->block;
        b.drafter               = true;
        // One residual stream, that nothing mixes nor discounts: only the gains are read, and runBlock() adds the updates.
        b.sublayers.push_back({Sublayer::Kind::sparseAttention, Sublayer::State::cache, 0, {.gain = vector16(layer + ".attention_norm.weight", g.dim)}, Write{}});
        b.wq                    = matrix(attention + ".wq");
        b.wk                    = matrix(attention + ".wk");
        b.wv                    = matrix(attention + ".wv");
        b.wo                    = matrix(attention + ".wo");
        // params.json asks for a full-precision attention cache in the drafter (docs/spec, G-12).
        loadSparseAttention(b, attention, quantize && (draftsByProgram || dsa["fp8_kv_cache"].asBool(true)));
        loadExperts(b, layer);
        b.sublayers.push_back({Sublayer::Kind::feedForward, Sublayer::State::none, 1, {.gain = vector16(layer + ".ffn_norm.weight", g.dim)}, Write{}});
        drafter = std::move(d);
    }

    Expert NemoChonk::expertAt(const std::uint8_t* base) const {
        const std::size_t codes = g.expertHidden * g.latent / 2, hiddenScales = g.expertHidden * g.latent / 32;
        // w1, its scales, w2, its scales: hidden x latent then latent x hidden, two weights per byte, one scale per 32.
        return {base, base + codes, base + codes + hiddenScales, base + 2 * codes + hiddenScales};
    }

    void NemoChonk::openStore(const model::ModelInfo& info, std::uint64_t arenaBytes, bool forDevice, std::uint64_t reachable) {
        std::vector<experts::Extent> extents(usage.size() * g.experts);
        for (const Block& b : blocks) {
            if (!b.mixture()) continue;
            if (b.extents.empty()) return;   // a checkpoint that scatters the tensors of an expert stays mapped
            std::copy(b.extents.begin(), b.extents.end(), extents.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(b.moeIndex) * g.experts));
        }
        constexpr unsigned readers = 8;   // as many as the parallel probe of the disk (lm.hw)
        // A device that lacks some experts copies them straight from memory of its driver. It cannot be paged out: only with room to spare.
        struct NoMemory {};
        const auto memory = [this, forDevice, reachable](std::size_t bytes, std::size_t count) -> std::vector<std::uint8_t*> {
            const auto now = hw::memoryNow();
            if (device && cache.enabled() && !cache.holdsAll() && std::uint64_t{bytes} * count <= reachable && experts::leavesRoom(std::uint64_t{bytes} * count, now.available, now.total)) arenaBlocks = device->hostBlocks(bytes, count);
            if (forDevice && arenaBlocks.empty()) throw NoMemory{};
            return arenaBlocks;
        };
        try {
            store = std::make_unique<experts::Store>(info.shards, std::move(extents), arenaBytes, readers, g.expertsPerToken, reads::Factory{}, true, memory);
        }
        catch (const NoMemory&) {
            return;   // the weight files stay mapped
        }
        if (!store->inGivenMemory()) return;
        for (const auto* block : arenaBlocks) arenaSlots.push_back(device->hostSlot(block));
        if (std::ranges::find(arenaSlots, compute::Device::noSlot) != arenaSlots.end()) arenaSlots.clear();
    }

    void NemoChonk::settleMissingExperts(MissingExperts asked) {
        missingExperts = MissingExperts::processor;
        if (!tokenPrograms || !cache.enabled() || cache.holdsAll() || integerExperts) return;   // no program would stop, or none runs
        if (arenaSlots.empty() || asked == MissingExperts::processor) return;
        if (asked == MissingExperts::automatic) {
            // Two: what a program of Mistral 5 Nano lacks at a stop, on average.
            std::tie(missedByProcessor, missedOverLink) = timeMissingExperts(std::min<std::size_t>(2, g.expertsPerToken));
            if (missedOverLink >= missedByProcessor) return;
        }
        missingExperts = MissingExperts::inPlace;
        keepsRead      = device->keptExperts() > 0 && expertcache::coverAll(store->capacity(), cache.slots(), usage.size() * g.experts);
        if (keepsRead) recent.assign(usage.size() * g.experts, 0);
    }

    std::uint64_t NemoChonk::openLanding(MissingExperts asked, std::uint64_t arenaBytes, std::uint64_t reachable) {
        if (groupedTokens == 0 || !groupsAsked || !tokenPrograms || !cache.enabled() || cache.holdsAll() || integerExperts) return 0;
        const auto          now   = hw::memoryNow();
        const std::uint64_t count = std::min<std::uint64_t>({mostLanding, arenaBytes / 2 / bytesPerExpert(), reachable / bytesPerExpert()});
        if (count == 0 || !experts::leavesRoom(count * bytesPerExpert(), now.available, now.total)) return 0;
        landing = device->hostBlocks(bytesPerExpert(), static_cast<std::size_t>(count));
        if (landing.empty()) return 0;
        for (const auto* block : landing) landingSlots.push_back(device->hostSlot(block));
        bool reached = std::ranges::find(landingSlots, compute::Device::noSlot) == landingSlots.end();
        if (reached && asked == MissingExperts::automatic) {
            std::tie(missedByProcessor, missedOverLink) = timeMissingExperts(std::min<std::size_t>({2, g.expertsPerToken, landing.size()}));
            reached                                     = missedOverLink < missedByProcessor;
        }
        if (!reached) closeLanding();
        return landing.size() * bytesPerExpert();
    }

    void NemoChonk::closeLanding() {
        if (landing.empty()) return;
        landing.clear();
        landingSlots.clear();
        device->releaseHostBlocks();
    }

    void NemoChonk::settlePairedExperts(std::optional<bool> asked) {
        if (!device || !device->canPairExperts()) return;
        if (!asked && groups()) std::tie(decodedByPairs, decodedOneByOne) = timePairedExperts();
        device->pairExperts(asked.value_or(decodedByPairs <= decodedOneByOne));   // the same bits: either way will do when they are as fast
    }

    template <class Record, class From>
    std::uint32_t NemoChonk::fewestTokens(std::uint32_t most, std::uint32_t least, const char* step, const Record& record, const From& from) {
        constexpr std::uint32_t repeats = 4;   // enough steps in a submission for its own cost not to decide
        std::uint32_t           found   = UINT32_MAX;
        for (std::uint32_t tokens = most; tokens >= least; tokens /= 2) {
            compute::Program program;
            for (std::uint32_t again = 0; again < repeats; ++again) record(program, tokens, again == 0);
            const auto timed = [&](std::uint32_t threshold) {
                from(threshold);
                const double began = util::seconds();
                device->run(program);
                return (util::seconds() - began) / repeats;
            };
            const auto times = trials::against([&] { return timed(1); }, [&] { return timed(UINT32_MAX); });
            attentionTimes.push(Json::object().set("step", step).set("tokens", tokens).set("togetherSeconds", times.first).set("apartSeconds", times.second));
            if (times.first > times.second) break;   // fewer tokens fill the device even less
            found = tokens;
        }
        from(found);   // the same bits either way
        return found;
    }

    void NemoChonk::settleAttention() {
        if (!device) return;
        const auto u = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        // Whether the user chose, to compare speeds; 0: never.
        const auto forced = [&](const char* name, const auto& from) {
            const auto value = util::env(name);
            if (value.empty()) return false;
            const auto least = static_cast<std::uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
            from(least == 0 ? UINT32_MAX : least);
            return true;
        };
        const auto fourHeads = [&](std::uint32_t tokens) { device->weighFourHeadsFrom(tokens); };
        const auto sharing   = [&](std::uint32_t tokens) { device->shareKeysFrom(tokens); };
        const bool weighs = device->fourHeadsFrom() != 0 && !forced("LOCALMIND_FOUR_HEADS_FROM", fourHeads), scores = device->sharedKeysFrom() != 0 && !forced("LOCALMIND_SHARED_KEYS_FROM", sharing);
        const auto holding = util::env("LOCALMIND_FEW_REGISTERS");
        if (!holding.empty()) device->holdFewer(holding != "0");
        const bool holds = device->canHoldFewer() && holding.empty();
        if (!groups() || attentionsOnDevice == 0) return;
        const auto block = std::ranges::find_if(blocks, [](const Block& b) { return !b.recurrent(); });
        if (block == blocks.end()) return;
        const std::uint32_t counts = std::min(64U, u(groupedTokens));
        if (weighs || holds) {
            const std::uint32_t      heads = u(g.queryHeads), width = u(g.headDim), positions = u(std::min(g.topK, deviceCapacity));
            const compute::Address   selectedAt = deviceScratch, queriesAt = selectedAt + positions, weighedAt = queriesAt + counts * heads * width, outAt = weighedAt + counts * heads * (positions + 1);
            const std::vector<float> queries(std::size_t{counts} * heads * width, 0.5F);
            std::vector<float>       selected(positions);
            for (std::uint32_t i = 0; i < positions; ++i) selected[i] = std::bit_cast<float>(i);
            const auto record = [&](compute::Program& program, std::uint32_t tokens, bool begins) {
                if (begins) program.upload(selected.data(), selectedAt, positions), program.upload(queries.data(), queriesAt, u(queries.size()));
                for (std::uint32_t t = 0; t < tokens; ++t)
                    program.sparseAttend(queriesAt + t * heads * width, block->keysAt, block->valuesAt, selectedAt, positions, positions, heads, width, weighedAt + t * heads * (positions + 1), outAt + t * heads * width);
                program.abreast(tokens);
            };
            if (holds) {   // first: how many tokens it takes to weigh four heads together depends on it
                constexpr int     repeats = 4;
                compute::Program  program;
                for (int again = 0; again < repeats; ++again) record(program, counts, again == 0);
                const auto usual = device->fourHeadsFrom();
                if (weighs) fourHeads(1);
                const auto timed = [&](bool few) {
                    device->holdFewer(few);
                    const double began = util::seconds();
                    device->run(program);
                    return (util::seconds() - began) / repeats;
                };
                const auto times = trials::against([&] { return timed(true); }, [&] { return timed(false); });
                attentionTimes.push(Json::object().set("step", "registers").set("tokens", counts).set("fewSeconds", times.first).set("manySeconds", times.second));
                device->holdFewer(times.first <= times.second);   // the same bits either way
                fourHeads(usual);
            }
            if (weighs) fewestTokens(counts, 8, "attend", record, fourHeads);
        }
        if (scores) {
            const std::uint32_t      heads = u(g.indexHeads), width = u(g.indexDim), row = heads * (width + 1);
            const auto               room      = static_cast<std::uint32_t>(std::min<std::size_t>(deviceScratchFloats / counts, UINT32_MAX));
            const std::uint32_t      positions = room > row ? std::min({room - row, u(deviceCapacity), 8192U}) : 0;   // of a conversation long enough for this to count
            if (positions == 0) return;
            const compute::Address   queriesAt = deviceScratch, weightsAt = queriesAt + counts * heads * width, scoresAt = weightsAt + counts * heads;
            const std::vector<float> asked(std::size_t{counts} * row, 0.5F);
            fewestTokens(counts, 8, "score", [&](compute::Program& program, std::uint32_t tokens, bool begins) {
                if (begins) program.upload(asked.data(), queriesAt, u(asked.size()));
                for (std::uint32_t t = 0; t < tokens; ++t) program.indexerScores(block->indexAt, positions, queriesAt + t * heads * width, weightsAt + t * heads, heads, width, 0.5F, scoresAt + t * positions);
                program.abreast(tokens);
            }, sharing);
        }
    }

    void NemoChonk::settleRecurrence(int adapter) {
        if (!device || !device->canSpreadRecurrence()) return;
        if (const auto asked = util::env("LOCALMIND_WIDE_RECURRENCE"); !asked.empty()) return device->spreadRecurrence(asked != "0");
        // Beside the cooperative matrices it always was the faster by far: their answers stay what they are (docs/adr/0108).
        const auto block = std::ranges::find_if(blocks, [](const Block& b) { return b.recurrent() && b.decayParameters.valid(); });
        if (device->reorderedProducts() || block == blocks.end()) return;
        // The two do not give the same bits. One measurement holds for the process, so that every engine of it answers alike.
        static std::mutex                                              access;
        static std::map<std::string, std::pair<double, double>>        measured;
        const std::string                                              of = device->name() + "/" + std::to_string(adapter) + "/" + std::to_string(g.heads) + "x" + std::to_string(g.keyDim) + "x" + std::to_string(g.valueDim) + "x" + std::to_string(g.updates);
        const std::lock_guard                                          lock(access);
        auto                                                           known = measured.find(of);
        if (known == measured.end()) {
            const auto          u = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
            const std::uint32_t memory = u(memorySize()), all = u(channels(*block)), logits = u(g.heads * (1 + g.updates)), row = u(g.heads * g.valueDim);
            const std::size_t   room   = deviceScratchFloats > memory ? (deviceScratchFloats - memory) / (std::size_t{all} + logits + row) : 0;
            const auto          tokens = u(std::min<std::size_t>(room, 32));   // of a prompt
            constexpr std::uint32_t      repeats  = 4;
            const compute::Address       memoryAt = deviceScratch, inputsAt = memoryAt + memory, logitsAt = inputsAt + tokens * all, readAt = logitsAt + tokens * logits;
            const std::vector<float>     zeros(memory, 0.0F), inputs(std::size_t{tokens} * (std::size_t{all} + logits), 0.5F);
            const compute::GdpSizes      sizes{u(g.heads), u(g.keyDim), u(g.valueDim), u(g.updates)};
            compute::Program             program;
            program.upload(zeros.data(), memoryAt, memory);
            program.upload(inputs.data(), inputsAt, u(inputs.size()));
            for (std::uint32_t again = 0; again < repeats; ++again)
                program.gdpRecur(block->decayParameters, sizes, memoryAt, inputsAt, inputsAt + u(block->wq.rows), inputsAt + u(block->wq.rows + block->wk.rows), logitsAt, readAt, tokens, all, logits);
            const auto timed = [&](bool wide) {
                device->spreadRecurrence(wide);
                const double began = util::seconds();
                device->run(program);
                return (util::seconds() - began) / repeats;
            };
            // No room for a token: not measured, and as binding for the engines that follow.
            const auto times = tokens == 0 ? trials::Times{} : trials::against([&] { return timed(true); }, [&] { return timed(false); });
            known            = measured.emplace(of, std::pair{times.first, times.second}).first;
        }
        std::tie(recurredWide, recurredByRow) = known->second;
        // Twice as fast at least: near a tie, the answers would change from one load to the next for nothing.
        device->spreadRecurrence(recurredWide > 0 && 2 * recurredWide <= recurredByRow);
    }

    std::pair<double, double> NemoChonk::timePairedExperts() {
        constexpr std::size_t each = compute::Program::usesPerJob;
        const auto            u    = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        // Other experts in every job, as in a prompt: none waits in a cache of the device. Within the room of routedExpertsGrouped().
        const std::size_t     jobs = std::min({groupedUses / each, groupedTokens * g.expertsPerToken / each, static_cast<std::size_t>(device->expertSlots())}), uses = jobs * each, count = std::min<std::size_t>(groupedTokens, 256);
        if (jobs == 0) return {};
        const compute::Address latentsAt = latentsPlace(), hiddenAt = (latentsAt + u(count * g.latent) + 3) / 4 * 4, outputsAt = hiddenAt + u(uses * g.expertHidden), jobsAt = outputsAt + u(uses * g.latent), usesAt = jobsAt + u(3 * jobs);
        const std::vector<float> latents(count * g.latent, 0.5F);
        std::vector<float>       table, rows;
        for (std::size_t j = 0; j < jobs; ++j)
            for (const std::size_t word : {j, j * each, each}) table.push_back(std::bit_cast<float>(u(word)));
        for (std::size_t i = 0; i < uses; ++i) rows.push_back(std::bit_cast<float>(u(i % count)));
        for (std::size_t i = 0; i < uses; ++i) rows.push_back(std::bit_cast<float>(u(i)));
        compute::Program program;
        program.upload(latents.data(), latentsAt, u(latents.size()));
        program.upload(table.data(), jobsAt, u(table.size()));
        program.upload(rows.data(), usesAt, u(rows.size()));
        program.groupedProducts(table.data(), u(jobs), jobsAt, usesAt, u(uses), latentsAt, u(count), hiddenAt, outputsAt, u(uses), true);
        const auto timed = [&](bool pairs) {
            device->pairExperts(pairs);
            const double began = util::seconds();
            device->run(program);
            return util::seconds() - began;
        };
        const auto times = trials::against([&] { return timed(true); }, [&] { return timed(false); });
        return {times.first, times.second};
    }

    std::pair<double, double> NemoChonk::timeMissingExperts(std::size_t count) {
        if (missedTimes) return *missedTimes;
        const auto            k = static_cast<std::uint32_t>(count), latent = static_cast<std::uint32_t>(g.latent), hidden = static_cast<std::uint32_t>(g.expertHidden);
        const compute::Address latentAt = deviceToken, chosenAt = latentAt + latent, hiddenAt = chosenAt + 3 * k, outputsAt = hiddenAt + k * hidden, scratchAt = outputsAt + k * latent;
        std::vector<float>    in(g.latent, 0.5F), slots(count), out(count * g.latent), flag(1);
        std::size_t next = 0;   // other experts at each round: none is in a cache of the processor or of the device
        const auto& blocksOf = landing.empty() ? arenaBlocks : landing;
        const auto& slotsOf  = landing.empty() ? arenaSlots : landingSlots;
        const auto  take     = [&] { return next++ % blocksOf.size(); };
        const auto  link = [&] {
            for (auto& slot : slots) slot = std::bit_cast<float>(slotsOf[take()]);
            compute::Program program;
            program.upload(in.data(), latentAt, latent);
            program.upload(slots.data(), chosenAt + k, k);
            program.routedProducts(chosenAt, k, latentAt, hiddenAt, outputsAt, scratchAt);
            program.download(outputsAt, out.data(), k * latent);
            const double began = util::seconds();
            device->run(program);
            return util::seconds() - began;
        };
        const auto processor = [&] {
            std::vector<const std::uint8_t*> from(count);
            for (auto& block : from) {
                block = blocksOf[take()];
                for (std::size_t at = 0; at < bytesPerExpert(); at += 4096) (void)*const_cast<const volatile std::uint8_t*>(block + at);   // nothing has met these pages yet: their faults are not the time of an expert
            }
            const double began = util::seconds();
            kernels::parallelFor(count, 1, [&](std::size_t begin, std::size_t end) {
                std::vector<float> between(g.expertHidden);
                for (std::size_t e = begin; e < end; ++e) computeExpert(expertAt(from[e]), in.data(), between.data(), out.data() + e * g.latent);
            });
            compute::Program resumed;   // what a stop costs beside them: the program is submitted again, with what the host made
            resumed.upload(out.data(), latentAt, latent);
            resumed.download(latentAt, flag.data(), 1);
            device->run(resumed);
            return util::seconds() - began;
        };
        const auto times = trials::against(processor, link);
        return {times.first, times.second};
    }

    void NemoChonk::resetCounters() {
        counters = Stats{};
        if (store) storeSpanned = store->traffic();
    }

    void NemoChonk::countStorageReads() {
        if (!store) return;
        const auto traffic      = store->traffic();
        // What was read since they were last counted: the figures may be those of another answer then.
        counters.expertBytesSsd += traffic.bytes - storeSpanned.bytes;
        counters.ssdReads       += traffic.reads - storeSpanned.reads;
        counters.ssdReadSeconds += traffic.seconds - storeSpanned.seconds;
        probe.read(traffic.bytes - storeSpanned.bytes, traffic.seconds - storeSpanned.seconds);
        storeSpanned = traffic;
    }

    std::uint32_t NemoChonk::submit(const compute::Program& program) const {
        const auto wait = probe.wait(timeline::Queue::deviceCompute);
        device->run(program);
        return wait.id();
    }

    std::uint32_t NemoChonk::waitFor(const execution::Ticket& ticket) const {
        const auto wait = probe.wait(timeline::Queue::deviceCompute);
        device->wait(ticket);
        return wait.id();
    }

    void NemoChonk::forgetCachedExperts() {
        cache.forget();
        if (recorder) recorder->forget();
    }

    void NemoChonk::setFixedRoutes(routes::FixedRoutes* to) {
        if (to != nullptr) settleFillings();
        if (to != nullptr && (to->layers() != usage.size() || to->experts() != g.experts || to->expertsPerToken() != g.expertsPerToken))
            throw std::runtime_error("the recorded routes are those of a model of another shape");
        fixed = to;
    }

    void NemoChonk::setProbe(insight::Probe* to) {
        insight = to;
        if (insight != nullptr) insight->open({.layers = blocks.size(), .streams = streams, .routedLayers = usage.size(), .expertsPerToken = g.expertsPerToken, .experts = g.experts, .width = g.dim});
    }

    void NemoChonk::showTokens(std::span<const std::int32_t> read) {
        insight->begin(fed.size(), read.size());
        for (std::size_t t = 0; insight->wantsStates() && t < read.size(); ++t) insight->word(fed.size() + t, tokens->piece(read[t], true));
    }

    void NemoChonk::show(std::uint64_t position, std::size_t layer, const float* of) {
        insight->streams(position, layer, {of, streams * g.dim});
        if (!insight->wantsStates()) return;
        scratch::Arena::Frame frame(temporaries);
        const auto            read = frame.floats(g.dim);
        readOut(of, read.data());
        insight->state(position, layer, read);
    }

    /// The `top` highest of the logits, with their share of the softmax.
    static std::vector<Engine::Guess> likeliest(std::span<const float> logits, std::size_t top) {
        std::vector<Engine::Guess> best(std::min(top, logits.size()));
        std::vector<std::int32_t>  order(logits.size());
        std::iota(order.begin(), order.end(), 0);
        std::ranges::partial_sort(order, order.begin() + static_cast<std::ptrdiff_t>(best.size()), std::greater{}, [&](std::int32_t id) { return logits[static_cast<std::size_t>(id)]; });
        if (best.empty()) return best;
        const float highest = logits[static_cast<std::size_t>(order.front())];
        double      sum     = 0;
        for (const float v : logits) sum += std::exp(static_cast<double>(v - highest));
        for (std::size_t k = 0; k < best.size(); ++k) best[k] = {order[k], static_cast<float>(std::exp(static_cast<double>(logits[static_cast<std::size_t>(order[k])] - highest)) / sum)};
        return best;
    }

    std::vector<std::vector<Engine::Guess>> NemoChonk::readStates(std::span<const float> states, std::size_t top) {
        if (states.size() % g.dim != 0) throw std::runtime_error("states of another model");
        const std::size_t  count = states.size() / g.dim;
        std::vector<float> all(count * g.vocabulary);
        productsChunk(count, {{&head, states.data(), all.data()}});
        std::vector<std::vector<Guess>> out(count);
        kernels::parallelFor(count, 1, [&](std::size_t begin, std::size_t end) {
            for (std::size_t n = begin; n < end; ++n) out[n] = likeliest(std::span<const float>(all).subspan(n * g.vocabulary, g.vocabulary), top);
        });
        return out;
    }

    void NemoChonk::setRouteRecorder(routes::Recorder* to) {
        if (to != nullptr) settleFillings();
        if (store) store->observe({});
        recorder = to;
        if (recorder == nullptr) return;
        routes::Start start;
        start.layers = usage.size(), start.experts = g.experts, start.expertsPerToken = g.expertsPerToken, start.expertBytes = bytesPerExpert();
        start.slots = cache.slots(), start.used = cache.used(), start.drawn = cache.drawn(), start.owners = cache.owners();
        for (const auto& layer : usage) start.usage.insert(start.usage.end(), layer.begin(), layer.end());
        start.prior  = prior;
        start.recent = recent;
        start.aged   = aged;
        if (store) {
            const auto contents = store->contents();
            start.arenaSlots = contents.experts.size(), start.arenaUsed = contents.used, start.arenaDrawn = contents.drawn, start.arena = contents.experts;
            start.extents.resize(usage.size() * g.experts);
            for (const Block& b : blocks) {
                if (!b.mixture()) continue;
                for (std::size_t e = 0; e < b.extents.size(); ++e)
                    start.extents[static_cast<std::size_t>(b.moeIndex) * g.experts + e] = {b.extents[e].shard, b.extents[e].offset, b.extents[e].bytes};
            }
        }
        recorder->begin(start);
        if (store)
            store->observe([to](std::span<const std::uint32_t> asked, std::span<const experts::Read> read) {
                std::vector<routes::ArenaRead> events;
                for (const auto& r : read) events.push_back({r.expert, r.slot, r.evicted});
                to->arena(asked, events);
            });
    }

    void NemoChonk::restartCaches() {
        reset();
        settleFillings();
        // A device that holds every expert was filled at load and keeps them: there is nothing it could hold differently.
        const bool emptied = cache.slots() > 0 && !cache.holdsAll();
        if (emptied) cache.forget();
        lendAhead(groupedChunk);   // as after a load
        if (store) store->clear();
        for (auto& layer : usage) std::fill(layer.begin(), layer.end(), 0);
        std::ranges::fill(recent, 0U);
        aged = 0;
        cache.reseed();
        if (recorder) recorder->restart(emptied);
        ranking.clear();
        warmed = 0;
        seedProfile(loadedProfile);
        rankExperts(loadedProfile);
        while (warm(256)) {
        }
    }

    experts::Store::Heat NemoChonk::heat() const {
        // What the device holds needs no copy in the arena: it goes first.
        return [this](std::uint32_t key) { return cache.holds(key) ? 0 : worth(key) + 1; };
    }

    void NemoChonk::rankExperts(const std::vector<float>& profile) {
        const std::size_t every = usage.size() * g.experts;
        const auto        used  = [&](std::size_t key) { return profile.size() == every && profile[key] > 0; };   // no profile, or that of another model: none is
        for (std::size_t key = 0; key < every; ++key)
            if (used(key)) ranking.push_back(static_cast<std::uint32_t>(key));
        std::stable_sort(ranking.begin(), ranking.end(), [&](std::uint32_t l, std::uint32_t r) { return profile[l] > profile[r]; });
        // Where the device reads the experts it lacks in the arena, one that is not there stops a pass until the storage gives it: those nobody
        // has asked for yet come after the others, a few of every layer at a time (docs/adr/0156). Only with room for all of them: they would
        // otherwise take the place of experts that a request has brought in.
        if (store && missingExperts == MissingExperts::inPlace && cache.slots() + store->capacity() >= every)
            for (std::size_t e = 0; e < g.experts; ++e)
                for (std::size_t layer = 0; layer < usage.size(); ++layer)
                    if (const std::size_t key = layer * g.experts + e; !used(key)) ranking.push_back(static_cast<std::uint32_t>(key));
        // A device that holds every expert was filled at load. Mapped files have no size of their own: the page cache takes them.
        if (cache.slots() > 0 && cache.slots() >= every) ranking.clear();
        else if (store) ranking.resize(std::min(ranking.size(), cache.slots() + store->capacity()));
    }

    bool NemoChonk::warm(std::size_t experts) {
        // The storage has more to read while a batch is put in its place: waiting for one before asking for the next left the drive idle (docs/adr/0180).
        if (fillsForRequests()) askAhead(experts, 3);
        if (!fillings.empty()) {   // of these, or of what a request has asked for: one batch a call, so that the next request may come in between
            fill(fillings.front());
            fillings.pop_front();
            return !fillings.empty() || warmed < ranking.size();
        }
        if (warmed >= ranking.size() || experts == 0) return false;
        fill(nextFilling(experts));
        return warmed < ranking.size();
    }

    bool NemoChonk::fillsForRequests() const {
        // A recorded or replayed run depends on its calls only, never on when a read ends.
        // Nor in a small arena: an expert being read keeps its place, and the passes ask for up to three blocks of them at once.
        return store && missingExperts == MissingExperts::inPlace && cache.slots() + store->capacity() >= usage.size() * g.experts && store->capacity() >= 4 * g.experts && recorder == nullptr && fixed == nullptr;
    }

    void NemoChonk::fillDevice(const std::function<bool()>& cancelled) {
        if (!fillsForRequests()) return;
        const double start = util::seconds();
        const auto   coming = [&] { return std::ranges::any_of(fillings, [](const Filling& f) { return std::ranges::find(f.forDevice, true) != f.forDevice.end(); }); };
        while ((warmed < std::min(cache.slots(), ranking.size()) || coming()) && util::seconds() - start < longestFilling && !(cancelled && cancelled())) {
            if (!fillBeside(beforePrompt)) return;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }

    bool NemoChonk::fillBeside(std::size_t experts) {
        if ((warmed >= ranking.size() && fillings.empty()) || !fillsForRequests()) return false;
        while (!fillings.empty() && !store->reading(fillings.front().keys)) {
            // Those a pass has sent away meanwhile, or whose read failed, are not waited for: a pass that needs one asks for it.
            Filling there;
            for (std::size_t i = 0; i < fillings.front().keys.size(); ++i)
                if (const auto key = fillings.front().keys[i]; fillings.front().forDevice[i] && inArena(key)) there.keys.push_back(key), there.forDevice.push_back(true);
            fillings.pop_front();
            if (!there.keys.empty()) fill(there);
        }
        askAhead(experts, 2);
        return !fillings.empty();
    }

    void NemoChonk::askAhead(std::size_t experts, std::size_t batches) {
        const std::size_t some = std::min(experts, store->capacity() / 16);
        while (some > 0 && fillings.size() < batches && warmed < ranking.size()) {
            fillings.push_back(nextFilling(some));
            requestExperts(fillings.back().keys, true);   // the places are given back at once, the reads go on; those a pass waits for go first
        }
    }

    void NemoChonk::settleFillings() {
        for (; !fillings.empty(); fillings.pop_front()) (void)requestExperts(fillings.front().keys).drained();
    }

    NemoChonk::Filling NemoChonk::nextFilling(std::size_t experts) {
        const std::size_t first = warmed;
        std::size_t       count = std::min(experts, ranking.size() - first);
        if (store) count = std::min(count, store->capacity());
        warmed += count;

        // The first of the ranking go to the free slots of the device, those after them to the system memory.
        Filling     filling;
        std::size_t free = cache.slots() - cache.used();
        for (std::size_t i = first; i < first + count; ++i) {
            const std::uint32_t key = ranking[i];
            if (cache.holds(key)) continue;   // a generation has taken it in
            const bool device_ = i < cache.slots() && free > 0;
            if (device_) --free;
            filling.keys.push_back(key);
            filling.forDevice.push_back(device_);
        }
        return filling;
    }

    void NemoChonk::fill(const Filling& filling) {
        const auto&           keys = filling.keys;
        experts::Store::Batch held;
        if (store) held = requestExperts(keys);
        std::vector<const Block*> mixtures(usage.size(), nullptr);
        for (const auto& b : blocks)
            if (b.mixture()) mixtures[static_cast<std::size_t>(b.moeIndex)] = &b;

        std::vector<Expert>        sources(keys.size());
        std::atomic<bool> lost{false};
        kernels::parallelFor(keys.size(), 1, [&](std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                if (store) {
                    const std::uint8_t* read = held.wait(i);
                    if (read == nullptr) lost = true;
                    else sources[i] = expertAt(read);
                    continue;
                }
                sources[i] = mixtures[keys[i] / g.experts]->experts[keys[i] % g.experts];
                // Mapped: one byte of each page brings the expert into the page cache, several experts at a time. Each tensor
                // within its own bounds: nothing says that a mapped expert is in one piece.
                const auto touch = [](const volatile std::uint8_t* tensor, std::size_t bytes) {
                    for (std::size_t at = 0; at < bytes; at += 4096) (void)tensor[at];
                    (void)tensor[bytes - 1];
                };
                const std::size_t codes = g.expertHidden * g.latent / 2, scales = g.expertHidden * g.latent / 32;
                touch(sources[i].w1, codes);
                touch(sources[i].s1, scales);
                touch(sources[i].w2, codes);
                touch(sources[i].s2, scales);
            }
        });
        checkRead(lost);
        std::vector<compute::Device::ExpertUpload> uploads;
        std::vector<std::uint32_t>                 put;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (!filling.forDevice[i] || cache.holds(keys[i]) || cache.used() >= cache.slots()) continue;   // a pass may have taken it in, or the last free slot
            const std::uint32_t slot = cache.put(keys[i]);
            put.push_back(keys[i]);
            uploads.push_back({slot, sources[i].w1, sources[i].s1, sources[i].w2, sources[i].s2});
        }
        if (recorder && !put.empty()) recorder->put(put);
        if (!uploads.empty()) device->storeExperts(uploads);
    }

    void NemoChonk::seedProfile(const std::vector<float>& profile) {
        if (profile.size() != usage.size() * g.experts) return;
        double total = 0;
        for (const float w : profile) total += w;
        if (!(total > 0)) return;
        constexpr double weight = 56000;   // 200 tokens of Mistral 5 Nano
        const double     scale  = std::min(1.0, weight / total);
        prior.resize(profile.size());
        for (std::size_t i = 0; i < profile.size(); ++i) prior[i] = static_cast<std::uint32_t>(std::lround(profile[i] * scale));
    }

    std::vector<Block*> NemoChonk::cachedBlocks() {
        std::vector<Block*> cached;
        for (auto& b : blocks)
            if (!b.recurrent()) cached.push_back(&b);
        if (drafter) cached.push_back(&drafter->block);
        return cached;
    }

    NemoChonk::NemoChonk(const model::ModelInfo& info, const LoadOptions& options, const std::function<void(double, const std::string&)>& progress) {
        if (!info.complete || info.tensors.empty()) throw std::runtime_error("the model is not completely present on this machine");
        quantize       = options.trainedQuantization;
        integerExperts = options.integerExperts;
        packedTrunk    = options.packedTrunk;
        wholeTrunk     = options.wholeTrunk;
        sixBitTrunk    = options.sixBitTrunk;
        devicePrograms = options.devicePrograms;
        deviceCachePositions = options.deviceCachePositions;
        kernels::setThreads(options.threads);
        promptChunk = options.promptChunk;
        tensors = info.tensors;
        for (const auto& t : tensors) byName.emplace(t.name, &t);
        for (std::size_t i = 0; i < info.shards.size(); ++i) {
            if (progress) progress(0.1 * static_cast<double>(i) / static_cast<double>(info.shards.size()), "mapping the weight files");
            files.push_back(std::make_unique<MappedFile>(info.shards[i]));
        }
        if (progress) progress(0.1, "loading the tokeniser");
        tokens = std::make_unique<Tokenizer>((std::filesystem::path(info.directory) / "tekken.json").string());

        const Json& p        = info.parameters;
        g.dim                = static_cast<std::size_t>(p["dim"].asInt());
        // A chunk holds some tens of values per token and per unit of width: enough for models wider than Mistral 5 Nano.
        temporaries.allow(std::uint64_t{settings::maxPromptChunk} * g.dim * 64 * sizeof(float));
        g.vocabulary         = static_cast<std::size_t>(p["vocab_size"].asInt());
        g.normEpsilon        = static_cast<float>(p["norm_eps"].asNumber(1e-5));
        g.heads              = static_cast<std::size_t>(p["gdp"]["n_qk_heads"].asInt());
        g.keyDim             = static_cast<std::size_t>(p["gdp"]["qk_head_dim"].asInt());
        g.valueDim           = static_cast<std::size_t>(p["gdp"]["v_head_dim"].asInt());
        g.updates            = static_cast<std::size_t>(p["gdp"]["num_householder"].asInt());
        g.convWidth          = static_cast<std::size_t>(p["gdp"]["conv_kernel_size"].asInt());
        g.queryHeads         = static_cast<std::size_t>(p["n_heads"].asInt());
        g.headDim            = static_cast<std::size_t>(p["head_dim"].asInt());
        g.topK               = static_cast<std::size_t>(p["dsa"]["topk"].asInt());
        g.indexHeads         = static_cast<std::size_t>(p["dsa"]["n_heads"].asInt());
        g.indexDim           = static_cast<std::size_t>(p["dsa"]["head_dim"].asInt());
        g.indexEpsilon       = static_cast<float>(p["dsa"]["norm_eps"].asNumber(1e-6));
        g.maxPositions       = static_cast<std::size_t>(p["max_position_embeddings"].asInt(1048576));
        g.experts            = static_cast<std::size_t>(p["moe"]["num_experts"].asInt());
        g.expertsPerToken    = static_cast<std::size_t>(p["moe"]["num_experts_per_tok"].asInt());
        g.latent             = static_cast<std::size_t>(p["moe"]["expert_latent_dim"].asInt());
        g.expertHidden       = static_cast<std::size_t>(p["moe"]["expert_hidden_dim"].asInt());
        g.routedScale        = static_cast<float>(p["moe"]["routed_scale"].asNumber(1.0));
        g.biasOnScores       = p["moe"]["router_bias_space"].asString("score") == "score";
        g.clampScale         = static_cast<float>(p["squared_relu_tanh_clamp_scale"].asNumber(16.0));
        activation           = kernels::ActivationTable(g.clampScale);
        g.maxForget          = static_cast<float>(p["residual"]["wide_residual"]["retention"]["max_forget"].asNumber(0.1));
        if (static_cast<std::size_t>(p["residual"]["wide_residual"]["num_residuals"].asInt()) != streams) throw std::runtime_error("this engine expects three residual streams");
        if (g.convWidth != 4 || p["n_kv_heads"].asInt() != 1) throw std::runtime_error("unsupported attention geometry");
        if (p["gdp"]["output_gate"].asString() != "mamba2" || p["ffn_type"].asString() != "squared_relu") throw std::runtime_error("unsupported layer variant");

        // The pattern lists sublayers; tensors are named by sublayer index: M and * open a block, - and E complete it.
        const auto pattern = p["hybrid_layer_pattern"].asString();
        for (std::size_t i = 0; i < pattern.size(); ++i) {
            const char symbol = pattern[i];
            if (symbol != 'M' && symbol != '*') throw std::runtime_error("malformed hybrid_layer_pattern");
            if (progress) progress(0.1 + 0.9 * static_cast<double>(i) / static_cast<double>(pattern.size()), "resolving the layers");
            Block       b;
            const auto  layer     = "layers." + std::to_string(i);
            const auto  attention = layer + ".attention";
            const bool  linear    = symbol == 'M';
            const auto [mixerRead, mixerWrite] = connection(layer + ".attention_connection", layer + ".attention_norm.weight");
            b.sublayers.push_back({linear ? Sublayer::Kind::linearAttention : Sublayer::Kind::sparseAttention, linear ? Sublayer::State::recurrent : Sublayer::State::cache, 0, mixerRead, mixerWrite});
            b.wq                  = matrix(attention + ".wq");
            b.wk                  = matrix(attention + ".wk");
            b.wv                  = matrix(attention + ".wv");
            b.wo                  = matrix(attention + ".wo");
            if (linear) {
                const std::size_t q = g.heads * g.keyDim, k = q * g.updates, v = g.heads * g.valueDim * g.updates;
                b.woGate     = matrix(attention + ".wo_gate");
                b.wDecay     = matrix(attention + ".w_decay");
                b.wBeta      = matrix(attention + ".w_beta");
                b.convQ      = vector16(attention + ".q_conv1d.weight", q * g.convWidth);
                b.convK      = vector16(attention + ".k_conv1d.weight", k * g.convWidth);
                b.convV      = vector16(attention + ".v_conv1d.weight", v * g.convWidth);
                b.outputNorm = vector16(attention + ".o_norm.weight", g.heads * g.valueDim);
                b.aLog       = floats(attention + ".decay.A_log");
                b.dtBias     = floats(attention + ".decay.dt_bias");
                if (b.wq.rows != q || b.wk.rows != k || b.wv.rows != v) throw std::runtime_error("unexpected linear attention shapes in " + layer);
            }
            else
                loadSparseAttention(b, attention, quantize);
            if (i + 1 < pattern.size() && (pattern[i + 1] == '-' || pattern[i + 1] == 'E')) {
                // Megatron naming: a dense feed-forward is a sublayer of its own, a mixture of experts is stored
                // under the sublayer of its mixer (the index of the E sublayer stays empty).
                const auto ffn = "layers." + std::to_string(pattern[i + 1] == '-' ? i + 1 : i);
                if (pattern[i + 1] == '-') {
                    b.w1 = matrix(ffn + ".ffn.ffn.w1");
                    b.w2 = matrix(ffn + ".ffn.ffn.w2");
                }
                else {
                    b.moeIndex = static_cast<int>(usage.size());
                    usage.emplace_back(g.experts, 0U);
                    loadExperts(b, ffn);
                }
                const auto [read, write] = connection(ffn + ".ffn_connection", ffn + ".ffn_norm.weight");
                b.sublayers.push_back({Sublayer::Kind::feedForward, Sublayer::State::none, 1, read, write});
                ++i;
            }
            blocks.push_back(std::move(b));
        }
        embedding = vector16("tok_embeddings.weight", g.vocabulary * g.dim);
        // Only noted here: a prompt without an image loads nothing of the tower.
        seesImages = p["vision_encoder"].isObject() && has("vision_encoder.patch_conv.weight") && tokens->tiling().has_value();
        if (seesImages) visionParameters = p;
        finalNorm = vector16("norm.weight", g.dim);
        head      = matrix("output");
        const auto read = floats("wide_residual_readout.read_logit");
        for (std::size_t s = 0; s < streams; ++s) readout[s] = roundBf16(kernels::sigmoid(read[s]));
        draftsByProgram = options.gpu >= 0 && devicePrograms && !integerExperts;
        if (options.drafter && has("mtp_linear.weight")) loadDrafter(p);
        seedProfile(options.expertProfile);
        prefetches = options.prefetch;
        if (prefetches) helper.emplace();
        if (options.gpu >= 0) {
            // The trunk and the head go to the device memory, in the order the layers run; what does not fit the
            // budget stays on the CPU. The routed experts are computed by the CPU in this version.
            auto opened          = compute::openWith(options.deviceApi, options.gpu, options.flushHostMemory ? compute::HostMemory::flushed : compute::HostMemory::asFound, options.rowsPerGroup, options.copyEngines);
            device               = std::move(opened.device);
            deviceApi            = opened.api;
            deviceFallback       = std::move(opened.instead);
            std::uint64_t budget = options.vramBudgetBytes;
            if (budget == 0) {
                // A driver that gives no budget leaves it unknown: what a bounded reservation obtains stands in.
                budget = hw::deviceBudget(options.gpu, options.vramLimitBytes > 0 ? std::min(hw::unknownBudgetBound, options.vramLimitBytes) : hw::unknownBudgetBound).bytes;
                // A model that sees keeps half a GiB more free: with the memory full, the driver puts the buffers of the vision
                // encoder where the device reads them slowly, and an image took three times as long (ADR 0026).
                budget -= std::min<std::uint64_t>(budget / 2, (std::uint64_t{1} << 30) + (seesImages ? std::uint64_t{512} << 20 : 0));
            }
            if (options.vramLimitBytes > 0) budget = std::min(budget, options.vramLimitBytes);
            // The experts take what the matrices leave: the device keeps no empty room behind those.
            std::uint64_t matrixBytes = head.bytes();
            for (Block& b : blocks)
                for (const Matrix* m : {&b.wq, &b.wk, &b.wv, &b.wo, &b.woGate, &b.wDecay, &b.wBeta, &b.indexQuery, &b.indexKey, &b.indexHeadWeights, &b.w1, &b.w2, &b.gate, &b.down, &b.up}) matrixBytes += m->bytes();
            if (drafter) {
                Block& b = drafter->block;
                for (const Matrix* m : {&drafter->input, &b.wq, &b.wk, &b.wv, &b.wo, &b.indexQuery, &b.indexKey, &b.indexHeadWeights, &b.w1, &b.w2, &b.gate, &b.down, &b.up}) matrixBytes += m->bytes();
            }
            device->expectMatrices(std::min(matrixBytes, budget));
            upload(head, budget);
            for (std::size_t i = 0; i < blocks.size(); ++i) {
                if (progress) progress(static_cast<double>(i) / static_cast<double>(blocks.size()), "copying the trunk to the GPU");
                Block& b = blocks[i];
                for (Matrix* m : {&b.wq, &b.wk, &b.wv, &b.wo, &b.woGate, &b.wDecay, &b.wBeta, &b.indexQuery, &b.indexKey, &b.indexHeadWeights, &b.w1, &b.w2, &b.gate, &b.down, &b.up})
                    upload(*m, budget);
            }
            if (drafter) {   // its matrices too; its experts wait for the cache of those of the trunk
                Block& b = drafter->block;
                for (Matrix* m : {&drafter->input, &b.wq, &b.wk, &b.wv, &b.wo, &b.indexQuery, &b.indexKey, &b.indexHeadWeights, &b.w1, &b.w2, &b.gate, &b.down, &b.up}) upload(*m, budget);
            }
            groupsAsked = options.expertArenaBytes > 0 && !integerExperts && (options.missingExperts == MissingExperts::automatic || options.missingExperts == MissingExperts::inPlace);
            if (devicePrograms) placePrograms(budget, std::min<std::size_t>(deviceCachePositions.value_or(positionsWithin(budget)), g.maxPositions));
            if (groupsAsked && groupedTokens != 0) {   // room for those on their way from the arena, that a cache with nearly every expert does not give up places for
                const std::uint64_t fits = budget / bytesPerExpert(), every = usage.size() * g.experts, least = compute::Device::passingExperts;
                const std::uint64_t room = fits >= every + least ? std::min<std::uint64_t>(fits - every, device->passingBeside(every)) : device->passingBeside(fits);
                budget -= std::min<std::uint64_t>(budget, room * bytesPerExpert());
            }
            // What is left of the budget becomes the expert cache. Unless it holds every expert, it starts empty and
            // fills as the router asks: no waiting at load, and the cache holds what this conversation uses.
            const std::uint64_t expertBytes = g.expertHidden * g.latent + g.expertHidden * g.latent / 16;
            const std::uint64_t affordable  = budget / expertBytes;
            // The drafter asks for its experts at every proposal: all of them there, unless they would take much from the trunk.
            const std::uint64_t trunk       = usage.size() * g.experts;
            const bool          roomy       = affordable >= 6 * g.experts && (affordable < trunk || affordable >= trunk + g.experts);
            const std::uint64_t drafting    = drafter && drafter->onDevice && roomy ? g.experts : 0;
            // Among them, room for the experts of the next block of a prompt, on their way beside the programs: none when the cache may hold them all.
            const std::uint64_t most        = std::min<std::uint64_t>(affordable - drafting, options.deviceExperts);
            const std::uint64_t coming      = groupsAsked && promptRoom != 0 && device->bringsExperts() && most < trunk ? std::min<std::uint64_t>(g.experts * (device->copyEngines() ? aheadShareByEngines : aheadShare) / 16, most / 8) : 0;
            const auto          wanted      = static_cast<std::uint32_t>(drafting + coming + std::min<std::uint64_t>(most - coming, trunk));
            if (wanted > 0 && g.expertsPerToken <= 16) {
                // A device without integer dot products runs the float shader: the CPU then computes in floats too, so that
                // what is computed does not depend on what the cache holds.
                if (integerExperts && !device->integerDotProduct()) integerExperts = false;
                device->configureExperts(g.latent, g.expertHidden, g.clampScale, quantize, wanted, integerExperts);
                const auto given = device->expertSlots();
                if (drafting > 0 && given > drafting) {
                    drafter->slots.resize(g.experts);
                    std::vector<compute::Device::ExpertUpload> uploads;
                    for (std::uint32_t e = 0; e < g.experts; ++e) {
                        const Expert&       expert = drafter->block.experts[e];
                        const std::uint32_t slot   = given - static_cast<std::uint32_t>(drafting) + e;
                        uploads.push_back({slot, expert.w1, expert.s1, expert.w2, expert.s2});
                        drafter->slots[e] = std::bit_cast<float>(slot);
                    }
                    device->storeExperts(uploads);
                }
                const auto forTrunk = given - static_cast<std::uint32_t>(drafter ? drafter->slots.size() : 0);
                aheadSlots          = given == wanted ? static_cast<std::uint32_t>(coming) : 0;   // fewer slots than asked: all for the cache
                aheadFrom           = forTrunk - aheadSlots;
                cache.configure(usage.size(), g.experts, aheadFrom);
                // When every expert fits there is nothing to choose: copy them all now, rather than have the CPU compute
                // each one the first time the router asks for it.
                if (cache.holdsAll()) {
                    std::vector<compute::Device::ExpertUpload> uploads(g.experts);
                    for (const Block& b : blocks) {
                        if (!b.mixture()) continue;
                        const auto layer = static_cast<std::size_t>(b.moeIndex);
                        if (progress) progress(static_cast<double>(layer) / static_cast<double>(usage.size()), "copying the experts to the GPU");
                        for (std::size_t e = 0; e < g.experts; ++e) {
                            const std::uint32_t slot = cache.put(static_cast<std::uint32_t>(layer * g.experts + e));
                            uploads[e]               = {slot, b.experts[e].w1, b.experts[e].s1, b.experts[e].w2, b.experts[e].s2};
                        }
                        device->storeExperts(uploads);
                    }
                }
            }
        }

        missedTimes = options.missingExpertsTimes;
        // After the device, whose driver may give the memory of the arena.
        if (options.expertArenaBytes > 0 && !usage.empty()) {
            std::uint64_t arena = options.expertArenaBytes, reachable = options.deviceHostBytes;
            if (device)   // what went to the device is read no more: it must not count as memory that the arena cannot have
                for (const auto& file : files) file->rest();
            // Counted again: the plan came before the device was opened, and other programs take of it too.
            if (device && reachable != UINT64_MAX) reachable = std::min(reachable, hw::sharedLeft(options.gpu));
            // A little less than planned still does, down to the experts that the device lacks.
            if (options.expertArenaForDevice && reachable >= (usage.size() * g.experts - std::min(usage.size() * g.experts, cache.slots())) * bytesPerExpert()) arena = std::min(arena, reachable);
            // What the driver cannot give whole stays in the memory of the process: an arena cut down to what it gives would serve a generation worse,
            // and a prompt goes through a few blocks all the same (docs/adr/0205).
            const std::uint64_t most = std::min(arena, usage.size() * g.experts * bytesPerExpert());
            const auto          now  = hw::memoryNow();
            const bool          kept = !options.expertArenaForDevice && (most > reachable || !experts::leavesRoom(most, now.available, now.total));
            // Nor does the device gain by reading there when most experts are in neither memory: a token stops for the storage anyway, and the processor
            // computes what the cache lacks beside the mixers. The measurement below does not see these stops (docs/adr/0208).
            const bool          few  = !options.expertArenaForDevice && options.missingExperts == MissingExperts::automatic && experts::mostlyOnStorage(cache.slots(), most / bytesPerExpert(), usage.size() * g.experts);
            std::uint64_t       land = 0;
            if (device && (kept || few)) land = openLanding(options.missingExperts, arena, reachable);   // both within what was given to the arena
            arena -= land;
            const bool          ours = kept || (few && land > 0);   // without these blocks, a prompt is better served by an arena that the device reads
            openStore(info, arena, options.expertArenaForDevice, ours ? 0 : reachable);
            // The driver refused what it seemed to have: the arena makes room for the blocks where the experts land, if it gives those.
            if (device && store && !ours && !options.expertArenaForDevice && !store->inGivenMemory() && groupsAsked && groupedTokens != 0 && !cache.holdsAll()) {
                store.reset();
                arena -= openLanding(options.missingExperts, arena, reachable);
                openStore(info, arena, false, 0);
            }
            if (!store) closeLanding();   // the experts stay in the mapped files
        }
        settleMissingExperts(options.missingExperts);
        settlePairedExperts(options.pairedExperts);
        settleAttention();
        if (const auto piece = std::strtoul(util::env("LOCALMIND_PIECE_BESIDE").c_str(), nullptr, 10); piece != 0) pieceBeside = piece, pieceAsked = true;
        settleRecurrence(options.gpu);
        if (options.expertArenaForDevice && store && missingExperts != MissingExperts::inPlace) {   // the device does not read there: that memory is better used elsewhere
            store.reset();
            arenaSlots.clear();
            arenaBlocks.clear();
            device->releaseHostBlocks();
        }
        // bringAhead() finds any expert in the arena, where the device reads it, or does not run: its room is then for the cache, still empty.
        if (aheadSlots > 0 && (missingExperts != MissingExperts::inPlace || !store || arenaBlocks.empty() || !expertcache::coverAll(store->capacity(), cache.slots(), usage.size() * g.experts))) {
            cache.configure(usage.size(), g.experts, aheadFrom + aheadSlots);
            aheadSlots = 0;
        }
        // Its room on the device is not given back: the slots of the cache are laid out before that is known.
        const bool judgesAtOnce = missingExperts == MissingExperts::inPlace && store && expertcache::coverAll(store->capacity(), cache.slots(), usage.size() * g.experts);
        if (options.drafterIfInPlace && !judgesAtOnce && !cache.holdsAll()) drafter.reset();
        loadedProfile = options.expertProfile;
        rankExperts(options.expertProfile);
        residual.resize(streams * g.dim);
        logits.resize(g.vocabulary);
        normed.resize(g.dim);
        shortcut.resize(g.dim);
        reset();
        if (progress) progress(1.0, "ready");
    }

    void NemoChonk::clearState() {
        fed.clear();
        if (insight) insight->truncate(0);
        midToken            = false;
        checkpoint.position = 0;
        marks.clear();
        nothingToTakeBack();
        resetCounters();
        for (auto& b : blocks) {
            if (!b.recurrent() || b.onDevice) continue;
            b.memory.assign(memorySize(), 0.0F);
            b.convState.assign(channels(b) * (g.convWidth - 1), 0.0F);
        }
        if (mixersOnDevice > 0) {
            compute::Program program;
            program.zero(0, static_cast<std::uint32_t>(deviceStateSize));
            submit(program);
        }
        if (drafter) drafter->cachedFor.reset(), drafter->waiting.clear();
        for (Block* b : cachedBlocks()) {
            b->keys.clear();
            b->values.clear();
            b->indexKeys.clear();
            b->deviceRows = 0;
        }
        if (drafter) drafter->hidden.assign(g.dim, 0.0F);
    }

    std::optional<std::size_t> NemoChonk::openConversation() {
        if (openConversations() >= mostConversations()) return std::nullopt;
        if (conversations.empty()) conversations.push_back(std::make_unique<Conversation>());   // number 0, in use until now without an entry
        auto opened = std::make_unique<Conversation>();
        for (const auto& b : blocks)
            if (b.recurrent() && !b.onDevice) opened->recurrent.emplace_back(memorySize(), 0.0F), opened->recurrent.emplace_back(channels(b) * (g.convWidth - 1), 0.0F);
        for (const Block* b : cachedBlocks()) {
            for (const auto* rows : {&b->keys, &b->values, &b->indexKeys}) opened->caches.emplace_back(rows->width(), rows->block(), rows->fp8());
            opened->deviceRows.push_back(0);
        }
        opened->logits.assign(logits.size(), 0.0F);
        if (drafter) opened->hidden.assign(g.dim, 0.0F);
        const auto closed = std::ranges::find_if(conversations, [](const auto& c) { return c == nullptr; });
        const auto number = static_cast<std::size_t>(closed - conversations.begin());
        if (closed == conversations.end()) conversations.push_back(std::move(opened));
        else *closed = std::move(opened);
        shareRows();
        return number;
    }

    void NemoChonk::useConversation(std::size_t number) {
        if (number == inUse) return;
        if (number >= conversations.size() || !conversations[number]) throw std::runtime_error("there is no conversation " + std::to_string(number));
        Conversation& left = *conversations[inUse];
        Conversation& next = *conversations[number];
        forgetProgramsAhead();
        if (insight) insight->truncate(0);
        if (mixersOnDevice > 0) {
            const auto       size = static_cast<std::uint32_t>(deviceStateSize);
            compute::Program program;
            // The stores keep the state after each token of a pass but the last: one that a conversation takes is missed by the longest passes only.
            const auto taken = journalStores.empty() ? std::nullopt : std::optional(journalStores.back());
            if (taken) program.save(0, *taken, 0, size);
            else {
                left.onHost.resize(deviceStateSize);
                program.download(0, left.onHost.data(), size);
            }
            if (next.store) program.restore(*next.store, 0, 0, size);
            else if (!next.onHost.empty()) program.upload(next.onHost.data(), 0, size);
            else program.zero(0, size);
            // Nothing changes hands before the device has done it. Should it fail, the state in use may be half replaced: it is read again.
            const bool before = std::exchange(midToken, true);
            submit(program);
            midToken = before;
            if (taken) journalStores.pop_back();
            left.store = taken;
            if (next.store) journalStores.push_back(*std::exchange(next.store, std::nullopt));
            next.onHost = {};
        }
        // The entry of the next one receives what was in use, and the empty one of the conversation left is now that of the next.
        exchange(next);
        std::swap(left.store, next.store);
        std::swap(left.onHost, next.onHost);
        std::swap(conversations[inUse], conversations[number]);
        inUse = number;
    }

    void NemoChonk::closeConversation(std::size_t number) {
        if (number == inUse) throw std::runtime_error("the conversation in use cannot be closed");
        if (number >= conversations.size() || !conversations[number]) throw std::runtime_error("there is no conversation " + std::to_string(number));
        if (conversations[number]->store) journalStores.push_back(*conversations[number]->store);
        conversations[number].reset();
        shareRows();
    }

    void NemoChonk::exchange(Conversation& with) {
        std::swap(fed, with.fed);
        std::swap(midToken, with.midToken);
        std::swap(checkpoint, with.checkpoint);
        std::swap(marks, with.marks);
        std::swap(logits, with.logits);
        std::swap(rowsHere, with.rows);
        std::size_t memory = 0, cache = 0, block = 0;
        for (auto& b : blocks) {
            if (!b.recurrent() || b.onDevice) continue;
            std::swap(b.memory, with.recurrent[memory++]);
            std::swap(b.convState, with.recurrent[memory++]);
        }
        for (Block* b : cachedBlocks()) {
            for (auto* rows : {&b->keys, &b->values, &b->indexKeys}) std::swap(*rows, with.caches[cache++]);
            std::swap(b->deviceRows, with.deviceRows[block++]);
        }
        if (!drafter) return;
        std::swap(drafter->hidden, with.hidden);
        std::swap(drafter->waiting, with.waiting);
        std::swap(drafter->cachedFor, with.cachedFor);
    }

    void NemoChonk::shareRows(std::size_t needing, std::size_t tokens) {
        if (deviceCapacity == 0) return;
        forgetProgramsAhead();
        const auto   filledBy = [&](std::size_t number) { return number == inUse ? fed.size() : conversations[number]->fed.size(); };
        const auto   open     = [&](std::size_t number) { return number == inUse || (number < conversations.size() && conversations[number]); };
        const auto   numbers  = std::max<std::size_t>(conversations.size(), 1);
        std::size_t  filled = 0, holders = 0;
        // One whose rows do not fit beside those before it has none: the host attends for it, as for one longer than the caches.
        std::vector<bool> holds(numbers, false);
        for (std::size_t n = 0; n < numbers; ++n)
            if (open(n) && filled + filledBy(n) <= deviceCapacity) holds[n] = true, filled += filledBy(n), ++holders;
        // What the next pass writes comes first: an equal share of the last rows may be less.
        const std::size_t asked = needing < numbers && holds[needing] && filled + tokens <= deviceCapacity ? tokens : 0;
        const std::size_t share = holders > 0 ? (deviceCapacity - filled - asked) / holders : 0;
        std::size_t       first = 0;
        for (std::size_t n = 0; n < numbers; ++n) {
            if (!open(n)) continue;
            Rows&      rows = n == inUse ? rowsHere : conversations[n]->rows;
            const Rows now{.first = first, .room = holds[n] ? filledBy(n) + share + (n == needing ? asked : 0) : 0};
            if (now.first != rows.first || now.room == 0) {   // the host holds every row: they are sent again where they are looked for
                if (n == inUse)
                    for (Block* b : cachedBlocks()) b->deviceRows = 0;
                else std::ranges::fill(conversations[n]->deviceRows, 0);
            }
            rows = now;
            first += now.room;
        }
    }

    void NemoChonk::makeRowsFor(std::size_t number, std::size_t tokens) {
        if (openConversations() == 1 || deviceCapacity == 0) return;
        const std::size_t read = number == inUse ? fed.size() : conversations[number]->fed.size(), room = number == inUse ? rowsHere.room : conversations[number]->rows.room;
        if (read + tokens + settings::mostRepeatTokens < room) return;
        std::size_t filled = fed.size();
        for (const auto& c : conversations)
            if (c) filled += c->fed.size();   // nothing in the entry of the one in use
        // The conversations behind this one are sent again: not for a few rows, which would have to be found again at the next token, unless this
        // pass does not fit without them. The host would attend for it, with other roundings than those of a conversation alone.
        const std::size_t worthMoving = std::max<std::size_t>(deviceCapacity / 128, 4);
        const bool        worth       = filled <= deviceCapacity && read + (deviceCapacity - filled) / openConversations() >= room + worthMoving;
        if (worth || (read + tokens > room && filled + tokens <= deviceCapacity)) shareRows(number, tokens);
    }

    void NemoChonk::copyRecurrent(std::vector<float>& into) const {
        std::size_t size = 0;
        for (const auto& b : blocks)
            if (b.recurrent()) size += stateSize(b);
        into.resize(size);
        compute::Program program;
        float*           to = into.data();
        for (const auto& b : blocks) {
            if (!b.recurrent()) continue;
            if (b.onDevice) program.download(b.stateAt, to, static_cast<std::uint32_t>(stateSize(b)));
            else std::copy(b.convState.begin(), b.convState.end(), std::copy(b.memory.begin(), b.memory.end(), to));
            to += stateSize(b);
        }
        if (!program.empty()) submit(program);
    }

    void NemoChonk::saveCheckpoint() {
        // The end of the previous prompt: where the last question asked again in other words starts from.
        if (markBytes > 0 && checkpoint.position >= leastKept && checkpoint.position < fed.size()) remember(std::make_shared<const Checkpoint>(std::move(checkpoint)));
        copyRecurrent(checkpoint.recurrent);
        checkpoint.position = fed.size();
        if (drafter) checkpoint.hidden = drafter->hidden;
    }

    void NemoChonk::restoreRecurrent(const float* from) {
        compute::Program program;
        for (auto& b : blocks) {
            if (!b.recurrent()) continue;
            if (b.onDevice) program.upload(from, b.stateAt, static_cast<std::uint32_t>(stateSize(b)));
            else {
                std::copy_n(from, b.memory.size(), b.memory.data());
                std::copy_n(from + b.memory.size(), b.convState.size(), b.convState.data());
            }
            from += stateSize(b);
        }
        if (!program.empty()) submit(program);
    }

    void NemoChonk::restoreJournal(std::size_t token) {
        const float* from = journal.recurrent[token].data();   // of the blocks on the host only
        for (auto& b : blocks) {
            if (!b.recurrent() || b.onDevice) continue;
            std::copy_n(from, b.memory.size(), b.memory.data());
            std::copy_n(from + b.memory.size(), b.convState.size(), b.convState.data());
            from += stateSize(b);
        }
        if (mixersOnDevice == 0) return;
        compute::Program program;
        if (journal.onHost) program.upload(journal.device[token].data(), 0, static_cast<std::uint32_t>(deviceStateSize));
        else program.restore(journalStores[token], 0, 0, static_cast<std::uint32_t>(deviceStateSize));
        submit(program);
    }

    void NemoChonk::truncateCaches(std::size_t length) {
        if (drafter) drafterForgetsAhead();
        for (Block* b : cachedBlocks()) {
            // The drafter's row of a position needs the token that follows it: the last one is not written yet.
            const std::size_t rows = b->drafter && length > 0 ? length - 1 : length;
            if (b->drafter) drafter->waiting.resize(std::min(drafterWaiting(), rows - std::min(rows, b->keys.rows())) * 2 * g.dim);
            b->keys.truncate(rows);
            b->values.truncate(rows);
            b->indexKeys.truncate(rows);
            b->deviceRows = std::min(b->deviceRows, rows);
        }
    }

    void NemoChonk::restoreCheckpoint() {
        restoreRecurrent(checkpoint.recurrent.data());
        truncateCaches(checkpoint.position);
        if (drafter && checkpoint.position > 0) drafter->hidden = checkpoint.hidden;
        fed.resize(checkpoint.position);
        std::erase_if(marks, [&](const Mark& m) { return m->position > checkpoint.position; });   // of a prompt that was stopped
        journal.tokens = 0;
    }

    /// Adds an earlier state of the conversation. Without room for one more, the one closest to its neighbours leaves: those that stay are spread
    /// over the conversation, and what is read again stays a part of it.
    void NemoChonk::remember(Mark mark) {
        const auto at = std::ranges::lower_bound(marks, mark->position, {}, [](const Mark& m) { return m->position; });
        if (at != marks.end() && (*at)->position == mark->position) return;
        marks.insert(at, std::move(mark));
        trimMarks();
    }

    void NemoChonk::trimMarks() {
        if (marks.empty()) return;
        constexpr std::size_t most = 8;
        const std::size_t     room = std::min<std::uint64_t>(most, markBytes / std::max<std::uint64_t>(marks.front()->bytes(), 1));
        while (marks.size() > room) {
            std::size_t closest = 0, least = std::numeric_limits<std::size_t>::max();
            for (std::size_t i = 0; i < marks.size(); ++i) {
                const std::size_t before = i == 0 ? 0 : marks[i - 1]->position, after = i + 1 < marks.size() ? marks[i + 1]->position : std::max(fed.size(), marks[i]->position);
                if (after - before < least) closest = i, least = after - before;
            }
            marks.erase(marks.begin() + static_cast<std::ptrdiff_t>(closest));
        }
    }

    /// Goes back to an earlier state of the conversation, whose caches hold at least its tokens.
    void NemoChonk::restoreMark(const Mark& mark) {
        const Mark kept = mark;   // it may be one of those forgotten below
        restoreRecurrent(kept->recurrent.data());
        truncateCaches(kept->position);
        if (drafter) drafter->hidden = kept->hidden;
        fed.resize(kept->position);
        journal.tokens = 0;
        if (checkpoint.position > kept->position) checkpoint.position = 0;
        std::erase_if(marks, [&](const Mark& m) { return m->position > kept->position; });
    }

    /// Keeps the state after the first `length` tokens of the prompt (the state holds exactly them), unless it is already kept.
    void NemoChonk::takeSnapshot(const std::vector<std::int32_t>& prompt, std::size_t length) {
        if (drafter) drafterForgetsAhead(), drafterSettle();
        for (auto& s : snapshots)
            if (s.tokens.size() == length && std::equal(s.tokens.begin(), s.tokens.end(), prompt.begin())) {
                s.lastUse = ++clock;
                return;
            }
        constexpr std::size_t kept = 4;   // a few system prompts: each takes the recurrent memories (about 30 MiB) and its caches
        if (snapshots.size() >= kept)
            snapshots.erase(std::min_element(snapshots.begin(), snapshots.end(), [](const Snapshot& l, const Snapshot& r) { return l.lastUse < r.lastUse; }));
        Snapshot snap;
        snap.tokens.assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(length));
        auto end = std::make_shared<Checkpoint>();
        copyRecurrent(end->recurrent);
        end->position = length;
        for (const Block* b : cachedBlocks()) {
            snap.caches.push_back(b->keys);
            snap.caches.push_back(b->values);
            snap.caches.push_back(b->indexKeys);
        }
        if (drafter) end->hidden = drafter->hidden;
        snap.end     = std::move(end);
        snap.lastUse = ++clock;
        snapshots.push_back(std::move(snap));
    }

    /// Keeps the conversation of the live state, which the caller is about to drop: the recurrent state of its last checkpoint is moved, its
    /// caches are copied. False when it is too short, or when `most` bytes do not hold it beside `next`, the one asked for: its checkpoint
    /// then still stands. Otherwise only clearState(), a mark or a snapshot makes a state again.
    bool NemoChonk::keepConversation(std::uint64_t most, const Snapshot* next) {
        if (midToken || checkpoint.position < leastKept) return false;
        truncateCaches(checkpoint.position);
        if (drafter) drafterSettle();
        std::uint64_t bytes = checkpoint.position * sizeof(std::int32_t) + checkpoint.bytes();
        for (const Block* b : cachedBlocks()) bytes += b->keys.bytes() + b->values.bytes() + b->indexKeys.bytes();
        if (bytes + (next != nullptr ? next->bytes() : 0) > most) return false;
        const std::uint64_t nextUse = next != nullptr ? next->lastUse : 0;
        fed.resize(checkpoint.position);
        std::erase_if(marks, [&](const Mark& m) { return m->position > checkpoint.position; });
        std::erase_if(left, [&](const Snapshot& earlier) { return earlier.lastUse != nextUse && earlier.tokens.size() <= fed.size() && std::equal(earlier.tokens.begin(), earlier.tokens.end(), fed.begin()); });   // earlier turns of the same
        trimConversations(most - bytes);   // before the copy: the bound holds at any time
        Snapshot snap;
        snap.tokens = fed;
        snap.marks  = marks;
        for (const Block* b : cachedBlocks())   // copied: those of the live state keep the room they took for the answer
            for (const auto* rows : {&b->keys, &b->values, &b->indexKeys}) snap.caches.push_back(*rows);
        snap.end            = std::make_shared<const Checkpoint>(std::move(checkpoint));
        checkpoint.position = 0;
        snap.lastUse        = ++clock;
        left.push_back(std::move(snap));
        trimConversations(most);   // its marks, which the live state held already
        return true;
    }

    /// Forgets the marks of the conversations left first, then these conversations, until the others take `most` bytes: a mark spares a part of a
    /// reading, a conversation all of it.
    void NemoChonk::trimConversations(std::uint64_t most) {
        std::uint64_t all = 0;
        for (const auto& s : left) all += s.bytes();
        while (all > most) {
            Snapshot* marked = nullptr;
            for (auto& s : left)
                if (!s.marks.empty() && (marked == nullptr || s.lastUse < marked->lastUse)) marked = &s;
            if (marked == nullptr) break;
            all -= marked->marksBytes();
            marked->marks.clear();
        }
        while (!left.empty() && all > most) {
            const auto oldest = std::ranges::min_element(left, {}, &Snapshot::lastUse);
            all -= oldest->bytes();
            left.erase(oldest);
        }
    }

    std::uint64_t NemoChonk::roomForLeft(std::uint64_t asked) const {
        if (asked == 0) return 0;
        // No more than a quarter of what the system has to spare: the experts may be read from files that it keeps there.
        std::uint64_t all = 0;
        for (const auto& s : left) all += s.bytes();
        const auto now = hw::memoryNow();
        return now.available > 0 ? std::min(asked, (now.available + all) / 4) : asked;
    }

    std::size_t NemoChonk::resume(const std::vector<std::int32_t>& prompt, std::uint64_t keptBytes) {
        keptBytes = roomForLeft(keptBytes);
        markBytes = keptBytes / 4;
        trimMarks();
        const auto last = [&](const std::vector<Mark>& some, const std::vector<std::int32_t>& of) -> Mark {   // the last mark the prompt shares; its last token is always fed
            const std::size_t shared = std::min<std::size_t>(static_cast<std::size_t>(std::ranges::mismatch(of, prompt).in1 - of.begin()), std::max<std::size_t>(prompt.size(), 1) - 1);
            const auto        past   = std::ranges::upper_bound(some, shared, {}, [](const Mark& m) { return m->position; });
            return past == some.begin() ? nullptr : *std::prev(past);
        };
        std::size_t from = midToken ? 0 : resumePoint(fed, checkpoint.position, prompt);
        Mark        back = midToken ? nullptr : last(marks, fed);   // where the live state may step back to, when its checkpoint is not shared or comes earlier
        if (back && back->position <= from) back = nullptr;
        if (back) from = back->position;
        // What the prompt does not share with the conversation is no longer looked at, wherever the state comes from.
        if (insight) insight->truncate(static_cast<std::uint64_t>(std::ranges::mismatch(fed, prompt).in1 - fed.begin()));
        // A kept prefix that the prompt starts with, longer than what the live state offers (the last token is always fed).
        Mark       start;   // the state of the one found to go on from
        const auto find = [&] {
            Snapshot* longest = nullptr;
            start             = nullptr;
            for (auto* some : {&snapshots, &left})
                for (auto& snap : *some) {
                    if (insight && some == &left) break;   // what it shows of these tokens is gone: they are read again
                    const bool whole = snap.tokens.size() < prompt.size() && std::equal(snap.tokens.begin(), snap.tokens.end(), prompt.begin());
                    const Mark state = whole ? snap.end : last(snap.marks, snap.tokens);
                    if (!state || state->position <= from) continue;
                    if (longest == nullptr || state->position > start->position) longest = &snap, start = state;
                }
            return longest;
        };
        Snapshot* best = find();
        if (best != nullptr) best->lastUse = ++clock;   // the last to give up its place
        trimConversations(keptBytes);
        best = find();
        // Another conversation, or an earlier turn of this one. Its caches are only cut to its checkpoint: an earlier mark still finds its rows there.
        const bool within = back && back->position < checkpoint.position;
        if (keptBytes > 0 && (best != nullptr || from == 0 || within) && keepConversation(keptBytes, best) && !within) from = 0, back = nullptr;
        best = find();
        if (best != nullptr) {
            if (drafter) drafter->cachedFor.reset(), drafter->waiting.clear();
            std::size_t cache = 0;
            for (Block* b : cachedBlocks()) {
                b->keys      = best->caches[cache++];
                b->values    = best->caches[cache++];
                b->indexKeys = best->caches[cache++];
                b->deviceRows = 0;   // other rows than the device holds
            }
            fed                 = best->tokens;
            marks               = best->marks;
            checkpoint.position = 0;
            midToken            = false;
            best->lastUse       = ++clock;
            restoreMark(start);
            if (start->position >= leastKept) remember(start);
            resetCounters();
            return start->position;
        }
        if (from == 0) clearState();
        else if (back) {
            if (insight) insight->truncate(from);   // what follows is read again
            restoreMark(back);
        }
        else if (from < fed.size()) restoreCheckpoint();
        resetCounters();
        return from;
    }

    // --- Building blocks --------------------------------------------------------------------------------------------

    bool NemoChonk::roundsToSixBits() const { return wholeTrunk && device && device->takesWhole6() && sixBitTrunk.value_or(device->prefersWhole6()); }

    void NemoChonk::upload(Matrix& m, std::uint64_t& budget) {
        if ((m.data == nullptr && !m.packed()) || m.columns % 8 != 0) return;
        std::uint64_t taken = std::uint64_t{m.rows} * (m.columns + m.columns / 32);
        try {
            if (const std::uint64_t packed = m.rows * (m.columns / 2 + m.columns / 4 + m.columns / 32); roundsToSixBits() && !m.packed() && m.columns % 32 == 0 && packed <= budget) {
                std::vector<std::uint8_t> low(m.rows * m.columns / 2), high(low.size() / 2), scales(m.rows * m.columns / 32);
                if (kernels::packWhole6(m.data, m.rows, m.columns, low.data(), high.data(), scales.data())) {
                    m.onDevice = device->addMatrixWhole6(low.data(), high.data(), scales.data(), m.rows, m.columns);
                    taken      = packed;
                }
            }
            if (!m.onDevice.valid() && wholeTrunk && !m.packed() && m.columns % 32 == 0 && taken <= budget && device->takesWhole8()) {
                std::vector<std::int8_t>  codes(m.rows * m.columns);
                std::vector<std::uint8_t> exponents(codes.size() / 32);
                if (kernels::packWhole8(m.data, m.rows, m.columns, codes.data(), exponents.data())) m.onDevice = device->addMatrixWhole8(codes.data(), exponents.data(), m.rows, m.columns);
            }
            if (!m.onDevice.valid()) {
                taken = m.bytes();
                if (taken > budget) return;
                m.onDevice = m.packed() ? device->addMatrixFp8(m.codes, m.exponents, m.rows, m.columns) : device->addMatrix(m.data, m.rows, m.columns);
            }
            budget -= taken;
            matrixBytesOnDevice += taken;
            ++matricesOnDevice;
        }
        catch (const std::exception&) {
            budget = 0;   // the device is full: everything else stays on the CPU
        }
    }

    void NemoChonk::products(std::initializer_list<Product> batch) {
        std::vector<compute::Operation> onDevice;
        for (const auto& p : batch) {
            if (device && p.matrix->onDevice.valid()) onDevice.push_back({p.matrix->onDevice, p.x, p.y});
            else if (p.matrix->packed()) kernels::matvecFp8(p.matrix->codes, p.matrix->exponents, p.matrix->rows, p.matrix->columns, p.x, p.y);
            else kernels::matvecBf16(p.matrix->data, p.matrix->rows, p.matrix->columns, p.x, p.y);
        }
        if (!onDevice.empty()) {
            const auto wait = probe.wait(timeline::Queue::deviceCompute);
            device->run(onDevice);
        }
    }

    void NemoChonk::linear(const Matrix& m, const float* x, float* y, bool round) {
        const float* input = x;
        if (m.scaled && quantize) {
            quantized.assign(x, x + m.columns);
            kernels::fakeQuantFp8(quantized.data(), m.columns, 32);
            input = quantized.data();
        }
        products({{&m, input, y}});
        if (round)
            for (std::size_t i = 0; i < m.rows; ++i) y[i] = roundBf16(y[i]);
    }

    void NemoChonk::productsChunk(std::size_t count, std::initializer_list<ProductChunk> batch) {
        // A submission holds at most 2^20 floats of inputs and of outputs (the buffers of the device): a long chunk goes in several.
        constexpr std::size_t           capacity = std::size_t{1} << 20;
        std::vector<compute::Operation> onDevice;
        std::size_t                     inputs = 0, outputs = 0;
        std::vector<const float*>       seen;
        const auto                      flush = [&] {
            if (!onDevice.empty()) {
                const auto wait = probe.wait(timeline::Queue::deviceCompute);
                device->run(onDevice);
            }
            onDevice.clear();
            seen.clear();
            inputs = outputs = 0;
        };
        for (const auto& p : batch) {
            if (device && p.matrix->onDevice.valid()) {
                for (std::size_t t = 0; t < count; ++t) {
                    const float* x     = p.x + t * p.matrix->columns;
                    const bool   fresh = std::find(seen.begin(), seen.end(), x) == seen.end();   // inputs shared by operations are sent once
                    if (inputs + (fresh ? p.matrix->columns : 0) > capacity || outputs + p.matrix->rows > capacity) {
                        flush();
                        seen.clear();
                    }
                    if (std::find(seen.begin(), seen.end(), x) == seen.end()) {
                        seen.push_back(x);
                        inputs += p.matrix->columns;
                    }
                    outputs += p.matrix->rows;
                    onDevice.push_back({p.matrix->onDevice, x, p.y + t * p.matrix->rows});
                }
            }
            else if (p.matrix->packed())
                kernels::matmulFp8(p.matrix->codes, p.matrix->exponents, p.matrix->rows, p.matrix->columns, p.x, count, p.y);
            else
                kernels::matmulBf16(p.matrix->data, p.matrix->rows, p.matrix->columns, p.x, count, p.y);
        }
        flush();
    }

    /// linear() for several inputs: each is quantised on its own, the products are made together.
    void NemoChonk::linearChunk(const Matrix& m, std::size_t count, const float* x, float* y, bool round) {
        const float* input = x;
        std::vector<float> staged;
        if (m.scaled && quantize) {
            staged.assign(x, x + count * m.columns);
            kernels::parallelFor(count, 8, [&](std::size_t begin, std::size_t end) {
                for (std::size_t t = begin; t < end; ++t) kernels::fakeQuantFp8(staged.data() + t * m.columns, m.columns, 32);
            });
            input = staged.data();
        }
        productsChunk(count, {{&m, input, y}});
        if (round)
            kernels::parallelFor(count, 8, [&](std::size_t begin, std::size_t end) {
                for (std::size_t i = begin * m.rows; i < end * m.rows; ++i) y[i] = roundBf16(y[i]);
            });
    }

    void NemoChonk::feedForwardChunk(const Matrix& w1, const Matrix& w2, std::size_t count, const float* in, float* out) {
        scratch::Arena::Frame frame(temporaries);
        const auto            hidden = frame.floats(count * w1.rows);
        linearChunk(w1, count, in, hidden.data());
        activation.apply(hidden.data(), count * w1.rows);
        linearChunk(w2, count, hidden.data(), out);
    }

    void NemoChonk::readNorm(const float* of, const float* factors, const std::uint16_t* gain, float* out) {
        thread_local std::vector<float> mixed;   // the tokens of a prompt are read by several threads
        mixed.resize(g.dim);
        kernels::mixStreams(factors, of, g.dim, mixed.data());
        kernels::rmsNorm(mixed.data(), gain, g.dim, g.normEpsilon, out);
    }

    void NemoChonk::write(const Write& c, const float* u, float* to) { kernels::writeStreams(u, c.factors, c.retention, g.dim, to); }

    void NemoChonk::feedForward(const Matrix& w1, const Matrix& w2, const float* in, float* out) {
        scratch::Arena::Frame frame(temporaries);
        const auto            hidden = frame.floats(w1.rows);
        linear(w1, in, hidden.data());
        activation.apply(hidden.data(), hidden.size());
        linear(w2, hidden.data(), out);
    }

    /// The part of the linear attention that cannot be batched over tokens: the convolution, the recurrence and the gate of one token.
    /// `mixed`: q, k, v projections (BF16-rounded) of the token; `gated` receives the normalised, gated read of the memory.
    void NemoChonk::linearMix(Block& b, const float* mixed, const float* gateLogits, const float* decayLogits, const float* betaLogits, float* gated) {
        const std::size_t qDim = b.wq.rows, kDim = b.wk.rows, vDim = b.wv.rows, channels = qDim + kDim + vDim, outDim = g.heads * g.valueDim;
        scratch::Arena::Frame frame(temporaries);
        const auto            conv = frame.floats(channels);
        kernels::gdpConvolve(b.convQ, mixed, b.convState.data(), conv.data(), qDim);
        kernels::gdpConvolve(b.convK, mixed + qDim, b.convState.data() + qDim * 3, conv.data() + qDim, kDim);
        kernels::gdpConvolve(b.convV, mixed + qDim + kDim, b.convState.data() + (qDim + kDim) * 3, conv.data() + qDim + kDim, vDim);

        const kernels::GdpShape shape{g.keyDim, g.valueDim, g.updates};
        const auto              read = frame.floats(outDim);
        kernels::parallelFor(g.heads, 2, [&](std::size_t begin, std::size_t end) {
            for (std::size_t h = begin; h < end; ++h)
                kernels::gdpRecur(shape, b.memory.data() + h * g.valueDim * g.keyDim, conv.data() + qDim + h * g.updates * g.keyDim, conv.data() + qDim + kDim + h * g.updates * g.valueDim,
                                  conv.data() + h * g.keyDim, b.aLog[h], b.dtBias[h], decayLogits[h], betaLogits + h * g.updates, read.data() + h * g.valueDim);
        });

        for (std::size_t h = 0; h < g.heads; ++h)
            kernels::gdpGate(read.data() + h * g.valueDim, gateLogits + h * g.valueDim, b.outputNorm + h * g.valueDim, g.valueDim, g.normEpsilon, gated + h * g.valueDim);
    }

    /// Gated DeltaProduct: per head, a matrix memory S (value x key). Each token decays S once, writes three
    /// (key, value) pairs with the delta rule, then reads with its query.
    std::size_t NemoChonk::positionsWithin(std::uint64_t budget) const {
        const auto  caches    = static_cast<std::uint64_t>(std::ranges::count_if(blocks, [](const Block& b) { return !b.recurrent(); })) + (drafter ? 1 : 0);
        std::size_t positions = LoadOptions::usualCachePositions;
        // The experts that give up their place are missed by every answer, the positions only by the long ones: hence a small share.
        while (2 * positions <= g.maxPositions && 2 * positions * cacheRowFloats() * sizeof(float) * caches <= budget / 24) positions *= 2;
        return positions;
    }

    void NemoChonk::placePrograms(std::uint64_t& budget, std::size_t capacity) {
        std::vector<Block*> mixers, feedForwards, attentions;
        std::size_t         states = 0, piece = 0;
        std::uint64_t       constants = 0;
        const std::size_t   outDim = g.heads * g.valueDim, partials = (g.dim + 63) / 64;
        const auto          there  = [](std::initializer_list<const Matrix*> matrices) {
            return std::all_of(matrices.begin(), matrices.end(), [](const Matrix* m) { return m->onDevice.valid(); });
        };
        // The FP8 rounding of the shader goes by whole blocks of 32 values.
        const auto rounds = [&](const Matrix& m) { return !(m.scaled && quantize) || m.columns % 32 == 0; };
        // What the shaders of the sparse attention ask of its shapes; the cache is FP8, the emulation the model was trained with.
        const bool attendable = quantize && capacity > 0 && g.dim % 32 == 0 && g.queryHeads * g.headDim % 32 == 0 && g.headDim % 8 == 0 && g.indexDim % 4 == 0;
        for (auto& b : blocks) {
            if (!b.recurrent() && attendable && b.keys.fp8() && there({&b.wq, &b.wk, &b.wv, &b.wo, &b.indexQuery, &b.indexKey, &b.indexHeadWeights})) {
                attentions.push_back(&b);
                constants += g.indexDim * 4 + g.dim * 4;
                states += capacity * cacheRowFloats();
            }
            if (b.recurrent() && g.keyDim <= 256 && g.keyDim % 8 == 0 && there({&b.wq, &b.wk, &b.wv, &b.woGate, &b.wDecay, &b.wBeta, &b.wo})) {
                mixers.push_back(&b);
                states += stateSize(b);
                constants += channels(b) * 8 + g.heads * (g.valueDim * 2 + 8);
            }
            if (b.find(Sublayer::Kind::feedForward) && there({&b.w1, &b.w2}) && rounds(b.w1) && rounds(b.w2)) {
                feedForwards.push_back(&b);
                constants += g.dim * 2;
            }
        }
        if (mixers.empty() && feedForwards.empty() && attentions.empty()) return;
        const auto pieceOf = [&](std::size_t tokens) {   // the floats a sublayer takes for that many tokens
            std::size_t floats = attentions.empty() ? 0 : attentionPiece(capacity, tokens);
            for (const Block* mixer : mixers) {
                const Block& b = *mixer;
                floats = std::max(floats, mixerFloats(b, tokens));
            }
            for (const Block* fed : feedForwards) {
                const Block& b = *fed;
                // What feedForwardSublayerOnDevice takes: the streams, the two updates that come from the host, what is read, the input
                // and the update, then the room of the kernel.
                floats = std::max(floats, tokens * (streams + 5) * g.dim + feedForwardFloats(b, tokens) + tokens * partials);
            }
            return floats;
        };
        // A token goes in one program when every sublayer of every block is on the device.
        const bool whole = mixers.size() + attentions.size() == blocks.size() && std::all_of(blocks.begin(), blocks.end(), [&](const Block& b) {
                               const bool fed      = !b.find(Sublayer::Kind::feedForward) || std::find(feedForwards.begin(), feedForwards.end(), &b) != feedForwards.end();
                               const bool routable = !b.mixture() || (there({&b.gate, &b.down, &b.up}) && rounds(b.up) && g.experts <= 1024);
                               return fed && routable;
                           });
        if (whole) constants += blocks.size() * (g.dim * 4 + g.latent * 2 + g.experts * 4);
        Block*     drafting = drafter && draftsByProgram ? &drafter->block : nullptr;
        const bool drafts   = whole && drafting != nullptr && attendable && drafting->keys.fp8() && head.onDevice.valid() && rounds(drafter->input) && rounds(drafting->w1) && rounds(drafting->w2) && rounds(drafting->up) &&
                            there({&drafter->input, &drafting->wq, &drafting->wk, &drafting->wv, &drafting->wo, &drafting->indexQuery, &drafting->indexKey, &drafting->indexHeadWeights, &drafting->w1, &drafting->w2,
                                   &drafting->gate, &drafting->down, &drafting->up});
        if (drafts) {
            attentions.push_back(drafting);
            constants += g.indexDim * 4 + g.dim * 14 + g.latent * 2 + g.experts * 4;
            states += capacity * cacheRowFloats();
        }
        repeatDepth = std::max<std::size_t>(draftDepth, settings::mostRepeatTokens);
        passTokens = whole && drafter ? 1 + repeatDepth : 1;
        const std::size_t resident = whole ? passTokens * tokenFloats() : 0;
        // The journal of multi-token prediction keeps the states of the mixers, not the caches, which only grow.
        std::size_t recurrent = 0;
        for (const Block* b : mixers) recurrent += stateSize(*b);
        const std::size_t   kept  = drafter ? repeatDepth : 0;   // journal stores of multi-token prediction
        const auto          total = [&] { return (states + recurrent * (kept) + resident + piece + promptRoom) * sizeof(float) + constants; };
        // Within the budget with that many bytes left, and within what the device takes in one buffer.
        const auto          fits  = [&](std::uint64_t left = 0) { return total() + left <= budget && 1 + states + resident + piece + promptRoom <= device->mostWorkingFloats(); };
        // A sublayer goes faster over more tokens at once, but not at the price of the experts: a sixteenth of the budget at most.
        devicePiece = mostPiece;
        while (devicePiece > leastPiece && (piece = pieceOf(devicePiece), !fits(15 * (piece * sizeof(float))))) devicePiece /= 2;
        piece = pieceOf(devicePiece);
        // Room for the experts of a chunk (DeviceExperts), if the budget has it: on Nano a little less than the sublayers above take.
        const std::size_t   alone = piece;
        if (!integerExperts && std::ranges::any_of(blocks, [](const Block& b) { return b.mixture(); })) piece = std::max(piece, leastPiece * expertRow());
        if (!fits()) piece = alone;
        groupedTokens = groupedChunk = promptRoom = 0;
        if (groupsAsked && whole && device->groupedExperts(g.latent, g.expertHidden))   // the experts of a long prompt: as many tokens together as there is room for
            for (std::size_t tokens = settings::groupedPromptChunk; tokens >= leastPiece && groupedTokens == 0; tokens /= 2) {
                const std::size_t most    = tokens + tokens / settings::groupedPromptRest;
                const std::size_t without = std::exchange(piece, std::max(piece, groupedFloats(most)));
                // No more than a sixteenth of what the experts would have.
                if (fits(15 * (groupedFloats(most) * sizeof(float)))) groupedTokens = most, groupedChunk = tokens;
                else piece = without;
            }
        if (groupedTokens != 0 && device->exactNorms()) {   // and their streams, by the same measure
            promptRoom = promptFloats(groupedTokens);
            if (!fits(15 * (promptRoom * sizeof(float)))) promptRoom = 0;
        }
        const std::uint64_t bytes = total();
        if (!fits()) {
            // The caches are what takes room: shorter ones first, then none, rather than leave the other sublayers on the host.
            if (!attentions.empty()) placePrograms(budget, capacity > 1024 ? capacity / 2 : 0);
            return;
        }
        try {
            for (Block* b : mixers) {
                std::vector<std::uint16_t> filters(channels(*b) * g.convWidth);
                std::copy_n(b->convQ, b->wq.rows * g.convWidth, filters.data());
                std::copy_n(b->convK, b->wk.rows * g.convWidth, filters.data() + b->wq.rows * g.convWidth);
                std::copy_n(b->convV, b->wv.rows * g.convWidth, filters.data() + (b->wq.rows + b->wk.rows) * g.convWidth);
                std::vector<float> parameters(b->aLog);
                parameters.insert(parameters.end(), b->dtBias.begin(), b->dtBias.end());
                b->convFilters     = device->addData(filters.data(), filters.size() * 2);
                b->gains           = device->addData(b->outputNorm, outDim * 2);
                b->decayParameters = device->addData(parameters.data(), parameters.size() * 4);
            }
            for (Block* b : feedForwards) {
                Read& read    = b->find(Sublayer::Kind::feedForward)->read;
                read.onDevice = device->addData(read.gain, g.dim * 2);
            }
            const auto pair = [&](const std::uint16_t* gain, const std::uint16_t* bias, std::size_t size) {
                std::vector<std::uint16_t> both(gain, gain + size);
                both.insert(both.end(), bias, bias + size);
                return device->addData(both.data(), both.size() * 2);
            };
            for (Block* b : attentions) {
                b->indexKeyNorm   = pair(b->indexKeyNormGain, b->indexKeyNormBias, g.indexDim);
                b->indexQueryNorm = pair(b->indexQueryNormGain, b->indexQueryNormBias, g.dim);
            }
            for (Block& b : blocks) {
                if (!whole) break;
                for (Sublayer& sublayer : b.sublayers)
                    if (!sublayer.read.onDevice.valid()) sublayer.read.onDevice = device->addData(sublayer.read.gain, g.dim * 2);
                if (!b.mixture()) continue;
                b.latentGain   = device->addData(b.latentNorm, g.latent * 2);
                b.biases       = device->addData(b.routerBias, g.experts * 4);
            }
            if (drafts) {
                for (Sublayer& sublayer : drafting->sublayers) sublayer.read.onDevice = device->addData(sublayer.read.gain, g.dim * 2);
                drafter->lastNorm      = device->addData(drafter->norm, g.dim * 2);
                drafter->embeddingGain = device->addData(drafter->embeddingNorm, g.dim * 2);
                drafter->hiddenGain    = device->addData(drafter->hiddenNorm, g.dim * 2);
                drafter->readoutGain   = device->addData(finalNorm, g.dim * 2);
                drafting->latentGain = device->addData(drafting->latentNorm, g.latent * 2);
                drafting->biases     = device->addData(drafting->routerBias, g.experts * 4);
            }
            // One float before the states: the flag that stops a program.
            device->reserveWorkingMemory(1 + states + resident + piece + promptRoom);
            for (std::size_t i = 0; i < kept && recurrent > 0; ++i) journalStores.push_back(device->addStore(1 + recurrent));
        }
        catch (const std::exception&) {
            budget        = 0;   // the device is full: these steps stay on the host, and the experts too
            groupedTokens = groupedChunk = promptRoom = 0;
            return;
        }
        compute::Address at = 1;
        for (Block* b : mixers) {
            b->onDevice = true;
            b->stateAt  = at;
            at += static_cast<compute::Address>(stateSize(*b));
        }
        // The states of the mixers come first: what clearState, the checkpoints and the journal move is one region.
        for (Block* b : attentions) {
            const auto column = [&](std::size_t floats) {
                const compute::Address here = at;
                at += static_cast<compute::Address>(capacity * floats);
                return here;
            };
            b->keysAt        = {column(g.headDim / 4), column(2)};
            b->valuesAt      = {column(g.headDim / 4), column(2)};
            b->indexAt       = {column(g.indexDim / 4), column(1)};
            b->cacheOnDevice = true;
        }
        for (Block* b : feedForwards) b->feedForwardOnDevice = true;
        for (Block& b : blocks) b.movesEarly = movesOf(b, true), b.movesInTurn = movesOf(b, false);
        mixersOnDevice       = mixers.size();
        feedForwardsOnDevice = feedForwards.size();
        attentionsOnDevice   = attentions.size() - (drafts ? 1 : 0);   // of the trunk
        if (drafts) {
            drafter->vocabulary = static_cast<std::uint32_t>(head.packed() ? g.vocabulary : std::min<std::size_t>(g.vocabulary, 65536));
            drafter->onDevice   = piece >= drafter->vocabulary;
        }
        deviceCapacity       = capacity;
        rowsHere             = {.first = 0, .room = capacity};
        deviceStateSize      = 1 + recurrent;
        deviceToken          = at;
        deviceScratch        = at + static_cast<compute::Address>(resident);
        deviceScratchFloats  = piece;
        tokenPrograms        = whole;
        budget -= bytes;
    }

    void NemoChonk::appendLinear(compute::Program& program, const Matrix& m, compute::Address x, compute::Address rounded, compute::Address y) const {
        if (m.scaled && quantize) {
            program.fakeQuantFp8(x, rounded, static_cast<std::uint32_t>(m.columns));
            x = rounded;
        }
        program.matvec(m.onDevice, x, y, true);
    }

    std::vector<Move> NemoChonk::movesOf(const Block& b, bool early) {
        std::vector<Move>          moves;
        std::size_t                writes = 0;
        std::optional<std::size_t> joined;
        const auto readDue = [&] {
            for (std::size_t s = 0; s < b.sublayers.size(); ++s)
                if (b.sublayers[s].after == writes) moves.push_back({Move::Kind::read, s});
        };
        const auto isEarly = [&](const Sublayer& sublayer) { return early && !sublayer.write && sublayer.after == 0; };
        readDue();
        for (std::size_t s = 0; s < b.sublayers.size(); ++s)
            if (isEarly(b.sublayers[s])) moves.push_back({Move::Kind::compute, s});
        for (std::size_t s = 0; s < b.sublayers.size(); ++s) {
            if (!isEarly(b.sublayers[s])) moves.push_back({Move::Kind::compute, s});
            if (!b.sublayers[s].write) {
                joined = s;
                continue;
            }
            if (joined) moves.push_back({Move::Kind::join, *joined, s});
            joined.reset();
            moves.push_back({Move::Kind::write, s});
            ++writes;
            readDue();
        }
        return moves;
    }

    template <class Compute> void NemoChonk::appendMove(compute::Program& program, const Block& b, const Move& move, const Places& places, const Compute& compute) const {
        const auto      dim = static_cast<std::uint32_t>(g.dim), width = static_cast<std::uint32_t>(streams * g.dim);
        const Sublayer& sublayer = b.sublayers[move.sublayer];
        switch (move.kind) {
        case Move::Kind::read:
            for (std::uint32_t t = 0; t < places.n; ++t) program.mixStreams(places.streams + t * width, sublayer.read.factors, places.read + t * dim, dim);
            program.abreast(places.n);
            for (std::uint32_t t = 0; t < places.n; ++t)
                program.rmsNorm(sublayer.read.onDevice, places.read + t * dim, places.in[move.sublayer] + t * dim, places.partials + t * (places.exact ? 2 : 1) * ((dim + 63) / 64), dim, g.normEpsilon,
                                places.exact && sublayer.kind != Sublayer::Kind::feedForward);   // that one was never the host's (docs/adr/0123)
            program.abreast(places.n);
            return;
        case Move::Kind::compute: return compute(move.sublayer);
        case Move::Kind::join: return program.add(places.out[move.sublayer], places.out[move.into], places.n * dim);
        case Move::Kind::write:
            for (std::uint32_t t = 0; t < places.n; ++t)
                program.writeStreams(places.out[move.sublayer] + t * dim, sublayer.write->factors, sublayer.write->retention, places.streams + t * width, dim);
            program.abreast(places.n);
            return;
        }
    }

    void NemoChonk::appendFeedForward(compute::Program& program, const Block& b, std::uint32_t n, compute::Address in, compute::Address out, compute::Address scratch) const {
        const auto dim = static_cast<std::uint32_t>(g.dim), hidden = static_cast<std::uint32_t>(b.w1.rows);
        // Laid out step after step rather than token after token, so that the products read and write whole runs.
        const compute::Address quant = scratch, inner = quant + n * dim, quantInner = inner + n * hidden, woven = n >= compute::Program::tilesFrom || readingPrompt ? quantInner + n * hidden : 0;
        const bool             scaled1 = b.w1.scaled && quantize, scaled2 = b.w2.scaled && quantize;
        if (scaled1) program.fakeQuantFp8(in, quant, n * dim);
        program.matmat(b.w1.onDevice, scaled1 ? quant : in, inner, n, 0, 0, woven, true, readingPrompt);
        program.clampedRelu2(inner, n * hidden, g.clampScale);
        if (scaled2) program.fakeQuantFp8(inner, quantInner, n * hidden);
        program.matmat(b.w2.onDevice, scaled2 ? quantInner : inner, out, n, 0, 0, woven, true, readingPrompt);
    }

    void NemoChonk::feedForwardSublayerOnDevice(Block& b, std::size_t count, float* streamsOf, const float* mixed, const float* routed) {
        const auto        u = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const std::size_t width = streams * g.dim, own = b.sublayers.size() - 1;
        // The mixer and the experts are done, on the host or on the device: what is left of the block starts with the first write.
        const auto left = std::ranges::find(b.movesEarly, Move::Kind::write, &Move::kind);
        for (std::size_t first = 0; first < count; first += devicePiece) {
            const std::size_t n    = std::min(devicePiece, count - first);
            compute::Address  at   = deviceScratch;
            const auto        take = [&](std::size_t floats) {
                const compute::Address here = at;
                at += u(floats);
                return here;
            };
            Places places{.n = u(n), .streams = take(n * width), .read = take(n * g.dim)};
            for (std::size_t s = 0; s < b.sublayers.size(); ++s) places.out[s] = take(n * g.dim);
            places.in[own]  = take(n * g.dim);
            places.partials = take(n * ((g.dim + 63) / 64));

            compute::Program program;
            program.upload(streamsOf + first * width, places.streams, u(n * width));
            program.upload(mixed + first * g.dim, places.out[0], u(n * g.dim));
            if (routed != nullptr) program.upload(routed + first * g.dim, places.out[1], u(n * g.dim));
            for (auto move = left; move != b.movesEarly.end(); ++move)
                appendMove(program, b, *move, places, [&](std::size_t s) { appendFeedForward(program, b, u(n), places.in[s], places.out[s], at); });
            program.download(places.streams, streamsOf + first * width, u(n * width));
            submit(program);
        }
    }

    std::size_t NemoChonk::attentionPiece(std::size_t capacity, std::size_t tokens) const {
        const std::size_t queryDim = g.queryHeads * g.headDim, partials = 2 * ((g.dim + 63) / 64) + 2 * ((g.indexDim + 63) / 64);
        const std::size_t selecting = 2 * g.dim + g.indexHeads * g.indexDim + capacity + compute::Program::topKScratch(static_cast<std::uint32_t>(capacity));
        // As many as sparseAttentionOnDevice takes: what each token of the piece keeps, then what it computes with, beside the others.
        // The last term is the widest input of a product, woven for the tiles of matmat.
        const std::size_t row = 3 * g.dim + 3 * queryDim + 2 * g.headDim + 2 * g.indexDim + g.indexHeads + g.topK + std::max(g.dim, queryDim);
        return tokens * (row + partials + selecting + g.queryHeads * (g.topK + 1));
    }

    void NemoChonk::sparseAttentionOnDevice(Block& b, std::size_t count, const float* x, float* out) {
        const auto n = static_cast<std::uint32_t>(count), dim = static_cast<std::uint32_t>(g.dim);
        const auto xAt = deviceScratch, outAt = xAt + n * dim;
        compute::Program program;
        Attending        run;
        program.upload(x, xAt, n * dim);
        appendAttention(program, b, count, xAt, outAt, outAt + n * dim, run);
        program.download(outAt, out, n * dim);
        submit(program);
        finishAttention(b, run);
    }

    void NemoChonk::appendAttention(compute::Program& program, Block& b, std::span<const Group> groups, std::size_t count, compute::Address xAt, compute::Address outAt, compute::Address scratch,
                                    std::span<Attending> runs, std::size_t later) {
        const auto u = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const auto n = u(count), dim = u(g.dim), d = u(g.headDim), queryDim = u(g.queryHeads * g.headDim), indexDim = u(g.indexDim), indexHeads = u(g.indexHeads), topK = u(g.topK),
                   heads = u(g.queryHeads);
        const auto        partials = u(2 * ((g.dim + 63) / 64) + 2 * ((g.indexDim + 63) / 64)), topRoom = compute::Program::topKScratch(u(deviceCapacity)), attendRoom = heads * (topK + 1), capacity = u(deviceCapacity);
        compute::Address  at   = scratch;
        const auto        take = [&](std::size_t floats) {
            const compute::Address here = at;
            at += u(floats);
            return here;
        };
        const auto quantizedAt = take(n * dim), queryAt = take(n * queryDim), keyAt = take(n * d), valueAt = take(n * d), indexKeyAt = take(n * indexDim), headAt = take(n * indexHeads),
                   normedAt = take(n * indexDim), attendedAt = take(n * queryDim), roundedAt = take(n * queryDim), pickedAt = take(n * topK),
                   partialsAt = take(n * partials), queryInAt = take(n * dim), queryQuantAt = take(n * dim), indexQueryAt = take(n * indexHeads * indexDim),
                   scoresAt = take(n * deviceCapacity), topScratchAt = take(n * topRoom), attendAt = take(n * attendRoom);
        // Room for the tiles of matmat to weave the inputs of a product, when the piece has tokens enough for them.
        const compute::Address woven = n >= compute::Program::tilesFrom || readingPrompt ? take(compute::Program::wovenFloats(n, std::max(dim, queryDim))) : 0;

        // Where the rows of the conversation of each token are, and how many of them it attends.
        struct Attended {
            compute::CacheAt keys, values, index;
            std::uint32_t    positions;
            bool             selects;
        };
        std::vector<Attended> attended;
        for (std::size_t q = 0; q < groups.size(); ++q)
            as(groups[q].of, [&] {
                Attending&        run  = runs[q];
                const std::size_t rows = b.keys.rows() + later;
                run.base  = rows;
                run.count = groups[q].count;
                run.first = rows >= g.topK ? 0 : std::min<std::size_t>(run.count, g.topK - rows);   // the first token that selects
                if (later == 0) appendStaleRows(program, b, run);
                const auto columns = columnsOf(b);
                for (std::size_t t = 0; t < run.count; ++t) attended.push_back({columns[0].device, columns[1].device, columns[2].device, u(rows + t + 1), t >= run.first});
            });

        // The projections: q, k and v share one quantisation of the input, the indexer reads it as it is.
        compute::Address input = xAt;
        if (b.wq.scaled) {
            program.fakeQuantFp8(xAt, quantizedAt, n * dim);
            input = quantizedAt;
        }
        // Every key of the piece is in the cache, and a token only looks at those before it and its own: the tokens go side by side.
        // From the first one that selects on: what is computed for one among them that does not is left there.
        const std::uint32_t first = u(static_cast<std::size_t>(std::ranges::find_if(attended, &Attended::selects) - attended.begin())), selecting = n - first;
        const auto          eachSelecting = [&](const auto& append) {
            std::uint32_t steps = 0;
            for (std::uint32_t t = first; t < n; ++t)
                if (attended[t].selects) append(t), ++steps;
            program.abreast(steps);
        };
        // The device waits before a step that needs one still running, and for all of them then. So the choice of the positions, a long chain of
        // small steps, goes beside the large products, not after them.
        if (selecting > 0) eachSelecting([&](std::uint32_t t) { program.layerNorm(b.indexQueryNorm, xAt + t * dim, queryInAt + t * dim, partialsAt + t * partials, dim, g.indexEpsilon); });
        // The tokens of the piece together: each matrix is read once for all of them where the device has tiles.
        program.matmat(b.indexKey.onDevice, xAt, indexKeyAt, n, 0, 0, woven, true, readingPrompt);
        program.matmat(b.indexHeadWeights.onDevice, xAt, headAt, n, 0, 0, woven, true, readingPrompt);
        program.matmat(b.wq.onDevice, input, queryAt, n, 0, 0, woven, true, readingPrompt);
        program.matmat(b.wk.onDevice, input, keyAt, n, 0, 0, woven, true, readingPrompt);
        program.matmat(b.wv.onDevice, input, valueAt, n, 0, 0, woven, true, readingPrompt);
        if (selecting > 0 && b.indexQuery.scaled) program.fakeQuantFp8(queryInAt + first * dim, queryQuantAt + first * dim, selecting * dim);
        for (std::uint32_t t = 0; t < n; ++t) program.layerNorm(b.indexKeyNorm, indexKeyAt + t * indexDim, normedAt + t * indexDim, partialsAt + t * partials, indexDim, g.indexEpsilon);
        program.abreast(n);
        const std::uint32_t asked = indexHeads * indexDim;
        // In the order of the reference: the products that reorder their sums save 2 % more of a prompt, and changed an answer.
        if (selecting > 0) program.matmat(b.indexQuery.onDevice, (b.indexQuery.scaled ? queryQuantAt : queryInAt) + first * dim, indexQueryAt + first * asked, selecting, 0, 0, woven, true);
        for (std::size_t q = 0; q < groups.size(); ++q)
            as(groups[q].of, [&] { appendRows(program, b, runs[q], {keyAt + u(groups[q].first) * d, valueAt + u(groups[q].first) * d, normedAt + u(groups[q].first) * indexDim}); });

        const float headScale = 1.0F / std::sqrt(static_cast<float>(g.indexDim)) / std::sqrt(static_cast<float>(g.indexHeads));
        if (selecting > 0) {
            program.fakeQuantFp8(indexQueryAt + first * asked, indexQueryAt + first * asked, selecting * asked, indexDim);
            eachSelecting([&](std::uint32_t t) { program.indexerScores(attended[t].index, attended[t].positions, indexQueryAt + t * asked, headAt + t * indexHeads, indexHeads, indexDim, headScale, scoresAt + t * capacity); });
            eachSelecting([&](std::uint32_t t) { program.topK(scoresAt + t * capacity, attended[t].positions, topK, topScratchAt + t * topRoom, pickedAt + t * topK); });
        }
        for (std::uint32_t t = 0; t < n; ++t) {
            const Attended& rows = attended[t];
            program.sparseAttend(queryAt + t * queryDim, rows.keys, rows.values, rows.selects ? pickedAt + t * topK : compute::Program::everyPosition, rows.selects ? topK : rows.positions, rows.positions, heads, d,
                                 attendAt + t * attendRoom, attendedAt + t * queryDim);
        }
        program.abreast(n);

        compute::Address woIn = attendedAt;
        if (b.wo.scaled) {
            program.fakeQuantFp8(attendedAt, roundedAt, n * queryDim);
            woIn = roundedAt;
        }
        program.matmat(b.wo.onDevice, woIn, outAt, n, 0, 0, woven, true, readingPrompt);
        for (std::size_t q = 0; q < groups.size(); ++q) {
            Attending& run = runs[q];
            as(groups[q].of, [&] { downloadRows(program, b, run); });
            // The selections come back to be checked, as those of the CPU are.
            if (run.first == run.count) continue;
            run.picked.resize((run.count - run.first) * g.topK);
            program.download(pickedAt + u(groups[q].first + run.first) * topK, run.picked.data(), u(run.picked.size()));
        }
    }

    void NemoChonk::appendStaleRows(compute::Program& program, Block& b, Attending& run) const {
        const auto        u       = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const auto        columns = columnsOf(b);
        const std::size_t rows    = b.keys.rows();
        for (std::size_t c = 0; c < 3 && b.deviceRows < rows; ++c) {
            const Column&     column  = columns[c];
            const std::size_t missing = rows - b.deviceRows;
            auto&             codes   = run.stale[2 * c];
            auto&             scales  = run.stale[2 * c + 1];
            codes.resize(missing * column.codes);
            scales.resize(missing * column.blocks);
            for (std::size_t j = 0; j < missing; ++j) {
                std::memcpy(codes.data() + j * column.codes, column.host->codesOf(b.deviceRows + j), column.codes * 4);
                for (std::size_t s = 0; s < column.blocks; ++s) scales[j * column.blocks + s] = std::bit_cast<float>(std::uint32_t{column.host->scalesOf(b.deviceRows + j)[s]} << 23);
            }
            program.upload(codes.data(), column.device.codes + u(b.deviceRows * column.codes), u(codes.size()));
            program.upload(scales.data(), column.device.scales + u(b.deviceRows * column.blocks), u(scales.size()));
        }
    }

    void NemoChonk::appendRows(compute::Program& program, Block& b, const Attending& run, const compute::Address (&sources)[3]) const {
        const auto u       = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const auto columns = columnsOf(b);
        for (std::size_t c = 0; c < 3; ++c) {
            const Column& column = columns[c];
            program.fp8Rows(sources[c], {column.device.codes + u(run.base * column.codes), column.device.scales + u(run.base * column.blocks)}, u(run.count) * column.blocks, column.codes * 4 / column.blocks);
        }
    }

    void NemoChonk::downloadRows(compute::Program& program, Block& b, Attending& run) const {
        const auto u       = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const auto columns = columnsOf(b);
        for (std::size_t c = 0; c < 3; ++c) {
            const Column& column = columns[c];
            run.fresh[2 * c].resize(run.count * column.codes);
            run.fresh[2 * c + 1].resize(run.count * column.blocks);
            program.download(column.device.codes + u(run.base * column.codes), run.fresh[2 * c].data(), u(run.count * column.codes));
            program.download(column.device.scales + u(run.base * column.blocks), run.fresh[2 * c + 1].data(), u(run.count * column.blocks));
        }
    }

    void NemoChonk::finishAttention(Block& b, const Attending& run) {
        const std::size_t count = run.count, base = run.base, first = run.first;
        const auto&       fresh  = run.fresh;
        const auto&       picked = run.picked;
        const auto        columns = columnsOf(b);

        for (std::size_t c = 0; c < 3; ++c) {
            const Column&             column = columns[c];
            std::vector<std::uint8_t> exponents(column.blocks);
            for (std::size_t j = 0; j < count; ++j) {
                for (std::size_t s = 0; s < column.blocks; ++s) exponents[s] = static_cast<std::uint8_t>(std::bit_cast<std::uint32_t>(fresh[2 * c + 1][j * column.blocks + s]) >> 23);
                column.host->pushEncoded(reinterpret_cast<const std::uint8_t*>(fresh[2 * c].data() + j * column.codes), exponents.data());
            }
        }
        b.deviceRows = b.keys.rows();
        for (std::size_t t = first; t < count; ++t) {
            ++counters.indexerRuns;
            const float* chosen = picked.data() + (t - first) * g.topK;
            bool         sound  = true;
            for (std::size_t k = 0; k < g.topK && sound; ++k) {
                const auto position = std::bit_cast<std::uint32_t>(chosen[k]);
                sound               = position <= base + t && (k == 0 || std::bit_cast<std::uint32_t>(chosen[k - 1]) < position);
            }
            if (!sound) ++counters.selectionFaults;
        }
    }

    void NemoChonk::linearAttentionOnDevice(Block& b, std::size_t count, const float* x, float* out, std::optional<std::size_t> keepFrom, std::size_t chunk) {
        const auto n = static_cast<std::uint32_t>(count), dim = static_cast<std::uint32_t>(g.dim);
        const auto xAt = deviceScratch, outAt = xAt + n * dim;
        compute::Program program;
        program.upload(x, xAt, n * dim);
        appendMixer(program, b, count, xAt, outAt, outAt + n * dim, keepFrom, chunk);
        program.download(outAt, out, n * dim);
        submit(program);
    }

    std::size_t NemoChonk::mixerFloats(const Block& b, std::size_t tokens) const {
        // x, the projections, the two logits and the gated reads of every token, and the widest input woven for the tiles of
        // matmat; the convolution and the read.
        const std::size_t outDim = g.heads * g.valueDim;
        return tokens * (g.dim + channels(b) + outDim + g.heads * (1 + g.updates) + 2 * outDim + g.dim + std::max(g.dim, outDim) + channels(b) + outDim);
    }

    template <class Recur>
    void NemoChonk::appendMixing(compute::Program& program, Block& b, std::size_t count, compute::Address xAt, compute::Address outAt, compute::Address scratch, const Recur& recur) {
        const auto u      = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const auto qDim = u(b.wq.rows), kDim = u(b.wk.rows), all = u(channels(b));
        const auto outDim = u(g.heads * g.valueDim), logits = u(g.heads * (1 + g.updates)), dim = u(g.dim), n = u(count);
        // The working memory of the piece: one row per token, then what one token at a time needs.
        compute::Address at = scratch;
        const auto       take = [&](std::uint32_t floats) {
            const compute::Address here = at;
            at += floats;
            return here;
        };
        const auto mixedAt = take(n * all), gateAt = take(n * outDim), logitsAt = take(n * logits), gatedAt = take(n * outDim), quantAt = take(n * outDim),
                   convAt = take(n * all), readAt = take(n * outDim);
        // Room for the tiles of matmat to weave the inputs of a product, when the piece has tokens enough for them.
        const compute::Address woven = n >= compute::Program::tilesFrom || readingPrompt ? take(compute::Program::wovenFloats(n, std::max(dim, outDim))) : 0;

        // The tokens of the piece together, q, k and v of a token side by side.
        program.matmat(b.wq.onDevice, xAt, mixedAt, n, all, 0, woven, true, readingPrompt);
        program.matmat(b.wk.onDevice, xAt, mixedAt + qDim, n, all, 0, woven, true, readingPrompt);
        program.matmat(b.wv.onDevice, xAt, mixedAt + qDim + kDim, n, all, 0, woven, true, readingPrompt);
        program.matmat(b.woGate.onDevice, xAt, gateAt, n, 0, 0, woven, true, readingPrompt);
        program.matmat(b.wDecay.onDevice, xAt, logitsAt, n, logits, 0, woven, true, readingPrompt);
        program.matmat(b.wBeta.onDevice, xAt, logitsAt + u(g.heads), n, logits, 0, woven, true, readingPrompt);
        recur(Mixing{.mixed = mixedAt, .gate = gateAt, .logits = logitsAt, .gated = gatedAt, .convolved = convAt, .read = readAt, .rest = at});
        compute::Address woIn = gatedAt;
        if (b.wo.scaled && quantize) {
            program.fakeQuantFp8(gatedAt, quantAt, n * outDim);
            woIn = quantAt;
        }
        program.matmat(b.wo.onDevice, woIn, outAt, n, 0, 0, woven, true, readingPrompt);
    }

    void NemoChonk::appendRecurrence(compute::Program& program, const Block& b, const Mixing& at, std::uint32_t t, std::uint32_t tokens, compute::Address state) const {
        const auto u    = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const auto qDim = u(b.wq.rows), kDim = u(b.wk.rows), all = u(channels(b)), outDim = u(g.heads * g.valueDim), logits = u(g.heads * (1 + g.updates));
        const compute::GdpSizes sizes{u(g.heads), u(g.keyDim), u(g.valueDim), u(g.updates)};
        program.gdpConvolve(b.convFilters, at.mixed + t * all, state + u(memorySize()), at.convolved, all, tokens);
        program.gdpRecur(b.decayParameters, sizes, state, at.convolved, at.convolved + qDim, at.convolved + qDim + kDim, at.logits + t * logits, at.read, tokens, all, logits);
        program.gdpGate(b.gains, sizes, g.normEpsilon, at.read, at.gate + t * outDim, at.gated + t * outDim, tokens);
    }

    void NemoChonk::appendMixer(compute::Program& program, Block& b, std::size_t count, compute::Address xAt, compute::Address outAt, compute::Address scratch,
                                std::optional<std::size_t> keepFrom, std::size_t chunk) {
        const auto u = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        appendMixing(program, b, count, xAt, outAt, scratch, [&](const Mixing& at) {
            // The recurrence takes the tokens in turn: together, unless the state is kept after each.
            for (std::uint32_t t = 0, n = u(count), some = keepFrom ? 1 : n; t < n; t += some) {
                appendRecurrence(program, b, at, t, some, b.stateAt);
                if (keepFrom && *keepFrom + t + 1 < chunk) {
                    if (journal.onHost) program.download(b.stateAt, journal.device[*keepFrom + t].data() + b.stateAt, u(stateSize(b)));
                    else program.save(b.stateAt, journalStores[*keepFrom + t], b.stateAt, u(stateSize(b)));
                }
            }
        });
    }

    void NemoChonk::appendMixer(compute::Program& program, Block& b, std::span<const Group> groups, std::size_t count, compute::Address xAt, compute::Address outAt, compute::Address scratch) {
        const auto u = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        if (groups.size() == 1 && groups.front().of == nullptr) return appendMixer(program, b, count, xAt, outAt, scratch, 0, count);
        appendMixing(program, b, count, xAt, outAt, scratch, [&](const Mixing& at) {
            const std::uint32_t size = u(stateSize(b));
            compute::Address    rest = at.rest;
            std::vector<compute::Address> states;
            for (const Group& group : groups) {
                states.push_back(group.of ? std::exchange(rest, rest + size) : b.stateAt);
                // A program stopped half way still copies: what it brings back to the store is then what it took from it.
                if (group.of) program.restore(*group.of->store, b.stateAt, states.back(), size);
            }
            for (std::size_t q = 0; q < groups.size(); ++q)
                for (std::size_t j = 0; j < groups[q].count; ++j) {
                    // Each token has its own place for what the recurrence reads and gives, so that the conversations need not wait for each other.
                    const auto t     = u(groups[q].first + j);
                    Mixing     apart = at;
                    apart.convolved += t * u(channels(b)), apart.read += t * u(g.heads * g.valueDim);
                    appendRecurrence(program, b, apart, t, 1, states[q]);
                    if (j + 1 < groups[q].count) program.save(states[q], journalStores[groups[q].kept + j], b.stateAt, size);
                }
            for (std::size_t q = 0; q < groups.size(); ++q)
                if (groups[q].of) program.save(states[q], *groups[q].of->store, b.stateAt, size);
        });
    }

    void NemoChonk::linearAttention(Block& b, const float* x, float* out) {
        if (b.onDevice) return linearAttentionOnDevice(b, 1, x, out, std::nullopt, 1);
        const std::size_t qDim = b.wq.rows, kDim = b.wk.rows, vDim = b.wv.rows, channels = qDim + kDim + vDim, outDim = g.heads * g.valueDim;
        scratch::Arena::Frame frame(temporaries);
        const auto            mixed = frame.floats(channels), gateLogits = frame.floats(outDim), decayLogits = frame.floats(g.heads), betaLogits = frame.floats(g.heads * g.updates);
        // None of these matrices carries scales: plain BF16 products of the same input, rounded to BF16.
        products({{&b.wq, x, mixed.data()}, {&b.wk, x, mixed.data() + qDim}, {&b.wv, x, mixed.data() + qDim + kDim},
                  {&b.woGate, x, gateLogits.data()}, {&b.wDecay, x, decayLogits.data()}, {&b.wBeta, x, betaLogits.data()}});
        for (const auto v : {mixed, gateLogits, decayLogits, betaLogits})
            for (auto& e : v) e = roundBf16(e);
        const auto gated = frame.floats(outDim);
        linearMix(b, mixed.data(), gateLogits.data(), decayLogits.data(), betaLogits.data(), gated.data());
        linear(b.wo, gated.data(), out);
    }

    /// The same for `count` tokens at once: the projections are products of all their inputs together (the weights are read once), the
    /// recurrence goes token after token.
    void NemoChonk::linearAttentionChunk(Block& b, std::size_t count, const float* x, float* out, std::vector<std::vector<float>>* states, std::size_t offset) {
        if (b.onDevice) {
            // States that go to the host leave through the transfer buffer: one token at a time keeps that one small.
            const std::size_t piece = states != nullptr && journal.onHost ? 1 : devicePiece;
            for (std::size_t first = 0; first < count; first += piece)
                linearAttentionOnDevice(b, std::min(piece, count - first), x + first * g.dim, out + first * g.dim, states != nullptr ? std::optional(first) : std::nullopt, count);
            return;
        }
        const std::size_t qDim = b.wq.rows, kDim = b.wk.rows, vDim = b.wv.rows, channels = qDim + kDim + vDim, outDim = g.heads * g.valueDim;
        scratch::Arena::Frame frame(temporaries);
        const auto            q = frame.floats(count * qDim), k = frame.floats(count * kDim), v = frame.floats(count * vDim), mixed = frame.floats(count * channels);
        const auto            gateLogits = frame.floats(count * outDim), decayLogits = frame.floats(count * g.heads), betaLogits = frame.floats(count * g.heads * g.updates);
        productsChunk(count, {{&b.wq, x, q.data()}, {&b.wk, x, k.data()}, {&b.wv, x, v.data()}, {&b.woGate, x, gateLogits.data()}, {&b.wDecay, x, decayLogits.data()}, {&b.wBeta, x, betaLogits.data()}});
        for (std::size_t t = 0; t < count; ++t) {
            std::copy_n(q.data() + t * qDim, qDim, mixed.data() + t * channels);
            std::copy_n(k.data() + t * kDim, kDim, mixed.data() + t * channels + qDim);
            std::copy_n(v.data() + t * vDim, vDim, mixed.data() + t * channels + qDim + kDim);
        }
        for (const auto values : {mixed, gateLogits, decayLogits, betaLogits})
            for (auto& e : values) e = roundBf16(e);
        const auto gated = frame.floats(count * outDim);
        for (std::size_t t = 0; t < count; ++t) {
            linearMix(b, mixed.data() + t * channels, gateLogits.data() + t * outDim, decayLogits.data() + t * g.heads, betaLogits.data() + t * g.heads * g.updates, gated.data() + t * outDim);
            if (states != nullptr && t + 1 < count) {
                float* kept = (*states)[t].data() + offset;
                std::copy(b.memory.begin(), b.memory.end(), kept);
                std::copy(b.convState.begin(), b.convState.end(), kept + b.memory.size());
            }
        }
        linearChunk(b.wo, count, gated.data(), out);
    }

    /// Appends a position to the attention cache: its key and value, and its indexer key.
    void NemoChonk::cacheAttention(Block& b, const float* key, const float* value, const float* indexed) {
        // The attention cache is FP8 with one scale per half vector; the current token is read back from it like the others.
        b.keys.push(key);
        b.values.push(value);

        // Indexer key of this position: LayerNorm of its projection, stored in FP8 with one scale.
        scratch::Arena::Frame frame(temporaries);
        const auto            normedKey = frame.floats(g.indexDim);
        kernels::layerNorm(indexed, b.indexKeyNormGain, b.indexKeyNormBias, g.indexDim, g.indexEpsilon, normedKey.data());
        b.indexKeys.push(normedKey.data());
    }

    /// Sparse multi-query attention without positional encoding: the indexer chooses at most topK past positions;
    /// below topK tokens every position is taken and this is plain causal attention.
    void NemoChonk::sparseAttend(Block& b, const float* x, const float* queryIn, const float* keyIn, const float* valueIn, const float* indexedIn, float* attendedOut) {
        const std::size_t d = g.headDim;
        const float* query = queryIn;
        const float* key = keyIn;
        const float* value = valueIn;
        const float* indexed = indexedIn;
        cacheAttention(b, key, value, indexed);

        const std::size_t          positions = b.keys.rows();
        std::vector<std::uint32_t> selected;
        if (positions > g.topK) {
            // Query side of the indexer: its own LayerNorm, an FP8 projection to indexHeads x indexDim, one scale per head.
            scratch::Arena::Frame indexing(temporaries);
            const auto            queryInput = indexing.floats(g.dim), indexQuery = indexing.floats(g.indexHeads * g.indexDim);
            kernels::layerNorm(x, b.indexQueryNormGain, b.indexQueryNormBias, g.dim, g.indexEpsilon, queryInput.data());
            linear(b.indexQuery, queryInput.data(), indexQuery.data());
            if (quantize) kernels::fakeQuantFp8(indexQuery.data(), indexQuery.size(), g.indexDim);
            const float        headScale = 1.0F / std::sqrt(static_cast<float>(g.indexDim)) / std::sqrt(static_cast<float>(g.indexHeads));
            const auto         headWeights = indexing.floats(g.indexHeads);
            for (std::size_t h = 0; h < g.indexHeads; ++h) headWeights[h] = indexed[g.indexDim + h] * headScale;
            selected = kernels::indexerSelect(indexQuery.data(), headWeights.data(), g.indexHeads, b.indexKeys, g.topK);
            // The selection must be topK distinct cached positions, in increasing order.
            if (!b.drafter) ++counters.indexerRuns;
            if (selected.size() != g.topK || selected.back() >= positions || std::adjacent_find(selected.begin(), selected.end(), std::greater_equal<>{}) != selected.end())
                ++counters.selectionFaults;
        }
        else {
            selected.resize(positions);
            std::iota(selected.begin(), selected.end(), 0U);
        }

        scratch::Arena::Frame frame(temporaries);
        const auto            room = frame.floats(selected.size() * (d + g.queryHeads));
        kernels::attendHeads(query, g.queryHeads, b.keys, b.values, selected.data(), selected.size(), room.data(), attendedOut);
    }

    void NemoChonk::sparseAttention(Block& b, const float* x, float* out) {
        if (b.cacheOnDevice && b.keys.rows() < rowsHere.room) return sparseAttentionOnDevice(b, 1, x, out);
        const std::size_t d = g.headDim, queryDim = g.queryHeads * d;
        // q, k and v share one quantisation of the input.
        scratch::Arena::Frame frame(temporaries);
        const auto            xq = frame.floats(g.dim);
        std::copy_n(x, g.dim, xq.begin());
        const float*       input = x;
        if (quantize && b.wq.scaled) {
            kernels::fakeQuantFp8(xq.data(), g.dim, 32);
            input = xq.data();
        }
        const auto query = frame.floats(queryDim), key = frame.floats(d), value = frame.floats(d), indexed = frame.floats(g.indexDim + g.indexHeads);
        products({{&b.wq, input, query.data()}, {&b.wk, input, key.data()}, {&b.wv, input, value.data()},
                  {&b.indexKey, x, indexed.data()}, {&b.indexHeadWeights, x, indexed.data() + g.indexDim}});   // the indexer reads the unquantised input
        for (const auto v : {query, key, value, indexed})
            for (auto& e : v) e = roundBf16(e);
        const auto attended = frame.floats(queryDim);
        sparseAttend(b, x, query.data(), key.data(), value.data(), indexed.data(), attended.data());
        linear(b.wo, attended.data(), out);
    }

    /// The same for `count` tokens: the projections are made together, then each token in turn is stored, selects and attends
    /// (causal: it sees the tokens before it, and itself), then the output projection is made together.
    void NemoChonk::sparseAttentionChunk(Block& b, std::size_t count, const float* x, float* out) {
        if (b.cacheOnDevice && b.keys.rows() + count <= rowsHere.room) {
            for (std::size_t first = 0; first < count; first += devicePiece) sparseAttentionOnDevice(b, std::min(devicePiece, count - first), x + first * g.dim, out + first * g.dim);
            return;
        }
        const std::size_t d = g.headDim, queryDim = g.queryHeads * d, indexedDim = g.indexDim + g.indexHeads;
        // q, k and v share one quantisation of the input.
        scratch::Arena::Frame frame(temporaries);
        const auto            xq = frame.floats(count * g.dim);
        std::copy_n(x, count * g.dim, xq.begin());
        const float*       input = x;
        if (quantize && b.wq.scaled) {
            for (std::size_t t = 0; t < count; ++t) kernels::fakeQuantFp8(xq.data() + t * g.dim, g.dim, 32);
            input = xq.data();
        }
        const auto query = frame.floats(count * queryDim), key = frame.floats(count * d), value = frame.floats(count * d), indexed = frame.floats(count * indexedDim);
        const auto indexKeyOut = frame.floats(count * g.indexDim), headOut = frame.floats(count * g.indexHeads);
        productsChunk(count, {{&b.wq, input, query.data()}, {&b.wk, input, key.data()}, {&b.wv, input, value.data()}, {&b.indexKey, x, indexKeyOut.data()}, {&b.indexHeadWeights, x, headOut.data()}});
        for (std::size_t t = 0; t < count; ++t) {
            std::copy_n(indexKeyOut.data() + t * g.indexDim, g.indexDim, indexed.data() + t * indexedDim);
            std::copy_n(headOut.data() + t * g.indexHeads, g.indexHeads, indexed.data() + t * indexedDim + g.indexDim);
        }
        for (const auto v : {query, key, value, indexed})
            for (auto& e : v) e = roundBf16(e);
        const auto attended = frame.floats(count * queryDim);
        for (std::size_t t = 0; t < count; ++t)
            sparseAttend(b, x + t * g.dim, query.data() + t * queryDim, key.data() + t * d, value.data() + t * d, indexed.data() + t * indexedDim, attended.data() + t * queryDim);
        linearChunk(b.wo, count, attended.data(), out);
    }

    /// The router and the latent projection of one token: the experts it uses (best first), their weights, and the FP8 latent
    /// they read.
    void NemoChonk::route(Block& b, const float* in, std::vector<std::uint32_t>& order, std::vector<float>& weight, std::vector<float>& latent) {
        scratch::Arena::Frame frame(temporaries);
        const auto            routerLogits = frame.floats(g.experts);
        latent.resize(g.latent);
        products({{&b.gate, in, routerLogits.data()}, {&b.down, in, latent.data()}});   // router logits stay FP32
        choose(b, routerLogits.data(), order, weight);
        roundLatent(latent);
    }

    void NemoChonk::choose(Block& b, const float* routerLogits, std::vector<std::uint32_t>& order, std::vector<float>& weight) {
        order.resize(g.expertsPerToken);
        weight.resize(g.expertsPerToken);
        kernels::routeExperts(routerLogits, b.routerBias, g.experts, g.expertsPerToken, g.biasOnScores, g.routedScale, order.data(), weight.data());
        if (fixed && !b.drafter)
            if (const auto* wanted = fixed->take(routing, static_cast<std::size_t>(b.moeIndex), order)) {
                order = *wanted;
                kernels::expertWeights(routerLogits, order.data(), order.size(), g.routedScale, weight.data());
            }
    }

    void NemoChonk::roundLatent(std::span<float> latent) const {
        for (auto& e : latent) e = roundBf16(e);
        // The experts read an FP8 activation, unless they quantise it to int8 themselves: not both roundings in a row.
        if (quantize && !integerExperts) kernels::fakeQuantFp8(latent.data(), g.latent, 32);
    }

    /// One expert on the CPU: latent -> hidden -> latent.
    void NemoChonk::computeExpert(const Expert& expert, const float* latent, float* hidden, float* out) {
        std::vector<std::int8_t> values;
        std::vector<float>       scales;
        const auto quantizeFor = [&](const float* x, std::size_t count) {
            values.resize(count);
            scales.resize(count / 32);
            kernels::quantizeInt8(x, count, values.data(), scales.data());
        };
        if (integerExperts) {
            quantizeFor(latent, g.latent);
            kernels::matvecW4A8(expert.w1, expert.s1, g.expertHidden, g.latent, values.data(), scales.data(), hidden);
        }
        else
            kernels::matvecMxfp4(expert.w1, expert.s1, g.expertHidden, g.latent, latent, hidden);
        activation.apply(hidden, g.expertHidden);
        if (integerExperts) {
            quantizeFor(hidden, g.expertHidden);
            kernels::matvecW4A8(expert.w2, expert.s2, g.latent, g.expertHidden, values.data(), scales.data(), out);
            return;
        }
        if (quantize) kernels::fakeQuantFp8(hidden, g.expertHidden, 32);
        kernels::matvecMxfp4(expert.w2, expert.s2, g.latent, g.expertHidden, hidden, out);
    }

    std::vector<std::uint32_t> NemoChonk::findCached(std::size_t layer, const std::vector<std::uint32_t>& order, std::vector<std::uint32_t>& cached, std::vector<std::uint32_t>& missing) {
        std::vector<std::uint32_t> slots;
        for (std::size_t k = 0; k < g.expertsPerToken; ++k) {
            if (const auto slot = cache.slotOf(layer, order[k]); slot >= 0) {
                slots.push_back(static_cast<std::uint32_t>(slot));
                cached.push_back(static_cast<std::uint32_t>(k));
            }
            else
                missing.push_back(static_cast<std::uint32_t>(k));
        }
        counters.expertHits += slots.size();
        counters.expertBytesVram += slots.size() * bytesPerExpert();
        counters.expertMisses += cache.enabled() ? missing.size() : 0;
        if (recorder) recorder->lookup(routing, layer, order, cached);
        return slots;
    }

    /// Experts of the token present in the device cache are started there; `cached` and `missing` are indices into `order`.
    void NemoChonk::submitCached(std::size_t layer, const std::vector<std::uint32_t>& order, const float* latent, std::vector<std::uint32_t>& cached, std::vector<std::uint32_t>& missing) {
        const auto slots = findCached(layer, order, cached, missing);
        if (slots.empty()) return;
        const auto sent = probe.transfer(timeline::Queue::deviceExperts, timeline::Domain::ram, timeline::Domain::vram, g.latent * sizeof(float));
        device->submitExperts(slots, latent);
    }

    void NemoChonk::collectCached(const std::vector<std::uint32_t>& cached, std::vector<float>& outputs) {
        if (cached.empty()) return;
        scratch::Arena::Frame frame(temporaries);
        const auto            fromDevice = frame.floats(cached.size() * g.latent);
        {
            const auto wait = probe.wait(timeline::Queue::deviceExperts, fromDevice.size() * sizeof(float), timeline::Domain::vram, timeline::Domain::ram);
            device->collectExperts(fromDevice.data());
        }
        for (std::size_t i = 0; i < cached.size(); ++i) std::copy_n(fromDevice.data() + i * g.latent, g.latent, outputs.data() + cached[i] * g.latent);
    }

    /// Takes the missed experts into the device cache (lm.expertcache), and copies there those it admitted.
    void NemoChonk::admit(Block& b, std::size_t layer, const std::vector<std::uint32_t>& order, const std::vector<std::uint32_t>& missing, const experts::Store::Batch* held) {
        if (missingExperts == MissingExperts::inPlace && held == nullptr) {
            admitFromArena(layer, order, missing);
            settleExchanges();
        }
        else if (cache.enabled() && !missing.empty()) {
            const std::uint32_t budget = replacementsLeft;
            const auto          taken  = cache.admit(layer, order, missing, replacementsLeft, [this](std::uint32_t key) { return worth(key); });
            if (recorder) recorder->admit(routing, layer, order, missing, budget, taken);
            std::vector<compute::Device::ExpertUpload> uploads;
            std::vector<std::uint32_t>                 keys;
            for (const auto& t : taken) {
                const Expert& e = b.experts[t.key % g.experts];
                uploads.push_back({t.slot, e.w1, e.s1, e.w2, e.s2});
                keys.push_back(t.key);
            }
            experts::Store::Batch again;
            if (store && !uploads.empty()) {   // the mapped pointers are replaced by those of the arena
                if (held == nullptr) again = requestExperts(keys);
                for (std::size_t u = 0; u < uploads.size(); ++u) {
                    const auto          wait = probe.wait(timeline::Queue::storage);
                    const std::uint8_t* read = held != nullptr ? held->wait(taken[u].missed) : again.wait(u);
                    if (read == nullptr) {   // the slots just given out hold nothing: the cache starts over
                        forgetCachedExperts();
                        checkRead(true);
                    }
                    const Expert e = expertAt(read);
                    uploads[u]     = {uploads[u].slot, e.w1, e.s1, e.w2, e.s2};
                }
            }
            if (!uploads.empty()) {
                {
                    const auto sent = probe.transfer(timeline::Queue::deviceExperts, timeline::Domain::ram, timeline::Domain::vram, uploads.size() * bytesPerExpert());
                    device->storeExperts(uploads);
                }
                counters.expertUploads += uploads.size();
                counters.expertUploadBytes += uploads.size() * bytesPerExpert();
            }
        }
        counters.cacheSlots = static_cast<std::uint32_t>(cache.slots());
        counters.cacheUsed  = static_cast<std::uint32_t>(cache.used());
    }

    bool NemoChonk::inArena(std::uint32_t key) const {
        if (key == expertcache::noKey) return true;
        std::uint32_t slot = expertcache::noKey;
        store->locate(key, {&slot, 1});
        return slot != expertcache::noKey;
    }

    void NemoChonk::countUse(std::size_t layer, const std::vector<std::uint32_t>& order) {
        for (const auto e : order) ++usage[layer][e];
        const bool lately = keepsRead && !promptTokens;
        for (const auto e : order)
            if (lately) recent[layer * g.experts + e] += routes::recentUse;
        if (recorder) recorder->use(layer, order, lately, !promptTokens);
    }

    void NemoChonk::ageUses(std::size_t count) {
        if (!keepsRead || promptTokens || (aged += count) < routes::recentTokens) return;
        aged = 0;
        for (auto& uses : recent) uses /= 2;
        if (recorder) recorder->age();
    }

    void NemoChonk::admitFromArena(std::size_t layer, const std::vector<std::uint32_t>& order, const std::vector<std::uint32_t>& missing, std::span<const float> kept) {
        const auto keptAt = [&](std::uint32_t m) { return std::bit_cast<std::uint32_t>(kept[m]); };
        std::vector<std::uint32_t> there;
        for (const auto m : missing) {   // one that a later request sent away is not read again for this
            std::uint32_t slot = expertcache::noKey;
            store->locate(static_cast<std::uint32_t>(layer * g.experts + order[m]), {&slot, 1});
            if (slot != expertcache::noKey && (kept.empty() || keptAt(m) != compute::Device::noSlot)) there.push_back(m);
        }
        if (there.empty()) return;
        const std::uint32_t budget = replacementsLeft;
        const auto          taken  = cache.admit(layer, order, there, replacementsLeft, [this](std::uint32_t key) { return worth(key); });
        if (recorder) recorder->admit(routing, layer, order, there, budget, taken);
        if (kept.empty()) return exchangeWithArena(taken);
        for (const auto& t : taken) {
            std::uint8_t* leaves = nullptr;   // where the expert whose slot is taken goes: nowhere when the arena has it
            if (!inArena(t.evicted)) {
                // It takes the place of an expert that the device will keep for long. The newcomer may leave soon: without its copy, it would
                // have to be written back in its turn (docs/adr/0157). A slot lent to the cache goes back at the next prompt: its expert keeps its copy.
                // So do the newcomers of this call, whose own place may be needed.
                const auto spare = cache.lasting(
                    [&](std::uint32_t key) {
                        const auto held = static_cast<std::uint32_t>(cache.slotOf(key / g.experts, key % g.experts));
                        return (aheadSlots == 0 || held < aheadFrom) && std::ranges::find(taken, key, &expertcache::Taken::key) == taken.end() && inArena(key);
                    },
                    [this](std::uint32_t key) { return worth(key); });
                const std::uint32_t gives = spare == expertcache::noKey ? t.key : spare;
                std::uint32_t       slot  = expertcache::noKey;
                store->locate(gives, {&slot, 1});
                leaves = arenaBlocks[slot];
                store->exchange(gives, t.evicted);
                if (recorder) recorder->exchange(gives, t.evicted);
                ++counters.expertWriteBacks;
            }
            keptExperts.push_back({keptAt(there[t.missed]), t.slot, leaves});
        }
        counters.expertUploads += taken.size();
    }

    void NemoChonk::exchangeWithArena(std::span<const expertcache::Taken> taken) {
        for (const auto& t : taken) {
            std::uint32_t slot = expertcache::noKey;
            store->locate(t.key, {&slot, 1});
            // Else it stays there: only the newcomer moves. So it does into a slot lent by bringAhead(), which is taken back without a copy.
            const bool lent = aheadSlots > 0 && t.slot >= aheadFrom;
            const bool back = t.evicted == expertcache::noKey ? !lent : !inArena(t.evicted);
            arrivals.push_back({t.slot, arenaBlocks[slot], back});
            if (!back) continue;
            if (t.evicted != expertcache::noKey) ++counters.expertWriteBacks;
            store->exchange(t.key, t.evicted);
            if (recorder) recorder->exchange(t.key, t.evicted);
        }
        counters.expertUploads += taken.size();
        counters.expertUploadBytes += taken.size() * bytesPerExpert();
    }

    void NemoChonk::settleExchanges() {
        if (arrivals.empty() && keptExperts.empty()) return;
        const auto made = std::exchange(arrivals, {});
        const auto stay = std::exchange(keptExperts, {});
        try {
            if (!stay.empty()) device->keepExperts(stay);
            if (made.empty()) return;
            const auto sent = probe.transfer(timeline::Queue::deviceExperts, timeline::Domain::ram, timeline::Domain::vram, made.size() * bytesPerExpert());
            for (std::size_t first = 0, end = 0; first < made.size(); first = end) {
                std::vector<compute::Device::ExpertExchange> both;
                std::vector<compute::Device::ExpertUpload>   oneWay;
                const auto again = [&](std::uint32_t slot) { return std::ranges::any_of(oneWay, [&](const auto& u) { return u.slot == slot; }); };   // the copies of one call have no order
                for (; end < made.size() && made[end].back == made[first].back && !again(made[end].slot); ++end) {
                    const Expert e = expertAt(made[end].block);
                    if (made[end].back) both.push_back({made[end].slot, made[end].block});
                    else oneWay.push_back({made[end].slot, e.w1, e.s1, e.w2, e.s2});
                }
                if (!both.empty()) device->exchangeExperts(both);
                else device->storeExperts(oneWay);
            }
        }
        catch (...) {   // neither memory holds what was decided: both start over
            forgetCachedExperts();
            store->clear();
            throw;
        }
    }

    experts::Store::Batch NemoChonk::requestExperts(const std::vector<std::uint32_t>& keys, bool ahead) {
        if (device) device->awaitKept();
        return store->request(keys, heat(), ahead);
    }

    void NemoChonk::fetchMissing(std::size_t block, const std::vector<std::uint32_t>& order) {
        const auto                 layer = static_cast<std::size_t>(blocks[block].moeIndex);
        std::vector<std::uint32_t> keys;   // those already there are asked for too, so that they do not make room for the others
        for (const auto expert : order)
            if (cache.slotOf(layer, expert) < 0) keys.push_back(static_cast<std::uint32_t>(layer * g.experts + expert));
        const auto held = requestExperts(keys);
        const auto wait = probe.wait(timeline::Queue::storage);
        bool       lost = false;
        for (std::size_t i = 0; i < keys.size(); ++i) lost = held.wait(i) == nullptr || lost;
        checkRead(lost);
    }

    void NemoChonk::mixExperts(Block& b, const std::vector<std::uint32_t>& order, const std::vector<float>& weight, const std::vector<float>& outputs, float* normed) {
        scratch::Arena::Frame frame(temporaries);
        const auto            mixed = frame.floats(g.latent);
        if (!b.drafter) {
            for (std::size_t k = 0; k < g.expertsPerToken; ++k) ++usage[static_cast<std::size_t>(b.moeIndex)][order[k]];
            if (recorder) recorder->use(static_cast<std::size_t>(b.moeIndex), order, false, !promptTokens);
        }
        kernels::mixOutputs(weight.data(), outputs.data(), g.expertsPerToken, g.latent, mixed.data());
        if (!b.drafter) {
            counters.expertReads += g.expertsPerToken;
            counters.expertBytes += g.expertsPerToken * (g.expertHidden * g.latent + g.expertHidden * g.latent / 16);
        }
        kernels::rmsNorm(mixed.data(), b.latentNorm, g.latent, g.normEpsilon, normed);
    }


    std::size_t NemoChonk::tokenFloats() const {
        const std::size_t k = g.expertsPerToken;
        return streams * g.dim + (1 + 2 * Block::mostSublayers) * g.dim + (g.dim + 63) / 64 + 2 * g.experts + 3 * k + (k + 4) / 4 * 4 + k * (g.expertHidden + g.latent) + 4 * g.latent + 2 * ((g.latent + 63) / 64) + compute::Program::routedScratch(static_cast<std::uint32_t>(k));
    }

    bool NemoChonk::deviceHoldsEveryExpert() const { return cache.slots() >= usage.size() * g.experts; }

    bool NemoChonk::wholeTokenOnDevice(std::size_t tokens) const {
        if (!tokenPrograms) return false;
        for (std::size_t t = 0; fixed && t < tokens; ++t)   // a program follows whole routes, where its router can be overruled
            for (std::size_t layer = 0; layer < usage.size(); ++layer)
                if (!device->imposesRoutes() || fixed->at(fed.size() + t, layer) == nullptr) return false;
        for (const auto& b : blocks) {
            if (!b.recurrent() && b.keys.rows() + tokens > rowsHere.room) return false;
            // The programs compute float experts, and need their cache.
            if (b.mixture() && (!cache.enabled() || integerExperts)) return false;
        }
        return true;
    }

    void NemoChonk::countProgram(std::uint32_t waited) {
        ++counters.tokenPrograms;
        countParts(waited);
    }

    void NemoChonk::countParts(std::uint32_t waited) {
        const auto spent = device->partSeconds();
        probe.device(waited, timeline::Segment::residual, spent[residualPart]);
        probe.device(waited, timeline::Segment::linearAttention, spent[linearPart]);
        probe.device(waited, timeline::Segment::sparseAttention, spent[sparsePart]);
        probe.device(waited, timeline::Segment::routedExperts, spent[routedPart]);
        probe.device(waited, timeline::Segment::sharedExpert, spent[sharedPart]);
        counters.residualSeconds += spent[residualPart];
        counters.linearAttentionSeconds += spent[linearPart];
        counters.sparseAttentionSeconds += spent[sparsePart];
        counters.routedExpertSeconds += spent[routedPart];
        counters.sharedExpertSeconds += spent[sharedPart];
    }

    void NemoChonk::locateExperts(std::size_t begin, std::size_t end, std::vector<float>& table) {
        std::vector<std::uint32_t> inArena(missingExperts == MissingExperts::inPlace ? g.experts : 0);
        for (std::size_t i = begin; i < end; ++i) {
            if (!blocks[i].mixture()) continue;
            const auto layer  = static_cast<std::size_t>(blocks[i].moeIndex);
            const auto cached = cache.slotsOf(layer);
            if (!inArena.empty()) store->locate(static_cast<std::uint32_t>(layer * g.experts), inArena);
            for (std::size_t e = 0; e < g.experts; ++e) {
                auto slot = cached.empty() ? compute::Device::noSlot : static_cast<std::uint32_t>(cached[e]);   // -1: noSlot
                if (slot == compute::Device::noSlot && !inArena.empty() && inArena[e] != expertcache::noKey) slot = arenaSlots[inArena[e]];
                table[i * g.experts + e] = std::bit_cast<float>(slot);
            }
        }
    }

    bool NemoChonk::passOnDevicePossible(std::size_t count) const {
        // A pass may ask for the experts of all its tokens at once: the arena has to hold them together.
        const bool reachable = deviceHoldsEveryExpert() || (missingExperts == MissingExperts::inPlace && arenaSlots.size() >= count * g.expertsPerToken);
        return drafter && count >= 1 && count <= passTokens && count <= passRuns.size() && reachable && !fixed && !insight && wholeTokenOnDevice(count);
    }

    /// The program of a pass from move `from` of block `next` on. `first`: the streams of its tokens are on the host. `later`: as for appendAttention().
    compute::Program NemoChonk::composePass(std::size_t count, PassRun& run, std::size_t next, std::size_t from, bool first, std::size_t later) {
        const auto u   = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const auto n = u(count), dim = u(g.dim), width = u(streams * g.dim), experts = u(g.experts), k = u(g.expertsPerToken), latent = u(g.latent), hidden = u(g.expertHidden);
        compute::Address at = deviceToken;
        const auto       take = [&](std::uint32_t floats) {   // a row per token
            const compute::Address here = at;
            at += n * floats;
            return here;
        };
        const std::uint32_t partials = u((g.dim + 63) / 64), latentPartials = 2 * u((g.latent + 63) / 64), room = compute::Program::routedScratch(k);
        Places              places{.n = n, .streams = take(width), .read = take(dim)};
        for (std::size_t s = 0; s < Block::mostSublayers; ++s) places.in[s] = take(dim), places.out[s] = take(dim);
        places.partials = take(partials);
        const auto logitsAt = take(experts), tableAt = take(experts), chosenAt = take(3 * k), hiddenAt = take(k * hidden), outputsAt = take(k * latent), latentAt = take(latent), mixedAt = take(latent),
                   latentNormedAt = take(latent), latentQuantAt = take(latent), latentPartialsAt = take(latentPartials), expertScratchAt = take(room), keptAt = take(k), keptCountAt = take(1);

        const std::size_t row = 3 * std::size_t{k};
        const bool        ahead = helper.has_value();   // as passOnDevice()
        const auto        movesOfBlock = [&](const Block& b) -> const std::vector<Move>& { return ahead ? b.movesEarly : b.movesInTurn; };
        static constexpr float lowered = 0;
        // Each token has its share of the places where experts of the host are kept: with one count for all, their experts would be computed one
        // token after the other (docs/adr/0116).
        const std::uint32_t keptPlaces = keepsRead ? device->keptExperts() : 0;
        const auto          placesFrom = [&](std::uint32_t t) { return static_cast<std::uint32_t>(std::uint64_t{keptPlaces} * t / n); };
        run.table.resize(g.experts * blocks.size());
        run.chosen.resize(row * count * blocks.size());
        run.kept.resize(keepsRead ? k * count * blocks.size() : 0);
        run.flag.resize(1);
        run.state.resize(count * width);
        run.attending.resize(blocks.size() * run.groups.size());
        run.firstPlaces.resize(count);
        for (std::uint32_t t = 0; t < n; ++t)   // a share may be empty, when the device had little room: noSlot is past every end
            run.firstPlaces[t] = std::bit_cast<float>(placesFrom(t) == placesFrom(t + 1) ? compute::Device::noSlot : placesFrom(t));
        const auto             routed  = [&](compute::Program& program, const Block& b, std::size_t i, compute::Address in, compute::Address out) {
            program.matmat(b.gate.onDevice, in, logitsAt, n);
            program.matmat(b.down.onDevice, in, latentAt, n, 0, 0, 0, true);
            if (quantize) program.fakeQuantFp8(latentAt, latentAt, n * latent);
            program.upload(run.table.data() + i * g.experts, tableAt, experts);
            // The flag says which token of which block lacks an expert, the first one.
            program.route(b.biases, logitsAt, experts, k, g.biasOnScores, g.routedScale, tableAt, chosenAt, u(i) * n + 1, false, n);
            for (std::uint32_t t = 0; t < n; ++t) program.routedProducts(chosenAt + t * 3 * k, k, latentAt + t * latent, hiddenAt + t * k * hidden, outputsAt + t * k * latent, expertScratchAt + t * room, keepsRead ? keptAt + t * k : 0, keptCountAt + t, placesFrom(t + 1));
            for (std::uint32_t t = 0; t < n; ++t) program.mixExperts(chosenAt + t * 3 * k, outputsAt + t * k * latent, k, latent, mixedAt + t * latent);
            for (std::uint32_t t = 0; t < n; ++t) program.rmsNorm(b.latentGain, mixedAt + t * latent, latentNormedAt + t * latent, latentPartialsAt + t * latentPartials, latent, g.normEpsilon);
            program.abreast(n);
            const bool rounded = b.up.scaled && quantize;
            if (rounded) program.fakeQuantFp8(latentNormedAt, latentQuantAt, n * latent);
            program.matmat(b.up.onDevice, rounded ? latentQuantAt : latentNormedAt, out, n, 0, 0, 0, true);
            program.download(chosenAt, run.chosen.data() + i * row * count, n * 3 * k);
            if (keepsRead) program.download(keptAt, run.kept.data() + i * k * count, n * k);
        };
        compute::Program program;
        program.upload(&lowered, 0, 1);
        if (first) program.upload(run.state.data(), places.streams, n * width);
        if (first && keepsRead) program.upload(run.firstPlaces.data(), keptCountAt, n);
        program.stopAtFlag();
        for (std::size_t i = next; i < blocks.size(); ++i) {
            Block&              b = blocks[i];
            std::optional<Part> marked;
            const auto&         moves = movesOfBlock(b);
            for (std::size_t m = i == next ? from : 0; m < moves.size(); ++m) {
                const Part part = moves[m].kind != Move::Kind::compute ? residualPart : partOf(b.sublayers[moves[m].sublayer].kind);
                if (marked != part) program.mark(part);
                marked = part;
                appendMove(program, b, moves[m], places, [&](std::size_t s) {
                    const compute::Address in = places.in[s], out = places.out[s];
                    switch (b.sublayers[s].kind) {
                    case Sublayer::Kind::linearAttention: return appendMixer(program, b, run.groups, count, in, out, deviceScratch);
                    case Sublayer::Kind::sparseAttention: {
                        const auto runs = std::span(run.attending).subspan(i * run.groups.size(), run.groups.size());
                        std::ranges::fill(runs, Attending{});
                        return appendAttention(program, b, run.groups, count, in, out, deviceScratch, runs, later);
                    }
                    case Sublayer::Kind::routedExperts: return routed(program, b, i, in, out);
                    case Sublayer::Kind::feedForward: return appendFeedForward(program, b, n, in, out, deviceScratch);
                    }
                });
            }
        }
        program.mark(residualPart);
        program.download(0, run.flag.data(), 1);
        program.download(places.streams, run.state.data(), n * width);
        if (!headInPass(count)) return program;
        program.milestone();   // the host does the accounts of the pass meanwhile
        program.mark(headPart);   // apart from the others: headSeconds counts what the host waits for it
        const compute::Address scoresAt = deviceScratch + n * dim, partialsAt = scoresAt + n * u(g.vocabulary);
        for (std::uint32_t t = 0; t < n; ++t) program.mixStreams(places.streams + t * width, readout, deviceScratch + t * dim, dim);
        program.abreast(n);
        for (std::uint32_t t = 0; t < n; ++t) program.rmsNorm(drafter->readoutGain, deviceScratch + t * dim, deviceScratch + t * dim, partialsAt + t * 2 * partials, dim, g.normEpsilon, true);   // with the bits of readOut()
        program.abreast(n);
        program.matmat(head.onDevice, deviceScratch, scoresAt, n);
        run.scores.resize(count);
        run.reach.reset();
        if (listsInPass(count)) {
            constexpr std::uint32_t floats = compute::Program::shortlistFloats(listedMost);
            const compute::Address  listsAt = partialsAt + n * 2 * partials;
            run.reach = reach;
            run.lists.resize(count);
            for (std::uint32_t t = 0; t < n; ++t) {
                run.lists[t].resize(floats);
                program.shortlist(scoresAt + t * u(g.vocabulary), u(g.vocabulary), *reach, listedMost, listsAt + t * floats);
                program.download(listsAt + t * floats, run.lists[t].data(), floats);
            }
            return program;
        }
        for (std::uint32_t t = 0; t < n; ++t) {
            run.scores[t].resize(g.vocabulary);
            program.download(scoresAt + t * u(g.vocabulary), run.scores[t].data(), u(g.vocabulary));
        }
        return program;
    }

    void NemoChonk::readLists(std::size_t count, PassRun& run) {
        listed.resize(std::max(listed.size(), count));
        compute::Program whole;
        for (std::size_t t = 0; t < count; ++t) {
            auto& list = listed[t];
            list.clear();
            const float* const  from  = run.lists[t].data();
            const std::uint32_t found = std::bit_cast<std::uint32_t>(from[1]);
            if (found == 0 || found > listedMost) {   // too many tokens are as likely: their scores are still on the device
                run.scores[t].resize(g.vocabulary);
                whole.download(deviceScratch + static_cast<compute::Address>(count * g.dim + t * g.vocabulary), run.scores[t].data(), static_cast<std::uint32_t>(g.vocabulary));
                continue;
            }
            for (std::uint32_t j = 0; j < found; ++j) list.emplace_back(std::bit_cast<std::int32_t>(from[2 + 2 * j]), from[3 + 2 * j]);
            std::ranges::sort(list, {}, &std::pair<std::int32_t, float>::first);
            ++counters.listedScores;
        }
        if (!whole.empty()) submit(whole);
    }

    void NemoChonk::preparePasses(std::size_t count, const execution::Ticket& running, double since) {
        for (auto& ready : passesReady) ready.count = 0;
        if (passesAhead == 0 || readingPrompt || journal.onHost || missingExperts != MissingExperts::inPlace) return;
        std::size_t place = 0;
        const auto  room  = [&](std::size_t kept, std::size_t n) {
            return n <= 1 + journalStores.size() && std::ranges::all_of(blocks, [&](const Block& b) { return b.recurrent() || b.keys.rows() + kept + n <= rowsHere.room; });
        };
        // A recording that outlasts the pass delays the one that follows, which may not even use it. The first pass of its length takes at least what a shorter one did.
        const double lasts  = passSeconds[count - 1] > 0 ? passSeconds[count - 1] : *std::ranges::max_element(passSeconds.begin(), passSeconds.begin() + static_cast<std::ptrdiff_t>(count));
        const auto   inTime = [&](std::size_t n) { return util::seconds() - since + recordingSeconds[n - 1] <= lasts && !device->complete(running); };
        const auto record = [&](std::size_t kept, std::size_t n) {
            const double began = util::seconds();
            PassAhead&   ready = passesReady[place++];
            ready.run.groups = {{.count = n}};
            device->prepare(composePass(n, ready.run, 0, 0, true, kept), static_cast<std::uint32_t>(place));
            recordingSeconds[n - 1] = util::seconds() - began;
            ready.count             = n;
        };
        if (longAhead > passesAhead && longAhead <= passTokens && room(count, longAhead) && inTime(longAhead)) record(count, longAhead);
        // Of those that follow a refusal, only the last token refused: it is the one the drafter was the least sure of.
        for (std::size_t kept = count; kept > 0 && kept + 1 >= count; --kept)
            for (std::size_t n = 1; n <= std::min(passesAhead, passTokens) && place < passesReady.size(); ++n) {
                if (!room(kept, n)) break;
                if (!inTime(n)) return;
                record(kept, n);
            }
    }

    void NemoChonk::prepareShared(std::span<const Group> groups) {
        for (auto& ready : passesReady) ready.count = 0;
        if (missingExperts != MissingExperts::inPlace || !std::ranges::all_of(groups, [](const Group& group) { return group.count == 1; })) return;
        for (const Group& group : groups)
            if (!as(group.of, [&] { return roomForNext(); })) return;
        PassAhead& ready = passesReady.front();
        ready.run.groups.assign(groups.begin(), groups.end());
        device->prepare(composePass(groups.size(), ready.run, 0, 0, true, 1), 1);
        ready.count = groups.size();
    }

    std::optional<std::size_t> NemoChonk::passAhead(std::size_t count, std::span<const Group> groups) {
        if (readingPrompt || journal.onHost) return std::nullopt;
        for (std::size_t p = 0; p < passesReady.size(); ++p) {
            const PassAhead& ready = passesReady[p];
            if (ready.count != count || !std::ranges::equal(ready.run.groups, groups) || ready.run.reach != (listsInPass(count) ? reach : std::nullopt)) continue;
            bool stands = true;
            for (std::size_t q = 0; q < groups.size() && stands; ++q)
                stands = as(groups[q].of, [&] {
                    for (std::size_t i = 0; i < blocks.size(); ++i)
                        if (!blocks[i].recurrent() && (blocks[i].keys.rows() != ready.run.attending[i * groups.size() + q].base || blocks[i].deviceRows != blocks[i].keys.rows())) return false;
                    return true;
                });
            if (stands) return p;
        }
        return std::nullopt;
    }

    void NemoChonk::passOnDevice(std::size_t count, std::span<const Group> groups, float* state, const std::function<void(const float*)>& computed, std::vector<std::vector<float>>& scores) {
        const auto        k     = static_cast<std::uint32_t>(g.expertsPerToken);
        const std::size_t row   = 3 * std::size_t{k};
        const bool        ahead = helper.has_value();   // the order of the moves of tokenOnDevice(): the journal and the caches do not depend on it
        const double      asked    = util::seconds();
        const bool        shared   = groups.size() > 1 || groups.front().of != nullptr;
        const auto        recorded = passAhead(count, groups);
        PassRun&          run      = passRuns[count - 1];
        if (recorded) {
            std::swap(run, passesReady[*recorded].run);
            passesReady[*recorded].count = 0;
            ++counters.programsAhead;
        }
        else run.groups.assign(groups.begin(), groups.end());
        std::vector<std::uint64_t> positions;   // of each token, in its conversation
        for (const Group& group : groups)
            for (std::size_t j = 0; j < group.count; ++j) positions.push_back((group.of ? group.of->fed.size() : fed.size()) + j);
        run.state.assign(state, state + count * streams * g.dim);
        const auto movesOfBlock = [&](const Block& b) -> const std::vector<Move>& { return ahead ? b.movesEarly : b.movesInTurn; };
        const auto orderOf = [&](std::size_t i, std::size_t t, std::vector<std::uint32_t>* cached = nullptr, std::vector<std::uint32_t>* missing = nullptr) {
            const float*               from = run.chosen.data() + (i * count + t) * row;
            std::vector<std::uint32_t> order(k);
            for (std::uint32_t j = 0; j < k; ++j) {
                order[j] = std::bit_cast<std::uint32_t>(from[j]);
                if (auto* to = std::bit_cast<std::uint32_t>(from[k + j]) < cache.slots() ? cached : missing) to->push_back(j);
            }
            return order;
        };

        std::size_t next = 0, from = 0;   // where a program starts: a block, and a move of it when that block lacked an expert
        bool        first = true, rerouted = false;
        execution::Ticket running;   // the program that ended the pass, once it is out of the loop
        while (next < blocks.size()) {
            run.table.resize(g.experts * blocks.size());
            locateExperts(next, blocks.size(), run.table);
            const double began = util::seconds();
            const auto   sent  = first && recorded ? device->submitPrepared(static_cast<std::uint32_t>(*recorded + 1)) : device->submit(composePass(count, run, next, from, first, 0));
            const double sentAt = util::seconds();
            if (first) shared ? prepareShared(groups) : preparePasses(count, sent, sentAt);
            {
                const auto wait = probe.wait(timeline::Queue::deviceCompute);
                device->waitMilestone(sent);
            }
            if (first && !shared) passSeconds[count - 1] = util::seconds() - sentAt;
            if (first && !recorded && !shared) recordingSeconds[count - 1] = sentAt - began;
            first = false;

            const std::uint32_t stopped = std::bit_cast<std::uint32_t>(run.flag[0]);
            const std::size_t   halted  = stopped == 0 ? blocks.size() : (stopped - 1) / count;
            running = sent;
            if (halted != blocks.size()) countProgram(waitFor(sent));
            else computed(run.state.data());
            for (std::size_t i = next; i < blocks.size() && (ahead ? i < halted : i <= halted); ++i) {
                Block& b = blocks[i];
                if (!b.recurrent() && (!rerouted || i != next || ahead))
                    for (std::size_t q = 0; q < groups.size(); ++q) as(groups[q].of, [&] { finishAttention(b, run.attending[i * groups.size() + q]); });
                if (!b.mixture() || i == halted) continue;
                const auto layer = static_cast<std::size_t>(b.moeIndex);
                for (std::size_t t = 0; t < count; ++t) {
                    std::vector<std::uint32_t> cached;
                    const auto                 order = orderOf(i, t, &cached);
                    if (recorder) recorder->lookup(positions[t], layer, order, cached);
                    countUse(layer, order);
                    counters.expertHits += cached.size();
                    counters.expertMisses += k - cached.size();
                    counters.expertReads += k;
                    counters.expertBytes += k * bytesPerExpert();
                    counters.expertBytesVram += cached.size() * bytesPerExpert();
                    counters.expertBytesRam += (k - cached.size()) * bytesPerExpert();
                }
            }
            rerouted = false;
            if (halted == blocks.size()) break;
            const auto  span  = probe.part(timeline::Segment::routedExperts, static_cast<std::int32_t>(halted));
            const Timer timer(counters.routedExpertSeconds);
            // The experts of the tokens that had chosen, together: what one of them needs does not send away what another does.
            std::vector<std::uint32_t> wanted;
            for (std::size_t t = 0; t <= (stopped - 1) % count; ++t)
                for (const auto e : orderOf(halted, t))
                    if (std::ranges::find(wanted, e) == wanted.end()) wanted.push_back(e);
            fetchMissing(halted, wanted);
            const auto& moves = movesOfBlock(blocks[halted]);
            next     = halted;
            from     = static_cast<std::size_t>(std::ranges::find_if(moves, [&](const Move& m) { return m.kind == Move::Kind::compute && blocks[halted].sublayers[m.sublayer].kind == Sublayer::Kind::routedExperts; }) - moves.begin());
            rerouted = true;
        }
        if (missingExperts == MissingExperts::inPlace) {
            for (std::size_t t = 0; t < count; ++t) {   // the replacements a token may ask for, as when it is read alone
                routing          = positions[t];   // whose admissions the recorder is told of
                replacementsLeft = 24;
                for (std::size_t i = 0; i < blocks.size(); ++i) {
                    if (!blocks[i].mixture()) continue;
                    std::vector<std::uint32_t> missing;
                    const auto                 order = orderOf(i, t, nullptr, &missing);
                    if (!missing.empty()) admitFromArena(static_cast<std::size_t>(blocks[i].moeIndex), order, missing, keepsRead ? std::span<const float>(run.kept).subspan((i * count + t) * k, k) : std::span<const float>{});
                }
            }
            settleExchanges();
            ageUses(count);
        }
        std::ranges::copy(run.state, state);
        {
            const Timer timer(counters.headSeconds);
            const auto  span = probe.part(timeline::Segment::head);
            countProgram(waitFor(running));
        }
        listed.clear();
        if (headInPass(count)) {
            if (run.reach) readLists(count, run);
            for (std::size_t t = 0; t < count; ++t)
                if (!run.reach || listed[t].empty()) std::swap(scores[t], run.scores[t]);
        }
        counters.cacheSlots = static_cast<std::uint32_t>(cache.slots());
        counters.cacheUsed  = static_cast<std::uint32_t>(cache.used());
        countStorageReads();
        if (shared) return;
        const double took = util::seconds() - asked;
        double&      mean = passMeans[count - 1];
        mean              = mean == 0 ? took : 0.75 * mean + 0.25 * took;
    }

    bool NemoChonk::longPassPays(std::size_t many, std::size_t few) {
        const auto perToken = [&](std::size_t count) { return passMeans[count - 1] / static_cast<double>(count); };
        double     best     = 0;   // of the lengths the drafter has asked for so far, which depend on the settings and on what it proposes
        for (std::size_t n = 1; n <= few; ++n)
            if (passMeans[n - 1] > 0 && (best == 0 || perToken(n) < best)) best = perToken(n);
        // A quarter more is no proof: the time of a pass depends most on the experts it lacks, and short ones have had those of an easier passage.
        if (best == 0 || perToken(many) < 1.25 * best) return true;
        return ++longDeclined % 32 == 0;   // the first ones may have been slow for lack of their experts
    }

    bool NemoChonk::nextStands() const {
        for (std::size_t i = 0; i < blocks.size(); ++i)
            if (!blocks[i].recurrent() && (blocks[i].keys.rows() != tokenRuns[1].attending[i].base || blocks[i].deviceRows != blocks[i].keys.rows())) return false;
        return true;
    }
    bool NemoChonk::roomForNext() const {
        return std::ranges::all_of(blocks, [&](const Block& b) { return b.recurrent() || b.keys.rows() + 2 <= rowsHere.room; });
    }
    void NemoChonk::tokenOnDevice(std::optional<std::size_t> keep, std::size_t chunk, bool wantLogits) {
        const auto u   = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const auto dim = u(g.dim), width = u(streams * g.dim), experts = u(g.experts), k = u(g.expertsPerToken), latent = u(g.latent), hidden = u(g.expertHidden);
        compute::Address at = deviceToken;
        const auto       take = [&](std::uint32_t floats) {
            const compute::Address here = at;
            at += floats;
            return here;
        };
        Places places{.streams = take(width), .read = take(dim)};
        for (std::size_t s = 0; s < Block::mostSublayers; ++s) places.in[s] = take(dim), places.out[s] = take(dim);
        places.partials = take(u((g.dim + 63) / 64));
        const auto logitsAt = take(experts), tableAt = take(experts), chosenAt = take(3 * k), hiddenAt = take(k * hidden), outputsAt = take(k * latent), latentAt = take(latent),
                   mixedAt = take(latent), latentNormedAt = take(latent), latentQuantAt = take(latent), latentPartialsAt = take(2 * u((g.latent + 63) / 64)),
                   expertScratchAt = take(compute::Program::routedScratch(k)), keptAt = take(k), keptCountAt = take(1);

        // With the helper, a block routes before its mixer, as the experts only read its input (docs/adr/0015, 0080): an expert
        // the card lacks is then known before the mixer, which the card computes while the helper computes that expert. Without
        // it (--no-prefetch) the mixer comes first and the host routes again: the order the other one is compared with.
        const bool                      ahead   = helper.has_value();
        const auto movesOfBlock = [&](const Block& b) -> const std::vector<Move>& { return ahead ? b.movesEarly : b.movesInTurn; };
        // Where the next program starts: a block, and a move of it. Past the first one, that block stopped the program before at its
        // experts: what the host mixed of them is in `mixedHere`, and what its other moves made stayed on the card.
        std::size_t                     next = 0, from = 0;
        // Or, when the device computes every expert, that block starts again from its router, with the experts it lacked in reach.
        const bool                      onCard   = missingExperts == MissingExperts::inPlace;
        bool                            rerouted = false;
        // A program records the blocks it may run, and one that stops ran few of them: when the last token stopped, a program takes
        // about twice the blocks it ran between two stops, and another follows if none came (docs/adr/0080).
        const std::size_t               window   = tokenWindow == 0 ? blocks.size() : tokenWindow;
        const bool                      foreseen = std::exchange(nextRecorded, false) && !keep && !insight && !fixed && !readingPrompt && window >= blocks.size() && nextStands();
        if (foreseen) {
            std::swap(tokenRuns[0], tokenRuns[1]);
            ++counters.programsAhead;
        }
        const auto sized = [&](TokenRun& run) {
            run.table.resize(g.experts * blocks.size());
            run.chosen.resize(3 * std::size_t{k} * blocks.size());
            run.kept.resize(std::size_t{k} * blocks.size());
            run.flag.resize(1);
            run.logits.resize(ahead ? experts : 0);
            run.latentIn.resize(ahead ? latent : 0);
            run.mixedHere.resize(latent);
            run.imposed.resize(fixed ? std::size_t{k} * blocks.size() : 0);
            run.itsLogits.resize(fixed ? g.experts * blocks.size() : 0);
            run.seen.resize(insight ? blocks.size() * width : 0);
            run.attending.resize(blocks.size());
        };
        sized(tokenRuns[0]);
        auto& [table, chosen, kept, flag, logits, latentIn, mixedHere, imposed, itsLogits, seen, attending] = tokenRuns[0];
        for (std::size_t i = 0; fixed && i < blocks.size(); ++i)
            if (blocks[i].mixture())
                std::ranges::transform(*fixed->at(routing, static_cast<std::size_t>(blocks[i].moeIndex)), imposed.begin() + static_cast<std::ptrdiff_t>(i * k), [](std::uint32_t e) { return std::bit_cast<float>(e); });
        const auto compared = [&](std::size_t i) {
            if (!fixed) return;
            std::vector<std::uint32_t> own(k);
            std::vector<float>         unused(k);
            kernels::routeExperts(itsLogits.data() + i * g.experts, blocks[i].routerBias, g.experts, k, g.biasOnScores, g.routedScale, own.data(), unused.data());
            (void)fixed->take(routing, static_cast<std::size_t>(blocks[i].moeIndex), own);
        };
        static constexpr float          lowered = 0;   // the flag
        std::size_t                     stops   = 0;
        bool                            first   = true;   // no program of this token has run yet: the streams are on the host
        const auto routedOf = [&](compute::Program& program, TokenRun& run, Block& b, std::size_t i, compute::Address in, compute::Address out) {
            // As route(): the router and the latent projection read the input as it is.
            program.matvec(b.gate.onDevice, in, logitsAt);
            program.matvec(b.down.onDevice, in, latentAt);
            program.roundBf16(latentAt, latent);
            if (quantize) program.fakeQuantFp8(latentAt, latentAt, latent);
            program.upload(run.table.data() + i * g.experts, tableAt, experts);   // locate() fills it when the program is sent
            if (fixed) program.upload(run.imposed.data() + i * k, chosenAt, k);
            program.route(b.biases, logitsAt, experts, k, g.biasOnScores, g.routedScale, tableAt, chosenAt, u(i + 1), fixed != nullptr);
            if (fixed) program.download(logitsAt, run.itsLogits.data() + i * g.experts, experts);
            program.routedProducts(chosenAt, k, latentAt, hiddenAt, outputsAt, expertScratchAt, keepsRead ? keptAt : 0, keptCountAt);
            program.mixExperts(chosenAt, outputsAt, k, latent, mixedAt);
            program.rmsNorm(b.latentGain, mixedAt, latentNormedAt, latentPartialsAt, latent, g.normEpsilon);
            appendLinear(program, b.up, latentNormedAt, latentQuantAt, out);
            program.download(chosenAt, run.chosen.data() + i * 3 * k, 3 * k);
            if (keepsRead) program.download(keptAt, run.kept.data() + i * k, k);
        };
        /// The moves [first, last) of block `i`. Its time goes to its sublayers, and what moves the residual apart from them.
        const auto append = [&](compute::Program& program, TokenRun& run, std::size_t i, std::size_t first, std::size_t last) {
            Block&     b     = blocks[i];
            const auto steps = [&](std::size_t s) {
                const compute::Address in = places.in[s], out = places.out[s];
                switch (b.sublayers[s].kind) {
                case Sublayer::Kind::linearAttention: return appendMixer(program, b, 1, in, out, deviceScratch, keep, chunk);
                case Sublayer::Kind::sparseAttention: return appendAttention(program, b, 1, in, out, deviceScratch, run.attending[i] = {}, &run == &tokenRuns[0] ? 0 : 1);
                case Sublayer::Kind::routedExperts: return routedOf(program, run, b, i, in, out);
                case Sublayer::Kind::feedForward: return appendFeedForward(program, b, 1, in, out, deviceScratch);
                }
            };
            std::optional<Part> marked;
            for (std::size_t m = first; m < last; ++m) {
                const Move& move = movesOfBlock(b)[m];
                const Part  part = move.kind != Move::Kind::compute ? residualPart : partOf(b.sublayers[move.sublayer].kind);
                if (marked != part) program.mark(part);
                marked = part;
                appendMove(program, b, move, places, steps);
            }
        };
        const auto lastOf = [&](std::size_t begin) { return std::min(blocks.size(), begin + window); };
        /// The program that takes the token on from move `move` of block `block`.
        const auto compose = [&](TokenRun& run, std::size_t block, std::size_t move, bool begins) {
            compute::Program program;
            program.upload(&lowered, 0, 1);
            // The streams of the host only go there once: after a program, those of the card are ahead of them.
            if (begins) program.upload(residual.data(), places.streams, width);
            if (begins && keepsRead) program.upload(&lowered, keptCountAt, 1);
            if (move != 0 && !rerouted) {   // the experts of the host: their projection goes with what follows rather than in a submission of its own
                program.mark(routedPart);
                program.upload(run.mixedHere.data(), latentNormedAt, latent);
                appendLinear(program, blocks[block].up, latentNormedAt, latentQuantAt, places.out[1]);
            }
            program.stopAtFlag();
            for (std::size_t i = block, end = lastOf(block); i < end; ++i) {
                append(program, run, i, i == block ? move : 0, movesOfBlock(blocks[i]).size());
                if (insight) program.download(places.streams, run.seen.data() + i * width, width);
            }
            program.mark(residualPart);
            program.download(0, run.flag.data(), 1);
            program.download(places.streams, residual.data(), width);
            // Of the block the program stopped at, if any: what its router read and made, which the steps after it left alone.
            if (ahead) {
                program.download(logitsAt, run.logits.data(), experts);
                program.download(latentAt, run.latentIn.data(), latent);
            }
            else program.download(places.in[1], shortcut.data(), dim);
            return program;
        };
        bool prepared = foreseen;   // the device already has the program that starts at `next`
        while (next < blocks.size()) {
            const std::size_t end = lastOf(next);
            locateExperts(next, end, table);
            const auto sent = prepared ? device->submitPrepared() : device->submit(compose(tokenRuns[0], next, from, first));
            // While the device computes, the program of the token that may follow: all of it is known but the values it is sent with.
            if (std::exchange(first, false) && onCard && !keep && !drafter && !insight && !fixed && !readingPrompt && end == blocks.size() && roomForNext()) {
                sized(tokenRuns[1]);
                device->prepare(compose(tokenRuns[1], 0, 0, true));
                nextRecorded = true;
            }
            prepared = false;
            countProgram(waitFor(sent));

            const std::uint32_t stoppedAt = std::bit_cast<std::uint32_t>(flag[0]);
            const std::size_t   halted    = stoppedAt == 0 ? end : stoppedAt - 1;
            if (halted == blocks.size() && onCard && wantLogits && head.onDevice.valid() && g.dim + g.vocabulary <= deviceScratchFloats) {
                readOut(residual.data(), normed.data());
                compute::Program last;
                last.upload(normed.data(), deviceScratch, dim);
                last.matvec(head.onDevice, deviceScratch, deviceScratch + dim);
                last.download(deviceScratch + dim, this->logits.data(), static_cast<std::uint32_t>(this->logits.size()));
                headed = device->submit(last);
            }
            for (std::size_t i = next; insight && i < halted; ++i) show(routing, i, seen.data() + i * width);
            // What the blocks that ran asked of the host, in their order. With `ahead` the block of the stop has only routed.
            for (std::size_t i = next; i < end && (ahead ? i < halted : i <= halted); ++i) {
                Block& b = blocks[i];
                if (from != 0 && i == next && !rerouted) continue;
                // A block that routes again has run its mixer already when that one comes first.
                if (!b.recurrent() && (!rerouted || i != next || ahead)) finishAttention(b, attending[i]);
                if (!b.mixture() || i == halted) continue;
                const auto layer = static_cast<std::size_t>(b.moeIndex);
                compared(i);
                std::vector<std::uint32_t> order(k), cached;
                for (std::uint32_t j = 0; j < k; ++j) {
                    order[j] = std::bit_cast<std::uint32_t>(chosen[i * 3 * k + j]);
                    if (std::bit_cast<std::uint32_t>(chosen[(i * 3 + 1) * k + j]) < cache.slots()) cached.push_back(j);
                }
                if (recorder) recorder->lookup(routing, layer, order, cached);
                countUse(layer, order);
                if (insight) insight->experts(routing, layer, order, std::span<const float>(chosen).subspan((i * 3 + 2) * k, k), cached);
                counters.expertHits += cached.size();
                counters.expertMisses += k - cached.size();
                counters.expertReads += k;
                counters.expertBytes += k * (g.expertHidden * g.latent + g.expertHidden * g.latent / 16);
                counters.expertBytesVram += cached.size() * bytesPerExpert();
                counters.expertBytesRam += (k - cached.size()) * bytesPerExpert();
            }
            rerouted = false;
            if (halted == end) {   // it ran to its end: the next blocks, if any
                next = end;
                from = 0;
                continue;
            }
            ++stops;
            Block&      b     = blocks[halted];
            const auto& moves = movesOfBlock(b);
            const auto  after = static_cast<std::size_t>(std::ranges::find_if(moves, [&](const Move& m) { return m.kind == Move::Kind::compute && b.sublayers[m.sublayer].kind == Sublayer::Kind::routedExperts; }) - moves.begin()) + 1;
            const auto  join  = static_cast<std::size_t>(std::ranges::find(moves, Move::Kind::join, &Move::kind) - moves.begin());
            const auto  span  = probe.part(timeline::Segment::routedExperts, static_cast<std::int32_t>(halted));
            if (onCard) {
                const Timer                timer(counters.routedExpertSeconds);
                std::vector<std::uint32_t> order(k);
                for (std::uint32_t j = 0; j < k; ++j) order[j] = std::bit_cast<std::uint32_t>(chosen[halted * 3 * k + j]);
                fetchMissing(halted, order);
                next     = halted;
                from     = after - 1;
                rerouted = true;
                continue;
            }
            if (!ahead) {
                const Timer timer(counters.routedExpertSeconds);
                Routed      routed;
                beginExperts(b, shortcut.data(), routed, false);
                endExperts(b, routed, mixedHere.data());
            }
            else {
                // The choice of the card, with the weights the host gives it and the latent input the card made: what route() gives.
                compared(halted);
                Routed routed;
                routed.order.resize(k);
                routed.weight.resize(k);
                for (std::uint32_t j = 0; j < k; ++j) routed.order[j] = std::bit_cast<std::uint32_t>(chosen[halted * 3 * k + j]);
                kernels::expertWeights(logits.data(), routed.order.data(), k, g.routedScale, routed.weight.data());
                routed.latent = latentIn;
                {
                    const Timer timer(counters.routedExpertSeconds);
                    startExperts(b, routed, true);
                }
                // Beside the helper: what the block does until the output of the experts joins it, its mixer and its shared expert.
                compute::Program beside;
                append(beside, tokenRuns[0], halted, after, join);
                const auto ticket = device->submit(beside);
                // While the card computes that, the program that follows is made ready: it only lacks what the host mixes of the
                // experts and where they are by then (docs/adr/0093).
                device->prepare(compose(tokenRuns[0], halted, join, false));
                prepared = true;
                countProgram(waitFor(ticket));
                if (!b.recurrent()) finishAttention(b, attending[halted]);
                const Timer timer(counters.routedExpertSeconds);
                endExperts(b, routed, mixedHere.data());
            }
            next = halted;
            from = ahead ? join : after;
        }
        if (onCard) {   // the token is over: the experts that deserve it change memories
            for (std::size_t i = 0; i < blocks.size(); ++i) {
                if (!blocks[i].mixture()) continue;
                std::vector<std::uint32_t> order(k), missing;
                for (std::uint32_t j = 0; j < k; ++j) {
                    order[j] = std::bit_cast<std::uint32_t>(chosen[i * 3 * k + j]);
                    if (std::bit_cast<std::uint32_t>(chosen[(i * 3 + 1) * k + j]) >= cache.slots()) missing.push_back(j);
                }
                if (!missing.empty()) admitFromArena(static_cast<std::size_t>(blocks[i].moeIndex), order, missing, keepsRead ? std::span<const float>(kept).subspan(i * k, k) : std::span<const float>{});
            }
            settleExchanges();
            ageUses(1);
            counters.cacheSlots = static_cast<std::uint32_t>(cache.slots());
            counters.cacheUsed  = static_cast<std::uint32_t>(cache.used());
            countStorageReads();
        }
        tokenWindow = stops == 0 ? 0 : std::max<std::size_t>(2, 2 * blocks.size() / (stops + 1));
    }

    /// The routed half of a mixture of experts: sigmoid router with load-balancing biases, top-k experts evaluated
    /// in the 768-dimensional latent space, weighted sum, norm, projection back to the model width.
    void NemoChonk::beginExperts(Block& b, const float* in, Routed& r, bool ahead) {
        route(b, in, r.order, r.weight, r.latent);
        startExperts(b, r, ahead);
    }

    void NemoChonk::startExperts(Block& b, Routed& r, bool ahead) {
        r.outputs.assign(g.expertsPerToken * g.latent, 0.0F);
        const bool fromStore = store && !b.drafter;
        if (b.drafter)
            for (std::uint32_t k = 0; k < g.expertsPerToken; ++k) r.missing.push_back(k);
        else
            submitCached(static_cast<std::size_t>(b.moeIndex), r.order, r.latent.data(), r.cached, r.missing);
        if (insight && !b.drafter) insight->experts(routing, static_cast<std::size_t>(b.moeIndex), r.order, r.weight, r.cached);
        if (r.missing.empty()) return;
        // Touches nothing that the mixer or its products use: the store, the weights and `r`.
        // Without the helper the engine waits for this fan-out, and with the arena its reads cannot be told apart from its
        // computing: the whole of it is then exposed, under `worker`.
        const auto compute = [this, &b, &r, fromStore, at = probe.here(), ahead] {
            const auto span   = !ahead && fromStore ? probe.wait(timeline::Queue::worker) : probe.aside(at, timeline::Kind::work, ahead ? timeline::Queue::helper : timeline::Queue::engine);
            const auto within = timeline::Context{span.id() != 0 ? span.id() : at.parent, at.segment, at.layer, at.position};
            if (fromStore) {
                std::vector<std::uint32_t> keys;
                for (const auto k : r.missing) keys.push_back(static_cast<std::uint32_t>(static_cast<std::size_t>(b.moeIndex) * g.experts + r.order[k]));
                r.held = requestExperts(keys);
            }
            kernels::parallelFor(r.missing.size(), 1, [&](std::size_t begin, std::size_t end) {
                std::vector<float> hidden(g.expertHidden);
                for (std::size_t m = begin; m < end; ++m) {
                    const std::uint8_t* read = nullptr;
                    if (fromStore) {
                        const auto wait = probe.aside(within, timeline::Kind::wait, timeline::Queue::storage);
                        read            = r.held.wait(m);
                    }
                    if (fromStore && read == nullptr) {
                        r.lost = true;
                        continue;
                    }
                    computeExpert(fromStore ? expertAt(read) : b.experts[r.order[r.missing[m]]], r.latent.data(), hidden.data(), r.outputs.data() + r.missing[m] * g.latent);
                }
            });
        };
        if (!ahead) {
            compute();   // the device works meanwhile
            return;
        }
        r.helper = &*helper;
        helper->start(compute);
    }

    void NemoChonk::endExperts(Block& b, Routed& r, float* normed) {
        if (r.helper != nullptr) {
            {
                const auto join = probe.wait(timeline::Queue::helper);   // the mixer is done, the experts it started before are not
                r.helper->wait();
            }
            if (const auto failure = r.helper->error()) std::rethrow_exception(failure);
        }
        if (!b.drafter) {
            const auto layer = static_cast<std::size_t>(b.moeIndex);
            collectCached(r.cached, r.outputs);
            checkRead(r.lost);
            counters.expertBytesRam += r.missing.size() * bytesPerExpert();
            if (missingExperts == MissingExperts::inPlace) r.held = {};   // an expert that somebody holds cannot change places
            admit(b, layer, r.order, r.missing, store && missingExperts != MissingExperts::inPlace ? &r.held : nullptr);
            countStorageReads();
        }
        mixExperts(b, r.order, r.weight, r.outputs, normed);
    }

    void NemoChonk::DeviceExperts::add(const std::vector<std::uint32_t>& slots, const std::vector<float>& latent, std::vector<std::uint32_t> cached, std::vector<float>& outputs) {
        if (slots.empty()) return;
        if (tokens.size() == leastPiece) {   // the working memory holds no more
            send();
            collect();
        }
        Token& token = tokens.emplace_back();
        for (const auto slot : slots) token.slots.push_back(std::bit_cast<float>(slot));
        token.made.resize(slots.size() * engine.g.latent);
        token.cached  = std::move(cached);
        token.latent  = &latent;
        token.outputs = &outputs;
    }

    void NemoChonk::DeviceExperts::send() {
        if (tokens.empty()) return;
        const auto       latent = static_cast<std::uint32_t>(engine.g.latent), hidden = static_cast<std::uint32_t>(engine.g.expertHidden);
        compute::Program program;
        compute::Address at = engine.deviceScratch;
        for (auto& token : tokens) {
            const auto k = static_cast<std::uint32_t>(token.slots.size());
            // Each token has its own rows: its steps wait for none of another token's.
            const compute::Address latentAt = at, chosenAt = latentAt + latent, hiddenAt = chosenAt + 3 * k, outputsAt = hiddenAt + k * hidden, scratchAt = outputsAt + k * latent;
            at += static_cast<compute::Address>(engine.expertRow());
            program.upload(token.latent->data(), latentAt, latent);
            program.upload(token.slots.data(), chosenAt + k, k);   // of what route() would leave there, the products only read the slots
            program.routedProducts(chosenAt, k, latentAt, hiddenAt, outputsAt, scratchAt);
            program.download(outputsAt, token.made.data(), k * latent);
        }
        const auto span = engine.probe.transfer(timeline::Queue::deviceExperts, timeline::Domain::ram, timeline::Domain::vram, tokens.size() * latent * sizeof(float));
        ticket = engine.device->submit(program);
        sent   = true;
    }

    void NemoChonk::DeviceExperts::collect() {
        if (!sent) return;
        std::size_t made = 0;
        for (const auto& token : tokens) made += token.made.size();
        {
            const auto wait = engine.probe.wait(timeline::Queue::deviceExperts, made * sizeof(float), timeline::Domain::vram, timeline::Domain::ram);
            sent            = false;
            engine.device->wait(ticket);
        }
        const std::size_t latent = engine.g.latent;
        for (const auto& token : tokens)
            for (std::size_t i = 0; i < token.cached.size(); ++i) std::copy_n(token.made.data() + i * latent, latent, token.outputs->data() + token.cached[i] * latent);
        tokens.clear();
    }

    /// The routed experts of a chunk of tokens at once: every expert the chunk needs is read once and applied to all the tokens that
    /// chose it, instead of once per token. The products of the router, the experts of the device and the projection back each take
    /// all the tokens in one submission (docs/adr/0091). Each token gets exactly what routedExperts gives it.
    void NemoChonk::routedExpertsChunk(Block& b, std::size_t count, const float* in, float* out) {
        struct Route {
            std::vector<std::uint32_t> order, missing;
            std::vector<float>         weight, latent, outputs;
        };
        std::vector<Route>    routes(count);
        const auto            layer = static_cast<std::size_t>(b.moeIndex);
        scratch::Arena::Frame frame(temporaries);
        const auto            routerLogits = frame.floats(count * g.experts), latentsIn = frame.floats(count * g.latent);
        productsChunk(count, {{&b.gate, in, routerLogits.data()}, {&b.down, in, latentsIn.data()}});
        const bool    together = expertsInPrograms();
        DeviceExperts onDevice(*this);
        for (std::size_t t = 0; t < count; ++t) {
            auto& r = routes[t];
            routing = fed.size() + t;
            r.latent.assign(latentsIn.data() + t * g.latent, latentsIn.data() + (t + 1) * g.latent);
            choose(b, routerLogits.data() + t * g.experts, r.order, r.weight);
            roundLatent(r.latent);
            r.outputs.assign(g.expertsPerToken * g.latent, 0.0F);
            std::vector<std::uint32_t> cached;
            if (together) {
                const auto slots = findCached(layer, r.order, cached, r.missing);
                onDevice.add(slots, r.latent, cached, r.outputs);
            }
            else submitCached(layer, r.order, r.latent.data(), cached, r.missing);
            if (insight) insight->experts(routing, layer, r.order, r.weight, cached);
            if (!together) collectCached(cached, r.outputs);
        }
        onDevice.send();   // the experts it lacks are computed here meanwhile
        // Expert by expert: (token, position among its experts) of every use of an expert the device does not hold.
        std::map<std::uint32_t, std::vector<std::pair<std::uint32_t, std::uint32_t>>> uses;
        for (std::size_t t = 0; t < count; ++t)
            for (const auto k : routes[t].missing) uses[routes[t].order[k]].emplace_back(static_cast<std::uint32_t>(t), k);
        std::vector<const std::pair<const std::uint32_t, std::vector<std::pair<std::uint32_t, std::uint32_t>>>*> jobs;
        for (const auto& use : uses) jobs.push_back(&use);
        // Through the store, as many experts at a time as its arena holds.
        const std::size_t batch = store ? store->capacity() : std::max<std::size_t>(jobs.size(), 1);
        for (std::size_t first = 0; first < jobs.size(); first += batch) {
            const std::size_t     some = std::min(batch, jobs.size() - first);
            experts::Store::Batch held;
            if (store) {
                std::vector<std::uint32_t> keys;
                for (std::size_t j = first; j < first + some; ++j) keys.push_back(static_cast<std::uint32_t>(layer * g.experts + jobs[j]->first));
                held = requestExperts(keys);
            }
            std::atomic<bool> lost{false};
            // The engine waits for this fan-out: with the arena, its reads included (see beginExperts()).
            const auto        span   = store ? probe.wait(timeline::Queue::worker) : probe.aside(probe.here(), timeline::Kind::work, timeline::Queue::engine);
            const auto        here   = probe.here();
            const auto        within = timeline::Context{span.id() != 0 ? span.id() : here.parent, here.segment, here.layer, here.position};
            kernels::parallelFor(some, 1, [&](std::size_t begin, std::size_t end) {
                for (std::size_t j = first + begin; j < first + end; ++j) {
                    const std::uint8_t* read = nullptr;
                    if (store) {
                        const auto wait = probe.aside(within, timeline::Kind::wait, timeline::Queue::storage);
                        read            = held.wait(j - first);
                    }
                    if (store && read == nullptr) {
                        lost = true;
                        continue;
                    }
                    const Expert expert = store ? expertAt(read) : b.experts[jobs[j]->first];
                    const auto&   list   = jobs[j]->second;
                    const std::size_t n  = list.size();
                    // The tokens that chose this expert go through it together: its weights are decoded once for all of them.
                    std::vector<float> latents(n * g.latent), hidden(n * g.expertHidden), results(n * g.latent);
                    for (std::size_t i = 0; i < n; ++i) std::copy_n(routes[list[i].first].latent.data(), g.latent, latents.data() + i * g.latent);
                    std::vector<std::int8_t> values;
                    std::vector<float>       scales;
                    const auto quantizeAll = [&](const std::vector<float>& x, std::size_t width) {   // the n activations of `x`
                        values.resize(x.size());
                        scales.resize(x.size() / 32);
                        for (std::size_t i = 0; i < n; ++i) kernels::quantizeInt8(x.data() + i * width, width, values.data() + i * width, scales.data() + i * width / 32);
                    };
                    if (integerExperts) {
                        quantizeAll(latents, g.latent);
                        kernels::matmulW4A8(expert.w1, expert.s1, g.expertHidden, g.latent, values.data(), scales.data(), n, hidden.data());
                    }
                    else
                        kernels::matmulMxfp4(expert.w1, expert.s1, g.expertHidden, g.latent, latents.data(), n, hidden.data());
                    for (std::size_t i = 0; i < n; ++i) {
                        float* h = hidden.data() + i * g.expertHidden;
                        activation.apply(h, g.expertHidden);
                        if (quantize && !integerExperts) kernels::fakeQuantFp8(h, g.expertHidden, 32);
                    }
                    if (integerExperts) {
                        quantizeAll(hidden, g.expertHidden);
                        kernels::matmulW4A8(expert.w2, expert.s2, g.latent, g.expertHidden, values.data(), scales.data(), n, results.data());
                    }
                    else
                        kernels::matmulMxfp4(expert.w2, expert.s2, g.latent, g.expertHidden, hidden.data(), n, results.data());
                    for (std::size_t i = 0; i < n; ++i) std::copy_n(results.data() + i * g.latent, g.latent, routes[list[i].first].outputs.data() + list[i].second * g.latent);
                }
            });
            checkRead(lost);
        }
        onDevice.collect();
        counters.expertBytesRam += jobs.size() * bytesPerExpert();   // each expert is read once for the tokens that chose it
        const auto normed = frame.floats(count * g.latent);
        for (std::size_t t = 0; t < count; ++t) {
            replacementsLeft = allowance[t];   // the allowance of a token is for all its layers, as when it is read alone
            routing          = fed.size() + t;
            admit(b, layer, routes[t].order, routes[t].missing, nullptr);
            allowance[t] = replacementsLeft;
            mixExperts(b, routes[t].order, routes[t].weight, routes[t].outputs, normed.data() + t * g.latent);
        }
        linearChunk(b.up, count, normed.data(), out);
        countStorageReads();
    }

    std::size_t NemoChonk::groupedFloats(std::size_t count) const {
        const std::size_t k = g.expertsPerToken, uses = count * k, partials = 2 * ((g.latent + 63) / 64);
        const auto        woven = [&](std::size_t columns) { return compute::Program::wovenFloats(static_cast<std::uint32_t>(count), static_cast<std::uint32_t>(columns)); };
        return std::max(count * (g.dim + g.experts + g.latent) + woven(g.dim),
                        count * (4 * g.latent + g.dim + partials) + woven(g.latent) + 6 * uses + std::min(uses, groupedUses) * g.expertHidden + uses * g.latent + 48);   // and what aligns each area
    }

    void NemoChonk::lendAhead(std::size_t count) {
        const std::size_t slots = aheadFrom + aheadSlots - aheadRoom(count);
        if (aheadSlots == 0 || slots == cache.slots()) return;
        if (slots < cache.slots()) settleExchanges();   // none may arrive once its slot is taken back
        cache.resize(slots);
        if (recorder) recorder->resize(slots);
        counters.cacheSlots = static_cast<std::uint32_t>(cache.slots());
        counters.cacheUsed  = static_cast<std::uint32_t>(cache.used());
    }

    void NemoChonk::bringAhead(const Block& b, std::size_t count) {
        brought.assign(g.experts, compute::Device::noSlot);
        broughtCount = 0;
        const std::size_t room = std::min(aheadRoom(count), aheadFrom + aheadSlots - cache.slots());   // fewer tokens ask for fewer experts, and are over sooner
        if (room == 0) return;
        const std::size_t          first = static_cast<std::size_t>(b.moeIndex) * g.experts;
        std::vector<std::uint32_t> where(g.experts), likely;
        store->locate(static_cast<std::uint32_t>(first), where);
        for (std::uint32_t e = 0; e < g.experts; ++e)
            if (where[e] != expertcache::noKey && !cache.holds(static_cast<std::uint32_t>(first + e))) likely.push_back(e);
        // Only the surest: the others are often copied for nothing, and the router says early enough which ones it wants (docs/adr/0168).
        const std::size_t some = std::min({(2 * aheadEven(count) + 4) / 5, room, likely.size()});
        std::ranges::partial_sort(likely, likely.begin() + static_cast<std::ptrdiff_t>(some), [&](std::uint32_t x, std::uint32_t y) {
            const auto a = worth(first + x), c = worth(first + y);
            return a != c ? a > c : x < y;
        });
        std::vector<compute::Device::ExpertBrought> experts;
        for (std::size_t i = 0; i < some; ++i) {
            brought[likely[i]] = static_cast<std::uint32_t>(cache.slots() + i);
            experts.push_back({brought[likely[i]], arenaBlocks[where[likely[i]]]});
        }
        device->bringExperts(experts);
        broughtCount = some;
    }

    void NemoChonk::readAhead(std::size_t layer, std::size_t held) {
        // A recording, or choices imposed on the engine, are of what a prompt asks for and of nothing else.
        if (!prefetches || recorder != nullptr || fixed != nullptr || layer + 1 >= usage.size() || !nextKeys.empty()) return;
        // What is read ahead, or for the memories to fill (askAhead()), may not be given up: the arena needs room for it beside what is held.
        const std::size_t capacity = store->capacity(), most = std::min(readsAhead, capacity / 8);
        if (most == 0 || held > capacity - capacity / 4) return;
        const std::size_t          first = (layer + 1) * g.experts;
        std::vector<std::uint32_t> where(g.experts);
        store->locate(static_cast<std::uint32_t>(first), where);
        nextKeys.clear();
        for (std::size_t e = 0; e < g.experts; ++e)
            if (const auto key = static_cast<std::uint32_t>(first + e); where[e] == expertcache::noKey && !cache.holds(key)) nextKeys.push_back(key);
        const std::size_t some = std::min(most, nextKeys.size());
        std::ranges::partial_sort(nextKeys, nextKeys.begin() + static_cast<std::ptrdiff_t>(some), [&](std::uint32_t x, std::uint32_t y) {
            const auto a = worth(x), b = worth(y);
            return a != b ? a > b : x < y;
        });
        nextKeys.resize(some);
        if (some > 0) nextRead = requestExperts(nextKeys, true);   // those a router has asked for go first
    }

    void NemoChonk::endReadAhead(std::size_t layer, const std::function<bool(std::uint32_t)>& wanted) {
        if (nextKeys.empty() || nextKeys.front() / g.experts != layer) return;   // the tokens of a layer may come in several groups
        const auto right = static_cast<std::size_t>(std::ranges::count_if(nextKeys, [&](std::uint32_t key) { return wanted(static_cast<std::uint32_t>(key % g.experts)); }));
        counters.readsAhead += right;
        // A wrong guess costs a read that others wait behind; a long prompt asks for most of the experts, a short one for few.
        if (4 * right >= 3 * nextKeys.size()) readsAhead = std::min(mostReadsAhead, 2 * readsAhead);
        else if (2 * right < nextKeys.size()) readsAhead = std::max(leastReadsAhead, readsAhead / 2);
        nextKeys.clear();
        nextRead = {};
    }

    void NemoChonk::appendRouting(compute::Program& program, const Block& b, std::size_t count, compute::Address from, float* logitsTo, float* latentsTo, const std::function<void()>& between) const {
        const auto             u        = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const bool             stays    = latentsTo == nullptr;
        const compute::Address downAt   = stays ? latentsPlace() : deviceScratch + u(count * g.dim), logitsAt = downAt + u(count * g.latent), wovenAt = logitsAt + u(count * g.experts);
        program.matmat(b.gate.onDevice, from, logitsAt, u(count), 0, 0, wovenAt, false, readingPrompt);
        program.download(logitsAt, logitsTo, u(count * g.experts));
        if (between) between();
        program.matmat(b.down.onDevice, from, downAt, u(count), 0, 0, wovenAt, stays, readingPrompt);
        if (!stays) program.download(downAt, latentsTo, u(count * g.latent));
        else if (quantize) program.fakeQuantFp8(downAt, downAt, u(count * g.latent));   // roundLatent()
    }

    /// The routed experts of up to groupedTokens tokens, on the device whichever memory holds them: each expert reads its weights once for
    /// the tokens that chose it, over the link when the cache lacks it (docs/adr/0102). What a token gets depends on no other.
    void NemoChonk::routedExpertsGrouped(Block& b, std::size_t count, const float* in, float* out, std::size_t firstOfChunk, const InMemory* there) {
        const auto            u     = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const auto            layer = static_cast<std::size_t>(b.moeIndex);
        const std::size_t     k = g.expertsPerToken, latent = g.latent;
        scratch::Arena::Frame frame(temporaries);
        const auto            weights      = frame.floats(count * k);
        const auto            routerLogits = there != nullptr ? std::span<float>(there->scored->logits) : frame.floats(count * g.experts);
        const auto            latents      = frame.floats(there != nullptr ? 0 : count * latent);   // with `there`, the device has them
        if (there == nullptr) {
            compute::Program program;
            program.upload(in, deviceScratch, u(count * g.dim));
            appendRouting(program, b, count, deviceScratch, routerLogits.data(), latents.data());
            submit(program);
        }
        std::vector<std::vector<std::uint32_t>> orders(count);
        struct Asked {
            std::uint32_t              expert = 0, slot = 0;
            std::vector<std::uint32_t> places;   // token * k + position among its experts
        };
        std::vector<Asked> held, away;   // by the cache, and by it not
        {
            std::vector<std::vector<std::uint32_t>> places(g.experts);
            const auto                              chooseFor = [&](std::size_t begin, std::size_t end) {
                std::vector<float> weight;
                for (std::size_t t = begin; t < end; ++t) {
                    if (fixed) routing = fed.size() + firstOfChunk + t;
                    choose(b, routerLogits.data() + t * g.experts, orders[t], weight);
                    if (there == nullptr) roundLatent(latents.subspan(t * latent, latent));
                    std::ranges::copy(weight, weights.data() + t * k);
                }
            };
            if (fixed) chooseFor(0, count);   // imposed choices are taken token after token
            else kernels::parallelFor(count, 8, chooseFor);
            if (recorder != nullptr || insight != nullptr) {
                for (std::size_t t = 0; t < count; ++t) {
                    routing = fed.size() + firstOfChunk + t;
                    std::vector<std::uint32_t> cached, missing;
                    for (std::size_t j = 0; j < k; ++j) (cache.slotOf(layer, orders[t][j]) >= 0 ? cached : missing).push_back(u(j));
                    if (recorder) recorder->lookup(routing, layer, orders[t], cached);
                    if (insight) insight->experts(routing, layer, orders[t], std::span<const float>(weights.data() + t * k, k), cached);
                }
            }
            routing = fed.size() + firstOfChunk + count - 1;
            std::vector<std::size_t> uses(g.experts);
            for (const auto& order : orders)
                for (const auto e : order) ++uses[e];
            for (std::size_t e = 0; e < g.experts; ++e) places[e].reserve(uses[e]);
            for (std::size_t t = 0; t < count; ++t)
                for (std::size_t j = 0; j < k; ++j) places[orders[t][j]].push_back(u(t * k + j));
            std::size_t hits = 0;
            for (std::uint32_t e = 0; e < g.experts; ++e) {
                if (places[e].empty()) continue;
                const auto slot = cache.slotOf(layer, e);
                if (slot >= 0) hits += uses[e];
                (slot >= 0 ? held : away).push_back({e, static_cast<std::uint32_t>(slot), std::move(places[e])});
            }
            counters.expertHits += hits;
            counters.expertBytesVram += hits * bytesPerExpert();
            counters.expertMisses += cache.enabled() ? count * k - hits : 0;
        }
        counters.expertBytesRam += away.size() * bytesPerExpert();   // each is read once for the tokens that chose it
        const auto broughtAt = [&](std::uint32_t expert) { return there != nullptr && broughtCount > 0 ? brought[expert] : compute::Device::noSlot; };
        if (there != nullptr) {
            const auto used = static_cast<std::size_t>(std::ranges::count_if(away, [&](const Asked& asked) { return broughtAt(asked.expert) != compute::Device::noSlot; }));
            counters.expertBytesRam += (broughtCount - used) * bytesPerExpert();
            counters.expertsAhead += used;
        }

        compute::Address at   = latentsPlace();
        const auto       take = [&](std::size_t floats) {
            const compute::Address here = (at + 3) / 4 * 4;   // the products of the experts load four values at a time
            at = here + u(floats);
            return here;
        };
        const std::size_t uses = count * k, partials = 2 * ((latent + 63) / 64);
        const auto latentsAt = take(count * latent), weightsAt = take(uses), jobsAt = take(3 * uses), usesAt = take(2 * uses), hiddenAt = take(std::min(uses, groupedUses) * g.expertHidden),
                   outputsAt = take(uses * latent), mixedAt = take(count * latent), normedAt = take(count * latent), quantAt = take(count * latent), partialsAt = take(count * partials),
                   wovenAt = take(compute::Program::wovenFloats(u(count), u(latent))), outAt = take(count * g.dim);
        std::size_t                     jobsPlaced = 0, usesPlaced = 0;   // in the tables of the device: a step writes over none of another
        std::deque<std::vector<float>>  tables;                           // until their programs are over
        /// The products of `some` experts, in the order of their slots.
        const auto append = [&](compute::Program& program, std::vector<Asked*> some) {
            std::ranges::sort(some, {}, [](const Asked* a) { return a->slot; });
            std::vector<float>         jobs;
            std::vector<std::uint32_t> places;
            const auto close = [&] {
                if (places.empty()) return;
                auto& job  = tables.emplace_back(std::move(jobs));
                auto& rows = tables.emplace_back();
                for (const auto place : places) rows.push_back(std::bit_cast<float>(u(place / k)));
                for (const auto place : places) rows.push_back(std::bit_cast<float>(place));
                const auto jobsHere = jobsAt + u(3 * jobsPlaced), usesHere = usesAt + u(2 * usesPlaced);
                program.upload(job.data(), jobsHere, u(job.size()));
                program.upload(rows.data(), usesHere, u(rows.size()));
                program.groupedProducts(job.data(), u(job.size() / 3), jobsHere, usesHere, u(places.size()), latentsAt, u(count), hiddenAt, outputsAt, u(uses), readingPrompt);
                jobsPlaced += job.size() / 3;
                usesPlaced += places.size();
                jobs = {};
                places.clear();
            };
            for (const Asked* asked : some)
                for (std::size_t from = 0; from < asked->places.size();) {
                    if (places.size() == groupedUses) close();
                    const std::size_t here = std::min({asked->places.size() - from, std::size_t{compute::Program::usesPerJob}, groupedUses - places.size()});
                    for (const std::uint32_t word : {asked->slot, u(places.size()), u(here)}) jobs.push_back(std::bit_cast<float>(word));
                    places.insert(places.end(), asked->places.begin() + static_cast<std::ptrdiff_t>(from), asked->places.begin() + static_cast<std::ptrdiff_t>(from + here));
                    from += here;
                }
            close();
        };
        std::vector<Asked*> ready;
        for (Asked& asked : held) ready.push_back(&asked);
        bool       begun = false, readOn = false;   // whether a program has begun, and whether the drive has been given what follows
        const auto begin = [&](compute::Program& program) {
            if (there != nullptr) program.mark(routedPart);   // the time of the others is that of the call
            if (!std::exchange(begun, true) && there == nullptr) program.upload(latents.data(), latentsAt, u(count * latent));
        };
        // As many of the absent experts at a time as the arena holds; the device computes those it can reach while the others are read.
        compute::Program last, after;
        compute::Program& ending = there != nullptr ? after : last;
        std::size_t       from   = 0, asked = 0, askedFrom = 0;
        const bool        lands  = !landing.empty();
        experts::Store::Batch window;   // with `lands`: as many as the arena holds are asked for at once, and land a few at a time
        do {
            const std::size_t          room = store->capacity() - nextKeys.size();   // beside what was read ahead, which the first request frees
            const std::size_t          some = std::min({lands ? landing.size() : room, room, away.size() - from});
            const bool                 ends = from + some == away.size();
            std::vector<std::uint32_t> keys, where(some);
            for (std::size_t i = 0; i < some; ++i) keys.push_back(u(layer * g.experts + away[from + i].expert));
            experts::Store::Batch batch;
            if (lands && some > 0 && from + some > asked) {
                window = {};   // its experts have landed
                std::vector<std::uint32_t> wanted;
                askedFrom = from;
                asked     = std::min(away.size(), from + room);
                for (std::size_t i = from; i < asked; ++i) wanted.push_back(u(layer * g.experts + away[i].expert));
                window = requestExperts(wanted);
            }
            else if (!lands && some > 0) batch = requestExperts(keys);
            if (from == 0) endReadAhead(layer, [&](std::uint32_t expert) { return std::ranges::binary_search(away, expert, {}, &Asked::expert); });
            if (const bool whole = lands ? asked == away.size() : ends; whole && !std::exchange(readOn, true)) readAhead(layer, lands ? asked - askedFrom : some);
            for (std::size_t i = 0; i < some; ++i)
                if (lands) where[i] = expertcache::noKey;
                else store->locate(keys[i], {&where[i], 1});
            // The router has said which experts the guess of bringAhead() missed: they follow, while the device computes the mixer and the experts it has.
            if (there != nullptr && from == 0 && broughtCount > 0) {
                std::vector<compute::Device::ExpertBrought> chosen;
                const std::size_t                           free = cache.slots() + broughtCount, end = aheadFrom + aheadSlots;
                for (std::size_t i = 0; i < some && free + chosen.size() < end; ++i) {
                    const auto expert = away[from + i].expert;
                    if (where[i] == expertcache::noKey || broughtAt(expert) != compute::Device::noSlot) continue;
                    brought[expert] = u(free + chosen.size());
                    chosen.push_back({brought[expert], arenaBlocks[where[i]]});
                }
                if (!chosen.empty()) device->bringExperts(chosen, true);
            }
            std::vector<Asked*> late, coming;   // to be read, and on their way since the block before
            for (std::size_t i = 0; i < some; ++i) {
                if (where[i] == expertcache::noKey) {
                    late.push_back(&away[from + i]);
                    continue;
                }
                const auto ahead    = broughtAt(away[from + i].expert);
                away[from + i].slot = ahead != compute::Device::noSlot ? ahead : arenaSlots[where[i]];
                (ahead != compute::Device::noSlot ? coming : ready).push_back(&away[from + i]);
            }
            std::optional<execution::Ticket> sent;
            if (!(late.empty() && coming.empty()) && !ready.empty()) {
                compute::Program first;
                begin(first);
                append(first, std::exchange(ready, {}));
                if (there != nullptr) {
                    device->prepare(std::move(first), promptPlace - 1);
                    if (from == 0) there->before();
                    sent = device->submitPrepared(promptPlace - 1);
                }
                else sent = device->submit(first);
            }
            else if (there != nullptr && from == 0) there->before();
            if (there != nullptr && from == 0) there->begun();
            {
                const auto wait = late.empty() ? probe.aside(probe.here(), timeline::Kind::work, timeline::Queue::engine) : probe.wait(timeline::Queue::storage);
                bool       lost = false;
                if (lands) {
                    std::atomic<bool> failed{false};
                    kernels::parallelFor(some, 1, [&](std::size_t begin, std::size_t end) {
                        for (std::size_t i = begin; i < end; ++i) {
                            const std::uint8_t* const read = window.wait(from - askedFrom + i);
                            if (read != nullptr) std::memcpy(landing[i], read, bytesPerExpert());
                            else failed = true;
                        }
                    });
                    lost = failed;
                    for (std::size_t i = 0; i < some; ++i) away[from + i].slot = landingSlots[i];
                }
                for (std::size_t i = 0; i < some && !lands; ++i) {
                    lost = batch.wait(i) == nullptr || lost;
                    if (where[i] != expertcache::noKey || lost) continue;
                    store->locate(keys[i], {&where[i], 1});
                    away[from + i].slot = arenaSlots[where[i]];
                }
                if (lost && sent) waitFor(*sent);
                checkRead(lost);
            }
            ready.insert(ready.end(), late.begin(), late.end());
            ready.insert(ready.end(), coming.begin(), coming.end());
            compute::Program  between;
            compute::Program& program = ends ? last : between;
            begin(program);
            append(program, std::exchange(ready, {}));
            if (ends) {
                if (there != nullptr) ending.mark(routedPart);
                ending.upload(weights.data(), weightsAt, u(uses));
                for (std::size_t t = 0; t < count; ++t)
                    ending.mixExperts(weightsAt + u(t * k) - 2 * u(k), outputsAt + u(t * k * latent), u(k), u(latent), mixedAt + u(t * latent));   // it reads the weights after two other lists
                ending.abreast(u(count));
                for (std::size_t t = 0; t < count; ++t)
                    ending.rmsNorm(b.latentGain, mixedAt + u(t * latent), normedAt + u(t * latent), partialsAt + u(t * partials), u(latent), g.normEpsilon);
                ending.abreast(u(count));
                const bool rounded = b.up.scaled && quantize;
                if (rounded) ending.fakeQuantFp8(normedAt, quantAt, u(count * latent));
                ending.matmat(b.up.onDevice, rounded ? quantAt : normedAt, there != nullptr ? there->out : outAt, u(count), 0, 0, wovenAt, true, readingPrompt);
                if (there == nullptr) ending.download(outAt, out, u(count * g.dim));
            }
            const auto over = [&](const execution::Ticket& ticket) {
                const auto waited = waitFor(ticket);   // the arena may then give up what the program held
                if (there != nullptr) countParts(waited);
            };
            const auto follow = [&] {
                if (!ends || there == nullptr) return;
                device->prepare(std::move(after));
            };
            const auto send = [&] {
                if (there != nullptr) device->awaitExperts();
                return device->submit(program);
            };
            if (sent) {   // the device computes the others while the last copies arrive
                follow();
                over(*sent);
                over(send());
            }
            else {
                const auto running = send();
                follow();
                over(running);
            }
            if (ends && there != nullptr) {
                const auto rest = device->submitPrepared();
                there->over();
                over(rest);
            }
            from += some;
        } while (from < away.size());

        for (std::size_t t = 0; t < count; ++t) {
            for (const auto e : orders[t]) ++usage[layer][e];
            if (recorder) recorder->use(layer, orders[t], false, !promptTokens);
        }
        counters.expertReads += uses;
        counters.expertBytes += uses * bytesPerExpert();
        counters.cacheSlots = u(cache.slots());
        counters.cacheUsed  = u(cache.used());
        countStorageReads();
    }

    void NemoChonk::bringFromArena(std::span<const expertcache::Taken> taken) {
        std::vector<std::uint32_t> keys;
        for (const auto& t : taken) keys.push_back(t.key);
        try {
            for (std::size_t from = 0; from < keys.size();) {
                const std::size_t some = std::min(keys.size() - from, store->capacity());
                const auto        held = requestExperts({keys.begin() + static_cast<std::ptrdiff_t>(from), keys.begin() + static_cast<std::ptrdiff_t>(from + some)});
                std::vector<compute::Device::ExpertUpload> uploads;
                for (std::size_t i = 0; i < some; ++i) {
                    const std::uint8_t* const read = held.wait(i);
                    checkRead(read == nullptr);
                    const Expert e = expertAt(read);
                    uploads.push_back({taken[from + i].slot, e.w1, e.s1, e.w2, e.s2});
                }
                device->storeExperts(uploads);
                from += some;
            }
        }
        catch (...) {
            forgetCachedExperts();   // the cache has given these slots out already: some would hold another expert
            throw;
        }
        counters.expertUploads += taken.size();
        counters.expertUploadBytes += taken.size() * bytesPerExpert();
    }

    void NemoChonk::admitPrompt(const std::vector<std::vector<std::uint32_t>>& before, std::size_t read) {
        // Reading an expert in place costs a third of an exchange, so that few of them pay for theirs: those asked for the most. The answer waits for
        // the exchanges: they stay a small part of the reading, which says little of what follows when it is short (docs/adr/0183).
        const std::size_t          most = std::min<std::size_t>(256, read / 8);
        if (most == 0) return;
        std::vector<std::uint32_t> wanted, slots(g.experts);
        for (std::size_t layer = 0; layer < usage.size(); ++layer) {
            store->locate(static_cast<std::uint32_t>(layer * g.experts), slots);
            for (std::size_t e = 0; e < g.experts; ++e) {
                const auto key = static_cast<std::uint32_t>(layer * g.experts + e);
                if (usage[layer][e] != before[layer][e] && slots[e] != expertcache::noKey && !cache.holds(key)) wanted.push_back(key);
            }
        }
        if (wanted.empty()) return;
        const auto taken = cache.admitTogether(wanted, most, [this](std::uint32_t key) { return worth(key); });
        if (recorder) recorder->together(wanted, most, taken);
        if (!landing.empty()) return bringFromArena(taken);
        exchangeWithArena(taken);
        settleExchanges();
    }

    // --- Forward ----------------------------------------------------------------------------------------------------

    const std::vector<float>* NemoChonk::forward(std::int32_t token, bool wantLogits) {
        (void)embeddingOf(token);   // refused before anything changes
        if (fed.size() >= g.maxPositions) throw std::runtime_error("the context window of " + std::to_string(g.maxPositions) + " tokens is full");
        nothingToTakeBack();
        makeRowsFor(1);
        return readToken(token, wantLogits, std::nullopt, 1);
    }

    const std::vector<float>* NemoChonk::readToken(std::int32_t token, bool wantLogits, std::optional<std::size_t> keep, std::size_t chunk) {
        const auto part          = probe.part(timeline::Segment::token, timeline::noLayer, fed.size());
        routing                  = fed.size();
        midToken                 = true;
        replacementsLeft         = 24;   // experts that may replace cached ones while this token is computed
        const std::uint16_t* row = embeddingOf(token);
        for (std::size_t s = 0; s < streams; ++s)
            for (std::size_t i = 0; i < g.dim; ++i) residual[s * g.dim + i] = bf16ToFloat(row[i]);

        // The token that follows the previous position is now known: the drafter caches it.
        if (drafter && !fed.empty()) drafterCommit(token, drafter->hidden.data());

        if (insight) showTokens({&token, 1});

        const bool whole = wholeTokenOnDevice(1);
        headed.reset();
        if (whole) tokenOnDevice(keep, chunk, wantLogits);
        else layerByLayer(1, residual.data(), false);
        if (insight) insight->end();
        if (drafter) readOut(residual.data(), drafter->hidden.data());
        fed.push_back(token);
        midToken = false;
        counters.attentionCacheBytes = 0;
        for (const Block* b : cachedBlocks()) counters.attentionCacheBytes += b->keys.bytes() + b->values.bytes() + b->indexKeys.bytes();
        if (!wantLogits) return nullptr;
        const Timer timer(counters.headSeconds);
        const auto  span = probe.part(timeline::Segment::head);
        if (headed) {
            waitFor(*std::exchange(headed, std::nullopt));
            return &logits;
        }
        readOut(residual.data(), normed.data());
        products({{&head, normed.data(), logits.data()}});   // the head works in FP32
        return &logits;
    }

    /// Feeds several tokens of a prompt (no logits wanted) layer by layer: the recurrence of the linear attention and the causal
    /// sparse attention still go token by token inside a layer, so the result is the one of feeding them one at a time, but the
    /// routed experts the chunk needs are read once for all its tokens.
    bool NemoChonk::layerByLayer(std::size_t count, float* state, bool journaled) {
        const std::size_t width = streams * g.dim;
        Walk              walk(*this, count, state, journaled);
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            if (stopPrompt && stopPrompt()) return false;
            runBlock(blocks[i], static_cast<std::int32_t>(i), walk);
            for (std::size_t t = 0; insight && t < count; ++t) show(fed.size() + t, i, state + t * width);
        }
        return true;
    }

    bool NemoChonk::promptOnDevice(std::span<const std::int32_t> chunk, const float* rows, float* state) {
        const std::size_t count = chunk.size();
        const auto        u     = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const std::size_t width = streams * g.dim;
        compute::Address  at    = deviceScratch + u(deviceScratchFloats);
        const auto        take  = [&](std::size_t floats) {
            const compute::Address here = (at + 3) / 4 * 4;   // the products load four values at a time
            at = here + u(floats);
            return here;
        };
        // Of the whole prompt, what is needed on both sides of the experts: the streams, what the experts and the sublayer after them read,
        // which may be before they are computed, and their update. Of a piece, the rest: the next one writes over it.
        const auto       streamsAt = take(groupedTokens * width), routedIn = take(groupedTokens * g.dim), sharedIn = take(groupedTokens * g.dim), routedOut = take(groupedTokens * g.dim);
        Places           pieceOf{.read = take(devicePiece * g.dim)};
        pieceOf.in[0]    = take(devicePiece * g.dim);
        pieceOf.out[0]   = take(devicePiece * g.dim);
        pieceOf.out[2]   = take(devicePiece * g.dim);
        pieceOf.partials = take(devicePiece * 2 * ((g.dim + 63) / 64));
        pieceOf.exact    = true;

        // The host only has to choose the experts: a program goes from those of a block to the router of the next. None depends on what is
        // chosen, so each is recorded while the one before runs: with a sparse attention it takes longer than the experts (docs/adr/0137).
        struct Due {
            Block*      block = nullptr;
            const Move* move  = nullptr;
        };
        struct Section {
            compute::Program                         program;
            std::deque<std::pair<Block*, Attending>> attending;
            Block*                                   routed = nullptr;   // whose router ends it; none: the end of the blocks
        };
        const auto routes = [](const Due& d) { return d.move->kind == Move::Kind::compute && d.block->sublayers[d.move->sublayer].kind == Sublayer::Kind::routedExperts; };
        std::vector<Due> all;
        for (Block& b : blocks)
            for (const Move& move : b.movesInTurn) all.push_back({&b, &move});
        Scored scored[2];   // of the block whose experts are computed, and of the next
        for (Scored& of : scored) of.logits.resize(count * g.experts);
        std::size_t next = 0, turn = 0;   // of `all`, and of `scored`: where the next section begins and leaves what its router says
        if (drafter && drafter->onDevice && !fed.empty()) drafterCommit(chunk[0], drafter->hidden.data());   // by a program of its own, before any other is recorded
        const auto section     = [&] {
            Section             made;
            compute::Program&   program = made.program;
            const std::size_t   from    = next;
            while (next < all.size() && !routes(all[next])) ++next;
            // The router reads what the block does before its mixer: it goes first, and the host chooses the experts while the device computes the
            // mixer (docs/adr/0159). `due` is what comes before the router, `beside` the rest: what the mixer reads is of the piece, and goes with it.
            std::vector<Due> due(all.begin() + static_cast<std::ptrdiff_t>(from), all.begin() + static_cast<std::ptrdiff_t>(next)), beside;
            if (next < all.size()) {
                const Block* const routed = all[next].block;
                const auto         reads  = [&](const Due& d) { return d.block == routed && d.move->kind == Move::Kind::read; };
                const auto         itsOwn = std::ranges::find_if(due, [&](const Due& d) { return reads(d) && routed->sublayers[d.move->sublayer].kind == Sublayer::Kind::routedExperts; });
                if (itsOwn != due.end()) {
                    beside.assign(itsOwn + 1, due.end());
                    due.erase(itsOwn + 1, due.end());
                    const auto others = std::ranges::find_if(due, reads);   // up to its own: the reads of the same streams
                    beside.insert(beside.begin(), others, due.end() - 1);
                    due.erase(others, due.end() - 1);
                }
            }
            std::optional<Part> marked;
            const auto          mark = [&](Part part) {
                if (marked != part) program.mark(part);
                marked = part;
            };
            mark(residualPart);
            const auto pieces = [&](std::span<const Due> some, bool begins) {
                for (std::size_t first = 0; first < count; first += devicePiece) {
                    const std::size_t n      = std::min(devicePiece, count - first);
                    Places            places = pieceOf;
                    places.n                 = u(n);
                    places.streams           = streamsAt + u(first * width);
                    places.in[1]             = routedIn + u(first * g.dim);
                    places.in[2]             = sharedIn + u(first * g.dim);
                    places.out[1]            = routedOut + u(first * g.dim);
                    if (begins) {   // every stream begins with the embedding
                        program.upload(rows + first * g.dim, deviceScratch, u(n * g.dim));
                        for (std::size_t s = 0; s < streams; ++s) program.copyRows(deviceScratch, places.streams + u(s * g.dim), u(g.dim), u(n), u(g.dim), u(width));
                    }
                    for (const auto& [block, move] : some) {
                        mark(move->kind != Move::Kind::compute ? residualPart : partOf(block->sublayers[move->sublayer].kind));
                        appendMove(program, *block, *move, places, [&](std::size_t s) {
                            switch (block->sublayers[s].kind) {
                            case Sublayer::Kind::linearAttention: return appendMixer(program, *block, n, places.in[s], places.out[s], deviceScratch, std::nullopt, count);
                            case Sublayer::Kind::sparseAttention: return appendAttention(program, *block, n, places.in[s], places.out[s], deviceScratch, made.attending.emplace_back(block, Attending{}).second, first);
                            case Sublayer::Kind::feedForward: return appendFeedForward(program, *block, u(n), places.in[s], places.out[s], deviceScratch);
                            case Sublayer::Kind::routedExperts: return;   // apart
                            }
                        });
                    }
                }
            };
            pieces(due, from == 0);
            if (next < all.size()) {
                made.routed = all[next++].block;
                mark(routedPart);
                appendRouting(program, *made.routed, count, routedIn, scored[turn].logits.data(), nullptr, [&] {
                    program.milestone();
                    pieces(beside, false);
                    mark(routedPart);
                });
                turn = 1 - turn;
                return made;
            }
            // Nothing but the drafter reads the streams of a prompt: where it is on the device, they stay there.
            program.mark(residualPart);
            if (drafter && drafter->onDevice) appendDrafterRows(program, count, streamsAt, rows + g.dim, made.attending);   // each with the token that follows
            else if (drafter) program.download(streamsAt, state, u(count * width));
            return made;
        };
        // Stopped or failed, it leaves no copy reading the arena, which the host may write once it returns.
        struct Copies {
            compute::Device& device;
            ~Copies() {
                try {
                    device.awaitExperts();
                }
                catch (...) {   // the device is lost: it reads nothing more, and what is asked of it next says so
                }
            }
        } const copies{*device};
        constexpr std::uint32_t place   = promptPlace;
        Section                 running = section();
        auto                    sent    = device->submit(running.program);
        if (running.routed != nullptr) bringAhead(*running.routed, count);
        while (true) {
            std::optional<Section> following;
            if (running.routed != nullptr) {
                following = section();
                device->prepare(std::move(following->program), place);
            }
            const std::function<void()> before = [&] { countParts(waitFor(sent)); };
            const std::function<void()> begun  = [&] {
                for (auto& [block, run] : running.attending) finishAttention(*block, run);
            };
            if (running.routed == nullptr) {
                before();
                begun();
                break;
            }
            {
                const auto wait = probe.wait(timeline::Queue::deviceCompute);
                device->waitMilestone(sent);
            }
            if (stopPrompt && stopPrompt()) {
                before();
                begun();
                return false;
            }
            {
                const std::size_t           said = following->routed != nullptr ? turn : 1 - turn;   // `turn` has moved on once for each router recorded
                const Block* const          then = following->routed;
                const std::function<void()> over = [&] {
                    if (then != nullptr) bringAhead(*then, count);
                };
                const auto     span = probe.part(timeline::Segment::routedExperts, static_cast<std::int32_t>(running.routed - blocks.data()));
                const InMemory there{&scored[said], routedOut, over, before, begun};
                routedExpertsGrouped(*running.routed, count, nullptr, nullptr, 0, &there);
            }
            running = std::move(*following);
            sent    = device->submitPrepared(place);
        }
        return true;
    }

    void NemoChonk::runBlock(Block& b, std::int32_t layer, Walk& walk) {
        const std::size_t row = walk.count * g.dim, width = b.drafter ? g.dim : streams * g.dim;
        const auto        inputOf  = [&](std::size_t s) { return walk.inputs.data() + s * row; };
        const auto        outputOf = [&](std::size_t s) { return walk.outputs.data() + s * row; };
        // The time of each kind, and the residual apart from the sublayers it feeds. The drafter's is counted whole by who runs it.
        const auto timed = [&](double& seconds, timeline::Segment segment, const auto& work) {
            if (b.drafter) return work();
            const Timer timer(seconds);
            const auto  span = probe.part(segment, layer);
            work();
        };
        const auto timedAs = [&](Sublayer::Kind kind, const auto& work) {
            switch (kind) {
            case Sublayer::Kind::linearAttention: return timed(counters.linearAttentionSeconds, timeline::Segment::linearAttention, work);
            case Sublayer::Kind::sparseAttention: return timed(counters.sparseAttentionSeconds, timeline::Segment::sparseAttention, work);
            case Sublayer::Kind::routedExperts: return timed(counters.routedExpertSeconds, timeline::Segment::routedExperts, work);
            case Sublayer::Kind::feedForward: return timed(counters.sharedExpertSeconds, timeline::Segment::sharedExpert, work);
            }
        };
        std::size_t writes = 0;
        const auto  readDue = [&](std::size_t t) {   // what the sublayers read once `writes` updates are in the residual
            for (std::size_t s = 0; s < b.sublayers.size(); ++s)
                if (const Sublayer& sublayer = b.sublayers[s]; sublayer.after == writes && !takesStreams(b, sublayer)) {
                    const float* from = walk.state + t * width;
                    if (b.drafter) kernels::rmsNorm(from, sublayer.read.gain, g.dim, g.normEpsilon, inputOf(s) + t * g.dim);
                    else readNorm(from, sublayer.read.factors, sublayer.read.gain, inputOf(s) + t * g.dim);
                }
        };
        timed(counters.residualSeconds, timeline::Segment::residual, [&] {
            kernels::parallelFor(walk.count, 8, [&](std::size_t begin, std::size_t end) {
                for (std::size_t t = begin; t < end; ++t) readDue(t);
            });
        });
        // The router reads the input of the block, not what the mixer makes of it: the experts can start before the mixer.
        if (walk.count == 1 && helper && !b.drafter && !groupedPrompt)
            for (std::size_t s = 0; s < b.sublayers.size(); ++s)
                if (b.sublayers[s].kind == Sublayer::Kind::routedExperts) timedAs(b.sublayers[s].kind, [&] { beginExperts(b, inputOf(s), walk.routed.emplace(), true); });
        walk.joined = walk.pending = nullptr;
        for (std::size_t s = 0; s < b.sublayers.size(); ++s) {
            const Sublayer& sublayer = b.sublayers[s];
            timedAs(sublayer.kind, [&] { runSublayer(b, sublayer, inputOf(s), outputOf(s), walk); });
            if (!sublayer.write) {
                walk.joined = outputOf(s);
                continue;
            }
            walk.joined = nullptr;
            ++writes;
            if (takesStreams(b, sublayer)) continue;   // its program wrote both updates
            const auto next = std::find_if(b.sublayers.begin() + static_cast<std::ptrdiff_t>(s) + 1, b.sublayers.end(), [](const Sublayer& after) { return after.write.has_value(); });
            if (next != b.sublayers.end() && takesStreams(b, *next)) {
                walk.pending = outputOf(s);
                continue;
            }
            timed(counters.residualSeconds, timeline::Segment::residual, [&] {
                kernels::parallelFor(walk.count, 8, [&](std::size_t begin, std::size_t end) {
                    for (std::size_t t = begin; t < end; ++t) {
                        if (b.drafter) addUpdate(outputOf(s) + t * g.dim, next == b.sublayers.end(), walk.state + t * width);
                        else write(*sublayer.write, outputOf(s) + t * g.dim, walk.state + t * width);
                        readDue(t);
                    }
                });
            });
        }
        walk.routed.reset();   // and what it holds of the arena
    }

    void NemoChonk::addUpdate(const float* update, bool last, float* stream) const {
        for (std::size_t i = 0; i < g.dim; ++i) stream[i] = last ? stream[i] + roundBf16(update[i]) : roundBf16(stream[i] + update[i]);
    }

    void NemoChonk::runSublayer(Block& b, const Sublayer& sublayer, const float* in, float* out, Walk& walk) {
        const std::size_t count = walk.count;
        const bool        one   = count == 1;
        switch (sublayer.kind) {
        case Sublayer::Kind::linearAttention:
            if (one) linearAttention(b, in, out);
            else linearAttentionChunk(b, count, in, out, walk.journaled ? &journal.recurrent : nullptr, walk.journalOffset);
            if (!b.onDevice) walk.journalOffset += stateSize(b);
            return;
        case Sublayer::Kind::sparseAttention:
            if (one) sparseAttention(b, in, out);
            else sparseAttentionChunk(b, count, in, out);
            return;
        case Sublayer::Kind::routedExperts:
            if (!b.drafter && groupedPrompt) {
                for (std::size_t first = 0; first < count; first += groupedTokens) routedExpertsGrouped(b, std::min(groupedTokens, count - first), in + first * g.dim, out + first * g.dim, first);
                return;
            }
            if (!one) return routedExpertsChunk(b, count, in, out);
            if (!walk.routed) beginExperts(b, in, walk.routed.emplace(), false);
            {
                scratch::Arena::Frame frame(temporaries);
                const auto            mixed = frame.floats(g.latent);
                endExperts(b, *walk.routed, mixed.data());
                linear(b.up, mixed.data(), out);
            }
            return;
        case Sublayer::Kind::feedForward:
            if (b.feedForwardOnDevice) return feedForwardSublayerOnDevice(b, count, walk.state, walk.pending, walk.joined);
            if (one) feedForward(b.w1, b.w2, in, out);
            else feedForwardChunk(b.w1, b.w2, count, in, out);
            for (std::size_t k = 0; walk.joined != nullptr && k < count * g.dim; ++k) out[k] += walk.joined[k];
            return;
        }
    }

    bool NemoChonk::forwardChunk(std::span<const std::int32_t> chunk, std::vector<std::vector<float>>* logitsOut) {
        const std::size_t count = chunk.size();
        if (fed.size() + count > g.maxPositions) throw std::runtime_error("the context window of " + std::to_string(g.maxPositions) + " tokens is full");
        for (const auto token : chunk) (void)embeddingOf(token);
        makeRowsFor(count);
        nothingToTakeBack();
        if (logitsOut != nullptr && count > 1) {
            std::size_t size = 0;   // of the blocks on the host: those on the device keep theirs there
            for (const auto& b : blocks)
                if (b.recurrent() && !b.onDevice) size += stateSize(b);
            if (journal.recurrent.size() < count - 1) journal.recurrent.resize(count - 1);
            for (auto& state : journal.recurrent) state.resize(size);
            // Beyond the stores the budget reserved, the states of the device go through the host rather than take more VRAM.
            journal.onHost = mixersOnDevice > 0 && count - 1 > journalStores.size();
            if (journal.onHost) {
                if (journal.device.size() < count - 1) journal.device.resize(count - 1);
                for (auto& state : journal.device) state.resize(deviceStateSize);
            }
        }
        const struct Ahead {   // also when the chunk is stopped or throws: the arena has its places back
            NemoChonk& engine;
            ~Ahead() {
                engine.nextKeys.clear();
                engine.nextRead = {};
            }
        } ahead{*this};
        readsAhead               = std::clamp(count / 8, leastReadsAhead, mostReadsAhead / 2);   // the more tokens, the surer the guesses
        const auto part          = probe.part(timeline::Segment::chunk, timeline::noLayer, fed.size());
        midToken                 = true;
        allowance.assign(count, 24);   // experts that may replace cached ones while each token is computed
        replacementsLeft         = 24;
        routing                  = fed.size();
        // Tokens whose logits are wanted are few (multi-token prediction): each goes in its own program when no expert can stop
        // it, with the arithmetic of forward(). Otherwise they go layer by layer like a prompt, the experts that the CPU computes
        // read once for all of them: a program per token stops at almost every layer, and a pass cost more than its tokens.
        const bool together = logitsOut != nullptr && passOnDevicePossible(count);
        const bool prompted = logitsOut == nullptr && promptOnDevicePossible(count);
        if (logitsOut != nullptr && !together && wholeTokenOnDevice(count) && deviceHoldsEveryExpert()) {
            logitsOut->resize(count);
            if (drafter) journal.hidden.resize(count);
            for (std::size_t t = 0; t < count; ++t) {
                replacementsLeft = 24;
                (*logitsOut)[t]  = *readToken(chunk[t], true, t, count);
                if (drafter) journal.hidden[t] = drafter->hidden;
            }
            journal.tokens = count;
            return true;
        }
        const std::size_t   width = streams * g.dim;
        // The threads that fill them touch them first: zeros would cost a long prompt more than its embeddings.
        const bool          kept  = !prompted || (drafter && !drafter->onDevice);   // a prompt on the device makes the streams there
        const auto          state = std::make_unique_for_overwrite<float[]>(kept ? count * width : 0), rows = std::make_unique_for_overwrite<float[]>(prompted ? count * g.dim : 0);
        kernels::parallelFor(count, 8, [&](std::size_t begin, std::size_t end) {
            for (std::size_t t = begin; t < end; ++t) {
                const std::uint16_t* row = embeddingOf(chunk[t]);
                for (std::size_t s = 0; s < (prompted ? 1 : streams); ++s)
                    for (std::size_t i = 0; i < g.dim; ++i) (prompted ? rows[t * g.dim + i] : state[t * width + s * g.dim + i]) = bf16ToFloat(row[i]);
            }
        });
        if (insight) showTokens(chunk);
        std::vector<float> read;   // of each token, by the head and the drafter
        const auto         readAll = [&](const float* from) {
            read.resize(count * g.dim);
            kernels::parallelFor(count, 8, [&](std::size_t begin, std::size_t end) {
                for (std::size_t t = begin; t < end; ++t) readOut(from + t * width, read.data() + t * g.dim);
            });
        };
        // The head is the largest matrix, read once for all the tokens. The device computes it while the host does the accounts of the pass.
        const auto       u         = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const bool       inPass    = together && headInPass(count);
        const bool       headAhead = together && !inPass && head.onDevice.valid() && count * (g.dim + g.vocabulary) <= deviceScratchFloats;
        compute::Program heads;
        execution::Ticket headsSent;
        const auto        startHead = [&](const float* from) {
            readAll(from);
            if (!headAhead) return;
            const compute::Address outAt = deviceScratch + u(count * g.dim);
            if (logitsOut->size() < count) logitsOut->resize(count);
            heads.upload(read.data(), deviceScratch, u(read.size()));
            heads.matmat(head.onDevice, deviceScratch, outAt, u(count));
            for (std::size_t t = 0; t < count; ++t) {
                (*logitsOut)[t].resize(g.vocabulary);
                heads.download(outAt + u(t * g.vocabulary), (*logitsOut)[t].data(), u(g.vocabulary));
            }
            headsSent = device->submit(heads);
        };
        if (together) {
            if (logitsOut->size() < count) logitsOut->resize(count);
            const Group all{.count = count};
            passOnDevice(count, {&all, 1}, state.get(), startHead, *logitsOut);
            if (headAhead) {
                const Timer timer(counters.headSeconds);
                const auto  span = probe.part(timeline::Segment::head);
                waitFor(headsSent);
            }
        }
        else if (!(prompted ? promptOnDevice(chunk, rows.get(), state.get()) : layerByLayer(count, state.get(), logitsOut != nullptr))) return false;
        if (insight) insight->end();
        if (drafter && !(prompted && drafter->onDevice)) {   // its last program did it there
            if (!together) readAll(state.get());
            if (logitsOut != nullptr) journal.hidden.resize(count);
            const bool wait = together && drafter->onDevice && device->exactNorms();
            if (wait) drafterFollows(chunk, read.data());
            else if (!fed.empty()) drafterCommit(chunk[0], drafter->hidden.data());
            constexpr std::size_t atOnce = 128;   // of the others, each with the hidden state before it: they are the whole of a prompt
            std::vector<float>    joined(std::min(atOnce, count) * 2 * g.dim);
            for (std::size_t from = 1; from < count && !wait; from += atOnce) {
                const std::size_t rows = std::min(atOnce, count - from);
                kernels::parallelFor(rows, 8, [&](std::size_t begin, std::size_t end) {
                    for (std::size_t t = begin; t < end; ++t) drafterJoin(chunk[from + t], read.data() + (from + t - 1) * g.dim, joined.data() + t * 2 * g.dim);
                });
                drafterCacheRows(rows, joined.data());
            }
            for (std::size_t t = 0; logitsOut != nullptr && t < count; ++t) journal.hidden[t].assign(read.data() + t * g.dim, read.data() + (t + 1) * g.dim);
            drafter->hidden.assign(read.data() + (count - 1) * g.dim, read.data() + count * g.dim);
        }
        fed.insert(fed.end(), chunk.begin(), chunk.end());
        midToken                     = false;
        counters.attentionCacheBytes = 0;
        for (const Block* b : cachedBlocks()) counters.attentionCacheBytes += b->keys.bytes() + b->values.bytes() + b->indexKeys.bytes();
        if (logitsOut == nullptr) return true;

        journal.tokens = count;
        if (headAhead || inPass) return true;
        const Timer        timer(counters.headSeconds);
        const auto         span = probe.part(timeline::Segment::head);
        std::vector<float> all(count * g.vocabulary);
        if (!together) readAll(state.get());
        productsChunk(count, {{&head, read.data(), all.data()}});
        logitsOut->resize(count);
        for (std::size_t t = 0; t < count; ++t)
            (*logitsOut)[t].assign(all.begin() + static_cast<std::ptrdiff_t>(t * g.vocabulary), all.begin() + static_cast<std::ptrdiff_t>((t + 1) * g.vocabulary));
        return true;
    }

    std::vector<std::vector<float>> NemoChonk::forwardMany(std::span<const std::int32_t> tokensIn) {
        std::vector<std::vector<float>> after;
        if (!tokensIn.empty()) forwardChunk(tokensIn, &after);
        return after;
    }

    void NemoChonk::rollBack(std::size_t kept) {
        const std::size_t read = journal.tokens;
        if (kept == 0 || kept > read) throw std::runtime_error("only the last tokens read together can be taken back, and not all of them");
        journal.tokens = 0;
        if (kept == read) return;
        // The recurrent memories cannot step back: they are put back as they were. The attention caches only grew: cutting them
        // is enough. What the expert cache holds and how often experts were chosen are not state of the model, and stay.
        midToken = true;   // until it is done: should the device fail, the state is read again
        restoreJournal(kept - 1);
        midToken = false;
        takeBackTo(fed.size() - (read - kept), drafter ? journal.hidden[kept - 1] : std::vector<float>{});
    }

    void NemoChonk::takeBackTo(std::size_t length, const std::vector<float>& hidden) {
        fed.resize(length);
        if (insight) insight->truncate(length);
        truncateCaches(length);
        if (drafter) drafter->hidden = hidden;
        if (checkpoint.position > length) checkpoint.position = 0;
        std::erase_if(marks, [&](const Mark& m) { return m->position > length; });
        counters.attentionCacheBytes = 0;
        for (const Block* b : cachedBlocks()) counters.attentionCacheBytes += b->keys.bytes() + b->values.bytes() + b->indexKeys.bytes();
    }

    bool NemoChonk::forwardTogether(std::span<const Feeding> feedings, std::vector<std::vector<float>>& after) {
        std::size_t count = 0, apart = 0, widest = 0;
        for (std::size_t q = 0; q < feedings.size(); ++q) {
            const auto& [number, ids] = feedings[q];
            if (ids.empty() || (number != inUse && (number >= conversations.size() || !conversations[number]))) throw std::runtime_error("there is nothing to read for conversation " + std::to_string(number));
            for (std::size_t p = 0; p < q; ++p)
                if (feedings[p].conversation == number) throw std::runtime_error("a conversation reads its tokens in one piece");
            for (const auto token : ids) (void)embeddingOf(token);
            count += ids.size();
            if (number == inUse) continue;
            ++apart;
            if (!conversations[number]->store) return false;   // its state is not where a program could bring it from
        }
        if (feedings.empty() || mixersOnDevice == 0 || count > passTokens || count - feedings.size() > journalStores.size() || !headInPass(count)) return false;
        for (const auto& b : blocks)
            if (b.recurrent()) widest = std::max(widest, mixerFloats(b, count) + compute::Program::wovenFloats(static_cast<std::uint32_t>(count), static_cast<std::uint32_t>(std::max(g.dim, g.heads * g.valueDim))) + apart * stateSize(b));
        if (widest > deviceScratchFloats) return false;
        for (const auto& [number, ids] : feedings) makeRowsFor(number, ids.size());
        std::vector<Group>        groups;
        std::vector<std::int32_t> chunk;
        std::size_t               kept = 0;
        for (const auto& [number, ids] : feedings) {
            Conversation* const of = parked(number);
            if (!as(of, [&] { return !midToken && fed.size() + ids.size() <= g.maxPositions && passOnDevicePossible(count); })) return false;
            groups.push_back({.of = of, .first = chunk.size(), .count = ids.size(), .kept = kept});
            chunk.insert(chunk.end(), ids.begin(), ids.end());
            kept += ids.size() - 1;
        }

        nothingToTakeBack();
        nextRecorded   = false;
        journal.onHost = false;
        const auto part = probe.part(timeline::Segment::chunk, timeline::noLayer, fed.size());
        const auto lost = [&](bool now) {
            for (const Group& group : groups) (group.of ? group.of->midToken : midToken) = now;
        };
        lost(true);
        allowance.assign(count, 24);
        replacementsLeft = 24;
        const std::size_t  width = streams * g.dim;
        std::vector<float> state(count * width), read(count * g.dim);
        for (std::size_t t = 0; t < count; ++t) {
            const std::uint16_t* row = embeddingOf(chunk[t]);
            for (std::size_t s = 0; s < streams; ++s)
                for (std::size_t i = 0; i < g.dim; ++i) state[t * width + s * g.dim + i] = bf16ToFloat(row[i]);
        }
        if (after.size() < count) after.resize(count);
        passOnDevice(count, groups, state.data(), [&](const float* from) {
            for (std::size_t t = 0; t < count; ++t) readOut(from + t * width, read.data() + t * g.dim);
        }, after);
        journal.hidden.resize(count);
        for (std::size_t t = 0; t < count; ++t) journal.hidden[t].assign(read.data() + t * g.dim, read.data() + (t + 1) * g.dim);
        for (const Group& group : groups)
            as(group.of, [&] {
                const auto ids = std::span(chunk).subspan(group.first, group.count);
                drafterFollows(ids, read.data() + group.first * g.dim);
                drafter->hidden = journal.hidden[group.first + group.count - 1];
                fed.insert(fed.end(), ids.begin(), ids.end());
            });
        lost(false);
        sharing = groups;
        for (const auto& feeding : feedings) sharingOf.push_back(feeding.conversation);
        return true;
    }

    void NemoChonk::rollBackOf(std::size_t number, std::size_t kept) {
        const auto at = std::ranges::find(sharingOf, number);
        if (at == sharingOf.end()) throw std::runtime_error("only the last tokens read together can be taken back");
        const Group group = sharing[static_cast<std::size_t>(at - sharingOf.begin())];
        if (kept == 0 || kept > group.count) throw std::runtime_error("only the last tokens read together can be taken back, and not all of them");
        sharing.erase(sharing.begin() + (at - sharingOf.begin()));
        sharingOf.erase(at);
        if (kept == group.count) return;
        compute::StoreId& state = journalStores[group.kept + kept - 1];
        if (group.of) {
            std::swap(*group.of->store, state);   // the store of the journal is now that of the conversation
            forgetRecorded();                     // what was recorded knows them by their former part
        }
        else {
            compute::Program program;
            program.restore(state, 0, 0, static_cast<std::uint32_t>(deviceStateSize));
            midToken = true;   // until it is done: should the device fail, the state is read again
            submit(program);
            midToken = false;
        }
        as(group.of, [&] { takeBackTo(fed.size() - (group.count - kept), journal.hidden[group.first + kept - 1]); });
    }

    // --- Drafter ----------------------------------------------------------------------------------------------------

    void NemoChonk::readOut(const float* of, float* out) {
        readNorm(of, readout, finalNorm, out);
    }

    void NemoChonk::drafterJoin(std::int32_t following, const float* hidden, float* joined) {
        const std::uint16_t* row = embeddingOf(following);
        std::vector<float>   embedded(g.dim);
        for (std::size_t i = 0; i < g.dim; ++i) embedded[i] = bf16ToFloat(row[i]);
        kernels::rmsNorm(embedded.data(), drafter->embeddingNorm, g.dim, g.normEpsilon, joined);   // [embedding | hidden state]
        kernels::rmsNorm(hidden, drafter->hiddenNorm, g.dim, g.normEpsilon, joined + g.dim);
    }

    void NemoChonk::drafterInput(std::int32_t following, const float* hidden, std::vector<float>& stream, std::vector<float>& mixerInput) {
        std::vector<float> joined(2 * g.dim);
        drafterJoin(following, hidden, joined.data());
        stream.resize(g.dim);
        mixerInput.resize(g.dim);
        linear(drafter->input, joined.data(), stream.data());
        kernels::rmsNorm(stream.data(), drafter->block.sublayers.front().read.gain, g.dim, g.normEpsilon, mixerInput.data());
    }

    void NemoChonk::drafterForgetsAhead() {
        if (!std::exchange(drafter->cachedFor, std::nullopt)) return;
        Block&            b    = drafter->block;
        const std::size_t rows = b.keys.rows() - 1;
        b.keys.truncate(rows);
        b.values.truncate(rows);
        b.indexKeys.truncate(rows);
        b.deviceRows = std::min(b.deviceRows, rows);
    }

    void NemoChonk::drafterOnDevice(std::int32_t following, const float* hidden, float* out, float* logitsOut) {
        const auto u   = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const auto dim = u(g.dim), experts = u(g.experts), k = u(g.expertsPerToken), latent = u(g.latent);
        Block&     b   = drafter->block;
        std::vector<float> joined(2 * g.dim);
        drafterJoin(following, hidden, joined.data());
        compute::Address at   = deviceToken;
        const auto       take = [&](std::size_t floats) {
            const compute::Address here = at;
            at += u(floats);
            return here;
        };
        const auto joinedAt = take(2 * dim), joinedQuantAt = take(2 * dim), streamAt = take(dim), partialsAt = take((g.dim + 63) / 64), attendsAt = take(dim), attendedAt = take(dim), routesAt = take(dim), routedAt = take(dim),
                   feedsAt = take(dim), fedAt = take(dim), outAt = take(dim), routerAt = take(experts), tableAt = take(experts), chosenAt = take(3 * k), hiddenAt = take(k * g.expertHidden), outputsAt = take(k * latent),
                   latentAt = take(latent), mixedAt = take(latent), latentNormedAt = take(latent), latentQuantAt = take(latent), latentPartialsAt = take(2 * ((g.latent + 63) / 64)), expertScratchAt = take(compute::Program::routedScratch(k));
        const Sublayer &   attention = *b.find(Sublayer::Kind::sparseAttention), &routed = *b.find(Sublayer::Kind::routedExperts), &shared = *b.find(Sublayer::Kind::feedForward);
        compute::Program   program;
        Attending          attending, before;
        // The rows that wait go first, at the end of the scratch memory: what the rest of the program computes there need not wait for them.
        const std::size_t  late = drafterWaiting(), room = (late * 2 * g.dim + joinedRowFloats(late) + 3) / 4 * 4;
        if (late > 0 && (late > settings::mostRepeatTokens || 2 * room > deviceScratchFloats)) {
            drafterSettle();
            return drafterOnDevice(following, hidden, out, logitsOut);
        }
        const auto         normedBy = [&](compute::MatrixId gain, compute::Address to) { program.rmsNorm(gain, streamAt, to, partialsAt, dim, g.normEpsilon); };
        // No expert is missing, so nothing raises the flag: it lets the device take in one wave the steps that share nothing, the experts beside the
        // attention (docs/adr/0112).
        static constexpr float lowered = 0;
        program.upload(&lowered, 0, 1);
        program.stopAtFlag();
        program.upload(joined.data(), joinedAt, 2 * dim);
        program.upload(drafter->slots.data(), tableAt, experts);
        if (late > 0) {
            const auto lateAt = static_cast<compute::Address>((deviceScratch + deviceScratchFloats - room) / 4 * 4);
            program.upload(drafter->waiting.data(), lateAt, u(drafter->waiting.size()));
            appendJoinedRows(program, late, b.keys.rows(), lateAt, lateAt + u(late * 2 * g.dim), true, before);
        }
        appendLinear(program, drafter->input, joinedAt, joinedQuantAt, streamAt);
        normedBy(attention.read.onDevice, attendsAt);
        normedBy(routed.read.onDevice, routesAt);

        program.matvec(b.gate.onDevice, routesAt, routerAt);
        program.matvec(b.down.onDevice, routesAt, latentAt, true);
        if (quantize) program.fakeQuantFp8(latentAt, latentAt, latent);
        program.route(b.biases, routerAt, experts, k, g.biasOnScores, g.routedScale, tableAt, chosenAt, 0);
        program.routedProducts(chosenAt, k, latentAt, hiddenAt, outputsAt, expertScratchAt);
        program.mixExperts(chosenAt, outputsAt, k, latent, mixedAt);
        program.rmsNorm(b.latentGain, mixedAt, latentNormedAt, latentPartialsAt, latent, g.normEpsilon);
        appendLinear(program, b.up, latentNormedAt, latentQuantAt, routedAt);

        appendAttention(program, b, 1, attendsAt, attendedAt, deviceScratch, attending, late);
        program.add(attendedAt, streamAt, dim);
        program.roundBf16(streamAt, dim);
        normedBy(shared.read.onDevice, feedsAt);
        appendFeedForward(program, b, 1, feedsAt, fedAt, deviceScratch);
        program.add(routedAt, fedAt, dim);
        program.roundBf16(fedAt, dim);
        program.add(fedAt, streamAt, dim);   // the last update is not rounded again
        normedBy(drafter->lastNorm, outAt);
        program.matvec(head.onDevice, outAt, deviceScratch, false, drafter->vocabulary == g.vocabulary ? 0 : drafter->vocabulary);
        program.download(outAt, out, dim);
        program.download(deviceScratch, logitsOut, drafter->vocabulary);
        submit(program);
        if (late > 0) finishAttention(b, before);
        drafter->waiting.clear();
        finishAttention(b, attending);
    }

    void NemoChonk::drafterCommit(std::int32_t following, const float* hidden) {
        if (drafter->cachedFor == following) {   // proposing what follows this token wrote its row
            drafter->cachedFor.reset();
            return;
        }
        drafterForgetsAhead();
        drafterSettle();
        std::vector<float> joined(2 * g.dim);
        drafterJoin(following, hidden, joined.data());
        drafterCacheRows(1, joined.data());
    }

    void NemoChonk::drafterSettle() {
        if (drafter->waiting.empty()) return;
        const auto joined = std::exchange(drafter->waiting, {});
        drafterCacheRows(joined.size() / (2 * g.dim), joined.data());
    }

    void NemoChonk::drafterFollows(std::span<const std::int32_t> chunk, const float* read) {
        // The rows of a pass wait for the next proposal, which computes them in its own program, those of refused tokens left out.
        const auto waits = [&](std::int32_t following, const float* hidden) {
            drafter->waiting.resize(drafter->waiting.size() + 2 * g.dim);
            drafterJoin(following, hidden, drafter->waiting.data() + drafter->waiting.size() - 2 * g.dim);
        };
        if (!fed.empty() && drafter->cachedFor == chunk[0]) drafter->cachedFor.reset();   // proposing what follows this token wrote its row
        else if (!fed.empty()) {
            drafterForgetsAhead();
            waits(chunk[0], drafter->hidden.data());
        }
        for (std::size_t t = 1; t < chunk.size(); ++t) waits(chunk[t], read + (t - 1) * g.dim);
    }

    void NemoChonk::drafterCacheRows(std::size_t count, const float* joined) {
        Block&             b = drafter->block;
        const std::size_t  d = g.headDim, indexed = b.indexKey.rows;
        std::vector<float> stream(count * g.dim), input(count * g.dim), keys(count * d), values(count * d), indexKeys(count * indexed);
        linearChunk(drafter->input, count, joined, stream.data());
        std::vector<float> quantizedInput(input.size());
        kernels::parallelFor(count, 8, [&](std::size_t begin, std::size_t end) {
            for (std::size_t t = begin; t < end; ++t) {
                float* const row = input.data() + t * g.dim;
                kernels::rmsNorm(stream.data() + t * g.dim, b.sublayers.front().read.gain, g.dim, g.normEpsilon, row);
                std::copy_n(row, g.dim, quantizedInput.data() + t * g.dim);
                if (quantize && b.wq.scaled) kernels::fakeQuantFp8(quantizedInput.data() + t * g.dim, g.dim, 32);
            }
        });
        productsChunk(count, {{&b.wk, quantizedInput.data(), keys.data()}, {&b.wv, quantizedInput.data(), values.data()}, {&b.indexKey, input.data(), indexKeys.data()}});
        for (auto* v : {&keys, &values, &indexKeys})
            for (auto& e : *v) e = roundBf16(e);
        for (std::size_t t = 0; t < count; ++t) cacheAttention(b, keys.data() + t * d, values.data() + t * d, indexKeys.data() + t * indexed);
    }

    std::size_t NemoChonk::joinedRowFloats(std::size_t rows) const {
        const std::size_t partials = 2 * ((std::max(g.dim, g.indexDim) + 63) / 64);
        return rows * (g.dim + 2 * g.headDim + 2 * g.indexDim + partials) + compute::Program::wovenFloats(static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(2 * g.dim));
    }

    void NemoChonk::appendJoinedRows(compute::Program& program, std::size_t rows, std::size_t base, compute::Address joinedAt, compute::Address scratch, bool stale, Attending& run) {
        const auto       u   = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const auto       n   = u(rows), dim = u(g.dim), d = u(g.headDim), indexDim = u(g.indexDim), partials = 2 * u((std::max(g.dim, g.indexDim) + 63) / 64);
        Block&           b   = drafter->block;
        const Sublayer&  sublayer = *b.find(Sublayer::Kind::sparseAttention);
        compute::Address at  = scratch;
        const auto       take = [&](std::size_t size) {
            const compute::Address here = at;
            at += u(size);
            return here;
        };
        const auto inputAt = take(n * dim), keyAt = take(n * d), valueAt = take(n * d), indexKeyAt = take(n * indexDim), normedAt = take(n * indexDim), partialsAt = take(n * partials), wovenAt = at;
        if (drafter->input.scaled && quantize) program.fakeQuantFp8(joinedAt, joinedAt, n * 2 * dim);
        program.matmat(drafter->input.onDevice, joinedAt, inputAt, n, 0, 0, wovenAt, true, readingPrompt);
        for (std::uint32_t t = 0; t < n; ++t) program.rmsNorm(sublayer.read.onDevice, inputAt + t * dim, inputAt + t * dim, partialsAt + t * partials, dim, g.normEpsilon, true);   // with the bits of the host
        program.abreast(n);
        program.matmat(b.indexKey.onDevice, inputAt, indexKeyAt, n, 0, 0, wovenAt, true, readingPrompt);
        if (b.wq.scaled && quantize) program.fakeQuantFp8(inputAt, inputAt, n * dim);
        program.matmat(b.wk.onDevice, inputAt, keyAt, n, 0, 0, wovenAt, true, readingPrompt);
        program.matmat(b.wv.onDevice, inputAt, valueAt, n, 0, 0, wovenAt, true, readingPrompt);
        for (std::uint32_t t = 0; t < n; ++t) program.layerNorm(b.indexKeyNorm, indexKeyAt + t * indexDim, normedAt + t * indexDim, partialsAt + t * partials, indexDim, g.indexEpsilon);
        program.abreast(n);
        run.base  = base;
        run.count = run.first = rows;   // none selects: nobody asks what the drafter would propose there
        if (stale) appendStaleRows(program, b, run);
        appendRows(program, b, run, {keyAt, valueAt, normedAt});
        downloadRows(program, b, run);
    }

    void NemoChonk::appendDrafterRows(compute::Program& program, std::size_t count, compute::Address streamsAt, const float* embedded, std::deque<std::pair<Block*, Attending>>& runs) {
        const auto        u        = [](std::size_t v) { return static_cast<std::uint32_t>(v); };
        const auto        dim      = u(g.dim), partials = 2 * u((std::max(g.dim, g.indexDim) + 63) / 64);
        Block&            b        = drafter->block;
        // What a token takes of the working memory, the widest input woven for the tiles of matmat included.
        const auto        floats   = [&](std::size_t n) { return n * (4 * g.dim + partials) + joinedRowFloats(n); };
        std::size_t       piece    = devicePiece;
        while (piece > 1 && floats(piece) > deviceScratchFloats) piece /= 2;
        for (std::size_t first = 0; first < count; first += piece) {
            const auto       n = u(std::min(piece, count - first)), rows = u(std::min<std::size_t>(n, count - 1 - first));   // no token follows the last
            compute::Address at   = deviceScratch;
            const auto       take = [&](std::size_t size) {
                const compute::Address here = at;
                at += u(size);
                return here;
            };
            const auto hiddenAt = take(n * dim), embeddedAt = take(n * dim), joinedAt = take(n * 2 * dim), partialsAt = take(n * partials), rowsAt = at;
            const auto normed = [&](compute::MatrixId gain, std::uint32_t tokens, compute::Address from, compute::Address to, std::uint32_t stride) {   // with the bits of the host
                for (std::uint32_t t = 0; t < tokens; ++t) program.rmsNorm(gain, from + t * dim, to + t * stride, partialsAt + t * partials, dim, g.normEpsilon, true);
                program.abreast(tokens);
            };
            for (std::uint32_t t = 0; t < n; ++t) program.mixStreams(streamsAt + u((first + t) * streams * g.dim), readout, hiddenAt + t * dim, dim);
            program.abreast(n);
            normed(drafter->readoutGain, n, hiddenAt, hiddenAt, dim);
            if (first + n == count) program.download(hiddenAt + (n - 1) * dim, drafter->hidden.data(), dim);
            if (rows == 0) continue;
            program.upload(embedded + first * g.dim, embeddedAt, rows * dim);
            normed(drafter->embeddingGain, rows, embeddedAt, joinedAt, 2 * dim);   // [embedding | hidden state]
            normed(drafter->hiddenGain, rows, hiddenAt, joinedAt + dim, 2 * dim);
            appendJoinedRows(program, rows, b.keys.rows() + first, joinedAt, rowsAt, first == 0, runs.emplace_back(&b, Attending{}).second);
        }
    }

    void NemoChonk::drafterPass(std::int32_t following, const float* hidden, float* out) {
        std::vector<float> stream, mixerInput;
        drafterInput(following, hidden, stream, mixerInput);
        Walk walk(*this, 1, stream.data(), false);
        runBlock(drafter->block, timeline::noLayer, walk);
        kernels::rmsNorm(stream.data(), drafter->norm, g.dim, g.normEpsilon, out);
    }

    // Measured on Mistral 5 Nano (docs/adr/0111, 0148): below the first, a proposal is refused too often to pay for its place in the pass; below
    // the second, the next one is not worth computing.
    constexpr double worthJudging = 0.5, worthFollowing = 0.9;

    void NemoChonk::propose(std::int32_t next, std::size_t count, bool likelyOnly, const SamplingOptions& options, std::mt19937_64& random, std::vector<std::int32_t>& chunk, std::vector<Distribution>& from) {
        const auto         part   = probe.part(timeline::Segment::draft, timeline::noLayer, fed.size());
        std::vector<float> hidden = drafter->hidden, out(g.dim);
        drafterForgetsAhead();
        Block&             b      = drafter->block;
        const std::size_t  rows   = b.keys.rows() + drafterWaiting();
        std::int32_t       token  = next;
        std::size_t        made   = 0;
        double             sure   = 1;   // that the trunk chooses every token so far
        for (std::size_t i = 0; i < count; ++i) {
            const bool byProgram = drafter->onDevice && !drafter->slots.empty() && b.keys.rows() + drafterWaiting() < rowsHere.room;
            draftLogits.resize(byProgram ? drafter->vocabulary : g.vocabulary);
            if (byProgram) drafterOnDevice(token, hidden.data(), out.data(), draftLogits.data());
            else {
                drafterSettle();
                drafterPass(token, hidden.data(), out.data());
                products({{&head, out.data(), draftLogits.data()}});
            }
            // Decided before the draw, on what the drafter knows alone: what is drawn of the trunk keeps its distribution.
            if (likelyOnly) sure *= likelihoodOfBest(draftLogits);
            if (sure < worthJudging) break;
            auto proposed = distribution(draftLogits, options);
            token         = draw(proposed, random);
            chunk.push_back(token);
            from.push_back(std::move(proposed));
            ++made;
            if (sure < worthFollowing) break;
            hidden = out;   // the drafter feeds itself at the positions the trunk has not reached
        }
        if (b.keys.rows() <= rows) return;   // nothing proposed: rows may still wait
        // The first row it cached rests on `next`, and stays for it. The others rest on proposals: their positions are written again once the
        // trunk has been there.
        b.keys.truncate(rows + 1);
        b.values.truncate(rows + 1);
        b.indexKeys.truncate(rows + 1);
        b.deviceRows       = std::min(b.deviceRows, rows + 1);
        drafter->cachedFor = next;
        if (made > 0 && options.reviseDraft && options.temperature <= 0) {
            std::vector<std::int32_t> revised(chunk.end() - static_cast<std::ptrdiff_t>(made), chunk.end());
            options.reviseDraft(revised);
            for (std::size_t i = 0; i < made && i < revised.size(); ++i) {
                chunk[chunk.size() - made + i]       = revised[i];
                from[from.size() - made + i].candidates = {{1.0F, revised[i]}};
            }
        }
    }

    std::vector<std::int32_t> NemoChonk::draft(std::int32_t next) {
        if (!drafter || fed.empty()) return {};
        if (next < 0 || static_cast<std::size_t>(next) >= g.vocabulary) throw std::runtime_error("token id out of range");
        SamplingOptions greedy;
        greedy.temperature = 0;
        std::mt19937_64           unused;
        std::vector<std::int32_t> chunk;
        std::vector<Distribution> from;
        propose(next, std::min<std::size_t>(draftDepth, g.maxPositions - fed.size()), false, greedy, unused, chunk, from);
        return chunk;
    }

    /// Feeds the prompt from `from`: in chunks, except the last token (alone, for its logits, after the checkpoint of the turn) and
    /// the tokens around the end of the prefix every conversation of a client starts with (the system prompt, the tools, the settings:
    /// everything before the first [INST]), where the state is kept. Stops early when the request is cancelled; `done` is how many
    /// tokens of the prompt the state holds.
    void NemoChonk::feedPrompt(const std::vector<std::int32_t>& prompt, std::size_t from, const SamplingOptions& options, const std::vector<float>*& next, std::size_t& done,
                               const std::function<void()>& between) {
        const std::size_t n        = prompt.size();
        const auto        inst     = tokens->control("[INST]");
        std::size_t       boundary = 0;
        for (std::size_t i = 0; i < n && inst >= 0; ++i)
            if (prompt[i] == inst) {
                boundary = i;
                break;
            }
        if (boundary < 16 || boundary + 1 >= n) boundary = 0;   // too short to be worth keeping, or nothing follows it
        done = from;
        const struct Reading {   // also when a chunk throws
            NemoChonk& engine;
            ~Reading() {
                engine.readingPrompt = engine.groupedPrompt = engine.promptTokens = false;
                engine.stopPrompt                           = {};
                engine.lendAhead(0);
            }
        } reading{*this};
        promptTokens = true;
        // Short prompts too: where the link beats the processor for the experts of one token, it does for those that several share.
        const bool                              byGroups = groups();
        std::vector<std::vector<std::uint32_t>> asked;    // of the experts, before this prompt
        std::vector<float>                      before;   // the recurrent state at the start of a chunk
        if (byGroups) asked = usage;
        if (byGroups && promptRoom != 0 && from + 1 < n) lendAhead(std::min(chunkOfPrompt(byGroups), n - 1 - from));
        while (done < n) {
            if (between) {   // what goes on beside is no prompt; before the first piece too, for a token chosen just now to leave
                readingPrompt = groupedPrompt = promptTokens = false;
                stopPrompt                                   = {};
                between();
                promptTokens = true;
            }
            readingPrompt = device && device->reorderedProducts() && done + 1 < n;
            groupedPrompt = byGroups && done + 1 < n;
            if (options.cancelled && options.cancelled()) return;
            if (boundary != 0 && done == boundary) takeSnapshot(prompt, boundary);
            if (done + 1 == n) {
                lendAhead(0);
                if (byGroups) admitPrompt(asked, done - from);
                // The next turn starts with this prompt, but not with what follows: the chat format drops the reasoning
                // from the history. Saved before the last token, so that the same prompt can also be answered again.
                saveCheckpoint();
                next = forward(prompt[done], true);
                ++done;
                continue;
            }
            // A caller may ask more than the settings offer: the temporaries of a chunk grow with it.
            std::size_t end = std::min<std::size_t>(done + std::clamp<std::size_t>(chunkOfPrompt(byGroups), 1, settings::maxPromptChunk), n - 1);
            if (byGroups && promptChunk == 0 && n - 1 - done <= groupedTokens) end = n - 1;   // a few tokens alone cost as much as many
            // What would remain after a piece goes with it when it is short: it would fetch nearly as many experts as a whole one.
            if (between && end - done > pieceBeside + pieceBeside / 4) end = done + pieceBeside;
            if (boundary > done) end = std::min(end, boundary);
            const std::span<const std::int32_t> chunk(prompt.data() + done, end - done);
            const double                        began = util::seconds();
            if (markBytes > 0 && done >= leastKept + std::max(checkpoint.position, marks.empty() ? 0 : marks.back()->position)) {
                auto mark = std::make_shared<Checkpoint>();
                copyRecurrent(mark->recurrent);
                mark->position = done;
                if (drafter) mark->hidden = drafter->hidden;
                remember(std::move(mark));
            }
            if (chunk.size() == 1 && !readingPrompt && !byGroups) next = forward(prompt[done], false);   // a token alone in its chunk still goes through the products of a prompt
            else if (chunk.size() > settings::usualPromptChunk && options.cancelled) {
                // Seconds of work: a request to stop does not wait for its end, and leaves the state where the chunk found it.
                const Mark marked = !marks.empty() && marks.back()->position == done ? marks.back() : nullptr;
                if (!marked) copyRecurrent(before);
                stopPrompt = options.cancelled;
                if (!forwardChunk(chunk)) {
                    restoreRecurrent(marked ? marked->recurrent.data() : before.data());
                    truncateCaches(fed.size());
                    midToken = false;
                    return;
                }
                stopPrompt = {};
            }
            else forwardChunk(chunk);
            if (between) timePiece(chunk.size(), util::seconds() - began);
            done = end;
        }
    }

    void NemoChonk::timePiece(std::size_t tokens, double seconds) {
        // A short piece, at the end of a prompt, tells little of a whole one: part of its time does not depend on its tokens.
        if (pieceAsked || tokens * 2 < std::min(pieceBeside, chunkOfPrompt(groups())) || seconds <= 0) return;
        // One step at a time, and up only with room to spare: much of the time of a piece goes to the experts it fetches, whatever its tokens.
        if (seconds > pauseBeside) pieceBeside = std::max(leastBeside, pieceBeside / 2);
        else if (seconds * 2.5 < pauseBeside) pieceBeside = std::min<std::size_t>(pieceBeside * 2, settings::maxPromptChunk);
    }

    // --- Images -----------------------------------------------------------------------------------------------------

    const std::uint16_t* NemoChonk::embeddingOf(std::int32_t token) const {
        if (token >= 0 && static_cast<std::size_t>(token) < g.vocabulary) return embedding + static_cast<std::size_t>(token) * g.dim;
        if (const auto* row = gallery ? gallery->row(token) : nullptr) return row;
        throw std::runtime_error("token id out of range");
    }

    bool NemoChonk::showImages(std::vector<std::int32_t>& prompt, const std::vector<std::shared_ptr<const image::Picture>>& pictures, const std::function<bool()>& cancelled) {
        if (!gallery) {
            const vision::Config config = vision::configOf(visionParameters);
            if (config.textDim != g.dim) throw std::runtime_error("the vision encoder is not made for this trunk");
            vision::Tower tower(config, [this](const std::string& name, const std::vector<std::uint64_t>& shape) {
                const auto& t = tensor(name);
                if (t.dtype != model::DType::bf16 || t.shape != shape) throw std::runtime_error("unexpected shape or type for " + name);
                return reinterpret_cast<const std::uint16_t*>(view(t, 2));
            });
            gallery.emplace(std::move(tower), *tokens->tiling(), static_cast<std::int32_t>(g.vocabulary), device ? vision::acceleratorOf(*device) : vision::Accelerator{});
        }
        return gallery->place(prompt, tokens->control("[IMG]"), pictures, [&] { return !cancelled || !cancelled(); });
    }

    // --- Generation -------------------------------------------------------------------------------------------------

    Stats NemoChonk::generate(const std::vector<ChatMessage>& messages, const SamplingOptions& options, const std::function<bool(const TokenEvent&)>& onToken) {
        Request request{.messages = messages, .options = options, .onToken = onToken, .apart = true, .prompt = {}};
        Answer  answer(request);
        answer.conversation = inUse;
        struct Reaching {   // forwardMany() wants every score
            std::optional<float>& reach;
            ~Reaching() { reach.reset(); }
        } const reaching{reach};
        if (begin(answer, {})) {
            settle(answer);
            while (advance(answer)) {}
        }
        conclude(answer);
        return withMemory(counters);
    }

    bool NemoChonk::begin(Answer& answer, const std::function<void()>& between) {
        const SamplingOptions& options = answer.request->options;
        std::vector<std::shared_ptr<const image::Picture>> pictures;
        auto                      prompt = tokens->encodeChat(answer.request->messages, options.reasoningEffort, options.tools, &pictures);
        if (!pictures.empty() && !seesImages) throw std::runtime_error("the model does not accept images");
        if (prompt.size() > g.maxPositions) throw std::runtime_error("the prompt has " + std::to_string(prompt.size()) + " tokens, more than the context window of " + std::to_string(g.maxPositions));
        const double              start  = util::seconds();
        const auto encodeImages = [&] {
            const auto part = probe.part(timeline::Segment::vision, timeline::noLayer, 0);
            return showImages(prompt, pictures, options.cancelled);
        };
        if (!pictures.empty() && !encodeImages()) {
            resetCounters();
            counters.stopReason = "cancelled";
            return false;
        }
        if (!between) fillDevice(options.cancelled);
        const std::size_t         reused = resume(prompt, std::uint64_t{options.keptMiB} << 20);
        const std::vector<float>* next   = nullptr;
        std::size_t               done   = reused;
        {
            const PromptThreads threads(options.promptThreads);
            feedPrompt(prompt, reused, options, next, done, between);
        }
        counters.promptTokens  = static_cast<std::uint32_t>(done);
        counters.reusedTokens  = static_cast<std::uint32_t>(reused);
        counters.promptSeconds = util::seconds() - start;
        if (done < prompt.size()) {   // cancelled while the prompt was read
            counters.stopReason = "cancelled";
            return false;
        }

        answer.random.seed(seedOf(options));
        answer.reply.emplace(*tokens, options, counters, answer.request->onToken);
        if (options.maxTokens == 0 || answer.reply->cancelled()) return false;
        answer.id = draw(distribution(*next, options), answer.random);
        return true;
    }

    void NemoChonk::settle(Answer& answer) {
        const SamplingOptions& options = answer.request->options;
        // Each proposal that the CPU has to judge costs the experts of a whole token, refused or not: beside a device that holds
        // only part of them, one proposal at a time, the one most often right, is what pays (ADR 0025). A device that reads the
        // others itself judges several in one program, but only those likely to be right pay for their experts (ADR 0111).
        answer.partial   = device && !deviceHoldsEveryExpert();
        answer.byProgram = answer.partial && passOnDevicePossible(2);
        answer.depth     = answer.partial && !answer.byProgram ? std::min<std::size_t>(draftDepth, 1) : draftDepth;
        passesAhead      = answer.byProgram && options.draftTokens > 0 ? 1 + std::min<std::size_t>(options.draftTokens, answer.depth) : 0;
        reach            = options.wholeScores ? std::nullopt : reachOf(options);
    }

    bool NemoChonk::advance(Answer& answer) {
        const SamplingOptions&    options    = answer.request->options;
        Reply&                    reply      = *answer.reply;
        std::mt19937_64&          random     = answer.random;
        std::int32_t&             id         = answer.id;
        const bool                byProgram  = answer.byProgram, likelyOnly = byProgram && !options.draftUnlikely;
        const std::size_t         depth      = answer.depth;
        const std::vector<float>* next       = nullptr;
        if (!reply.emit(id) || fed.size() >= g.maxPositions) return false;   // the window is full: a length stop
        fillBeside(besideAnswer);
        // The drafter proposes what follows `id`; the trunk reads `id` and the proposals in one pass, and judges them.
        const std::size_t wanted = std::min<std::size_t>({drafter ? options.draftTokens : 0U, depth, options.maxTokens - counters.generatedTokens,
                                                          g.maxPositions - fed.size() - 1});
        if (wanted == 0) {
            next = forward(id, true);
            if (reply.cancelled()) return false;
            id = draw(distribution(*next, options), random);
            return true;
        }
        std::vector<std::int32_t> chunk{id};
        std::vector<Distribution> drafts;
        bool                      copied = false;   // from an earlier passage
        longAhead                        = 0;
        {
            const Timer timer(counters.draftSeconds);
            if (options.draftRepeats && !options.reviseDraft) {
                const std::size_t shorter = std::min<std::size_t>(wanted, options.repeatTokens);
                const std::size_t longer  = std::min<std::size_t>({options.draftTokens > 0 ? repeatDepth : 0, options.repeatTokens, options.maxTokens - counters.generatedTokens, g.maxPositions - fed.size() - 1});
                // Sixteen tokens that come again are seldom a coincidence: only then does a pass longer than the drafter's pay (docs/adr/0147).
                const bool extended = longer > draftDepth && passOnDevicePossible(longer + 1) && !afterRepeat(fed, id, 1, g.vocabulary, 4 * options.repeatLength).empty() &&
                                       (options.temperature > 0 || longPassPays(longer + 1, shorter + 1));   // what is drawn from a seed must not depend on the time
                const auto repeated = afterRepeat(fed, id, extended ? longer : shorter, g.vocabulary, options.repeatLength);
                if (repeated.size() > draftDepth) ++counters.longRepeats;
                for (const auto token : repeated) {
                    chunk.push_back(token);
                    drafts.push_back({.candidates = {{1.0F, token}}, .total = 1});   // proposed for certain: the rule then keeps it as often as the trunk would draw it
                }
                // If the trunk agrees with this copy and with the token after it, is the next one long? It is the test above, that far ahead.
                const std::size_t after = chunk.size();
                if (byProgram && !repeated.empty() && longer > draftDepth && passOnDevicePossible(longer + 1) && counters.generatedTokens + after + longer <= options.maxTokens) {
                    const auto further = afterRepeat(fed, id, after, g.vocabulary, options.repeatLength);
                    if (further.size() == after) {
                        std::vector<std::int32_t> then = fed;
                        then.insert(then.end(), chunk.begin(), chunk.end());
                        if (!afterRepeat(then, further.back(), 1, g.vocabulary, 4 * options.repeatLength).empty() && afterRepeat(then, further.back(), longer, g.vocabulary, options.repeatLength).size() == longer)
                            longAhead = longer + 1;
                    }
                }
            }
            copied = !drafts.empty();
            if (!copied) propose(id, wanted, likelyOnly, options, random, chunk, drafts);
        }
        if (chunk.size() == 1 && !byProgram) {   // nothing worth judging: a pass of one token otherwise, which may be recorded ahead
            next = forward(id, true);
            if (reply.cancelled()) return false;
            id = draw(distribution(*next, options), random);
            return true;
        }
        listed.clear();
        forwardChunk(chunk, &judged);
        const auto   after  = [&](std::size_t t) { return t < listed.size() && !listed[t].empty() ? distribution(listed[t], options) : distribution(judged[t], options); };
        std::size_t  kept   = 1;   // `id`, then the proposals the trunk agrees with
        bool         refused = false, stopped = reply.cancelled();
        std::int32_t following = 0;
        for (std::size_t i = 0; i + 1 < chunk.size() && !stopped && !refused; ++i) {
            ++counters.draftedTokens;
            if (copied) ++counters.repeatedTokens;
            const auto verdict = speculate(chunk[i + 1], drafts[i], after(i), random);
            if (!verdict.accepted) {
                following = verdict.token;
                refused   = true;
            }
            else {
                ++counters.acceptedTokens;
                if (!reply.emit(chunk[i + 1]) || reply.cancelled()) stopped = true;
                else ++kept;
            }
        }
        if (!stopped && !refused) following = draw(after(chunk.size() - 1), random);
        rollBack(kept);
        if (stopped) return false;
        id = following;
        return true;
    }

    void NemoChonk::conclude(Answer& answer) {
        longAhead = 0;
        if (!answer.reply) return;
        answer.reply->close();
        std::uint64_t distinct = 0;
        for (const auto& layer : usage)
            for (const auto count : layer) distinct += count > 0 ? 1 : 0;
        counters.distinctExperts = distinct;
    }

    // --- Several requests --------------------------------------------------------------------------------------------

    void NemoChonk::serve(Desk& desk) {
        struct Reaching {
            std::optional<float>& reach;
            ~Reaching() { reach.reset(); }
        } const reaching{reach};
        struct Leaving {   // an exception that leaves here leaves no answer behind
            NemoChonk& engine;
            ~Leaving() {
                engine.answers.clear();
                for (std::size_t number = 0; number < engine.conversations.size(); ++number) {
                    try {
                        if (number != engine.inUse && engine.conversations[number]) engine.closeConversation(number);
                    }
                    catch (const std::exception&) {   // its room is lost until the model is loaded again
                    }
                }
            }
        } const leaving{*this};
        for (const Answer* alone = nullptr;;) {
            const std::size_t before = answers.size();
            admit(desk);
            if (answers.empty()) return;
            if (answers.size() > 1) {
                alone = nullptr;
                const std::size_t together = answers.size();
                const double      start    = util::seconds();
                fillBeside(besideAnswer);
                advanceTogether(desk);
                double& mean = secondsPerToken[together];
                if (const double each = (util::seconds() - start) / static_cast<double>(together); before == together) mean = mean == 0 ? each : 0.9 * mean + 0.1 * each;
                continue;
            }
            Answer& answer = *answers.front();
            std::exception_ptr failure;
            bool               goesOn = false;
            try {
                useConversation(answer.conversation);
                if (std::exchange(alone, &answer) != &answer) settle(answer);
                const double start = util::seconds();
                with(answer, [&] {
                    const std::uint32_t given = counters.generatedTokens;
                    goesOn                    = advance(answer);
                    if (counters.generatedTokens == given) return;
                    double&      mean = secondsPerToken[1];
                    const double each = (util::seconds() - start) / (counters.generatedTokens - given);
                    mean              = mean == 0 ? each : 0.9 * mean + 0.1 * each;
                });
            }
            catch (...) {
                failure = std::current_exception();
            }
            if (!goesOn) end(desk, 0, failure), alone = nullptr;
        }
    }

    bool NemoChonk::sharable(const Request& request) {
        // What is drawn from a seed has to come out the same whoever else asks, and drafts draw from it too.
        const SamplingOptions& options = request.options;
        return !request.apart && !showsImages(request.messages) && (options.seed == 0 || options.temperature <= 0) && !options.reviseDraft && !options.wholeScores;
    }

    bool NemoChonk::mayShare(Request& request) {
        const std::size_t together = answers.size() + 1;
        if (together > mostConversations() || fixed || insight || recorder) return false;
        if (!sharable(request) || !std::ranges::all_of(answers, [](const auto& answer) { return sharable(*answer->request); })) return false;
        if (journalStores.empty() || !headInPass(together) || !passOnDevicePossible(together)) return false;
        // Every conversation has to keep its rows on the device, with some to write.
        constexpr std::size_t toWrite = 1024;
        if (request.prompt.empty()) {
            try {
                request.prompt = tokens->encodeChat(request.messages, request.options.reasoningEffort, request.options.tools);
            }
            catch (const std::exception&) {   // told to whoever asked at its turn, and to nobody else
                request.apart = true;
                return false;
            }
        }
        std::size_t filled = request.prompt.size() + toWrite * together;
        for (const auto& answer : answers) filled += as(parked(answer->conversation), [&] { return fed.size(); });
        if (filled > deviceCapacity) return false;
        // Together they have to give more than one alone: as measured, and measured again now and then.
        if (secondsPerToken[1] == 0 || secondsPerToken[together] == 0 || secondsPerToken[together] < secondsPerToken[1]) return true;
        return ++sharingDeclined % 32 == 0;
    }

    void NemoChonk::admit(Desk& desk) {
        for (Request* request = desk.waiting(); request != nullptr; request = desk.waiting()) {
            const bool beside = !answers.empty();
            if (beside && !mayShare(*request)) return;
            const auto opened = beside ? openConversation() : std::optional(inUse);
            if (!opened) return;
            desk.taken();
            auto answer          = std::make_unique<Answer>(*request);
            answer->conversation = *opened;
            std::exception_ptr failure;
            bool               goesOn = false;
            try {
                useConversation(*opened);
                double start = util::seconds();
                // The others have a part of the time: their answers slow down, and do not stop.
                const auto others = [&] {
                    const double until = util::seconds() + shareBeside * (util::seconds() - start);
                    const Counting counting(counters, answer->stats);
                    for (int passes = 0; !answers.empty() && (passes < passesBeside || util::seconds() < until); ++passes) advanceTogether(desk);
                    start = util::seconds();
                };
                with(*answer, [&] { goesOn = begin(*answer, beside ? std::function<void()>(others) : std::function<void()>{}); });
            }
            catch (...) {
                failure = std::current_exception();
            }
            answers.push_back(std::move(answer));
            if (!goesOn) end(desk, answers.size() - 1, failure);
        }
    }

    void NemoChonk::advanceTogether(Desk& desk) {
        for (std::size_t i = 0; i < answers.size();) {
            Answer&            answer = *answers[i];
            std::exception_ptr failure;
            bool               goesOn = false;
            try {
                goesOn = with(answer, [&] { return answer.reply->emit(answer.id) && fed.size() < g.maxPositions && !answer.reply->cancelled(); });
            }
            catch (...) {
                failure = std::current_exception();
            }
            if (goesOn) ++i;
            else end(desk, i, failure);
        }
        if (answers.empty()) return;
        std::vector<Feeding> feedings;
        reach = 0.0F;
        for (const auto& answer : answers) {
            feedings.push_back({answer->conversation, {&answer->id, 1}});
            const auto its = reachOf(answer->request->options);
            reach          = reach && its ? std::optional(std::max(*reach, *its)) : std::nullopt;
        }
        listed.clear();
        try {
            const Counting counting(counters, answers.front()->stats);   // what the pass costs is counted once, for the first
            if (forwardTogether(feedings, judged)) {
                for (std::size_t t = 0; t < answers.size(); ++t) {
                    Answer&     answer  = *answers[t];
                    const auto& options = answer.request->options;
                    answer.id           = draw(t < listed.size() && !listed[t].empty() ? distribution(listed[t], options) : distribution(judged[t], options), answer.random);
                }
                return;
            }
            const std::size_t reading = inUse;
            for (const auto& answer : answers) {
                useConversation(answer->conversation);
                answer->id = draw(distribution(*forward(answer->id, true), answer->request->options), answer->random);
            }
            useConversation(reading);
        }
        catch (...) {   // the device failed: none of them can go on
            const auto failure = std::current_exception();
            while (!answers.empty()) end(desk, answers.size() - 1, failure);
        }
    }

    void NemoChonk::end(Desk& desk, std::size_t at, std::exception_ptr failure) {
        const auto        answer = std::move(answers[at]);
        const std::size_t number = answer->conversation;
        answers.erase(answers.begin() + static_cast<std::ptrdiff_t>(at));
        with(*answer, [&] { conclude(*answer); });
        if (openConversations() > 1) {
            // Its next turn goes on from what is kept of it, as that of a conversation another one replaced.
            try {
                if (!failure) as(parked(number), [&] { return keepConversation(roomForLeft(std::uint64_t{answer->request->options.keptMiB} << 20), nullptr); });
            }
            catch (const std::exception&) {   // its next turn is read whole: the answer stands, and the others go on
            }
            if (number == inUse) {
                std::size_t other = 0;
                while (other == number || other >= conversations.size() || !conversations[other]) ++other;
                useConversation(other);
            }
            closeConversation(number);
        }
        desk.answered(*answer->request, withMemory(answer->stats), failure);
    }

}   // namespace

std::unique_ptr<Engine> load(const model::ModelInfo& model, const LoadOptions& options, const std::function<void(double, const std::string&)>& progress) {
    if (model.architecture.family == model::Family::nemochonk) return std::make_unique<NemoChonk>(model, options, progress);
    if (model.architecture.family == model::Family::mistralDense || model.architecture.family == model::Family::mistralMixture) return loadDense(model, options, progress);
    throw std::runtime_error("LocalMind has no engine for this architecture yet: " + model.architecture.familyName);
}

Json toJson(const Stats& s) {
    return Json::object()
        .set("promptTokens", s.promptTokens)
        .set("reusedTokens", s.reusedTokens)
        .set("generatedTokens", s.generatedTokens)
        .set("promptSeconds", s.promptSeconds)
        .set("generationSeconds", s.generationSeconds)
        .set("promptTokensPerSecond", s.promptSeconds > 0 ? (s.promptTokens - s.reusedTokens) / s.promptSeconds : 0.0)
        .set("tokensPerSecond", s.generationSeconds > 0 ? s.generatedTokens / s.generationSeconds : 0.0)
        .set("linearAttentionSeconds", s.linearAttentionSeconds)
        .set("sparseAttentionSeconds", s.sparseAttentionSeconds)
        .set("routedExpertSeconds", s.routedExpertSeconds)
        .set("sharedExpertSeconds", s.sharedExpertSeconds)
        .set("headSeconds", s.headSeconds)
        .set("residualSeconds", s.residualSeconds)
        .set("expertReads", s.expertReads)
        .set("expertBytes", s.expertBytes)
        .set("expertBytesVram", s.expertBytesVram)
        .set("expertBytesRam", s.expertBytesRam)
        .set("expertBytesSsd", s.expertBytesSsd)
        .set("ssdReads", s.ssdReads)
        .set("ssdReadSeconds", s.ssdReadSeconds)
        .set("tokenPrograms", s.tokenPrograms)
        .set("programsAhead", s.programsAhead)
        .set("listedScores", s.listedScores)
        .set("distinctExperts", s.distinctExperts)
        .set("expertHits", s.expertHits)
        .set("expertMisses", s.expertMisses)
        .set("expertUploads", s.expertUploads)
        .set("expertUploadBytes", s.expertUploadBytes)
        .set("expertWriteBacks", s.expertWriteBacks)
        .set("expertsAhead", s.expertsAhead)
        .set("readsAhead", s.readsAhead)
        .set("cacheSlots", s.cacheSlots)
        .set("cacheUsed", s.cacheUsed)
        .set("attentionCacheBytes", s.attentionCacheBytes)
        .set("indexerRuns", s.indexerRuns)
        .set("selectionFaults", s.selectionFaults)
        .set("draftedTokens", s.draftedTokens)
        .set("acceptedTokens", s.acceptedTokens)
        .set("repeatedTokens", s.repeatedTokens)
        .set("longRepeats", s.longRepeats)
        .set("draftSeconds", s.draftSeconds)
        .set("scratchPeakBytes", s.scratchPeakBytes)
        .set("scratchPaddingBytes", s.scratchPaddingBytes)
        .set("scratchReservedBytes", s.scratchReservedBytes)
        .set("alignmentCopyBytes", s.alignmentCopyBytes)
        .set("convertedBytes", s.convertedBytes)
        .set("conversionSeconds", s.conversionSeconds)
        .set("stopReason", s.stopReason);
}

}   // namespace lm::engine
