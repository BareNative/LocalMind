// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Inference engine interface: one Engine holds one loaded model and one conversation state.
// Thread: single (one generation at a time; Api.cpp serialises) | Alloc: heap
// LLM: Implementations: EngineNemoChonk.cpp (Mistral 5), EngineDense.cpp (dense Mistral) and EngineMock.cpp (scripted); Sampling.cpp holds the choice and the delivery of tokens

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
export module lm.engine;
import lm.compute;
import lm.json;
import lm.model;
import lm.insight;
import lm.routes;
import lm.settings;
import lm.timeline;
import lm.tokenizer;

export namespace lm::engine {

/// Where the routed experts that the cache of the device lacks are computed while it runs a token (docs/adr/0101).
enum class MissingExperts {
    automatic,   // as measured at load: on the device from system memory where it is faster, else by the processor
    processor,   // the program stops, the processor computes them: the reference
    inPlace,     // the device reads them in the expert arena, over its link; needs an arena the driver gives
};
inline constexpr const char* missingExpertsNames[] = {"auto", "processor", "link"};

struct LoadOptions {
    /// Reproduce the FP8 quantisation of activations, attention cache and indexer the model was trained with.
    /// Off: full-precision intermediates (the "A16" fallback of the reference implementation), slightly faster.
    bool         trainedQuantization = true;
    unsigned     threads = 0;   // 0: the physical cores
    /// Vulkan index of the adapter that holds the trunk and computes its products; -1: CPU only.
    int           gpu = -1;
    /// What drives that adapter. The others fall back to Vulkan when they cannot; description() then says why ("deviceFallback").
    compute::Api  deviceApi = compute::Api::vulkan;
    /// Rows of a matrix one workgroup of that adapter computes through Vulkan (compute::open); 0: what LocalMind chooses. Only the
    /// order of the sums changes.
    std::uint32_t rowsPerGroup = 0;
    /// Device memory the engine may use; 0: what the adapter reports as free, minus a margin.
    std::uint64_t vramBudgetBytes = 0;
    /// A cap on that budget, 0: none. A unified memory needs it: the heap the adapter reports there is the memory the
    /// system and the applications are using, and taking all of it stalls the machine.
    std::uint64_t vramLimitBytes = 0;
    /// Load the drafter of multi-token prediction when the checkpoint has one.
    bool          drafter = false;
    /// Nobody asked for it: it is dropped when the device turns out not to compute the experts its cache lacks, or not to reach them all (docs/adr/0122).
    bool          drafterIfInPlace = false;
    /// System memory for the routed experts that do not all fit in it: they are read from the weight files with direct I/O
    /// into an arena of this size (docs/adr/0013). 0: the weight files stay mapped, and the page cache is the RAM tier.
    std::uint64_t expertArenaBytes = 0;
    /// That arena is only worth its memory where the device reads it (docs/adr/0114): without memory of its driver for the whole of it, the
    /// weight files stay mapped.
    bool          expertArenaForDevice = false;
    /// Host memory that may be given to the card (hw::sharedRoom). A larger arena stays in the memory of the process, where the card does not read.
    std::uint64_t deviceHostBytes = UINT64_MAX;
    /// The usage profile saved by earlier sessions, [moeLayer * experts + expert] (profile::Profile::weight): what it
    /// ranks high is kept in the expert caches in preference. Empty, or of another size: every expert starts equal.
    std::vector<float> expertProfile;
    /// Route and start the experts of a block before its mixer, so that both run at once. And while a prompt is read by groups, have the storage read the
    /// experts that the next block will probably ask for (docs/adr/0207). What is computed does not change.
    bool prefetch = true;
    /// Compute the routed experts with integer W4A8 products: int8 activations in place of the FP8 ones of training, so
    /// the outputs differ (docs/adr/0016). Off: the float products, which are the reference.
    bool integerExperts = false;
    /// Hold the trunk matrices that carry FP8 scales on one byte per weight, on the CPU and on the device. Off: their
    /// FP8 rounding in BF16, twice the size and the same bits - the reference the packed products are compared with.
    bool packedTrunk = true;
    /// Hold on the device, on one byte per weight, the matrices of the trunk and the head that the checkpoint keeps in BF16: whole numbers
    /// that share a power of two by 32 (docs/adr/0120). They take half the memory and are read twice as fast, but they are rounded, so the
    /// outputs differ. The host keeps them in BF16. Off: BF16 everywhere, the reference, and what an engine does
    /// unless it is asked; LocalMind asks for it when nobody chose (docs/adr/0152).
    bool wholeTrunk = false;
    /// With wholeTrunk, hold these matrices on six bits per weight instead of a byte (docs/adr/0173): faster again, and rounded more. The CPU ignores it, and so does a device without such products.
    /// Without a value, where the device prefers them (compute::Device::prefersWhole6()). LocalMind leaves it so when nobody chose (docs/adr/0175, 0204).
    std::optional<bool> sixBitTrunk = false;
    /// Decode the weights of the experts of a prompt several at a time where the device can (compute::Device::pairExperts()): the same bits.
    /// Without a value, the faster way, measured on the device at load.
    std::optional<bool> pairedExperts;
    /// With Vulkan: have the driver show the engines of the card that only copy, where it hides them (hw::hidesCopyEngines()), to bring the experts of a
    /// prompt beside the programs: the same bits. Off: the driver is left as it is (docs/adr/0134).
    bool copyEngines = false;
    /// With a device: chain the steps of a sublayer there, in one submission, the recurrent state staying in its memory
    /// (docs/adr/0018). Off: only the products run on the device, the steps between them on the host - the reference.
    bool devicePrograms = true;
    /// With a device: flush and invalidate the mapped memory shared with it even where it is coherent (compute::HostMemory),
    /// so that the path memory that is not coherent needs runs on any adapter. What is computed does not change.
    bool flushHostMemory = false;
    /// Routed experts the device may cache. 0: the CPU computes them all, so what is computed no longer depends on what was read
    /// before - for comparisons that need the same bits from two readings (docs/adr/0010).
    std::size_t deviceExperts = static_cast<std::size_t>(-1);
    MissingExperts missingExperts = MissingExperts::automatic;
    /// Seconds that the processor and the link take for the missing experts, in place of those measured at load: for the tests of what follows from them.
    std::optional<std::pair<double, double>> missingExpertsTimes;
    /// Positions the attention cache of a sparse layer keeps on the device with devicePrograms; a longer conversation is
    /// attended on the host, many times slower. Without a value: usualCachePositions, or as many more as take little of the device (docs/adr/0176).
    std::optional<std::size_t> deviceCachePositions;
    static constexpr std::size_t usualCachePositions = 32768;
    /// Tokens of a prompt processed together (Engine::setPromptChunk).
    std::size_t promptChunk = settings::defaultPromptChunk;
};

struct SamplingOptions {
    std::uint32_t maxTokens   = 256;
    float         temperature = 1.0F;   // 0: greedy
    float         topP        = 1.0F;
    float         minP        = 0.005F;   // Mistral's recommended setting for Mistral 5
    std::uint64_t seed        = 0;        // 0: from the clock
    std::string   reasoningEffort;        // low, high, max; empty: the default of the model
    /// Polled before every token, those of the prompt included: true ends the generation with the stop reason `cancelled`.
    std::function<bool()> cancelled;
    /// Told every token of the reply as it is chosen, those onToken never gets included: the marks of the reasoning and the end of sequence.
    std::function<void(std::int32_t)> chosen;
    Json          tools;                  // the functions the model may call, in the form Tokenizer::encodeChat takes; null: none
    /// Host memory for the conversations that others replaced, so that a prompt that goes on with one of them does not read it again; 0: none.
    std::uint32_t keptMiB = settings::defaultKeptMiB;
    /// With a drafter: how many tokens it proposes before each pass of the trunk (at most its depth; 0: none). The generation
    /// is distributed as without it, and with temperature 0 is the same, only faster or slower.
    std::uint32_t draftTokens = settings::defaultDraftTokens;
    /// Where the text repeats itself, what followed the first time is proposed in place of what the drafter would (afterRepeat()).
    bool draftRepeats = true;
    /// The most tokens copied at once. More than the drafter's depth only where sixteen tokens came again and the device takes the whole trunk.
    std::uint32_t repeatTokens = settings::mostRepeatTokens;
    /// How many tokens have to come again before that. For the tests, whose small model never repeats four of them; 0: as many as may be copied, after any token already read.
    std::uint32_t repeatLength = 4;
    /// Judges every proposal of the drafter, even one that will probably be refused: for the tests, as it costs time.
    bool draftUnlikely = false;
    /// Reads the scores of the whole vocabulary after each pass, even where the device can list the few that matter: for the tests.
    bool wholeScores = false;
    /// Threads of the CPU kernels while the prompt is read; 0: those of the rest. What is computed does not change.
    unsigned      promptThreads = 0;
    /// For tests, with temperature 0: may replace what the drafter proposed before the trunk judges it. Repeats are then not proposed.
    std::function<void(std::vector<std::int32_t>&)> reviseDraft;
};

/// Puts the chosen settings (lm.settings) into the options of a load and of a generation. What was not chosen is left as it
/// is. The device "cpu" or an adapter replaces `gpu`, which the caller has set to the one the planner chose.
void apply(const settings::Values& values, LoadOptions& options);
void apply(const settings::Values& values, SamplingOptions& options);
/// The values the engine of these options runs with, {id: value}, for those that are decided at load.
Json inUse(const LoadOptions& options);

/// Time and traffic of the last generation: what the interface shows while tokens stream.
struct Stats {
    std::uint32_t promptTokens = 0, generatedTokens = 0;
    std::uint32_t reusedTokens = 0;         // tokens of the prompt the conversation state already held: not computed again
    double        promptSeconds = 0, generationSeconds = 0;
    // Seconds per part of the model, summed over the tokens this generation processed.
    double        linearAttentionSeconds = 0, sparseAttentionSeconds = 0, routedExpertSeconds = 0, sharedExpertSeconds = 0, headSeconds = 0, residualSeconds = 0;
    std::uint64_t expertReads = 0;          // routed experts evaluated
    std::uint64_t expertBytes = 0;          // weight bytes they read
    std::uint64_t distinctExperts = 0;      // different (layer, expert) pairs touched so far
    // Weight bytes of routed experts read from each tier: evaluated on the device from its memory, evaluated by the CPU from
    // the system memory (mapped files or arena: a page the system reads from storage behind the mapping counts here), and
    // read from the storage into the arena, with the time during which such reads were in flight.
    std::uint64_t expertBytesVram = 0, expertBytesRam = 0, expertBytesSsd = 0, ssdReads = 0;
    double        ssdReadSeconds = 0;
    // Expert cache in device memory (zero on the CPU engine)
    std::uint64_t expertHits = 0, expertMisses = 0;   // reads served by the cache / computed by the CPU
    std::uint64_t expertUploads = 0, expertUploadBytes = 0;   // experts copied to the device
    std::uint64_t expertWriteBacks = 0;   // those that left it for an arena that had no copy of them
    std::uint64_t expertsAhead = 0;                           // copied for a block of a prompt before its router spoke, and then asked for
    std::uint64_t readsAhead = 0;                             // read from the storage for a block of a prompt before its router spoke, and then asked for
    std::uint32_t cacheSlots = 0, cacheUsed = 0;
    // Programs that computed whole tokens on the device: one per token when the router never asked for an expert it lacked.
    std::uint64_t tokenPrograms = 0;
    std::uint64_t programsAhead = 0;   // of them, those recorded while the device computed the token or the pass before
    std::uint64_t listedScores  = 0;   // tokens of the passes whose best scores alone were read from the device
    // Sparse attention: bytes of the attention cache (FP8 keys, values and indexer keys), selections made by the indexer
    // (only when the context is longer than dsa.topk), and those that were not topK distinct cached positions.
    std::uint64_t attentionCacheBytes = 0, indexerRuns = 0, selectionFaults = 0;
    // Multi-token prediction: tokens the drafter proposed to the trunk, those the trunk accepted, and the time the drafter took.
    std::uint64_t draftedTokens = 0, acceptedTokens = 0;
    std::uint64_t repeatedTokens = 0;   // of the proposed ones, those copied from an earlier passage
    std::uint64_t longRepeats    = 0;   // times that more of them were copied than the drafter proposes
    double        draftSeconds = 0;
    std::string   stopReason;               // eos, length, cancelled
    // Temporary buffers of the session (lm.scratch): the most held at once since the load, what alignment added to it, and
    // what stays allocated.
    std::uint64_t scratchPeakBytes = 0, scratchPaddingBytes = 0, scratchReservedBytes = 0;
    // What reading the checkpoint in another form costs, since the load: the copies of the tensors a file places at odd
    // addresses (lm.layout, padding included), and the matrices rebuilt from the stored weights (FP8 rounding), with their time.
    std::uint64_t alignmentCopyBytes = 0, convertedBytes = 0;
    double        conversionSeconds = 0;
};

struct TokenEvent {
    std::int32_t id = 0;
    std::string  text;        // bytes of the token (may end in the middle of a UTF-8 character)
    bool         reasoning = false;   // inside [THINK] ... [/THINK]
};

/// What a token is drawn from: the candidates the sampling options leave, most likely first, with weights of sum `total`.
struct Distribution {
    std::vector<std::pair<float, std::int32_t>> candidates;
    double                                      total  = 0;
    bool                                        greedy = false;   // one candidate, taken without drawing
    double                                      probability(std::int32_t token) const;
};

Distribution distribution(const std::vector<float>& logits, const SamplingOptions& options);
/// The same from some of the logits, each after its token, in increasing order of the tokens: at least all those within reachOf() of the largest.
Distribution distribution(std::span<const std::pair<std::int32_t, float>> some, const SamplingOptions& options);
/// How far below the largest logit a token may still be drawn; none: however far it is.
std::optional<float> reachOf(const SamplingOptions& options);
/// The place of the largest value, the first of them: what a search from first to last finds, where a NaN is larger than nothing, but many at a time.
std::size_t  placeOfLargest(std::span<const float> values);
/// The probability of the most likely token, to a few millionths: what the drafter goes on or stops by, once per proposal.
double       likelihoodOfBest(std::span<const float> logits);
std::int32_t draw(const Distribution& from, std::mt19937_64& random);
/// What followed the last tokens of `read`, then `next`, the last time they came: at most `most` tokens, none unless `least` of them are
/// the same, then one, and one more for each that is the same beyond those; `most` after any token already read when `least` is 0. Only ids below `vocabulary`: the others are pieces of images.
std::vector<std::int32_t> afterRepeat(std::span<const std::int32_t> read, std::int32_t next, std::size_t most, std::size_t vocabulary, std::size_t least = 4);

/// The verdict of the trunk on one drafted token (docs/spec, F.6). Accepted: `token` is the drafted one. Refused: `token`
/// takes its place, and what was drafted after it is dropped.
struct Speculation {
    bool         accepted = false;
    std::int32_t token    = 0;
};
/// `drafted` was drawn from `draft`; the result is distributed as `target`, whatever `draft` is.
Speculation speculate(std::int32_t drafted, const Distribution& draft, const Distribution& target, std::mt19937_64& random);

/// Where to resume a conversation: how many tokens of `prompt` need not be fed again. The state follows `fed`, the
/// tokens it has seen; the recurrent memories cannot step back, except to `checkpoint`, a saved position of `fed`
/// (0: none). The last token of the prompt is always fed, for its logits. Returns fed.size() to go on from the live
/// state, `checkpoint` to restore it, 0 to start over.
inline std::size_t resumePoint(std::span<const std::int32_t> fed, std::size_t checkpoint, std::span<const std::int32_t> prompt) {
    if (prompt.empty()) return 0;
    const auto        mismatch = std::ranges::mismatch(fed, prompt).in1;
    const std::size_t limit    = std::min(static_cast<std::size_t>(mismatch - fed.begin()), prompt.size() - 1);
    if (fed.size() <= limit) return fed.size();
    return checkpoint <= limit ? checkpoint : 0;
}

/// Whether a message of the conversation shows a picture.
inline bool showsImages(const std::vector<ChatMessage>& messages) {
    return std::ranges::any_of(messages, [](const ChatMessage& message) { return std::ranges::any_of(message.parts, [](const ContentPart& part) { return part.picture != nullptr; }); });
}

/// How many tokens of a prompt are read at once while other answers wait, learnt from how long each piece takes (docs/adr/0199).
class PieceBeside {
public:
    static constexpr std::size_t least = 512, most = settings::maxPromptChunk;
    static constexpr double      pause = 1.25;   // seconds that a piece may hold the other answers

    std::size_t tokens() const { return size; }
    /// Always that many: nothing is learnt.
    void        impose(std::size_t asked) { size = asked, imposed = true; }
    /// A piece of `read` tokens took `seconds`; `longest`: the most a prompt is read by, whoever waits.
    void        took(std::size_t read, double seconds, std::size_t longest = most) {
        // A short piece, at the end of a prompt, tells little of a whole one: part of its time does not depend on its tokens.
        if (imposed || read * 2 < std::min(size, longest) || seconds <= 0) return;
        // Much of the time of a piece goes to the experts it fetches, whatever its tokens: a cut that hardly shortens the wait lengthens the
        // reading for nothing, and is taken back. Pieces are longer or shorter than asked for: what was saved is held against the tokens left out.
        if (const Timed before = std::exchange(beforeCut, {}); before.tokens > read) {   // else the cut left the pieces as they were: nothing to judge
            const double left = 1 - static_cast<double>(read) / static_cast<double>(before.tokens);
            if (1 - seconds / before.seconds < worthCutting * left) {
                size *= 2;
                patience = triesAgainAfter;
                return;
            }
        }
        if (seconds > pause) {
            if (patience > 0) --patience;
            else if (size / 2 >= least && read * 4 >= std::min(size, longest) * 3) size /= 2, beforeCut = {read, seconds};
        }
        else if (seconds * 2.5 < pause) size = std::min(size * 2, most);   // up only with room to spare
    }

private:
    struct Timed {
        std::size_t tokens  = 0;
        double      seconds = 0;
    };
    static constexpr double worthCutting    = 2.0 / 3;   // of the time the tokens left out would save, if only they counted
    static constexpr int    triesAgainAfter = 32;        // pieces that were too long, before another cut is tried: the caches change
    std::size_t             size            = 2048;
    Timed                   beforeCut;             // the piece that had the last cut made, until another tells what it saved
    int                     patience        = 0;
    bool                    imposed         = false;
};

class Engine {
public:
    virtual ~Engine() = default;

    /// Forgets the conversation: attention caches and recurrent states go back to empty.
    virtual void reset() = 0;
    /// Feeds one token and returns the logits of the next one (vocabulary-sized), or nothing when `wantLogits`
    /// is false (the head is then skipped: prompt tokens but the last do not need it).
    virtual const std::vector<float>* forward(std::int32_t token, bool wantLogits) = 0;
    virtual std::uint64_t position() const = 0;   // tokens fed since reset()
    /// The logits last computed: after a generate() of no token, those that follow its prompt. Valid until the next call; empty when the engine has none.
    virtual std::span<const float> lastLogits() const { return {}; }
    /// Feeds several tokens in one pass and returns the logits after each of them: what forward() gives token by token. The
    /// tokens after the first may be guesses, to be taken back with rollBack().
    virtual std::vector<std::vector<float>> forwardMany(std::span<const std::int32_t> /*tokens*/) { throw std::runtime_error("this engine reads one token at a time"); }
    /// Takes back the end of the last forwardMany(): the state becomes the one after its first `kept` tokens (at least one).
    /// Allowed once, before anything else changes the state.
    virtual void rollBack(std::size_t /*kept*/) { throw std::runtime_error("there is nothing to take back"); }
    /// The tokens the drafter proposes after `next`, the token that follows those fed so far (and is not fed yet): the most
    /// likely one at each of the next positions, as many as the depth of the drafter. Leaves the state as it was. Empty
    /// without a drafter or before any token was fed.
    virtual std::vector<std::int32_t> draft(std::int32_t /*next*/) { return {}; }

    /// How many conversations the engine holds at once. Everything else in this interface is about the one in use: number 0 until
    /// useConversation() names another. One that is alone has all the room there is (docs/adr/0197).
    virtual std::size_t mostConversations() const { return 1; }
    /// Opens one more, empty, and returns its number; none when the engine holds as many as it can. The one in use stays in use.
    virtual std::optional<std::size_t> openConversation() { return std::nullopt; }
    /// The one in use waits as it is, and `number` goes on from where it was left. To call between two tokens.
    virtual void useConversation(std::size_t number) {
        if (number != 0) throw std::runtime_error("this engine holds one conversation");
    }
    /// Forgets a conversation that is not in use, and gives its room to the others.
    virtual void closeConversation(std::size_t /*number*/) { throw std::runtime_error("this engine holds one conversation"); }

    /// Tokens that a conversation reads next.
    struct Feeding {
        std::size_t                   conversation = 0;
        std::span<const std::int32_t> tokens;
    };
    /// Feeds several conversations in one pass, which reads the weights once for all of them: `after` receives the logits after each token, in
    /// the order of `feedings`, those its conversation gives alone. False, and nothing was read, when they have to go one after the other.
    virtual bool forwardTogether(std::span<const Feeding> /*feedings*/, std::vector<std::vector<float>>& /*after*/) { return false; }
    /// rollBack() of one of these conversations. Allowed once for each, before anything else changes a state.
    virtual void rollBackOf(std::size_t /*conversation*/, std::size_t /*kept*/) { throw std::runtime_error("there is nothing to take back"); }

    /// Runs a conversation: tokenises `messages`, feeds the prompt, samples until end of sequence or `maxTokens`.
    /// `onToken` returns false to stop. What the prompt shares with the conversation so far is not fed again
    /// (see resumePoint); the result is the one a full reading gives.
    virtual Stats generate(const std::vector<ChatMessage>& messages, const SamplingOptions& options, const std::function<bool(const TokenEvent&)>& onToken) = 0;

    /// What generate() is asked, for serve(). It lives until it is answered.
    struct Request {
        std::vector<ChatMessage>               messages;
        SamplingOptions                        options;
        std::function<bool(const TokenEvent&)> onToken;
        bool                                   apart = false;   // answered alone, whatever the engine could do
        std::vector<std::int32_t>              prompt;          // the engine's: its tokens, once it has looked at it
    };
    /// Where serve() finds the requests and tells what became of them, all from the thread that serves.
    class Desk {
    public:
        virtual ~Desk() = default;
        /// The next request, which stays there; null when none waits.
        virtual Request* waiting() = 0;
        /// The one waiting() gave is being answered.
        virtual void taken() = 0;
        /// A request is answered, or `failure` says why it could not be.
        virtual void answered(Request& request, const Stats& stats, std::exception_ptr failure) = 0;
    };
    /// Answers the requests of the desk, those that come meanwhile included, until none is left. Each answer is the one generate() gives; where
    /// the device gains by it, several are computed together, and the prompt of a newcomer is read in pieces between which the others go on
    /// (docs/adr/0199).
    virtual void serve(Desk& desk);

    /// Records the spans of what the engine does into `timeline` until it is given another or none; null: none, the default.
    /// What is computed does not change. To call while nothing is generated; the timeline outlives its use.
    virtual void             setTimeline(timeline::Timeline* /*timeline*/) {}
    /// What the submissions to the device have cost so far (compute::Device::activity); all zero without a device.
    virtual timeline::DeviceActivity deviceActivity() { return {}; }
    /// Records into `recorder` which experts each token uses and what the caches do with them, starting from where they stand,
    /// until it is given another or none. What is computed does not change. Throws std::runtime_error when the engine has no
    /// routed expert, whose recording would hold nothing. To call while nothing is generated; the recorder outlives its use.
    virtual void             setRouteRecorder(routes::Recorder* recorder) {
        if (recorder != nullptr) throw std::runtime_error("this model has no routed experts whose routes could be recorded");
    }
    /// Makes the router follow `routes` in place of its own choice, until it is given others or none; its choice is counted
    /// against them (FixedRoutes::agreement). Tokens are then not chained on a device whose router cannot be overruled.
    /// Throws std::runtime_error when the routes are those of a model of another shape, or the engine has no routed expert.
    /// To call while nothing is generated; the routes outlive their use.
    virtual void             setFixedRoutes(routes::FixedRoutes* routes) {
        if (routes != nullptr) throw std::runtime_error("this model has no routed experts to follow recorded routes");
    }
    /// Fills `probe` with what each token goes through (lm.insight), until the engine is given another or none; null: none, the
    /// default, which costs nothing. What is computed does not change. Throws std::runtime_error for an engine that has no such view.
    /// To call while nothing is generated; the probe outlives its use.
    virtual void             setProbe(insight::Probe* probe) {
        if (probe != nullptr) throw std::runtime_error("what this model computes cannot be looked at yet");
    }
    /// What the head reads in hidden states, those lm.insight keeps after each layer, one after the other: for each, the `top` tokens
    /// it finds the most likely next, best first. Throws std::runtime_error for an engine without them. Between two tokens or while
    /// nothing is generated, from the thread that generates or holds the engine; the generation does not change.
    struct Guess {
        std::int32_t token       = 0;
        float        probability = 0;   // of the whole vocabulary, at temperature 1
    };
    virtual std::vector<std::vector<Guess>> readStates(std::span<const float> /*states*/, std::size_t /*top*/) { throw std::runtime_error("the states of this model cannot be read"); }
    virtual const Tokenizer& tokenizer() const = 0;
    /// Whether generate() takes messages that show images; it throws for one otherwise.
    virtual bool             acceptsImages() const { return false; }
    virtual Stats            stats() const = 0;
    /// Where the model runs: {backend, device, deviceFallback, vramBytes, threads}.
    virtual Json             description() const = 0;
    /// Tokens the context can hold (prompt and answer); 0 when the engine sets no limit.
    virtual std::uint64_t    contextWindow() const { return 0; }
    /// How many tokens of a prompt are processed together (0 or 1: one by one, as while generating). The result is the same.
    virtual void             setPromptChunk(std::size_t) {}
    /// Threads of the CPU kernels, for the whole process (0: the physical cores). What is computed does not change.
    virtual void             setThreads(unsigned count);
    /// Fills the expert caches from the profile given at load, at most `experts` of them per call: the device memory with
    /// the most used, the system memory with those that follow. Where the device reads in the arena what it lacks and both hold every
    /// expert, those that no profile names come last (docs/adr/0156). To call while nothing is generated, as long as it returns true. What is computed does not change, only where the weights are read from.
    virtual bool             warm(std::size_t /*experts*/) { return false; }
    /// Forgets the conversation and puts the expert caches back to what a fresh load leaves of them, filled from the profile
    /// given at load, so that two measurements start from the same state. The counts of expertUsage() start over: not for an
    /// engine whose profile is saved.
    virtual void             restartCaches() { reset(); }
    /// How often each routed expert was selected since the model was loaded: [moeLayer][expert]. The profile the
    /// expert cache is ordered by.
    virtual const std::vector<std::vector<std::uint32_t>>& expertUsage() const = 0;
};

/// The same once the engine is loaded: what it fell back to is what it runs with.
Json inUse(const LoadOptions& options, const Engine& engine);

/// A seed for the draws of a generation: the one asked for, or the clock.
std::uint64_t seedOf(const SamplingOptions& options);

/// Loads a model LocalMind has an engine for; throws std::runtime_error otherwise or when a tensor is missing.
/// `progress` receives a fraction and a stage while the files are mapped.
std::unique_ptr<Engine> load(const model::ModelInfo& model, const LoadOptions& options = {}, const std::function<void(double, const std::string&)>& progress = {});

/// A scripted engine on a real tokeniser (`tekkenPath`): it reasons briefly, then repeats the question. For the interface, the
/// HTTP API and their tests, without a 60 GB model.
std::unique_ptr<Engine> loadMock(const std::string& tekkenPath);

Json toJson(const Stats& stats);

}   // namespace lm::engine

// What the engines share, not exported.
namespace lm::engine {

/// The reply of one generation as its tokens are chosen: handed over one by one, counted, and ended by the end of sequence,
/// the length asked for, the caller or a cancellation. The reason goes to `stats.stopReason`.
class Reply {
public:
    Reply(const Tokenizer& tokenizer, const SamplingOptions& options, Stats& stats, const std::function<bool(const TokenEvent&)>& onToken);
    bool cancelled();
    /// Hands a chosen token over; false when the generation ends with it.
    bool emit(std::int32_t id);
    /// Records how long the generation took.
    void close();

private:
    const Tokenizer&                              tokenizer;
    const SamplingOptions&                        options;
    Stats&                                        stats;
    const std::function<bool(const TokenEvent&)>& onToken;
    std::int32_t                                  thinkBegin, thinkEnd;
    bool                                          reasoning = false;
    bool                                          wrote     = false;   // some text has been handed over
    double                                        start;
};

/// The threads of SamplingOptions::promptThreads, for as long as it lives.
class PromptThreads {
public:
    explicit PromptThreads(unsigned count);
    ~PromptThreads();
    PromptThreads(const PromptThreads&)            = delete;
    PromptThreads& operator=(const PromptThreads&) = delete;

private:
    unsigned before = 0;   // 0: nothing was changed
};

/// The engine of the dense Mistral models (EngineDense.cpp).
std::unique_ptr<Engine> loadDense(const model::ModelInfo& model, const LoadOptions& options, const std::function<void(double, const std::string&)>& progress);

}   // namespace lm::engine
