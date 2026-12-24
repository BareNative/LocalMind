// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-24
//
// LocalMind — core
// Role: What a model computes, kept for a view: the norm of each residual stream after each layer, the experts each layer chose with their weights and, when asked, what the head would read after each layer.
// Thread: any (the engine records from its thread, a view reads from another) | Alloc: heap
// LLM: It reads what the engine computed and never gives anything back to it: the generation keeps its bits. A hidden state can be read back into text (ADR 0008): it is only held after keepStates(), in memory, and nothing here writes it anywhere

module;
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <span>
#include <string>
#include <vector>
export module lm.insight;

export namespace lm::insight {

/// The figures of a token are flat, in the order of the layers, as a page takes them.
struct Shape {
    std::size_t layers = 0, streams = 0;             // norms: layers * streams
    std::size_t routedLayers = 0, expertsPerToken = 0;   // experts and weights: routedLayers * expertsPerToken
    std::size_t experts = 0;                         // of a routed layer, those the router chooses among
    std::size_t width = 0;                           // of what the head reads; 0: the engine does not give it
    bool        operator==(const Shape&) const = default;
};

/// What the probe writes where an expert was not computed by the device.
inline constexpr std::uint32_t notOnDevice = 0x80000000U;

struct Token {
    std::uint64_t              position = 0;
    std::uint64_t              serial   = 0;   // one more than that of the token begun before it, whatever their positions
    std::vector<float>         norms;     // [layer][stream]: L2 norm of the stream after the layer
    std::vector<std::uint32_t> experts;   // [routed layer][rank]: the expert, best first, with `notOnDevice` set when the CPU computed it
    std::vector<float>         weights;   // [routed layer][rank]
};

/// What a view that knows the tokens up to a serial has to change.
struct News {
    std::uint64_t      opened = 0;            // which opening of the probe: a view of another one starts again from nothing
    Shape              shape;
    std::uint64_t      first = 0, end = 0;    // the positions that are kept, [first, end): what a view knows of others is gone
    std::uint64_t      serial = 0;            // the last serial the view knows once it has read `tokens`
    bool               more   = false;        // others wait: ask again
    std::vector<Token> tokens;                // oldest first; each replaces what was known of its position and of what follows it
};

/// The tokens whose states are kept, seen from the plane that spreads them most: the first two principal components of what the head
/// would read after a layer.
struct Cloud {
    std::uint64_t              opened = 0, serial = 0;   // of the probe, and of the states it keeps: another one each time they change
    bool                       same   = false;           // nothing changed since the cloud the view knows: the rest is left empty
    std::vector<std::uint64_t> positions;                // oldest first
    std::vector<std::string>   words;                    // the text of each token
    std::vector<float>         x, y;
    float                      share = 0;                // of the variance of the states, what the plane shows: 0 to 1
};

/// The first two principal components of `count` rows: their coordinates and the share of the variance they carry. The sign of an axis is
/// chosen so that its farthest point is on the positive side.
void project(std::span<const float> rows, std::size_t count, std::vector<float>& x, std::vector<float>& y, float& share);

/// Keeps the last `capacity` tokens the engine read. A token read again, or taken back, replaces what was known of its position and forgets what followed.
class Probe {
public:
    explicit Probe(std::size_t capacity = 4096) : limit(std::max<std::size_t>(capacity, 1)) {}

    /// By the engine, when it is given the probe: forgets everything.
    void open(const Shape& of);
    /// `count` tokens from `position` on are about to be read.
    void begin(std::uint64_t position, std::size_t count);
    /// The streams of a token after a layer, one after the other.
    void streams(std::uint64_t position, std::size_t layer, std::span<const float> values);
    /// The experts of a token at a routed layer; `held` are the positions in `order` of those the device computes.
    void experts(std::uint64_t position, std::size_t routedLayer, std::span<const std::uint32_t> order, std::span<const float> weights, std::span<const std::uint32_t> held);
    /// Whether state() and word() are to be called for the tokens being read.
    bool wantsStates() const { return stateBytes.load(std::memory_order_relaxed) > 0; }
    /// The text of a token, which only goes with its states.
    void word(std::uint64_t position, std::string text);
    /// What the head would read of a token if the model stopped after this layer. The layers come in order.
    void state(std::uint64_t position, std::size_t layer, std::span<const float> values);
    /// The conversation goes back to `position` tokens.
    void truncate(std::uint64_t position);
    /// The tokens read since the last `begin` are complete: the oldest give way beyond the capacity.
    void end();

    Shape shape() const {
        const std::scoped_lock lock(mutex);
        return form;
    }
    /// The tokens from `position` on, in order. While tokens are being read, the last ones are partly filled.
    std::vector<Token> tokens(std::uint64_t position = 0) const;
    /// What changed for a view that knows the tokens up to `serial` of the opening `opened`: `limit` tokens at most, all complete.
    News since(std::uint64_t opened, std::uint64_t serial, std::size_t limit) const;

    /// By a view: the states of the last tokens are kept from the next one on, as many as `bytes` hold; those that no longer fit
    /// are forgotten at once. 0, the default: none.
    void keepStates(std::uint64_t bytes);
    /// How many tokens keep their states at most, with this model.
    std::size_t stateCapacity() const;
    /// [layer][width] of a token of the opening `opened`; empty when they are not kept, or not whole yet.
    std::vector<float> states(std::uint64_t opened, std::uint64_t position) const;
    /// The tokens whose states are kept, after `layer`. `opened` and `serial` are those of the cloud the view has for this layer.
    Cloud cloud(std::size_t layer, std::uint64_t opened = 0, std::uint64_t serial = 0) const;

private:
    struct Kept {
        Token              token;
        bool               named = false;   // its text was given: states are only kept with it
        std::string        word;
        std::vector<float> states;          // empty when they are not kept
    };
    void        cut(std::uint64_t position);
    Kept*       find(std::uint64_t position);
    const Kept* find(std::uint64_t position) const;
    std::size_t holdable() const;
    void        makeRoom(std::size_t most);

    mutable std::mutex mutex;
    std::size_t        limit;
    Shape              form;
    std::deque<Kept>   kept;
    std::size_t        holding = 0;   // of `kept`, those with their states
    std::uint64_t      changes = 1;   // of the states a view can see; 0 is a view that knows none
    std::atomic<std::uint64_t> stateBytes{0};
    std::uint64_t      openings = 0, begun = 0, complete = 0;   // serials: the last one begun, the last one whose figures are all there
};

}   // namespace lm::insight
