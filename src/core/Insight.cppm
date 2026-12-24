// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-24
//
// LocalMind — core
// Role: What a model computes, kept for a view: the norm of each residual stream after each layer, and the experts each layer chose with their weights.
// Thread: any (the engine records from its thread, a view reads from another) | Alloc: heap
// LLM: It reads what the engine computed and never gives anything back to it: the generation keeps its bits. It holds no token and no hidden state, which can be read back into text (ADR 0008)

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <span>
#include <vector>
export module lm.insight;

export namespace lm::insight {

/// The figures of a token are flat, in the order of the layers, as a page takes them.
struct Shape {
    std::size_t layers = 0, streams = 0;             // norms: layers * streams
    std::size_t routedLayers = 0, expertsPerToken = 0;   // experts and weights: routedLayers * expertsPerToken
    bool        operator==(const Shape&) const = default;
};

/// What the probe writes where an expert was not computed by the device.
inline constexpr std::uint32_t notOnDevice = 0x80000000U;

struct Token {
    std::uint64_t              position = 0;
    std::vector<float>         norms;     // [layer][stream]: L2 norm of the stream after the layer
    std::vector<std::uint32_t> experts;   // [routed layer][rank]: the expert, best first, with `notOnDevice` set when the CPU computed it
    std::vector<float>         weights;   // [routed layer][rank]
};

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

private:
    void cut(std::uint64_t position);
    Token* find(std::uint64_t position);

    mutable std::mutex mutex;
    std::size_t        limit;
    Shape              form;
    std::deque<Token>  kept;
};

}   // namespace lm::insight
