// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: Which routed expert holds which slot: the policy of the cache of experts in device memory and the choice of the slot given up in the arena in system memory.
// Thread: one owner at a time (the engine serialises its calls) | Alloc: heap-init (at configure)
// LLM: A recorded run is replayed against this policy (lm.routes): every decision depends only on the calls and on the number of draws, never on time or on an address

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
export module lm.expertcache;

export namespace lm::expertcache {

/// A generator that can be put back where it was by the number of values drawn: the textual state of std::mt19937 differs
/// from one standard library to another, its sequence does not.
class Draws {
public:
    explicit Draws(std::uint32_t seed) : start(seed), engine(seed) {}
    std::uint32_t operator()() {
        ++count;
        return static_cast<std::uint32_t>(engine());
    }
    std::uint64_t drawn() const { return count; }
    void          restart(std::uint64_t drawn = 0) {
        engine.seed(start);
        engine.discard(drawn);
        count = drawn;
    }

private:
    std::uint32_t start;
    std::mt19937  engine;
    std::uint64_t count = 0;
};

/// Whether an arena of `held` experts and a cache of `slots` on the device hold all the `experts` between them. The arena gives up first those
/// that the device has. It may lack as many as three quarters of what the device holds: the fewer it has, the more of the experts that leave the
/// cache are written back to it, which costs less than going without the drafter (docs/adr/0153). The last quarter is for the slots that a
/// prompt borrows from the cache.
constexpr bool coverAll(std::uint64_t held, std::uint64_t slots, std::uint64_t experts) { return held + slots / 4 * 3 >= experts; }

inline constexpr std::size_t   noSlot = static_cast<std::size_t>(-1);
inline constexpr std::uint32_t noKey  = UINT32_MAX;

/// The slot given up in an arena of `slots`: the least worthy of a few drawn at random among those that are idle, then the
/// first idle one; noSlot when none is.
std::size_t leastWorthy(Draws& random, std::size_t slots, const std::function<bool(std::size_t)>& idle, const std::function<std::uint64_t(std::size_t)>& worth) {
    std::size_t   victim = noSlot;
    std::uint64_t lowest = UINT64_MAX;
    const auto    weigh  = [&](std::size_t s) {
        if (!idle(s)) return;
        const std::uint64_t value = worth(s);
        if (victim == noSlot || value < lowest) victim = s, lowest = value;
    };
    for (int draw = 0; draw < 8; ++draw) weigh(random() % slots);
    for (std::size_t s = 0; victim == noSlot && s < slots; ++s) weigh(s);
    return victim;
}

/// An expert that has just taken a slot. `key` is layer * experts + expert.
struct Taken {
    std::uint32_t slot = 0, key = 0;
    std::uint32_t evicted = noKey;   // who had the slot
    std::uint32_t missed  = 0;       // index in the list of missed positions given to admit()
};

/// Slots drawn for one replacement. With 8, those given up were too often still in use: a missed expert costs a card more than the draws cost the
/// processor, which makes them while the card computes the head (docs/adr/0144).
inline constexpr int candidates = 64;

/// How much an expert is worth keeping, by its key.
using Worth = std::function<std::uint64_t(std::uint32_t)>;

/// The routed experts that device memory holds. Without a configure() it holds nothing and admits nothing.
class DeviceCache {
public:
    void configure(std::size_t layerCount, std::size_t expertCount, std::size_t slotCount) {
        layers = layerCount, experts = expertCount;
        slotOfKey.assign(layers, std::vector<std::int32_t>(experts, -1));
        owner.assign(slotCount, noKey);
        taken = 0;
        random.restart();
        spares.restart();
    }
    bool        enabled() const { return !slotOfKey.empty(); }
    std::size_t slots() const { return owner.size(); }
    std::size_t used() const { return taken; }
    bool        holdsAll() const { return owner.size() >= layers * experts; }
    /// The slot of an expert, -1 when it is not held.
    std::int32_t slotOf(std::size_t layer, std::size_t expert) const { return enabled() ? slotOfKey[layer][expert] : -1; }
    /// slotOf() of every expert of a layer; empty when the cache is not enabled.
    std::span<const std::int32_t> slotsOf(std::size_t layer) const { return enabled() ? std::span<const std::int32_t>(slotOfKey[layer]) : std::span<const std::int32_t>{}; }
    bool         holds(std::uint32_t key) const { return enabled() && slotOfKey[key / experts][key % experts] >= 0; }
    /// The key held by each slot, noKey for a free one.
    const std::vector<std::uint32_t>& owners() const { return owner; }
    std::uint64_t                     drawn() const { return random.drawn(); }

    /// Has `slotCount` slots from now on: those added are free, and the experts of those taken away are forgotten.
    void resize(std::size_t slotCount) {
        for (std::size_t slot = slotCount; slot < owner.size(); ++slot)
            if (owner[slot] != noKey) slotOfKey[owner[slot] / experts][owner[slot] % experts] = -1;
        owner.resize(slotCount, noKey);
        taken = std::min(taken, slotCount);
    }

    /// Empties the slots; the generator goes on.
    void forget() {
        for (auto& layer : slotOfKey) std::fill(layer.begin(), layer.end(), -1);
        std::fill(owner.begin(), owner.end(), noKey);
        taken = 0;
    }
    /// Puts the generators back to where a fresh load leaves them.
    void reseed() {
        random.restart();
        spares.restart();
    }

    /// The worthiest of a few experts held, drawn at random among those that `eligible` accepts: the one that will probably stay the longest.
    /// noKey when none of them is. It draws from a generator of its own: what admit() decides, which recordings replay, does not depend on it.
    std::uint32_t lasting(const std::function<bool(std::uint32_t)>& eligible, const Worth& worth) {
        std::uint32_t found = noKey;
        std::uint64_t most  = 0;
        for (int draw = 0; draw < candidates && !owner.empty(); ++draw) {
            const std::uint32_t key = owner[spares() % owner.size()];
            if (key == noKey) continue;
            const std::uint64_t value = worth(key);
            if ((found == noKey || value > most) && eligible(key)) found = key, most = value;
        }
        return found;
    }

    /// Gives the next free slot to an expert that is not held: what is filled before the router asks.
    std::uint32_t put(std::uint32_t key) {
        if (taken >= owner.size() || key >= layers * experts) throw std::runtime_error("the cache of experts has no free slot for this expert");
        const auto slot                             = static_cast<std::uint32_t>(taken++);
        slotOfKey[key / experts][key % experts] = static_cast<std::int32_t>(slot);
        owner[slot]                             = key;
        return slot;
    }

    /// Takes into the cache the experts of one token at one layer that were not in it: `order` the experts the router chose,
    /// `missed` the positions in `order` of those computed elsewhere. A free slot first, else the slot of a less used expert
    /// (the least used of `candidates` drawn at random), while `replacements` lasts, so that a change of subject cannot flood the
    /// link. Never one of the experts of `order`.
    std::vector<Taken> admit(std::size_t layer, std::span<const std::uint32_t> order, std::span<const std::uint32_t> missed, std::uint32_t& replacements, const Worth& worth) {
        std::vector<Taken> out;
        if (!enabled()) return out;
        for (std::size_t m = 0; m < missed.size(); ++m) {
            const std::uint32_t expert = order[missed[m]];
            if (slotOfKey[layer][expert] >= 0) continue;   // an earlier token of the chunk has just taken it in
            Taken next{.key = static_cast<std::uint32_t>(layer * experts + expert), .missed = static_cast<std::uint32_t>(m)};
            if (taken < owner.size()) next.slot = static_cast<std::uint32_t>(taken++);
            else if (replacements > 0) {
                std::uint32_t victim    = UINT32_MAX;
                std::uint64_t victimUse = UINT64_MAX;
                for (int draw = 0; draw < candidates; ++draw) {
                    const auto          candidate = static_cast<std::uint32_t>(random() % owner.size());
                    const std::uint32_t held      = owner[candidate];
                    if (held / experts == layer && std::find(order.begin(), order.end(), held % experts) != order.end()) continue;   // in use by this very token
                    const std::uint64_t use = worth(held);
                    if (use < victimUse) victim = candidate, victimUse = use;
                }
                if (victim == UINT32_MAX || victimUse >= worth(next.key) + 1) continue;
                next.slot    = victim;
                next.evicted = owner[victim];
                slotOfKey[next.evicted / experts][next.evicted % experts] = -1;
                --replacements;
            }
            else
                continue;
            owner[next.slot]           = next.key;
            slotOfKey[layer][expert]   = static_cast<std::int32_t>(next.slot);
            out.push_back(next);
        }
        return out;
    }

    /// Takes in at once the experts of `wanted`, none of them held, that deserve it: the worthiest first, each in a free slot, else in
    /// that of the least worthy expert held, as long as it is worth more; `most` of them at most. What a prompt asked for, once it is read.
    std::vector<Taken> admitTogether(std::vector<std::uint32_t> wanted, std::size_t most, const Worth& worth) {
        std::vector<Taken> out;
        if (!enabled()) return out;
        const auto byWorth = [&](std::vector<std::uint32_t>& keys, std::size_t count, bool worthiest) {
            std::vector<std::pair<std::uint64_t, std::uint32_t>> weighed;
            for (const auto key : keys) weighed.emplace_back(worth(key), key);
            std::ranges::partial_sort(weighed, weighed.begin() + static_cast<std::ptrdiff_t>(count), [&](const auto& l, const auto& r) {
                return l.first != r.first ? (worthiest ? l.first > r.first : l.first < r.first) : l.second < r.second;
            });
            weighed.resize(count);
            return weighed;
        };
        const auto                 comers = byWorth(wanted, std::min(most, wanted.size()), true);
        std::vector<std::uint32_t> held;
        for (const auto key : owner)
            if (key != noKey) held.push_back(key);
        const auto  leavers = byWorth(held, std::min(comers.size(), held.size()), false);
        std::size_t left    = 0;
        for (std::size_t c = 0; c < comers.size(); ++c) {
            const auto [value, key] = comers[c];
            if (key >= layers * experts || holds(key)) throw std::runtime_error("an expert admitted twice");
            Taken next{.key = key, .missed = static_cast<std::uint32_t>(c)};
            if (taken < owner.size()) next.slot = static_cast<std::uint32_t>(taken++);
            else {
                if (left == leavers.size() || leavers[left].first >= value) break;
                next.evicted = leavers[left++].second;
                next.slot    = static_cast<std::uint32_t>(std::exchange(slotOfKey[next.evicted / experts][next.evicted % experts], -1));
            }
            owner[next.slot]                  = key;
            slotOfKey[key / experts][key % experts] = static_cast<std::int32_t>(next.slot);
            out.push_back(next);
        }
        return out;
    }

    /// Puts the cache where a recording found it.
    void restore(std::span<const std::uint32_t> owners, std::size_t used, std::uint64_t drawn) {
        if (owners.size() != owner.size() || used > owner.size()) throw std::runtime_error("the recorded cache has another size");
        forget();
        for (std::size_t slot = 0; slot < owners.size(); ++slot) {
            const std::uint32_t key = owners[slot];
            if (key == noKey) continue;
            if (key >= layers * experts) throw std::runtime_error("the recorded cache holds an expert the model does not have");
            owner[slot]                             = key;
            slotOfKey[key / experts][key % experts] = static_cast<std::int32_t>(slot);
        }
        taken = used;
        random.restart(drawn);
    }

private:
    std::size_t                            layers = 0, experts = 0, taken = 0;
    std::vector<std::vector<std::int32_t>> slotOfKey;   // [layer][expert], -1 when not held
    std::vector<std::uint32_t>             owner;       // slot -> key
    Draws                                  random{12345}, spares{54321};   // of admit(), of lasting()
};

}   // namespace lm::expertcache
