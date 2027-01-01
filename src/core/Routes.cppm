// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: The recorded routes of a run (which experts each token used at each layer, what the caches did with them) as JSON lines, their replay against the cache policy, and the routes a run is made to follow.
// Thread: any for the recorder (the engine records from its thread and its helper); a replay is single | Alloc: heap
// LLM: The format is shared with the disk experiments of #174 and described in docs/inference/routes.md: a change needs a new version. It holds no prompt, no token id and no weight

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module lm.routes;
import lm.expertcache;
import lm.json;
import lm.util;

export namespace lm::routes {

inline constexpr const char* formatName = "localmind.routes";
inline constexpr int         formatVersion = 1;

/// What one use by a generated token adds to the worth of an expert, on top of the count of its uses, and how many tokens halve it. A
/// prompt or a profile only counts uses, so that 256 of them weigh as much as a fresh one (docs/adr/0113).
inline constexpr std::uint32_t recentUse = 256;
inline constexpr std::size_t   recentTokens = 256;

/// What the replay starts from: the shape of the mixtures, the caches as they stand and the figures the choice of a victim
/// reads. `key` is layer * experts + expert.
struct Start {
    std::size_t layers = 0, experts = 0, expertsPerToken = 0;
    std::uint64_t expertBytes = 0;

    std::size_t                slots = 0, used = 0;   // of the cache of the device; 0 slots: none
    std::uint64_t              drawn = 0;
    std::vector<std::uint32_t> owners;

    std::size_t                arenaSlots = 0, arenaUsed = 0;   // 0 slots: no arena
    std::uint64_t              arenaDrawn = 0;
    std::vector<std::uint32_t> arena;

    std::vector<std::uint32_t> usage;   // [key]: how often each expert was chosen
    std::vector<std::uint32_t> prior;   // [key], from the saved profile; empty: none
    std::vector<std::uint32_t> recent;  // [key], what the generated tokens used of late; empty: it is not told apart
    std::size_t                aged = 0;   // tokens since `recent` was halved
    /// Where the weights of each expert are, [key]: shard, offset, bytes. Empty without an arena.
    struct Extent {
        std::uint32_t shard = 0;
        std::uint64_t offset = 0, bytes = 0;
    };
    std::vector<Extent> extents;
};

/// An expert an arena request had to read.
struct ArenaRead {
    std::uint32_t expert = 0, slot = 0, evicted = expertcache::noKey;
};

/// Keeps the events of a run, one JSON line each, the first line being the start. Events are dropped, and counted, beyond
/// `capacity` lines.
class Recorder {
public:
    explicit Recorder(std::size_t capacity = std::size_t{1} << 20, double (*clock)() = util::seconds) : limit(capacity), clock(clock) {}

    /// Forgets what was recorded and writes the first line.
    void begin(const Start& start);
    /// The router chose `order` for the token at `position` in layer `layer`; `held` are the positions in `order` of the
    /// experts the device cache computes.
    void lookup(std::uint64_t position, std::size_t layer, std::span<const std::uint32_t> order, std::span<const std::uint32_t> held);
    /// The experts of `order` at the positions `missed` were offered to the cache, which could still replace `budget`;
    /// `taken` came in.
    void admit(std::uint64_t position, std::size_t layer, std::span<const std::uint32_t> order, std::span<const std::uint32_t> missed, std::uint32_t budget,
               std::span<const expertcache::Taken> taken);
    /// The experts of `wanted` (keys) were offered to the cache together, `most` of them at most; `taken` came in.
    void together(std::span<const std::uint32_t> wanted, std::size_t most, std::span<const expertcache::Taken> taken);
    /// The experts of `order` are counted as used.
    void use(std::size_t layer, std::span<const std::uint32_t> order, bool recent = false, bool generated = false);
    /// The recent uses were halved.
    void age();
    /// The arena was asked for `asked` (keys) and had to read `read`.
    void arena(std::span<const std::uint32_t> asked, std::span<const ArenaRead> read);
    /// The slot of the arena that held `held` now holds `instead`, which was in the device (lm::expertcache::noKey: nothing).
    void exchange(std::uint32_t held, std::uint32_t instead);
    /// Experts put in free slots of the device before anything asks for them.
    void put(std::span<const std::uint32_t> keys);
    /// The cache of the device has `slots` slots from now on.
    void resize(std::size_t slots);
    /// The cache of the device was emptied.
    void forget();
    /// The caches and the counts of use went back to what a fresh load leaves (Engine::restartCaches).
    void restart(bool deviceForgets);

    std::vector<std::string> lines() const {
        const std::scoped_lock lock(mutex);
        return rows;
    }
    std::string text() const {
        std::string out;
        for (const auto& line : lines()) out += line + "\n";
        return out;
    }
    std::uint64_t dropped() const {
        const std::scoped_lock lock(mutex);
        return lost;
    }

private:
    void add(Json event);

    mutable std::mutex       mutex;
    std::vector<std::string> rows;
    std::size_t              limit;
    std::uint64_t            lost = 0;
    double (*clock)();
    double origin = 0;
};

/// How what the router would have chosen compares with the routes imposed on it, a lookup being one token at one layer.
struct Agreement {
    std::uint64_t lookups = 0;       // imposed
    std::uint64_t sameOrder = 0;     // the same experts in the same order
    std::uint64_t sameExperts = 0;   // the same experts, in any order
    std::uint64_t shared = 0;        // experts chosen by both, over `lookups * expertsPerToken`
    std::uint64_t unknown = 0;       // lookups the recording has no route for: the router's own is followed
    Json          toJson() const;
};

/// The routes of a recording, for a run that follows them instead of its router's choice: the workload of two runs is then
/// the same whatever their arithmetic or their caches, which is what a free generation cannot promise (ADR 0035). The last
/// recorded route of a position and layer is the one. Not thread-safe: the engine asks from the thread that routes.
class FixedRoutes {
public:
    /// Throws std::runtime_error for a text that is no recording of this version.
    explicit FixedRoutes(std::string_view recording);

    std::size_t layers() const { return layerCount; }
    std::size_t experts() const { return expertCount; }
    std::size_t expertsPerToken() const { return perToken; }
    std::size_t size() const { return routes.size(); }

    /// The route recorded at this position and layer; null when there is none.
    const std::vector<std::uint32_t>* at(std::uint64_t position, std::size_t layer) const {
        const auto found = routes.find({position, layer});
        return found == routes.end() ? nullptr : &found->second;
    }
    /// The route to follow at this position and layer, where the router chose `own`; null when there is none. Counted.
    const std::vector<std::uint32_t>* take(std::uint64_t position, std::size_t layer, std::span<const std::uint32_t> own);
    const Agreement&                  agreement() const { return counts; }
    void                              resetAgreement() { counts = {}; }

private:
    std::size_t                                                              layerCount = 0, expertCount = 0, perToken = 0;
    std::map<std::pair<std::uint64_t, std::size_t>, std::vector<std::uint32_t>> routes;
    Agreement                                                                counts;
};

/// What a replay found. `mismatches`: {line, what}, the first 20 decisions the recording made differently; empty: the policy
/// reproduces them all.
///
/// `optimal`: what is left of the misses to a cache of as many slots that knows the experts to come, and gives up or leaves out the one needed
/// the furthest from now (Belady). It takes in an expert as soon as it was missed, or when the policy was given it: no choice of what to keep does
/// better. `generated` tells apart the tokens of the answers, each of which starts from what the policy held (docs/inference/routes.md).
struct Outcome {
    struct Bound {
        std::uint64_t lookups = 0, misses = 0, optimalMisses = 0;
    };
    Bound         all, generated;
    std::uint64_t events = 0, lookups = 0, hits = 0, misses = 0, uploads = 0, evictions = 0;
    std::uint64_t arenaRequests = 0, arenaReads = 0, arenaEvictions = 0, arenaBytes = 0;
    std::uint64_t differences = 0;
    Json          mismatches = Json::array();
    Json          toJson() const;
};

/// What the arena of a recorded run read, for a benchmark that reads the same experts in the same order. These are the
/// reads the run made, whatever its arena held and gave up: no policy is replayed to find them.
struct ArenaWorkload {
    struct Request {
        std::vector<std::uint32_t> keys;          // the experts read for one request, never empty
        double                     seconds = 0;   // since the start of the recording
    };
    std::vector<Start::Extent> extents;   // [key]
    std::size_t                slots = 0;
    std::vector<Request>       requests;
};
/// Throws std::runtime_error for a text that is no recording of this version, or one made without an arena.
ArenaWorkload arenaRequests(std::string_view text);

/// The lines of a recording of this version, for a reader of its own: the first one, then each event in order.
void forEachEvent(std::string_view text, const std::function<void(const Json&)>& header, const std::function<void(const Json&)>& event);

/// Plays the events of a recording against the cache policy of this build and compares each decision with the recorded one.
/// Throws std::runtime_error for a text that is no recording of this version.
Outcome replay(std::string_view text);

}   // namespace lm::routes

namespace lm::routes {
namespace {

    Json list(std::span<const std::uint32_t> values) {
        Json out = Json::array();
        for (const auto v : values) out.push(v);
        return out;
    }
    /// Keys, the absent one written -1.
    Json keys(std::span<const std::uint32_t> values) {
        Json out = Json::array();
        for (const auto v : values) out.push(v == expertcache::noKey ? Json(-1) : Json(v));
        return out;
    }
    /// Values below `below`; -1, nobody, only where the format allows an empty slot.
    std::vector<std::uint32_t> numbers(const Json& array, std::uint64_t below, bool mayBeAbsent = false) {
        std::vector<std::uint32_t> out;
        for (const auto& v : array.items()) {
            const auto n = v.asInt(-2);
            if (n == -1 && mayBeAbsent) out.push_back(expertcache::noKey);
            else if (n < 0 || static_cast<std::uint64_t>(n) >= below) throw std::runtime_error("a recorded value is out of range");
            else out.push_back(static_cast<std::uint32_t>(n));
        }
        return out;
    }

}   // namespace

void Recorder::begin(const Start& start) {
    Json header = Json::object();
    header.set("format", formatName).set("version", formatVersion);
    header.set("model", Json::object().set("layers", start.layers).set("experts", start.experts).set("expertsPerToken", start.expertsPerToken).set("expertBytes", start.expertBytes));
    header.set("cache", Json::object().set("slots", start.slots).set("used", start.used).set("drawn", start.drawn).set("owners", keys(start.owners)));
    header.set("arena", Json::object().set("slots", start.arenaSlots).set("used", start.arenaUsed).set("drawn", start.arenaDrawn).set("experts", keys(start.arena)));
    header.set("usage", list(start.usage)).set("prior", list(start.prior)).set("recent", list(start.recent)).set("aged", start.aged);
    Json extents = Json::array();
    for (const auto& e : start.extents) extents.push(Json::array().push(e.shard).push(e.offset).push(e.bytes));
    header.set("extents", std::move(extents));
    const std::scoped_lock lock(mutex);
    rows.clear();
    lost   = 0;
    origin = clock();
    rows.push_back(header.dump());
}

void Recorder::add(Json event) {
    const std::scoped_lock lock(mutex);
    if (rows.empty() || rows.size() > limit) {
        ++lost;
        return;
    }
    event.set("t", clock() - origin);
    rows.push_back(event.dump());
}

void Recorder::lookup(std::uint64_t position, std::size_t layer, std::span<const std::uint32_t> order, std::span<const std::uint32_t> held) {
    add(Json::object().set("e", "lookup").set("p", position).set("l", layer).set("x", list(order)).set("h", list(held)));
}

void Recorder::admit(std::uint64_t position, std::size_t layer, std::span<const std::uint32_t> order, std::span<const std::uint32_t> missed, std::uint32_t budget,
                     std::span<const expertcache::Taken> taken) {
    Json out = Json::array();
    for (const auto& t : taken) out.push(Json::array().push(t.slot).push(t.key).push(t.evicted == expertcache::noKey ? Json(-1) : Json(t.evicted)));
    add(Json::object().set("e", "admit").set("p", position).set("l", layer).set("x", list(order)).set("m", list(missed)).set("b", budget).set("k", std::move(out)));
}

void Recorder::together(std::span<const std::uint32_t> wanted, std::size_t most, std::span<const expertcache::Taken> taken) {
    Json out = Json::array();
    for (const auto& t : taken) out.push(Json::array().push(t.slot).push(t.key).push(t.evicted == expertcache::noKey ? Json(-1) : Json(t.evicted)));
    add(Json::object().set("e", "together").set("x", list(wanted)).set("b", most).set("k", std::move(out)));
}

void Recorder::use(std::size_t layer, std::span<const std::uint32_t> order, bool recent, bool generated) {
    auto event = Json::object().set("e", "use").set("l", layer).set("x", list(order));
    if (recent) event.set("recent", true);
    else if (generated) event.set("generated", true);
    add(std::move(event));
}
void Recorder::age() { add(Json::object().set("e", "age")); }

void Recorder::arena(std::span<const std::uint32_t> asked, std::span<const ArenaRead> read) {
    Json out = Json::array();
    for (const auto& r : read) out.push(Json::array().push(r.slot).push(r.expert).push(r.evicted == expertcache::noKey ? Json(-1) : Json(r.evicted)));
    add(Json::object().set("e", "arena").set("k", list(asked)).set("r", std::move(out)));
}

void Recorder::exchange(std::uint32_t held, std::uint32_t instead) {
    add(Json::object().set("e", "exchange").set("k", Json::array().push(held).push(instead == expertcache::noKey ? Json(-1) : Json(instead))));
}

void Recorder::put(std::span<const std::uint32_t> experts) { add(Json::object().set("e", "put").set("k", list(experts))); }
void Recorder::resize(std::size_t slots) { add(Json::object().set("e", "resize").set("n", slots)); }
void Recorder::forget() { add(Json::object().set("e", "forget")); }
void Recorder::restart(bool deviceForgets) { add(Json::object().set("e", "restart").set("forget", deviceForgets)); }

Json Outcome::toJson() const {
    return Json::object()
        .set("events", events)
        .set("lookups", lookups)
        .set("hits", hits)
        .set("misses", misses)
        .set("uploads", uploads)
        .set("evictions", evictions)
        .set("optimalMisses", all.optimalMisses)
        .set("generated", Json::object().set("lookups", generated.lookups).set("misses", generated.misses).set("optimalMisses", generated.optimalMisses))
        .set("arenaRequests", arenaRequests)
        .set("arenaReads", arenaReads)
        .set("arenaEvictions", arenaEvictions)
        .set("arenaBytes", arenaBytes)
        .set("differences", differences)
        .set("mismatches", mismatches);
}

namespace {

    /// What happened to the device cache, for the one that knows it all.
    struct Step {
        std::vector<std::uint32_t> asked;            // a lookup, by keys
        std::vector<std::uint32_t> given, gone;      // what the policy took in, and what left it
        std::size_t                slots     = 0;
        std::size_t                missed    = 0;   // of `asked`, by the policy
        bool                       generated = false;
        bool                       emptied   = false;
    };

    /// The misses of the best cache over `steps`, which holds `held` at first. An expert no longer needed there is worth no slot, nor is one that the
    /// policy will be given before it is needed: this cache may take it then.
    void playOptimal(std::span<const Step> steps, const std::vector<bool>& held, Outcome::Bound& out) {
        constexpr std::size_t    never = SIZE_MAX;
        std::vector<std::size_t> next(held.size(), never), kept(held.size(), never);   // [key]: when it is asked for next; the same, when it is held
        std::vector<std::vector<std::size_t>> following(steps.size());                 // of the experts asked for or given, once the step is over
        for (std::size_t s = steps.size(); s-- > 0;) {
            for (const auto key : steps[s].asked) following[s].push_back(next[key]);   // a step is a lookup, or gives experts
            for (const auto key : steps[s].given) following[s].push_back(next[key]);
            for (const auto key : steps[s].asked) next[key] = s;
            for (const auto key : steps[s].given) next[key] = never;
        }
        std::set<std::pair<std::size_t, std::uint32_t>> cache;   // by next use, the furthest last
        const auto drop = [&](std::uint32_t key) {
            cache.erase({kept[key], key});
            kept[key] = never;
        };
        const auto offer = [&](std::uint32_t key, std::size_t slots) {
            if (kept[key] != never || next[key] == never || slots == 0) return;
            if (cache.size() >= slots) {
                if (cache.rbegin()->first <= next[key]) return;
                drop(cache.rbegin()->second);
            }
            cache.insert({kept[key] = next[key], key});
        };
        for (std::uint32_t key = 0; key < held.size(); ++key)
            if (held[key]) offer(key, held.size());
        for (std::size_t s = 0; s < steps.size(); ++s) {
            const Step& step = steps[s];
            if (step.emptied)
                while (!cache.empty()) drop(cache.begin()->second);
            while (cache.size() > step.slots) drop(cache.rbegin()->second);
            if (!step.asked.empty()) ++out.lookups, out.misses += step.missed;
            std::vector<bool> hit;
            for (std::size_t i = 0; i < step.asked.size(); ++i) {
                const auto key = step.asked[i];
                next[key]      = following[s][i];
                hit.push_back(kept[key] != never);
                if (hit.back()) drop(key);
            }
            for (std::size_t i = 0; i < step.asked.size(); ++i)   // those held stay before the others come
                if (hit[i]) offer(step.asked[i], step.slots);
            for (std::size_t i = 0; i < step.asked.size(); ++i)
                if (!hit[i]) ++out.optimalMisses, offer(step.asked[i], step.slots);
            for (std::size_t i = 0; i < step.given.size(); ++i) {
                next[step.given[i]] = following[s][step.asked.size() + i];
                offer(step.given[i], step.slots);
            }
        }
    }

    /// The whole recording, then each answer: the lookups of generated tokens up to the next one that is of a prompt.
    void boundMisses(std::span<const Step> steps, std::vector<bool> held, Outcome& out) {
        playOptimal(steps, held, out.all);
        bool fresh = true;   // no token of this answer has been met yet
        for (std::size_t s = 0; s < steps.size(); ++s) {
            const auto ofPrompt = [&](std::size_t i) { return !steps[i].asked.empty() && !steps[i].generated; };
            if (steps[s].generated && std::exchange(fresh, false)) {
                std::size_t end = s;
                while (end < steps.size() && !ofPrompt(end)) ++end;
                playOptimal(steps.subspan(s, end - s), held, out.generated);
            }
            if (ofPrompt(s)) fresh = true;
            if (steps[s].emptied) held.assign(held.size(), false);   // what the policy holds next
            for (const auto key : steps[s].gone) held[key] = false;
            for (const auto key : steps[s].given) held[key] = true;
        }
    }

    /// The state a replay keeps: the device cache itself, and the arena as lm::experts::Store keeps it.
    class Player {
    public:
        explicit Player(const Json& header) {
            const auto& model = header["model"];
            layers  = static_cast<std::size_t>(model["layers"].asInt());
            experts = static_cast<std::size_t>(model["experts"].asInt());
            perToken    = static_cast<std::size_t>(model["expertsPerToken"].asInt());
            expertBytes = static_cast<std::uint64_t>(model["expertBytes"].asInt());
            if (layers == 0 || experts == 0 || perToken == 0 || perToken > experts || layers > 1024 || experts > 65536) throw std::runtime_error("the recorded model has no sensible shape");
            keyCount = layers * experts;
            usage    = numbers(header["usage"], UINT32_MAX);
            prior    = numbers(header["prior"], UINT32_MAX);
            recent   = numbers(header["recent"], UINT32_MAX);
            if (usage.size() != keyCount || (!prior.empty() && prior.size() != keyCount) || (!recent.empty() && recent.size() != keyCount)) throw std::runtime_error("the recorded counts do not match the model");

            const auto& recorded = header["cache"];
            const auto  slots    = static_cast<std::size_t>(recorded["slots"].asInt());
            if (slots > keyCount) throw std::runtime_error("the recorded cache is larger than the model");
            if (slots > 0) {
                device.configure(layers, experts, slots);
                device.restore(numbers(recorded["owners"], keyCount, true), static_cast<std::size_t>(recorded["used"].asInt()), static_cast<std::uint64_t>(recorded["drawn"].asInt()));
            }
            unmatched.resize(layers);
            held.assign(keyCount, false);
            for (const auto key : device.owners())
                if (key != expertcache::noKey) held[key] = true;
            const auto& arena = header["arena"];
            residents         = numbers(arena["experts"], keyCount, true);
            if (residents.size() != static_cast<std::size_t>(arena["slots"].asInt())) throw std::runtime_error("the recorded arena has another size");
            arenaUsed = static_cast<std::size_t>(arena["used"].asInt());
            if (arenaUsed > residents.size()) throw std::runtime_error("the recorded arena has used more slots than it has");
            draws.restart(static_cast<std::uint64_t>(arena["drawn"].asInt()));
            slotOfResident.assign(keyCount, expertcache::noSlot);
            for (std::size_t s = 0; s < residents.size(); ++s)
                if (residents[s] != expertcache::noKey) slotOfResident[residents[s]] = s;
        }

        void apply(const Json& event, std::uint64_t line, Outcome& out) {
            const std::string kind = event["e"].asString();
            const auto        differ = [&](const char* what) {
                if (++out.differences <= 20) out.mismatches.push(Json::object().set("line", line).set("what", what));
            };
            const auto layerOf = [&] {
                const auto l = event["l"].asInt(-1);
                if (l < 0 || static_cast<std::size_t>(l) >= layers) throw std::runtime_error("a recorded layer is out of range");
                return static_cast<std::size_t>(l);
            };
            const auto orderOf = [&] {
                auto order = numbers(event["x"], experts);
                if (order.size() != perToken) throw std::runtime_error("a recorded route has another number of experts");
                return order;
            };
            if (kind == "lookup") {
                const auto                 layer = layerOf();
                const auto                 order = orderOf();
                std::vector<std::uint32_t> held;
                for (std::uint32_t k = 0; k < order.size(); ++k)
                    if (device.slotOf(layer, order[k]) >= 0) held.push_back(k);
                ++out.lookups;
                out.hits += held.size();
                if (device.enabled()) {
                    out.misses += order.size() - held.size();
                    unmatched[layer].push_back(steps.size());
                    auto& step  = stepNow();
                    step.missed = order.size() - held.size();
                    for (const auto e : order) step.asked.push_back(static_cast<std::uint32_t>(layer * experts + e));
                }
                if (held != numbers(event["h"], perToken)) differ("the experts the device holds");
            }
            else if (kind == "admit") {
                const auto layer  = layerOf();
                const auto order  = orderOf();
                const auto missed = numbers(event["m"], perToken);
                auto       budget = static_cast<std::uint32_t>(event["b"].asInt());
                const auto taken  = device.admit(layer, order, missed, budget, [this](std::uint32_t key) { return worth(key); });
                if (!sameAs(taken, event["k"], out)) differ("the experts admitted to the device");
            }
            else if (kind == "together") {
                const auto most  = event["b"].asInt(-1);
                const auto taken = device.admitTogether(numbers(event["x"], keyCount), static_cast<std::size_t>(std::max<std::int64_t>(most, 0)), [this](std::uint32_t key) { return worth(key); });
                if (!sameAs(taken, event["k"], out)) differ("the experts admitted together to the device");
            }
            else if (kind == "use") {
                const auto layer = layerOf();
                const auto order = orderOf();
                if (event["recent"].asBool(false) || event["generated"].asBool(false)) tellGenerated(layer, order);
                else if (!unmatched[layer].empty()) unmatched[layer].pop_front();
                for (const auto e : order) {
                    ++usage[layer * experts + e];
                    if (event["recent"].asBool(false)) {
                        if (recent.empty()) recent.resize(keyCount);
                        recent[layer * experts + e] += recentUse;
                    }
                }
            }
            else if (kind == "age")
                for (auto& uses : recent) uses /= 2;
            else if (kind == "arena") request(numbers(event["k"], keyCount), event["r"], out, differ);
            else if (kind == "exchange") {
                const auto swapped = numbers(event["k"], keyCount, true);
                if (swapped.size() != 2 || swapped[0] == expertcache::noKey) throw std::runtime_error("a recorded exchange has no sense");
                const std::size_t slot = std::exchange(slotOfResident[swapped[0]], expertcache::noSlot);
                if (slot == expertcache::noSlot) return differ("an expert exchanged that the arena does not hold");
                residents[slot] = swapped[1];
                if (swapped[1] == expertcache::noKey) return;
                if (const std::size_t other = std::exchange(slotOfResident[swapped[1]], slot); other != expertcache::noSlot && other != slot) residents[other] = expertcache::noKey;
            }
            else if (kind == "put") {
                auto& step = stepNow();
                for (const auto key : numbers(event["k"], keyCount))
                    if (!device.holds(key)) device.put(key), step.given.push_back(key);
            }
            else if (kind == "resize") {
                const auto slots = event["n"].asInt(-1);
                if (!device.enabled() || slots <= 0 || static_cast<std::size_t>(slots) > keyCount) throw std::runtime_error("a recorded size of the cache has no sense");
                const std::vector<std::uint32_t> before = device.owners();
                device.resize(static_cast<std::size_t>(slots));
                auto& step = stepNow();
                for (const auto key : before)
                    if (key != expertcache::noKey && !device.holds(key)) step.gone.push_back(key);
            }
            else if (kind == "forget") {
                device.forget();
                stepNow().emptied = true;
            }
            else if (kind == "restart") {
                if (event["forget"].asBool()) {
                    device.forget();
                    stepNow().emptied = true;
                }
                device.reseed();
                std::fill(residents.begin(), residents.end(), expertcache::noKey);
                std::fill(slotOfResident.begin(), slotOfResident.end(), expertcache::noSlot);
                std::fill(usage.begin(), usage.end(), 0U);
                std::fill(recent.begin(), recent.end(), 0U);
                arenaUsed = 0;
                draws.restart();
            }
            else
                throw std::runtime_error("unknown recorded event: " + kind);
        }

        /// Once every event is applied.
        void bound(Outcome& out) const {
            if (device.enabled()) boundMisses(steps, held, out);
        }

    private:
        std::uint64_t worth(std::uint32_t key) const { return (prior.empty() ? 0 : prior[key]) + std::uint64_t{usage[key]} + (recent.empty() ? 0 : recent[key]); }

        Step& stepNow() {
            steps.emplace_back().slots = device.slots();
            return steps.back();
        }

        /// The use of a generated token follows its lookup, of the same layer and the same experts; those of the others of its pass may come between.
        void tellGenerated(std::size_t layer, const std::vector<std::uint32_t>& order) {
            auto& waiting = unmatched[layer];
            for (auto at = waiting.begin(); at != waiting.end(); ++at)
                if (std::ranges::equal(steps[*at].asked, order, {}, {}, [&](std::uint32_t e) { return static_cast<std::uint32_t>(layer * experts + e); })) {
                    steps[*at].generated = true;
                    waiting.erase(at);
                    return;
                }
        }

        /// Counts what the cache took, and says whether the recording took the same.
        bool sameAs(const std::vector<expertcache::Taken>& taken, const Json& list, Outcome& out) {
            out.uploads += taken.size();
            auto& step = stepNow();
            for (const auto& t : taken) {
                step.given.push_back(t.key);
                if (t.evicted != expertcache::noKey) step.gone.push_back(t.evicted);
            }
            const auto& recorded = list.items();
            bool        same     = recorded.size() == taken.size();
            for (std::size_t i = 0; i < taken.size(); ++i) {
                const auto evicted = taken[i].evicted == expertcache::noKey ? std::int64_t{-1} : std::int64_t{taken[i].evicted};
                if (taken[i].evicted != expertcache::noKey) ++out.evictions;
                same = same && recorded[i].items().size() == 3 && recorded[i].items()[0].asInt(-2) == taken[i].slot && recorded[i].items()[1].asInt(-2) == taken[i].key &&
                       recorded[i].items()[2].asInt(-2) == evicted;
            }
            return same;
        }

        void request(const std::vector<std::uint32_t>& asked, const Json& recorded, Outcome& out, const auto& differ) {
            if (residents.empty()) throw std::runtime_error("a recorded request to an arena the recording does not have");
            ++out.arenaRequests;
            std::vector<unsigned>    pinned(residents.size(), 0);
            std::vector<std::size_t> missing;
            for (std::size_t i = 0; i < asked.size(); ++i) {
                const auto slot = slotOfResident[asked[i]];
                if (slot == expertcache::noSlot) missing.push_back(i);
                else ++pinned[slot];
            }
            std::vector<ArenaRead> read;
            for (const auto i : missing) {
                const std::uint32_t expert = asked[i];
                std::size_t         chosen = slotOfResident[expert];
                if (chosen == expertcache::noSlot) {
                    if (arenaUsed < residents.size()) chosen = arenaUsed++;
                    else
                        chosen = expertcache::leastWorthy(
                            draws, residents.size(), [&](std::size_t s) { return pinned[s] == 0; },
                            // What the device holds needs no copy in the arena: it goes first.
                            [&](std::size_t s) -> std::uint64_t { return residents[s] == expertcache::noKey || device.holds(residents[s]) ? 0 : worth(residents[s]) + 1; });
                    if (chosen == expertcache::noSlot) throw std::runtime_error("a recorded request does not fit in the arena");
                    read.push_back({expert, static_cast<std::uint32_t>(chosen), residents[chosen]});
                    if (residents[chosen] != expertcache::noKey) slotOfResident[residents[chosen]] = expertcache::noSlot;
                    residents[chosen]      = expert;
                    slotOfResident[expert] = chosen;
                }
                ++pinned[chosen];
            }
            out.arenaReads += read.size();
            out.arenaBytes += read.size() * expertBytes;
            bool same = recorded.items().size() == read.size();
            for (std::size_t i = 0; i < read.size(); ++i) {
                const auto evicted = read[i].evicted == expertcache::noKey ? std::int64_t{-1} : std::int64_t{read[i].evicted};
                if (read[i].evicted != expertcache::noKey) ++out.arenaEvictions;
                same = same && recorded.items()[i].items().size() == 3 && recorded.items()[i].items()[0].asInt(-2) == read[i].slot && recorded.items()[i].items()[1].asInt(-2) == read[i].expert &&
                       recorded.items()[i].items()[2].asInt(-2) == evicted;
            }
            if (!same) differ("what the arena read and gave up");
        }

        std::size_t                layers = 0, experts = 0, perToken = 0, keyCount = 0, arenaUsed = 0;
        std::uint64_t              expertBytes = 0;
        std::vector<std::uint32_t> usage, prior, recent, residents;
        std::vector<std::size_t>   slotOfResident;
        expertcache::DeviceCache   device;
        expertcache::Draws         draws{97};

        std::vector<bool>                    held;        // [key], by the device cache when the recording begins
        std::vector<Step>                    steps;
        std::vector<std::deque<std::size_t>> unmatched;   // [layer]: the lookups whose use has not come yet
    };

}   // namespace

Json Agreement::toJson() const {
    return Json::object().set("lookups", lookups).set("sameOrder", sameOrder).set("sameExperts", sameExperts).set("sharedExperts", shared).set("unknown", unknown);
}

namespace {
    /// Calls `header` with the first line of a recording of this version, then `event` with each following one and its number.
    void read(std::string_view text, const auto& header, const auto& event) {
        std::uint64_t number = 0;
        bool          begun  = false;
        while (!text.empty()) {
            const auto end  = text.find('\n');
            const auto line = text.substr(0, end);
            text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
            ++number;
            if (line.empty()) continue;
            const Json value = Json::parse(std::string(line));
            if (!begun) {
                if (value["format"].asString() != formatName || value["version"].asInt() != formatVersion) throw std::runtime_error("not a recording of routes of this version");
                header(value);
                begun = true;
                continue;
            }
            event(value, number);
        }
        if (!begun) throw std::runtime_error("an empty recording");
    }
}   // namespace

FixedRoutes::FixedRoutes(std::string_view recording) {
    read(
        recording,
        [&](const Json& header) {
            const auto& model = header["model"];
            layerCount        = static_cast<std::size_t>(model["layers"].asInt());
            expertCount       = static_cast<std::size_t>(model["experts"].asInt());
            perToken          = static_cast<std::size_t>(model["expertsPerToken"].asInt());
            if (layerCount == 0 || expertCount == 0 || perToken == 0 || perToken > expertCount) throw std::runtime_error("the recorded model has no sensible shape");
        },
        [&](const Json& event, std::uint64_t) {
            if (event["e"].asString() != "lookup") return;
            const auto position = event["p"].asInt(-1), layer = event["l"].asInt(-1);
            auto       order    = numbers(event["x"], expertCount);
            if (position < 0 || layer < 0 || static_cast<std::size_t>(layer) >= layerCount || order.size() != perToken) throw std::runtime_error("a recorded route does not fit its model");
            routes[{static_cast<std::uint64_t>(position), static_cast<std::size_t>(layer)}] = std::move(order);
        });
}

const std::vector<std::uint32_t>* FixedRoutes::take(std::uint64_t position, std::size_t layer, std::span<const std::uint32_t> own) {
    const auto found = routes.find({position, layer});
    if (found == routes.end()) {
        ++counts.unknown;
        return nullptr;
    }
    const auto& order = found->second;
    std::size_t both  = 0;
    for (const auto e : own) both += std::find(order.begin(), order.end(), e) != order.end() ? 1 : 0;
    ++counts.lookups;
    counts.shared += both;
    counts.sameExperts += both == order.size() ? 1 : 0;
    counts.sameOrder += std::equal(order.begin(), order.end(), own.begin(), own.end()) ? 1 : 0;
    return &order;
}

ArenaWorkload arenaRequests(std::string_view text) {
    ArenaWorkload out;
    read(
        text,
        [&](const Json& header) {
            const auto& model = header["model"];
            const auto  keys  = static_cast<std::uint64_t>(model["layers"].asInt()) * static_cast<std::uint64_t>(model["experts"].asInt());
            out.slots         = static_cast<std::size_t>(header["arena"]["slots"].asInt());
            for (const auto& e : header["extents"].items()) {
                const auto& v = e.items();
                if (v.size() != 3 || v[0].asInt(-1) < 0 || v[1].asInt(-1) < 0 || v[2].asInt(-1) <= 0) throw std::runtime_error("a recorded extent is out of range");
                out.extents.push_back({static_cast<std::uint32_t>(v[0].asInt()), static_cast<std::uint64_t>(v[1].asInt()), static_cast<std::uint64_t>(v[2].asInt())});
            }
            if (out.slots == 0 || keys == 0 || out.extents.size() != keys) throw std::runtime_error("the recording was made without an arena: it has no expert reads to replay");
        },
        [&](const Json& event, std::uint64_t) {
            if (event["e"].asString() != "arena") return;
            ArenaWorkload::Request request{{}, event["t"].asNumber()};
            for (const auto& read : event["r"].items()) {
                const auto key = read.items().size() == 3 ? read.items()[1].asInt(-1) : -1;
                if (key < 0 || static_cast<std::uint64_t>(key) >= out.extents.size()) throw std::runtime_error("a recorded read is out of range");
                request.keys.push_back(static_cast<std::uint32_t>(key));
            }
            if (!request.keys.empty()) out.requests.push_back(std::move(request));
        });
    if (out.requests.empty()) throw std::runtime_error("the recording read nothing into its arena");
    return out;
}

void forEachEvent(std::string_view text, const std::function<void(const Json&)>& header, const std::function<void(const Json&)>& event) {
    read(text, header, [&](const Json& line, std::uint64_t) { event(line); });
}

Outcome replay(std::string_view text) {
    Outcome             out;
    std::vector<Player> player;   // empty until the header is read
    read(
        text, [&](const Json& header) { player.emplace_back(header); },
        [&](const Json& event, std::uint64_t number) {
            ++out.events;
            player.front().apply(event, number, out);
        });
    player.front().bound(out);
    return out;
}

}   // namespace lm::routes
