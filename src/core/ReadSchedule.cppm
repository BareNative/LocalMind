// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: What other ways of scheduling expert reads could have done on a recorded run: coalescing of adjacent extents, reads by position, and prefetch of the next layer from usage or from what followed before.
// Thread: any | Alloc: heap (the counts of the pairs of experts: layers x experts x experts)
// LLM: A prediction uses only what the run had seen when it is made; nothing is read and no policy of the engine is replayed (ADR 0050)

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
export module lm.readsched;
import lm.json;
import lm.routes;

export namespace lm::readsched {

struct Options {
    std::vector<unsigned> depths      = {1, 2, 4, 8};   // experts prefetched ahead of each request
    double                readSeconds = 0.0007;         // of a few experts read together: a prefetch issued later than that before its use is late
};

/// {"requests", "asked", "reads", "bytes",
///  "coalescing": {"adjacent", "requestsSaved"}, "order": {"requestsByPosition"},
///  "prefetch": [{"predictor", "depth", "issued", "used", "late", "unused", "usedBytes", "unusedBytes", "readsAvoided"}]}
/// Throws std::runtime_error for a text that is no recording of this version, or one made without an arena.
Json analyse(std::string_view recording, const Options& options = {});

}   // namespace lm::readsched

namespace lm::readsched {
namespace {

    struct Prefetched {
        std::vector<std::uint32_t> keys;
        double                     at = 0;
    };

    /// One predictor at one depth: what it has issued for each layer and what became of it.
    struct Trial {
        bool                    follow = false;   // from the pairs of the previous layer, else from the counts alone
        unsigned                depth  = 1;
        std::vector<Prefetched> pending;          // [layer]
        std::uint64_t           issued = 0, used = 0, late = 0, usedBytes = 0, unusedBytes = 0;
    };

}   // namespace

Json analyse(std::string_view recording, const Options& options) {
    std::size_t                layers = 0, experts = 0;
    std::vector<std::uint32_t> shard;
    std::vector<std::uint64_t> offset, bytes;
    std::vector<char>          resident, onDevice;                 // [key]
    std::vector<std::uint32_t> usage;                              // [key]
    std::vector<std::uint32_t> follows;                            // [layer of the first][expert][expert of the next]
    std::vector<std::unordered_map<std::int64_t, std::vector<std::uint32_t>>> routed;   // [layer][position]
    struct {   // the layer the pass is at, until it has asked the arena or the pass has left it
        std::size_t                layer = 0;
        std::vector<std::uint32_t> route;
        double                     at   = 0;
        bool                       open = false;
    } due;
    std::vector<Trial>         trials;
    std::uint64_t              requests = 0, asked = 0, reads = 0, readBytes = 0, adjacent = 0, byPosition = 0, saved = 0;

    const auto key = [&](const Json& value) {
        const auto k = value.asInt(-1);
        if (k < 0 || static_cast<std::uint64_t>(k) >= shard.size()) throw std::runtime_error("a recorded expert is out of range");
        return static_cast<std::uint32_t>(k);
    };

    // The pass is done with a layer: what was fetched ahead for it meets what it read, none when the device had it all, and
    // the next layer of the same pass is fetched ahead.
    const auto leave = [&](double now, const std::vector<std::uint32_t>& demanded) {
        const std::size_t layer = due.layer;
        for (auto& trial : trials) {
            auto& ahead = trial.pending[layer];
            for (const auto k : ahead.keys) {
                if (std::ranges::find(demanded, k) != demanded.end()) {
                    ++trial.used;
                    trial.usedBytes += bytes[k];
                    if (now - ahead.at < options.readSeconds) ++trial.late;
                }
                else
                    trial.unusedBytes += bytes[k];
            }
            ahead.keys.clear();
            const std::size_t next = layer + 1;
            if (next >= layers) continue;
            std::vector<std::pair<std::uint64_t, std::uint32_t>> scored;
            for (std::size_t e = 0; e < experts; ++e) {
                const auto k = static_cast<std::uint32_t>(next * experts + e);
                if (resident[k] != 0 || onDevice[k] != 0) continue;
                std::uint64_t score = 0;
                if (trial.follow)
                    for (const auto a : due.route) score += follows[(layer * experts + a) * experts + e];
                else score = usage[k];
                if (score > 0) scored.emplace_back(score, k);
            }
            const auto count = std::min<std::size_t>(trial.depth, scored.size());
            std::ranges::partial_sort(scored, scored.begin() + static_cast<std::ptrdiff_t>(count), [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            trial.pending[next].at = now;
            for (std::size_t i = 0; i < count; ++i) trial.pending[next].keys.push_back(scored[i].second);
            trial.issued += count;
        }
        due.route.clear();
        due.open = false;
    };

    routes::forEachEvent(
        recording,
        [&](const Json& header) {
            const auto& model = header["model"];
            layers  = static_cast<std::size_t>(model["layers"].asInt());
            experts = static_cast<std::size_t>(model["experts"].asInt());
            if (layers == 0 || experts == 0 || layers > 1024 || experts > 4096) throw std::runtime_error("the recorded model has no sensible shape");
            for (const auto& e : header["extents"].items()) {
                if (e.items().size() != 3) throw std::runtime_error("a recorded extent is out of range");
                shard.push_back(static_cast<std::uint32_t>(e.items()[0].asInt()));
                offset.push_back(static_cast<std::uint64_t>(e.items()[1].asInt()));
                bytes.push_back(static_cast<std::uint64_t>(e.items()[2].asInt()));
            }
            if (shard.size() != layers * experts) throw std::runtime_error("the recording was made without an arena: it has no expert reads to schedule");
            resident.assign(shard.size(), 0), onDevice.assign(shard.size(), 0), usage.assign(shard.size(), 0);
            follows.assign(layers * experts * experts, 0);
            routed.assign(layers, {});
            for (const auto& owner : header["cache"]["owners"].items())
                if (owner.asInt(-1) >= 0) onDevice[key(owner)] = 1;
            for (const auto& held : header["arena"]["experts"].items())
                if (held.asInt(-1) >= 0) resident[key(held)] = 1;
            for (const bool follow : {false, true})
                for (const auto depth : options.depths) trials.push_back({follow, depth, std::vector<Prefetched>(layers), 0, 0, 0, 0, 0});
        },
        [&](const Json& event) {
            const auto kind = event["e"].asString();
            if (kind == "lookup") {
                const auto l = event["l"].asInt(-1), p = event["p"].asInt(-1);
                if (l < 0 || static_cast<std::size_t>(l) >= layers) throw std::runtime_error("a recorded layer is out of range");
                // Before anything is learnt from this layer: what was fetched ahead of it could not know its experts.
                if (due.open && due.layer != static_cast<std::size_t>(l)) leave(due.at, {});
                std::vector<std::uint32_t> order;
                for (const auto& x : event["x"].items()) {
                    const auto e = x.asInt(-1);
                    if (e < 0 || static_cast<std::size_t>(e) >= experts) throw std::runtime_error("a recorded expert is out of range");
                    order.push_back(static_cast<std::uint32_t>(e));
                    ++usage[static_cast<std::size_t>(l) * experts + static_cast<std::size_t>(e)];
                }
                // What the same token chose one layer before is what the next layer is learnt to follow.
                if (l > 0)
                    if (const auto before = routed[static_cast<std::size_t>(l - 1)].find(p); before != routed[static_cast<std::size_t>(l - 1)].end())
                        for (const auto a : before->second)
                            for (const auto b : order) ++follows[(static_cast<std::size_t>(l - 1) * experts + a) * experts + b];
                due.layer = static_cast<std::size_t>(l), due.open = true, due.at = event["t"].asNumber();
                due.route.insert(due.route.end(), order.begin(), order.end());
                routed[static_cast<std::size_t>(l)][p] = std::move(order);
            }
            else if (kind == "admit") {
                for (const auto& taken : event["k"].items()) {
                    if (taken.items().size() != 3) throw std::runtime_error("a recorded admission is out of range");
                    onDevice[key(taken.items()[1])] = 1;
                    if (taken.items()[2].asInt(-1) >= 0) onDevice[key(taken.items()[2])] = 0;
                }
            }
            else if (kind == "put") {
                for (const auto& k : event["k"].items()) onDevice[key(k)] = 1;
            }
            else if (kind == "forget" || kind == "restart") {
                if (due.open) leave(due.at, {});
                if (kind == "forget" || event["forget"].asBool()) std::fill(onDevice.begin(), onDevice.end(), 0);
                if (kind == "restart") std::fill(resident.begin(), resident.end(), 0), std::fill(usage.begin(), usage.end(), 0U);
            }
            else if (kind == "arena") {
                if (event["k"].items().empty()) return;
                const double      now   = event["t"].asNumber();
                const std::size_t layer = key(event["k"].items().front()) / experts;
                if (due.open && due.layer != layer) leave(due.at, {});
                due.layer = layer;
                ++requests;
                asked += event["k"].size();
                std::vector<std::uint32_t> demanded;
                for (const auto& r : event["r"].items()) {
                    if (r.items().size() != 3) throw std::runtime_error("a recorded read is out of range");
                    demanded.push_back(key(r.items()[1]));
                    if (r.items()[2].asInt(-1) >= 0) resident[key(r.items()[2])] = 0;
                    resident[demanded.back()] = 1;
                }
                reads += demanded.size();
                for (const auto k : demanded) readBytes += bytes[k];
                // Reads that touch in their file could be one; and the request may already be in file order.
                const auto before = [&](std::uint32_t a, std::uint32_t b) { return shard[a] != shard[b] ? shard[a] < shard[b] : offset[a] < offset[b]; };
                if (!demanded.empty()) {
                    byPosition += std::ranges::is_sorted(demanded, before) ? 1 : 0;
                    auto sorted = demanded;
                    std::ranges::sort(sorted, before);
                    for (std::size_t i = 1; i < sorted.size(); ++i)
                        if (shard[sorted[i]] == shard[sorted[i - 1]] && offset[sorted[i - 1]] + bytes[sorted[i - 1]] == offset[sorted[i]]) ++adjacent, ++saved;
                }
                leave(now, demanded);
            }
        });
    if (due.open) leave(due.at, {});
    if (requests == 0) throw std::runtime_error("the recording asks the arena nothing");

    Json prefetch = Json::array();
    for (auto& trial : trials) {
        for (const auto& ahead : trial.pending)   // fetched for a request that never came
            for (const auto k : ahead.keys) trial.unusedBytes += bytes[k];
        prefetch.push(Json::object()
                          .set("predictor", trial.follow ? "follow" : "usage")
                          .set("depth", trial.depth)
                          .set("issued", trial.issued)
                          .set("used", trial.used)
                          .set("late", trial.late)
                          .set("unused", trial.issued - trial.used)
                          .set("usedBytes", trial.usedBytes)
                          .set("unusedBytes", trial.unusedBytes)
                          .set("readsAvoided", reads > 0 ? static_cast<double>(trial.used - trial.late) / static_cast<double>(reads) : 0.0));
    }
    return Json::object()
        .set("requests", requests)
        .set("asked", asked)
        .set("reads", reads)
        .set("bytes", readBytes)
        .set("coalescing", Json::object().set("adjacent", adjacent).set("requestsSaved", reads > 0 ? static_cast<double>(saved) / static_cast<double>(reads) : 0.0))
        .set("order", Json::object().set("requestsByPosition", byPosition))
        .set("prefetch", std::move(prefetch));
}

}   // namespace lm::readsched
