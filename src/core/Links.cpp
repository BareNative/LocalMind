// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: Directed links between memory domains: latency and bandwidth by size, the route between two domains, their public form.
// Thread: any (pure functions) | Alloc: heap
// LLM: A link has a direction and a load; what was not measured is unknown: never answer with the other direction or with the idle figures

module;
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
module lm.hw;

namespace lm::hw {

namespace {
    /// The time of a transfer of `bytes`: between two measured sizes, on the line that joins them; below the smallest,
    /// its time (the latency of a submission); above the largest, at its rate.
    double timeOf(const std::vector<LinkPoint>& points, std::uint64_t bytes, double LinkPoint::*percentile) {
        const auto after = std::find_if(points.begin(), points.end(), [&](const LinkPoint& p) { return p.bytes >= bytes; });
        if (after == points.begin()) return (*after).*percentile;
        if (after == points.end()) return points.back().*percentile * static_cast<double>(bytes) / static_cast<double>(points.back().bytes);
        const auto&  before = *(after - 1);
        const double along  = static_cast<double>(bytes - before.bytes) / static_cast<double>(after->bytes - before.bytes);
        return before.*percentile + along * ((*after).*percentile - before.*percentile);
    }

    const DirectedLink* find(const std::vector<DirectedLink>& links, std::string_view from, std::string_view to, LinkLoad load) {
        const auto found = std::find_if(links.begin(), links.end(),
                                        [&](const DirectedLink& l) { return l.from == from && l.to == to && l.load == load && !l.points.empty(); });
        return found == links.end() ? nullptr : &*found;
    }
}   // namespace

const char* name(LinkLoad load) {
    switch (load) {
    case LinkLoad::idle: return "idle";
    case LinkLoad::compute: return "compute";
    case LinkLoad::deviceCompute: return "deviceCompute";
    case LinkLoad::storage: return "storage";
    case LinkLoad::reverse: return "reverse";
    }
    return "";
}

LinkPoint linkPoint(std::uint64_t bytes, std::vector<double> microseconds) {
    if (microseconds.empty()) return {bytes, 0, 0};
    std::sort(microseconds.begin(), microseconds.end());
    // Nearest rank: a value that was measured, never one between two of them.
    const auto at = [&](double share) {
        const auto rank = static_cast<std::size_t>(std::ceil(share * static_cast<double>(microseconds.size())));
        return microseconds[std::clamp<std::size_t>(rank, 1, microseconds.size()) - 1];
    };
    return {bytes, at(0.5), at(0.95)};
}

Route route(const std::vector<DirectedLink>& links, std::string_view from, std::string_view to, std::uint64_t bytes, LinkLoad load) {
    if (const auto* direct = find(links, from, to, load))
        return {true, direct->verified, {}, timeOf(direct->points, bytes, &LinkPoint::p50Us), timeOf(direct->points, bytes, &LinkPoint::p95Us)};
    // Between two devices nothing but the host is known to be reachable: a copy in, then a copy out.
    if (from == "host" || to == "host") return {};
    const auto* in  = find(links, from, "host", load);
    const auto* out = find(links, "host", to, load);
    if (in == nullptr || out == nullptr) return {};
    return {true, in->verified && out->verified, "host", timeOf(in->points, bytes, &LinkPoint::p50Us) + timeOf(out->points, bytes, &LinkPoint::p50Us),
            timeOf(in->points, bytes, &LinkPoint::p95Us) + timeOf(out->points, bytes, &LinkPoint::p95Us)};
}

Json toJson(const std::vector<DirectedLink>& links) {
    Json out = Json::array();
    for (const auto& link : links) {
        Json points = Json::array();
        for (const auto& p : link.points) {
            Json point = Json::object().set("bytes", p.bytes).set("p50Us", p.p50Us).set("p95Us", p.p95Us);
            if (p.p50Us > 0) point.set("GBps", static_cast<double>(p.bytes) / p.p50Us / 1000.0);
            points.push(std::move(point));
        }
        out.push(Json::object().set("from", link.from).set("to", link.to).set("load", name(link.load)).set("verified", link.verified).set("points", std::move(points)));
    }
    return out;
}

bool shareRootPort(const Gpu& a, const Gpu& b) {
    return !a.rootPort.empty() && a.rootPort == b.rootPort && a.pciAddress != b.pciAddress;
}

}   // namespace lm::hw
