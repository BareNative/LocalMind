// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2027-01-01
//
// LocalMind — core
// Role: The score of a machine with a model, from the speeds measured by lm.bench, and the best configurations of a search.
// Thread: any (pure functions) | Alloc: heap
// LLM: The formula is shown to the user (docs/adr/0201) and scores are compared over time: change it only with a new ADR. Nothing here is an estimate

module;
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>
export module lm.score;
import lm.json;
import lm.optimise;
import lm.settings;

export namespace lm::score {

/// The time of a typical exchange (lm.optimise) worth 1,000 points: one twice as fast is worth 2,000.
inline constexpr double secondsOfThousand = 100;

/// {points, seconds, readingSeconds, writingSeconds} of a typical exchange at these speeds, in tokens per second; null when one is unknown.
Json of(double promptRate, double generationRate) {
    if (!(promptRate > 0) || !(generationRate > 0)) return {};
    const double reading = optimise::typicalPrompt / promptRate, writing = optimise::typicalAnswer / generationRate;
    return Json::object()
        .set("points", std::round(1000 * secondsOfThousand / (reading + writing)))
        .set("seconds", reading + writing)
        .set("readingSeconds", reading)
        .set("writingSeconds", writing);
}
/// The same of a configuration measured by lm.bench, at its median speeds.
Json of(const Json& configuration) {
    return of(configuration["promptTokensPerSecond"]["median"].asNumber(), configuration["tokensPerSecond"]["median"].asNumber());
}

/// Whether two configurations {id: value} are the same one, in whatever order they were written. As JSON and not as settings::Values, which refuse a
/// setting another version of LocalMind had: old results are read too.
bool sameSettings(const Json& a, const Json& b) {
    return a.members().size() == b.members().size() && std::ranges::all_of(a.members(), [&](const auto& m) { return b.contains(m.first) && b[m.first].dump() == m.second.dump(); });
}

/// What a result of lm.bench says of the machine:
/// {first, best: of() of the configuration measured before any was tried, and of the best one; gain: of speed, from one to the other;
/// podium: the best configurations, at most `places`: [{settings, prompt, generation (tokens per second), score, gain over `first`, close: no clear difference
/// with the one before, kept: the one the search chose, ramBytes, vramBytes}]}.
/// Null when nothing was measured. The CPU reference of a run is no candidate, nor is a configuration whose answers a setting changed, computed by
/// another API than asked, given up after one run or failed: those settings are offered apart (docs/adr/0200).
Json summary(const Json& result, std::size_t places = 3) {
    const auto&              all = result["configurations"].items();
    std::vector<const Json*> ranked;
    const Json*              first = nullptr;
    const auto               secondsOf = [](const Json* c) { return of(*c)["seconds"].asNumber(); };
    for (std::size_t i = result["reference"].asBool(false) ? 1 : 0; i < all.size(); ++i) {
        const Json& c = all[i];
        if (c.contains("error") || of(c).isNull()) continue;
        if (first == nullptr) first = &c;
        // Against the first: what somebody chose for the whole run is the same for all.
        const bool alters = std::ranges::any_of(settings::all(), [&](const settings::Setting& s) {
            const std::string id(s.id);
            return s.results == settings::Results::different && c["settings"][id].dump() != (*first)["settings"][id].dump();
        });
        // Another API computed in the place of the one asked for, which was not measured.
        const Json &asked = c["settings"]["deviceApi"], &ran = c["inUse"]["deviceApi"];
        const bool  other = &c != first && !asked.isNull() && !ran.isNull() && asked.dump() != ran.dump();
        if (alters || other || c["dropped"].asBool(false)) continue;
        // The same settings measured again are one configuration, at its last measurement.
        const auto same = std::ranges::find_if(ranked, [&](const Json* r) { return sameSettings((*r)["settings"], c["settings"]); });
        if (same != ranked.end()) *same = &c;
        else ranked.push_back(&c);
    }
    if (first == nullptr) return {};
    std::ranges::stable_sort(ranked, {}, secondsOf);

    Json        kept   = Json::object();   // what the search ended with: what it was given, and what it chose over it
    const Json& choice = result["choice"];
    for (const Json* part : {&choice["under"]["fixed"], &choice["values"]})
        for (const auto& [id, value] : part->members()) kept.set(id, value);
    const double start  = secondsOf(first);
    Json         podium = Json::array();
    for (std::size_t i = 0; i < std::min(places, ranked.size()); ++i) {
        const Json& c = *ranked[i];
        podium.push(Json::object()
                        .set("settings", c["settings"])
                        .set("prompt", c["promptTokensPerSecond"]["median"])
                        .set("generation", c["tokensPerSecond"]["median"])
                        .set("score", of(c))
                        .set("gain", start / secondsOf(&c) - 1)
                        .set("close", i > 0 && secondsOf(&c) < secondsOf(ranked[i - 1]) * (1 + optimise::leastGain))
                        .set("kept", !choice.isNull() && sameSettings(c["settings"], kept))
                        .set("ramBytes", c["memory"]["ram"]["peakBytes"])
                        .set("vramBytes", c["memory"]["vram"]["bytes"]));
    }
    const Json best = ranked.empty() ? of(*first) : of(*ranked.front());
    return Json::object().set("first", of(*first)).set("best", best).set("gain", start / best["seconds"].asNumber() - 1).set("podium", std::move(podium));
}

}   // namespace lm::score
