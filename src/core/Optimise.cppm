// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — core
// Role: Search of the fastest settings on this machine with this model, one setting at a time, and when a measured choice applies to a load.
// Thread: the caller's, as lm.bench | Alloc: heap
// LLM: Only values candidates() gives are tried (never a setting that changes the results, docs/adr/0028); a difference within the spread of the runs is no difference

module;
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
export module lm.optimise;
import lm.bench;
import lm.json;
import lm.settings;

export namespace lm::optimise {

/// The use a setting that acts on both speeds is judged on: tokens of prompt read for tokens generated.
inline constexpr double typicalPrompt = 1000, typicalAnswer = 500;
/// A gain below this is not kept, however narrow the spread of a few runs came out.
inline constexpr double leastGain = 0.02;

/// A setting of the prompt is judged on one that takes about this long to read, of so many tokens at most; on the prompts of the benchmark when
/// the machine reads fewer than the least in that time (docs/adr/0172).
inline constexpr double      readingSeconds = 4;
inline constexpr std::size_t leastReading = 1000, mostReading = 8000;

/// Tokens of the prompt to judge such a setting on, from the speed of the short ones; 0: theirs will do.
std::size_t readingLength(double promptRate) {
    const auto tokens = static_cast<std::size_t>(std::max(0.0, promptRate) * readingSeconds);
    return tokens < leastReading ? 0 : std::min(tokens, mostReading);
}

/// Seconds one unit of the use takes at these speeds: a token for one use, a typical exchange for both. 0 when unknown.
double seconds(settings::Use use, double promptRate, double generationRate) {
    if (use == settings::Use::prompt) return promptRate > 0 ? 1 / promptRate : 0;
    if (use == settings::Use::generation) return generationRate > 0 ? 1 / generationRate : 0;
    return promptRate > 0 && generationRate > 0 ? typicalPrompt / promptRate + typicalAnswer / generationRate : 0;
}

/// The time at the greatest, median and least speeds of a result of lm.bench.
struct Time {
    double best = 0, median = 0, worst = 0;
    bool   known() const { return best > 0; }
};
Time timeOf(const Json& result, settings::Use use) {
    const auto at = [&](const char* which) { return seconds(use, result["promptTokensPerSecond"][which].asNumber(), result["tokensPerSecond"][which].asNumber()); };
    return {at("max"), at("median"), at("min")};
}

/// Whether `candidate` is faster than `current` beyond the spread of both: even its slowest run beats the fastest one.
bool clearlyFaster(const Json& candidate, const Json& current, settings::Use use) {
    const Time a = timeOf(candidate, use), b = timeOf(current, use);
    return a.known() && b.known() && a.worst < b.best && a.median < b.median * (1 - leastGain);
}

const char* nameOf(settings::Use use) {
    return use == settings::Use::prompt ? "Lecture du prompt" : use == settings::Use::generation ? "Génération" : "Échange type";
}

const char* nameOfUse(settings::Use use) { return use == settings::Use::prompt ? "prompt" : use == settings::Use::generation ? "generation" : "both"; }

/// Why `candidate`, measured against `current` whose value is `over`, was not kept: what clearlyFaster() found missing.
std::string whyNot(const Json& candidate, const Json& current, settings::Use use, const std::string& over) {
    const Time a = timeOf(candidate, use), b = timeOf(current, use);
    if (!a.known() || !b.known()) return "Pas de vitesse à comparer.";
    char         text[200];
    const double gain = b.median / a.median - 1;   // of speed
    const char*  what = nameOf(use);
    if (candidate["atMost"].asBool(false)) {   // stopped on its way
        std::snprintf(text, sizeof text, "%s au moins %.0f %% plus %s qu'avec %s : course arrêtée.", what, -100 * gain, use == settings::Use::both ? "lent" : "lente", over.c_str());
        return text;
    }
    if (a.median > b.median * (1 + leastGain))
        std::snprintf(text, sizeof text, "%s %.0f %% plus %s qu'avec %s%s.", what, -100 * gain, use == settings::Use::both ? "lent" : "lente", over.c_str(), candidate["dropped"].asBool(false) ? ", à en juger par une seule course" : "");
    else if (a.median >= b.median * (1 - leastGain))
        std::snprintf(text, sizeof text, "%s : moins de %.0f %% d'écart avec %s.", what, 100 * leastGain, over.c_str());
    else
        std::snprintf(text, sizeof text, "%s %.0f %% plus rapide qu'avec %s, mais les courses des deux se recouvrent.", what, 100 * gain, over.c_str());
    return text;
}

/// What `result` changed of `against`, added to `effect`: the ratios of the speeds, the differences of the memory, whether the answers moved.
Json withEffect(Json effect, const Json& result, const Json& against) {
    const auto ratio = [&](const char* figure) {
        const double now = result[figure]["median"].asNumber(), then = against[figure]["median"].asNumber();
        return now > 0 && then > 0 ? Json(now / then) : Json();
    };
    return effect.set("prompt", ratio("promptTokensPerSecond"))
        .set("generation", ratio("tokensPerSecond"))
        .set("ramBytes", result["peakRamBytes"].asNumber() - against["peakRamBytes"].asNumber())
        .set("vramBytes", result["vramBytes"].asNumber() - against["vramBytes"].asNumber())
        .set("promptTokens", result["promptTokens"])
        .set("promptTokensPerSecond", result["promptTokensPerSecond"]["median"])
        .set("diverged", result["divergences"].isArray() && !result["divergences"].items().empty());
}

/// The settings a measured choice holds for: a load that asks for another of one of them is not what was measured.
inline constexpr const char* conditions[] = {"device", "deviceApi", "contextTokens", "vramGiB", "expertRamGiB", "fp8Emulation", "integerExperts"};

/// What a load uses: `measured` (the `choice` of a search, or null), over which what was asked wins. The measured values are
/// left out altogether when what was asked changes a condition they were measured under. `used` says whether they were.
settings::Values applied(const Json& measured, const settings::Values& asked, bool* used = nullptr) {
    if (used) *used = false;
    if (measured.isNull()) return asked;
    for (const char* id : conditions) {
        const Json value = asked.get(id);
        const Json under = measured["under"][id];   // null: that of a search older than the condition
        if (!value.isNull() && value.dump() != (under.isNull() ? settings::find(id)->fallback : under).dump()) return asked;
    }
    // What the search itself was given to measure under has to be asked of the load too.
    for (const auto& [id, fixed] : measured["under"]["fixed"].members()) {
        const auto* setting = settings::find(id);
        if (!setting) return asked;
        const Json value = asked.get(id);
        if ((value.isNull() ? setting->fallback : value).dump() != fixed.dump()) return asked;
    }
    settings::Values out;
    for (const auto& [id, value] : measured["values"].members()) {
        try {
            out.set(id, value);
        }
        catch (const std::invalid_argument&) {   // a setting of another version of LocalMind
        }
    }
    if (used) *used = !out.empty();
    out.merge(asked);
    return out;
}

/// Told each step of a search as it is taken, as an object with its `step`:
///   first       {prompt, generation (tokens per second), planned: [{id, values}]}: measured with nothing tried yet, and what may be tried
///   planned     {planned}: the same once a value was kept, which opens some values and closes others
///   again       {id, value}: the value in use is measured on a long prompt, which those of this setting are compared on
///   trying      {id, value, over}
///   tried       the same, `use`, `gain` and the members of `effects`, with `speeds: {prompt, generation}` of what is kept from now on, when it is this value
///   offered     {id, value, over} and a member of `offers`, with `speeds`: a value that changes the answers, never kept
///   unmeasured  {id, value, over, reason}
using Observer = std::function<void(const Json& step)>;

/// The steps told so far as one document, for who joins in the middle: {planned, first: {prompt, generation}, best: the same, current: the last
/// `again` or `trying` while it is being measured, else null, steps: what came out of each value, in order}.
class Followed {
public:
    void operator()(const Json& step) {
        const auto kind = step["step"].asString();
        if (kind == "first") {
            const Json speeds = Json::object().set("prompt", step["prompt"]).set("generation", step["generation"]);
            state.set("planned", step["planned"]).set("first", speeds).set("best", speeds);
        }
        else if (kind == "planned") state.set("planned", step["planned"]);
        else if (kind == "trying" || kind == "again") state.set("current", step);
        else {
            Json steps = state["steps"];
            steps.push(step);
            state.set("current", Json()).set("steps", std::move(steps));
            if (step["kept"].asBool(false)) state.set("best", step["speeds"]);
        }
    }
    const Json& document() const { return state; }

private:
    Json state = Json::object().set("planned", Json::array()).set("first", Json()).set("best", Json()).set("current", Json()).set("steps", Json::array());
};

/// Measures what LocalMind does with the `fixed` settings, then the other values of each setting in the order of the list, keeping
/// each one that is clearly faster than what was kept so far; a fixed setting is not tried. `configurations` receives every
/// result. Returns the choice:
/// {values: {id: value}, why: {id: {value, over, use, gain, reason}}, effects: {id: [{value, over, prompt, generation
/// (speed ratios), ramBytes, vramBytes (differences), promptTokens, promptTokensPerSecond, diverged, kept, reason}]}, unmeasured: {id: [{value, reason}]} (what failed or
/// could not run), offers: [...], under: {id: value, fixed: {id: value}}}, or null when nothing could be
/// measured or the search was cancelled. `observe` is told each step, and changes none.
/// `altering`: ids of settings that change the answers or are experiments of the driver (settings::offered()), which somebody asked to see measured too. Each of their other values is measured alone over what was
/// kept, at the end, and goes to `offers`: {id, value, over, gain (of a typical exchange, negative for a loss), changed and source (settings::Cost; null for
/// the arithmetic of the model), the members of `effects` but kept and reason}. None is ever kept (docs/adr/0028). An experimental one also has
/// `experimental`, `clear` (its gain goes beyond the spread of the runs) and, on a machine that reads fast, `reading`: {tokens, over, seconds (to read a long prompt
/// without and with it), gain}. That is what it is for, and the prompts of the benchmark are short.
Json search(bench::Session& session, const settings::Context& context, const settings::Values& fixed, Json& configurations, const Observer& observe = {},
            const std::vector<std::string>& altering = {}) {
    settings::Values chosen = fixed, found;
    Json             why = Json::object(), effects = Json::object(), unmeasured = Json::object();
    Json             best = session.measure(chosen);
    if (best.isNull()) return {};
    configurations.push(best);
    if (best.contains("error")) return {};
    const auto speedsOf = [](const Json& result) {
        return Json::object().set("prompt", result["promptTokensPerSecond"]["median"]).set("generation", result["tokensPerSecond"]["median"]);
    };
    const auto planned = [&] {
        Json planned = Json::array();
        for (const auto& setting : settings::all()) {
            if (fixed.has(setting.id) || !settings::unavailable(setting, context, chosen).empty()) continue;
            Json values = Json::array();
            for (auto& value : settings::candidates(setting, context, best["inUse"]["device"])) values.push(std::move(value));
            if (std::ranges::find(altering, setting.id) != altering.end())
                for (auto& value : settings::alternatives(setting, best["inUse"][std::string(setting.id)])) values.push(std::move(value));
            if (!values.items().empty()) planned.push(Json::object().set("id", std::string(setting.id)).set("values", std::move(values)));
        }
        return planned;
    };
    // A long prompt is read faster than the short ones, which set the first length: it is set again from the speed it shows. False: cancelled.
    const auto lengthen = [&](const settings::Values& values, std::size_t& reading) {
        for (int round = 0; round < 3 && reading < mostReading; ++round) {
            const Json tried = session.read(values, reading, 0, true);
            if (tried.isNull()) return false;
            const std::size_t next = readingLength(tried["promptTokensPerSecond"]["median"].asNumber());
            if (next <= reading + reading / 4) break;
            reading = next;
        }
        return true;
    };
    if (observe) observe(speedsOf(best).set("step", "first").set("planned", planned()));
    for (const auto& setting : settings::all()) {
        const std::string id(setting.id);
        if (fixed.has(id)) continue;
        std::size_t reading = setting.use == settings::Use::prompt ? readingLength(best["promptTokensPerSecond"]["median"].asNumber()) : 0;
        Json              longer;   // the long prompt with what was kept, once there is something to compare with it
        for (const auto& candidate : settings::candidates(setting, context, best["inUse"]["device"])) {
            // What the engine runs with now, or what the list says when the load does not tell.
            const Json current = chosen.has(id) ? chosen.get(id) : best["inUse"].contains(id) ? best["inUse"][id] : setting.fallback;
            if (current.dump() == candidate.dump()) continue;
            if (!settings::unavailable(setting, context, chosen).empty()) break;
            const bool onCpu = best["inUse"]["device"].asString() == "cpu";
            if (setting.needsGpu && setting.type != settings::Type::device && onCpu) break;
            if ((id == "draftTokens" || id == "draftRepeats" || id == "repeatTokens") && best["inUse"]["mtp"].asString() == "off") break;   // no drafter is loaded
            if (const auto api = best["inUse"]["deviceApi"].asString(); id == "rowsPerGroup" && api != "" && api != "vulkan") break;   // they have their own count
            // A thread count of 0 already is the physical cores; the prompt reads with those of the rest.
            if (id == "threads" && current.asInt() == 0 && candidate.asInt() == static_cast<std::int64_t>(context.cores)) continue;
            if (id == "promptThreads") {
                const std::int64_t rest = chosen.get("threads").asInt(context.cores);
                if (candidate.asInt() == (current.asInt() == 0 ? rest : current.asInt())) continue;
            }
            settings::Values trial = chosen;
            trial.set(id, candidate);
            // Each API rounds the trunk as suits it when nobody says, which changes the answers: another is tried, and then used, with the rounding in use.
            // One without those products computes closer to the model, never further. An explicit "auto" asks for the choice of each API, and keeps it.
            const bool sameRounding = id == "deviceApi" && !chosen.has("sixBitTrunk") && best["inUse"]["sixBitTrunk"].isString();
            if (sameRounding) trial.set("sixBitTrunk", best["inUse"]["sixBitTrunk"]);
            const auto step = [&](const char* kind) { return Json::object().set("step", kind).set("id", id).set("value", candidate).set("over", current); };
            if (reading > 0 && longer.isNull()) {
                if (observe) observe(Json::object().set("step", "again").set("id", id).set("value", current));
                if (!lengthen(chosen, reading)) return {};
                longer = session.read(chosen, reading);
                if (longer.isNull()) return {};
                if (!timeOf(longer, setting.use).known()) reading = 0;   // nothing to compare with: the prompts of the benchmark will do
            }
            const Json& against = reading > 0 ? longer : best;
            const Time  before  = timeOf(against, setting.use);
            if (observe) observe(step("trying"));
            Json        result  = reading > 0 ? session.read(trial, reading, longer["waitedSeconds"].asNumber() * 1.25)
                                              : session.measure(trial, [&](double promptRate, double generationRate) {
                                                    const double now = seconds(setting.use, promptRate, generationRate);
                                                    return before.known() && now > before.worst * 1.25;
                                                });
            if (result.isNull()) return {};
            if (reading == 0) configurations.push(result);   // of the same prompts as the others
            const auto without = [&](const std::string& reason) {
                Json list = unmeasured.contains(id) ? unmeasured[id] : Json::array();
                list.push(Json::object().set("value", candidate).set("reason", reason));
                unmeasured.set(id, std::move(list));
                if (observe) observe(step("unmeasured").set("reason", reason));
            };
            if (result.contains("error")) {
                without("Échec : " + result["error"].asString());
                continue;
            }
            // An API that could not drive the device left it to Vulkan: that is not a measurement of this value.
            if (id == "deviceApi" && result["inUse"]["deviceApi"].dump() != candidate.dump()) {
                const auto said = result["engine"]["deviceFallback"].asString();
                without("Vulkan a calculé à sa place" + (said.empty() ? std::string(".") : " : " + said));
                continue;
            }
            bool kept   = !result["dropped"].asBool(false) && clearlyFaster(result, against, setting.use);
            bool shorts = true;   // whether the short prompts lose nothing by it
            Json again;
            if (kept && reading > 0) {
                again = session.measure(trial);
                if (again.isNull()) return {};
                configurations.push(again);
                shorts = !again.contains("error") && !clearlyFaster(best, again, setting.use);
                kept   = shorts;
            }
            const double      gain   = kept ? before.median / timeOf(result, setting.use).median - 1 : 0;
            const std::string reason = [&] {
                if (!shorts) return std::string("Plus rapide sur un long prompt, mais plus lent sur les courts.");
                if (!kept) return whyNot(result, against, setting.use, current.dump());
                char text[160];
                std::snprintf(text, sizeof text, "%s %.0f %% plus rapide qu'avec %s.", nameOf(setting.use), 100 * gain, current.dump().c_str());
                return std::string(text);
            }();
            // What this value alone changed, gains and losses both, against what was kept when it was tried.
            {
                const auto measured = [&](Json effect) { return withEffect(std::move(effect), result, against).set("kept", kept).set("reason", reason); };
                if (observe) observe(measured(step("tried")).set("use", nameOfUse(setting.use)).set("gain", gain).set("speeds", kept ? speedsOf(reading > 0 ? again : result) : Json()));
                Json list = effects.contains(id) ? effects[id] : Json::array();
                list.push(measured(Json::object().set("value", candidate).set("over", current)));
                effects.set(id, std::move(list));
            }
            if (!kept) continue;
            why.set(id, Json::object()
                            .set("value", candidate)
                            .set("over", current)
                            .set("use", nameOfUse(setting.use))
                            .set("gain", gain)
                            .set("reason", reason));
            chosen = std::move(trial);
            found.set(id, candidate);
            if (sameRounding) found.set("sixBitTrunk", chosen.get("sixBitTrunk"));
            if (reading > 0) best = std::move(again), longer = std::move(result);
            else best = std::move(result);
            if (observe) observe(Json::object().set("step", "planned").set("planned", planned()));
        }
    }
    Json offers = Json::array();
    for (const auto& setting : settings::all()) {
        const std::string id(setting.id);
        if (fixed.has(id) || std::ranges::find(altering, id) == altering.end() || !settings::unavailable(setting, context, chosen).empty()) continue;
        if (setting.needsGpu && best["inUse"]["device"].asString() == "cpu") continue;
        // What it depends on may be off without anybody having said so: a device without its kernels.
        if (!setting.dependsOn.empty() && best["inUse"][std::string(setting.dependsOn)].dump() == setting.dependsOff.dump()) continue;
        const Json current = best["inUse"].contains(id) ? best["inUse"][id] : setting.fallback;
        for (const auto& value : settings::alternatives(setting, current)) {
            settings::Values trial = chosen;
            trial.set(id, value);
            const auto step = [&](const char* kind) { return Json::object().set("step", kind).set("id", id).set("value", value).set("over", current); };
            if (observe) observe(step("trying"));
            Json result = session.measure(trial);
            if (result.isNull()) return {};
            configurations.push(result);
            // A device without the kernels of a value computes as before: that is not a measurement of it.
            const bool ignored = result["inUse"].contains(id) && result["inUse"][id].dump() != value.dump();
            if (result.contains("error") || ignored) {
                const std::string reason = ignored ? "Le moteur a gardé " + result["inUse"][id].dump() + "." : "Échec : " + result["error"].asString();
                Json              list   = unmeasured.contains(id) ? unmeasured[id] : Json::array();
                list.push(Json::object().set("value", value).set("reason", reason));
                unmeasured.set(id, std::move(list));
                if (observe) observe(step("unmeasured").set("reason", reason));
                continue;
            }
            const Time now = timeOf(result, settings::Use::both), then = timeOf(best, settings::Use::both);
            const auto* cost  = settings::costOf(setting, value, result["inUse"]);
            Json        offer = withEffect(Json::object().set("id", id).set("value", value).set("over", current), result, best);
            offer.set("gain", now.known() && then.known() ? Json(then.median / now.median - 1) : Json());
            if (setting.experimental) {
                bool clear = clearlyFaster(result, best, settings::Use::both);
                if (std::size_t tokens = readingLength(best["promptTokensPerSecond"]["median"].asNumber()); tokens > 0) {
                    if (!lengthen(trial, tokens)) return {};
                    const Json with = session.read(trial, tokens), without = with.isNull() ? Json() : session.read(chosen, tokens);   // the one in memory first
                    if (without.isNull()) return {};
                    const Time slow = timeOf(without, settings::Use::prompt), fast = timeOf(with, settings::Use::prompt);
                    if (slow.known() && fast.known()) {
                        const double read = with["promptTokens"].asNumber(static_cast<double>(tokens));
                        offer.set("reading", Json::object().set("tokens", read).set("over", slow.median * read).set("seconds", fast.median * read).set("gain", slow.median / fast.median - 1));
                        clear = clear || clearlyFaster(with, without, settings::Use::prompt);
                    }
                }
                offer.set("experimental", true).set("clear", clear);
            }
            offer.set("changed", cost ? Json(cost->changed) : Json()).set("source", cost ? Json(std::string(cost->source)) : Json());
            if (observe) observe(Json(offer).set("step", "offered").set("speeds", speedsOf(result)));
            offers.push(std::move(offer));
        }
    }
    Json under = Json::object();
    for (const char* id : conditions) under.set(id, chosen.has(id) ? chosen.get(id) : best["inUse"].contains(id) ? best["inUse"][id] : settings::find(id)->fallback);
    // The planner decides the device memory and the arena: a load that names one is another condition.
    under.set("vramGiB", chosen.has("vramGiB") ? chosen.get("vramGiB") : Json(0)).set("expertRamGiB", chosen.get("expertRamGiB")).set("fixed", fixed.toJson());
    return Json::object().set("values", found.toJson()).set("why", std::move(why)).set("effects", std::move(effects)).set("unmeasured", std::move(unmeasured)).set("offers", std::move(offers)).set("under", std::move(under));
}

}   // namespace lm::optimise
