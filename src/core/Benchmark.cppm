// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — core
// Role: Measures configurations of settings on this machine with a fixed set of prompts: speeds, load time, memory, cache and drafter figures, and the divergence from a reference.
// Thread: the caller's, one measurement at a time, plus one sampling the memory of the process | Alloc: heap
// LLM: Figures of two configurations compare only when each run starts from the same state (restartCaches, greedy, same prompts): keep it so

module;
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
export module lm.bench;
import lm.engine;
import lm.json;
import lm.settings;
import lm.tokenizer;
import lm.util;

export namespace lm::bench {

struct Prompt {
    std::string name, text;
};

struct Level {
    std::string         name;
    std::vector<Prompt> prompts;
    std::uint32_t       tokens  = 32;   // generated per prompt
    unsigned            warmups = 1, runs = 3;
};

/// "quick" or "thorough"; throws std::invalid_argument for another name. The prompts are the same from one version of
/// LocalMind to the next as long as `promptSet` is.
Level level(const std::string& name);
inline constexpr int promptSet = 1;

/// A loaded engine and the settings it runs with.
struct Loaded {
    std::unique_ptr<engine::Engine> engine;
    Json                            inUse;   // {id: value}, what the load decided
};
/// Loads the model with these choices; throws when it cannot.
using Loader = std::function<Loaded(const settings::Values&)>;

struct Hooks {
    std::function<void(double fraction, const std::string& stage)> progress;
    std::function<bool()>                                          cancelled;
};

/// The speeds of the first measured run of a configuration: true drops it without the other runs, clearly beaten as it is.
using Hopeless = std::function<bool(double promptRate, double generationRate)>;

/// The ids each prompt generated, to compare a configuration with the reference.
using Outputs = std::vector<std::vector<std::int32_t>>;

/// Median of the runs, with the least and the greatest of them: what a figure may be trusted to.
Json spread(std::vector<double> values) {
    if (values.empty()) return {};
    std::ranges::sort(values);
    const std::size_t half   = values.size() / 2;
    const double      median = values.size() % 2 != 0 ? values[half] : (values[half - 1] + values[half]) / 2;
    return Json::object().set("median", median).set("min", values.front()).set("max", values.back());
}

/// The value below which a share `q` (0 to 1) of the values lie, between the two nearest when it falls between them; 0
/// without values.
double percentile(std::vector<double> values, double q) {
    if (values.empty()) return 0;
    std::ranges::sort(values);
    const double      at    = std::clamp(q, 0.0, 1.0) * static_cast<double>(values.size() - 1);
    const std::size_t below = static_cast<std::size_t>(at);
    const std::size_t above = std::min(below + 1, values.size() - 1);
    return values[below] + (at - static_cast<double>(below)) * (values[above] - values[below]);
}

/// Where `outputs` leaves `reference`: [{prompt, token}], the first difference of each prompt that has one.
Json divergences(const Level& level, const Outputs& reference, const Outputs& outputs) {
    Json out = Json::array();
    for (std::size_t p = 0; p < std::min(reference.size(), outputs.size()); ++p) {
        const auto [a, b] = std::ranges::mismatch(reference[p], outputs[p]);
        if (a == reference[p].end() && b == outputs[p].end()) continue;
        out.push(Json::object().set("prompt", p < level.prompts.size() ? level.prompts[p].name : std::to_string(p)).set("token", static_cast<std::uint64_t>(a - reference[p].begin())));
    }
    return out;
}

/// How long `configurations` measurements will take, from the speeds expected of one of them: an estimate, to announce.
double expectedSeconds(const Level& level, std::size_t configurations, double tokensPerSecond, double loadSeconds) {
    std::size_t characters = 0;
    for (const auto& prompt : level.prompts) characters += prompt.text.size();
    const double prompt    = static_cast<double>(characters) / 4.0;   // about four characters a token
    const double generated = static_cast<double>(level.prompts.size()) * level.tokens;
    const double rate      = std::max(tokensPerSecond, 0.1);
    const double run       = generated / rate + prompt / (3.0 * rate);   // a prompt is read in chunks, about three times as fast
    return static_cast<double>(configurations) * (loadSeconds + (level.warmups + level.runs) * run);
}

/// The settings that differ between two configurations all act on a loaded engine: no new load is needed.
bool sameLoad(const settings::Values& a, const settings::Values& b) {
    return std::ranges::all_of(settings::all(), [&](const settings::Setting& s) { return !s.reload || a.get(s.id).dump() == b.get(s.id).dump(); });
}

/// Measures configurations one at a time on engines `load` makes, reusing the engine while only live settings change. The
/// outputs of the first one are the reference the others are compared with.
class Session {
public:
    /// `expected`: how many configurations the progress is counted against.
    Session(Level level, Loader load, Hooks hooks = {}, std::size_t expected = 1);
    /// The figures of one configuration; `error` says why there are none, `dropped` that it was given up after one run.
    /// A null result: cancelled.
    Json measure(const settings::Values& values, const Hopeless& hopeless = {});
    bool cancelled() const { return stopped; }
    /// {level, promptSet, prompts, tokens, runs, cancelled} and these configurations.
    Json report(Json configurations) const;
    const Level& measured() const { return level; }

private:
    Level             level;
    Loader            load;
    Hooks             hooks;
    Loaded            current;
    settings::Values  loadedAs;
    double            loadSeconds = 0;
    std::uint64_t     loadPeak    = 0;   // of the engine in memory
    Outputs           reference;
    bool              stopped = false, first = true;
    std::size_t       expected, count = 0, done = 0;
};

/// Measures the configurations one after the other. A configuration that fails says why in its `error` and the others go
/// on. Returns {level, promptSet, tokens, runs, cancelled, configurations: [...]}.
Json measure(const std::vector<settings::Values>& configurations, const Level& level, const Loader& load, const Hooks& hooks = {});

}   // namespace lm::bench

namespace lm::bench {
namespace {

    /// Greatest resident memory seen while it lives, sampled ten times a second and once at each end.
    class Watch {
    public:
        Watch() {
            sample();
            thread = std::thread([this] {
                while (!done) {
                    sample();
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            });
        }
        ~Watch() { stop(); }
        Watch(const Watch&)            = delete;
        Watch& operator=(const Watch&) = delete;
        std::uint64_t stop() {
            done = true;
            if (thread.joinable()) thread.join();
            sample();
            return peak;
        }

    private:
        void sample() { peak = std::max<std::uint64_t>(peak, util::residentBytes()); }
        std::atomic<std::uint64_t> peak{0};
        std::atomic<bool>          done{false};
        std::thread                thread;
    };

    struct Run {
        double        promptTokens = 0, promptSeconds = 0, generatedTokens = 0, generationSeconds = 0;
        std::uint64_t hits = 0, misses = 0, drafted = 0, accepted = 0, storageBytes = 0;
        Outputs       outputs;
        // What a caller sees, from the clock at each token it is given.
        std::vector<double> firstToken, gaps;   // per prompt; between two tokens of one answer
        double              answerSeconds = 0;  // from each request to its last token, or to its end without one, summed
        std::uint64_t       answered      = 0;  // tokens given to the caller
    };

    /// Every prompt, each as a conversation of its own, from the same state of the caches.
    bool readPrompts(engine::Engine& engine, const Level& level, const engine::SamplingOptions& sampling, const std::function<bool()>& cancelled, const std::function<void()>& step, Run& out) {
        engine.restartCaches();
        for (const auto& prompt : level.prompts) {
            if (cancelled && cancelled()) return false;
            engine.reset();
            auto& ids = out.outputs.emplace_back();
            const double asked = util::seconds();
            double       last  = asked;
            const auto   stats = engine.generate({{"user", prompt.text}}, sampling, [&](const engine::TokenEvent& event) {
                const double now = util::seconds();
                if (ids.empty()) out.firstToken.push_back(now - asked);
                else out.gaps.push_back(now - last);
                last = now;
                ids.push_back(event.id);
                return true;
            });
            if (stats.stopReason == "cancelled") return false;
            // A response of no token still took its time: left out, the others would look faster.
            out.answerSeconds += (ids.empty() ? util::seconds() : last) - asked;
            out.answered += ids.size();
            out.storageBytes += stats.expertBytesSsd;
            out.promptTokens += stats.promptTokens - stats.reusedTokens;
            out.promptSeconds += stats.promptSeconds;
            out.generatedTokens += stats.generatedTokens;
            out.generationSeconds += stats.generationSeconds;
            out.hits += stats.expertHits;
            out.misses += stats.expertMisses;
            out.drafted += stats.draftedTokens;
            out.accepted += stats.acceptedTokens;
            step();
        }
        return true;
    }

}   // namespace

Session::Session(Level level, Loader load, Hooks hooks, std::size_t expected)
    : level(std::move(level)), load(std::move(load)), hooks(std::move(hooks)), expected(std::max<std::size_t>(1, expected)) {}

Json Session::measure(const settings::Values& values, const Hopeless& hopeless) {
    const std::size_t each  = (level.warmups + level.runs) * level.prompts.size();
    const std::size_t index = count++;
    expected                = std::max(expected, count);
    done                    = index * each;
    const std::string name  = "configuration " + std::to_string(index + 1) + "/" + std::to_string(expected);
    const auto        tell  = [&](const std::string& stage) {
        if (hooks.progress) hooks.progress(static_cast<double>(done) / static_cast<double>(expected * each), name + ": " + stage);
    };
    const bool isReference = std::exchange(first, false);
    Json       result      = Json::object();
    result.set("settings", values.toJson());
    try {
        if (stopped || (hooks.cancelled && hooks.cancelled())) {
            stopped = true;
            return {};
        }
        const bool reused = current.engine && sameLoad(loadedAs, values);
        if (!reused) {
            tell("loading the model");
            current.engine.reset();   // the memory of the last one is given back before the next is taken
            Watch        loading;
            const double start = util::seconds();
            current            = load(values);
            loadSeconds        = util::seconds() - start;
            loadPeak           = loading.stop();
            loadedAs           = values;
        }
        auto& engine = *current.engine;
        // The settings that act without a load: threads, prompt chunk, draft length.
        engine.setThreads(static_cast<unsigned>(values.get("threads").asInt(0)));
        engine.setPromptChunk(static_cast<std::size_t>(values.get("promptChunk").asInt(static_cast<std::int64_t>(settings::defaultPromptChunk))));
        engine::SamplingOptions sampling;
        sampling.temperature = 0;   // greedy: the same ids from the same computation
        sampling.maxTokens   = level.tokens;
        sampling.cancelled   = hooks.cancelled;
        engine::apply(values, sampling);

        Watch               watch;
        std::vector<double> promptRates, generationRates;
        std::vector<double> firstTokens, medianGaps, tailGaps, usefulRates;
        Run                 total;
        Outputs             outputs;
        bool                stable = true, dropped = false;
        unsigned            measured = 0;   // runs: fewer than asked when the configuration is dropped
        for (unsigned r = 0; r < level.warmups + level.runs && !dropped; ++r) {
            const bool warm = r < level.warmups;
            Run        run;
            const auto stage = warm ? "warm-up" : "run " + std::to_string(r - level.warmups + 1) + "/" + std::to_string(level.runs);
            tell(stage);
            if (!readPrompts(engine, level, sampling, hooks.cancelled, [&] { ++done, tell(stage); }, run)) {
                stopped = true;
                return {};
            }
            if (warm) continue;
            ++measured;
            const double promptRate     = run.promptSeconds > 0 ? run.promptTokens / run.promptSeconds : 0;
            const double generationRate = run.generationSeconds > 0 ? run.generatedTokens / run.generationSeconds : 0;
            if (promptRate > 0) promptRates.push_back(promptRate);
            if (generationRate > 0) generationRates.push_back(generationRate);
            if (!run.firstToken.empty()) firstTokens.push_back(percentile(run.firstToken, 0.5));
            if (!run.gaps.empty()) medianGaps.push_back(percentile(run.gaps, 0.5)), tailGaps.push_back(percentile(run.gaps, 0.95));
            if (run.answerSeconds > 0) usefulRates.push_back(static_cast<double>(run.answered) / run.answerSeconds);
            total.storageBytes += run.storageBytes, total.promptTokens += run.promptTokens, total.answered += run.answered;
            total.hits += run.hits, total.misses += run.misses, total.drafted += run.drafted, total.accepted += run.accepted;
            if (outputs.empty()) {
                outputs = std::move(run.outputs);
                dropped = hopeless && hopeless(promptRate, generationRate);
            }
            else
                stable = stable && run.outputs == outputs;
        }
        const Json description = engine.description();
        result.set("inUse", current.inUse).set("engine", description);
        result.set("loadSeconds", reused ? Json() : Json(loadSeconds));
        result.set("promptTokensPerSecond", spread(promptRates)).set("tokensPerSecond", spread(generationRates));
        const std::uint64_t peakRam = std::max(loadPeak, watch.stop());
        result.set("firstTokenSeconds", spread(firstTokens));
        result.set("tokenGapSeconds", Json::object().set("p50", spread(medianGaps)).set("p95", spread(tailGaps)));
        result.set("usefulTokensPerSecond", spread(usefulRates));
        result.set("promptTokens", total.promptTokens / std::max(1U, measured)).set("generatedTokens", total.answered / std::max(1U, measured));
        result.set("peakRamBytes", peakRam).set("vramBytes", description["vramBytes"]);
        // Each domain with how its figure was had: none of them is an estimate, and none sees more than it says.
        result.set("memory",
                   Json::object()
                       .set("ram", Json::object().set("peakBytes", peakRam).set("how", "resident set of the process, sampled every 100 ms"))
                       .set("vram", Json::object().set("bytes", description["vramBytes"]).set("how", "allocated by the engine, not sampled"))
                       .set("storage", Json::object()
                                           .set("readBytes", total.storageBytes / std::max(1U, measured))
                                           .set("how", "direct reads into the expert arena, per run; pages read behind mapped files are not seen")));
        result.set("expertHitRate", total.hits + total.misses > 0 ? Json(static_cast<double>(total.hits) / static_cast<double>(total.hits + total.misses)) : Json());
        result.set("acceptedDraftRate", total.drafted > 0 ? Json(static_cast<double>(total.accepted) / static_cast<double>(total.drafted)) : Json());
        result.set("stable", stable);
        if (dropped) result.set("dropped", true);
        if (isReference) reference = outputs;
        else if (!reference.empty()) result.set("divergences", divergences(level, reference, outputs));
    }
    catch (const std::exception& e) {
        result.set("error", e.what());
        current.engine.reset();
    }
    return result;
}

Json Session::report(Json configurations) const {
    Json names = Json::array();
    for (const auto& prompt : level.prompts) names.push(prompt.name);
    return Json::object()
        .set("level", level.name)
        .set("promptSet", promptSet)
        .set("prompts", std::move(names))
        .set("tokens", level.tokens)
        .set("runs", level.runs)
        .set("cancelled", stopped)
        .set("configurations", std::move(configurations));
}

Json measure(const std::vector<settings::Values>& configurations, const Level& level, const Loader& load, const Hooks& hooks) {
    Session session(level, load, hooks, configurations.size());
    Json    results = Json::array();
    for (const auto& values : configurations) {
        Json result = session.measure(values);
        if (result.isNull()) break;
        results.push(std::move(result));
    }
    return session.report(std::move(results));
}

Level level(const std::string& name) {
    // A long passage first, so that the reading speed of a prompt is measured on more than a few tokens.
    static const std::string passage =
        "La bibliothèque municipale ouvre ses portes du mardi au samedi. Les lecteurs peuvent emprunter des livres, des revues et des "
        "enregistrements pour trois semaines, et renouveler leur prêt tant que personne d'autre ne les a réservés. Les ouvrages anciens "
        "se consultent sur place, dans la salle du premier étage, après une demande écrite auprès du conservateur. Chaque mois, un comité "
        "de lecture choisit les nouveautés : il tient compte des suggestions déposées à l'accueil, des manques constatés dans les fonds et "
        "du budget accordé par la commune. Les écoles du quartier viennent le jeudi matin pour des ateliers d'écriture, et un club de "
        "traduction se réunit le vendredi soir autour d'un poème choisi à tour de rôle par ses membres. ";
    const std::vector<Prompt> prompts = {
        {"résumé (français)", passage + passage + "Résume en trois phrases le fonctionnement de cette bibliothèque."},
        {"code", "Write a C++ function that returns the n-th Fibonacci number without recursion, then explain its complexity."},
        {"reasoning (English)", "A train leaves at 9:40 and travels 270 km at 90 km/h. At what time does it arrive? Explain each step."},
        {"Deutsch", "Erkläre in einfachen Worten, warum der Himmel tagsüber blau ist und bei Sonnenuntergang rot wird."},
        {"español", "Escribe una carta breve para pedir a un vecino que baje el volumen de la música por la noche."},
        {"long (English)", "The following notes describe a village fair. " + passage + passage + passage + "Translate the main points into English."},
    };
    if (name == "quick") return {name, {prompts[0], prompts[1]}, 32, 1, 3};
    if (name == "thorough") return {name, prompts, 128, 1, 5};
    throw std::invalid_argument("a benchmark is 'quick' or 'thorough', not '" + name + "'");
}

}   // namespace lm::bench
