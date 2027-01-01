// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — core
// Role: Measures configurations of settings on this machine with a fixed set of prompts: speeds, load time, memory, cache and drafter figures, the divergence from a reference, and paired comparisons.
// Thread: the caller's, one measurement at a time, plus one sampling the memory of the process | Alloc: heap
// LLM: Figures of two configurations compare only when each run starts from the same state (restartCaches, greedy, same prompts): keep it so

module;
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
export module lm.bench;
import lm.engine;
import lm.image;
import lm.json;
import lm.paired;
import lm.routes;
import lm.timeline;
import lm.settings;
import lm.tokenizer;
import lm.util;

export namespace lm::bench {

struct Prompt {
    std::string                           name, text;
    std::shared_ptr<const image::Picture> picture = {};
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
    std::function<bool()>                                          evict;   // drops the model from the page cache; false: could not
    /// What the prompt in progress shows, in tokens per second, for a display: a few times a second at most; 0: nothing new about that one.
    /// No measurement is made of it.
    std::function<void(double promptRate, double generationRate)>  speeds = {};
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

/// Greatest resident memory seen while it lives, sampled ten times a second and once at each end.
class MemoryWatch {
public:
    MemoryWatch() {
        sample();
        thread = std::thread([this] {
            while (!done) {
                sample();
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
    }
    ~MemoryWatch() { stop(); }
    MemoryWatch(const MemoryWatch&)            = delete;
    MemoryWatch& operator=(const MemoryWatch&) = delete;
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

/// What the caller of one generation waited for, and what the process used meanwhile. Made just before the generation,
/// told each token, asked once it is over. Times are those of util::seconds().
class CallerMeter {
public:
    explicit CallerMeter(double now = util::seconds()) : start(now), last(now), cpu(util::processCpuSeconds()) {}
    void token(double now = util::seconds()) {
        if (first) gaps.push_back(now - last);
        else first = now - start;
        last = now;
    }
    /// {firstTokenSeconds, tokenGapSeconds: {count, p50, p95, p99, max}, cpuSeconds, peakRamBytes}. A figure that could not
    /// be had is null: no token, a single one, or a system that does not say.
    Json report() {
        const double        used = util::processCpuSeconds() - cpu;
        const std::uint64_t peak = memory.stop();
        Json                between;
        if (!gaps.empty())
            between = Json::object().set("count", static_cast<std::uint64_t>(gaps.size())).set("p50", percentile(gaps, 0.5))
                          .set("p95", percentile(gaps, 0.95)).set("p99", percentile(gaps, 0.99)).set("max", std::ranges::max(gaps));
        return Json::object()
            .set("firstTokenSeconds", first ? Json(*first) : Json())
            .set("tokenGapSeconds", between)
            .set("cpuSeconds", used > 0 ? Json(used) : Json())
            .set("peakRamBytes", peak > 0 ? Json(peak) : Json());
    }

private:
    double                start, last, cpu;
    std::optional<double> first;
    std::vector<double>   gaps;
    MemoryWatch           memory;
};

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
    /// The reading of one long prompt of about `tokens` tokens, `level.runs` times after a warm-up: what shows a setting of the prompt that a few
    /// hundred tokens hide (docs/adr/0172). A run longer than `longest` seconds ends there and drops the configuration, whose speed is then the most
    /// it could be (`atMost`); 0: none is too long. `waitedSeconds` is what to set it from: it counts the same time, until the first token.
    /// `once`: a single run and no warm-up, to learn about how fast it reads.
    Json read(const settings::Values& values, std::size_t tokens, double longest = 0, bool once = false);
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
    Outputs           longReference;      // what the first long prompt of `longAsked` tokens was answered, for the others of that length
    std::size_t       longAsked = 0;
    double            longLength = 0;     // the tokens it really had
    bool              stopped = false, first = true;
    std::size_t       expected, count = 0, done = 0;

    bool ready(const settings::Values& values);
};

/// Measures the configurations one after the other. A configuration that fails says why in its `error` and the others go
/// on. Returns {level, promptSet, tokens, runs, cancelled, configurations: [...]}.
Json measure(const std::vector<settings::Values>& configurations, const Level& level, const Loader& load, const Hooks& hooks = {});

/// About `tokens` tokens of made-up sentences, the same on every machine: words drawn from the prompts of the levels, so that a mixture of
/// experts does not read the same passage again and again.
std::string longPrompt(std::size_t tokens);

/// The paired comparison of two configurations (docs/inference/mesures.md).
struct Protocol {
    unsigned pairs = static_cast<unsigned>(paired::minimumPairs), warmups = 3;
    bool     traceSecond = false;   // record the spans of the second arm: what the instrumentation costs
    bool     withImage   = false;   // add a prompt that shows a picture
    bool     fixedRoutes = false;   // both arms follow the experts the first one chose (lm.routes)
};

/// Cold starts of both arms, their warm-ups, then `protocol.pairs` pairs run A B, B A, and so on. Returns the runs, the ratios
/// of each metric with their intervals, and the verdict; `cancelled` true when it was stopped. Throws when an arm cannot
/// load or lacks what the protocol asks.
Json compare(const settings::Values& first, const settings::Values& second, const Protocol& protocol, Level level, const Loader& load, const Hooks& hooks = {});

}   // namespace lm::bench

namespace lm::bench {
namespace {

    struct Run {
        double        promptTokens = 0, promptSeconds = 0, generatedTokens = 0, generationSeconds = 0;
        std::uint64_t hits = 0, misses = 0, drafted = 0, accepted = 0, storageBytes = 0;
        double        draftSeconds = 0;
        Outputs       outputs;
        // What a caller sees, from the clock at each token it is given.
        std::vector<double> firstToken, gaps;   // per prompt; between two tokens of one answer
        double              answerSeconds = 0;  // from each request to its last token, or to its end without one, summed
        std::uint64_t       answered      = 0;  // tokens given to the caller
    };

    /// Every prompt, each as a conversation of its own, from the same state of the caches. `around(p, false)` is called
    /// before prompt p and `around(p, true)` after it.
    bool readPrompts(engine::Engine& engine, const Level& level, const engine::SamplingOptions& sampling, const std::function<bool()>& cancelled, const std::function<void()>& step, Run& out,
                     const std::function<void(std::size_t, bool)>& around = {}, const std::function<void(double, double)>& speeds = {}) {
        engine.restartCaches();
        for (std::size_t p = 0; p < level.prompts.size(); ++p) {
            const auto& prompt = level.prompts[p];
            if (cancelled && cancelled()) return false;
            engine.reset();
            auto& ids = out.outputs.emplace_back();
            const double asked = util::seconds();
            double       last  = asked, began = asked, told = asked;   // `began`: the first token
            ChatMessage message{"user", prompt.text};
            if (prompt.picture) message.parts = {{prompt.text, {}}, {{}, prompt.picture}};
            if (around) around(p, false);
            const auto stats = engine.generate({message}, sampling, [&](const engine::TokenEvent& event) {
                const double now = util::seconds();
                if (ids.empty()) out.firstToken.push_back(now - asked), began = now;
                else out.gaps.push_back(now - last);
                last = now;
                ids.push_back(event.id);
                if (speeds && now > began && now - told > 0.25) told = now, speeds(0, static_cast<double>(ids.size() - 1) / (now - began));
                return true;
            });
            if (around) around(p, true);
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
            out.draftSeconds += stats.draftSeconds;
            if (speeds)
                speeds(stats.promptSeconds > 0 ? static_cast<double>(stats.promptTokens - stats.reusedTokens) / stats.promptSeconds : 0,
                       stats.generationSeconds > 0 ? static_cast<double>(stats.generatedTokens) / stats.generationSeconds : 0);
            step();
        }
        return true;
    }

}   // namespace

Session::Session(Level level, Loader load, Hooks hooks, std::size_t expected)
    : level(std::move(level)), load(std::move(load)), hooks(std::move(hooks)), expected(std::max<std::size_t>(1, expected)) {}

/// Loads the model unless the engine in memory will do, and gives it the settings that act without a load. Whether it was loaded.
bool Session::ready(const settings::Values& values) {
    const bool loads = !current.engine || !sameLoad(loadedAs, values);
    if (loads) {
        current.engine.reset();   // the memory of the last one is given back before the next is taken
        MemoryWatch        loading;
        const double start = util::seconds();
        current            = load(values);
        loadSeconds        = util::seconds() - start;
        loadPeak           = loading.stop();
        loadedAs           = values;
    }
    // Threads, prompt chunk; the length of a draft goes with the sampling.
    current.engine->setThreads(static_cast<unsigned>(values.get("threads").asInt(0)));
    current.engine->setPromptChunk(static_cast<std::size_t>(values.get("promptChunk").asInt(static_cast<std::int64_t>(settings::defaultPromptChunk))));
    return loads;
}

Json Session::read(const settings::Values& values, std::size_t tokens, double longest, bool once) {
    Json result = Json::object();
    result.set("settings", values.toJson());
    try {
        const auto cancelled = [&] { return hooks.cancelled && hooks.cancelled(); };
        if (stopped || cancelled()) {
            stopped = true;
            return {};
        }
        const double share = std::min(1.0, static_cast<double>(count) / static_cast<double>(std::max(expected, count)));
        if (hooks.progress) hooks.progress(share, "long prompt");
        ready(values);
        auto&                         engine = *current.engine;
        if (const auto window = engine.contextWindow(); window > 0) tokens = std::min<std::size_t>(tokens, window / 2);   // the text may have more than asked
        const std::vector<ChatMessage> messages{{"user", longPrompt(tokens)}};
        MemoryWatch                   watch;
        std::vector<double>           rates;
        Outputs                       outputs;
        bool                          dropped = false;
        double                        waited  = 0;   // the longest of the runs, from the request to the first token
        if (tokens != longAsked) longAsked = tokens, longLength = 0, longReference.clear();   // another text
        const unsigned                warmups = once ? 0 : level.warmups, runs = once ? 1 : level.runs;
        for (unsigned r = 0; r < warmups + runs && !dropped; ++r) {
            engine.restartCaches();
            engine.reset();
            const double            began = util::seconds();
            const auto              late  = [&] { return longest > 0 && util::seconds() - began > longest; };
            engine::SamplingOptions sampling;
            engine::apply(values, sampling);
            sampling.temperature = 0;
            sampling.maxTokens   = 8;   // enough to see an answer change
            std::vector<std::int32_t> ids;
            sampling.cancelled = [&] { return cancelled() || (ids.empty() && late()); };   // the prompt alone is timed
            double     first = 0;
            const auto stats = engine.generate(messages, sampling, [&](const engine::TokenEvent& event) {
                if (ids.empty()) first = util::seconds() - began;
                ids.push_back(event.id);
                return true;
            });
            if (cancelled()) {
                stopped = true;
                return {};
            }
            if (stats.stopReason == "cancelled") {   // at best this fast
                dropped = true;
                rates.assign(1, (longLength > 0 ? longLength : static_cast<double>(tokens)) / longest);
                break;
            }
            longLength = static_cast<double>(stats.promptTokens - stats.reusedTokens);
            if (hooks.speeds && stats.promptSeconds > 0) hooks.speeds(longLength / stats.promptSeconds, 0);
            if (r < warmups) continue;
            waited = std::max(waited, first);
            if (stats.promptSeconds > 0) rates.push_back(longLength / stats.promptSeconds);
            if (outputs.empty()) outputs.push_back(std::move(ids));
        }
        const Json description = engine.description();
        result.set("inUse", current.inUse).set("engine", description).set("promptTokensPerSecond", spread(rates)).set("promptTokens", longLength).set("waitedSeconds", waited);
        result.set("peakRamBytes", std::max(loadPeak, watch.stop())).set("vramBytes", description["vramBytes"]);
        if (dropped) result.set("dropped", true).set("atMost", true);
        else if (longReference.empty()) longReference = std::move(outputs);
        else result.set("divergences", divergences(level, longReference, outputs));
    }
    catch (const std::exception& e) {
        result.set("error", e.what());
        current.engine.reset();
    }
    return result;
}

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
        if (!reused) tell("loading the model");
        ready(values);
        auto& engine = *current.engine;
        engine::SamplingOptions sampling;
        sampling.temperature = 0;   // greedy: the same ids from the same computation
        sampling.maxTokens   = level.tokens;
        sampling.cancelled   = hooks.cancelled;
        engine::apply(values, sampling);

        MemoryWatch               watch;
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
            if (!readPrompts(engine, level, sampling, hooks.cancelled, [&] { ++done, tell(stage); }, run, {}, hooks.speeds)) {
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

namespace {

    /// A picture with some detail, the same on every machine.
    std::shared_ptr<const image::Picture> gradient(std::uint32_t side) {
        auto picture = std::make_shared<image::Picture>();
        picture->width = picture->height = side;
        for (std::uint32_t y = 0; y < side; ++y)
            for (std::uint32_t x = 0; x < side; ++x)
                for (const std::uint32_t value : {x * 255 / side, y * 255 / side, ((x / 32 + y / 32) % 2) * 255}) picture->rgb.push_back(static_cast<std::uint8_t>(value));
        return picture;
    }

    /// The figures of one run that are compared, and whether a higher one is better.
    struct Metric {
        const char* name;
        bool        higher;
        double (*of)(const Run&);
    };
    constexpr std::array<Metric, 6> metrics{{
        {"firstTokenSeconds", false, [](const Run& r) { return percentile(r.firstToken, 0.5); }},
        {"tokenGapP50Seconds", false, [](const Run& r) { return percentile(r.gaps, 0.5); }},
        {"tokenGapP95Seconds", false, [](const Run& r) { return percentile(r.gaps, 0.95); }},
        {"secondsPerToken", false, [](const Run& r) { return r.answered > 0 ? r.answerSeconds / static_cast<double>(r.answered) : 0; }},
        {"promptTokensPerSecond", true, [](const Run& r) { return r.promptSeconds > 0 ? r.promptTokens / r.promptSeconds : 0; }},
        {"usefulTokensPerSecond", true, [](const Run& r) { return r.answerSeconds > 0 ? static_cast<double>(r.answered) / r.answerSeconds : 0; }},
    }};

    struct Arm {
        settings::Values    values;
        Json                inUse, description, cold;
        std::vector<Run>    runs;
        std::uint64_t       peak = 0, spans = 0;
        timeline::DeviceActivity activity{};   // of the measured runs
        double              activitySeconds = 0;
        Json                criticalPath;   // of the last traced run
        std::uint64_t       imposed = 0, unrecorded = 0, sameExperts = 0;   // lookups of the measured runs, with fixed routes
        bool                stable = true;
    };

}   // namespace

Json compare(const settings::Values& first, const settings::Values& second, const Protocol& protocol, Level level, const Loader& load, const Hooks& hooks) {
    if (protocol.pairs == 0) throw std::invalid_argument("a comparison needs at least one pair of runs");
    if (protocol.withImage) level.prompts.push_back({"image", "Describe this picture.", gradient(224)});
    std::array<Arm, 2> arms{Arm{.values = first}, Arm{.values = second}};
    const bool         shared = sameLoad(first, second);
    Loaded             current;
    timeline::Timeline spans;
    std::vector<std::unique_ptr<routes::FixedRoutes>> followed(level.prompts.size());
    routes::Recorder   recorder;

    const std::size_t each  = 2 * (1 + (shared ? protocol.warmups + protocol.pairs : protocol.pairs * (protocol.warmups + 1))) * level.prompts.size();
    std::size_t       done  = 0;
    std::string       stage;
    const auto        tell  = [&] {
        if (hooks.progress) hooks.progress(std::min(1.0, static_cast<double>(done) / static_cast<double>(each)), stage);
    };
    const auto step      = [&] { ++done, tell(); };
    bool       stopped   = false;
    const auto cancelled = [&] { return stopped = stopped || (hooks.cancelled && hooks.cancelled()); };
    const auto sampling  = [&](const Arm& arm) {
        engine::SamplingOptions out;
        out.temperature = 0;
        out.maxTokens   = level.tokens;
        out.cancelled   = hooks.cancelled;
        engine::apply(arm.values, out);
        return out;
    };
    const auto configure = [&](const Arm& arm) {
        current.engine->setThreads(static_cast<unsigned>(arm.values.get("threads").asInt(0)));
        current.engine->setPromptChunk(static_cast<std::size_t>(arm.values.get("promptChunk").asInt(static_cast<std::int64_t>(settings::defaultPromptChunk))));
    };
    const auto loadArm = [&](std::size_t a) {
        current.engine.reset();   // the memory of the other is given back before this one is taken
        current = load(arms[a].values);
    };

    // One run of an arm on the engine at hand. With fixed routes, the first run of all records them.
    bool       haveRoutes = false;
    const auto run        = [&](std::size_t a, Run& out, bool counted) {
        Arm& arm = arms[a];
        configure(arm);
        const bool recording = protocol.fixedRoutes && !haveRoutes, traced = protocol.traceSecond && a == 1;
        if (traced) spans.clear(), current.engine->setTimeline(&spans);
        const bool finished = readPrompts(*current.engine, level, sampling(arm), hooks.cancelled, step, out, [&](std::size_t p, bool after) {
            if (!protocol.fixedRoutes) return;
            if (recording) {
                current.engine->setRouteRecorder(after ? nullptr : &recorder);
                if (after) followed[p] = std::make_unique<routes::FixedRoutes>(recorder.text());
            }
            else {
                current.engine->setFixedRoutes(after ? nullptr : followed[p].get());
                if (!after) followed[p]->resetAgreement();
                else if (counted) {
                    const auto& agreement = followed[p]->agreement();
                    arm.imposed += agreement.lookups, arm.unrecorded += agreement.unknown, arm.sameExperts += agreement.sameExperts;
                }
            }
        });
        if (traced) {
            current.engine->setTimeline(nullptr);
            arm.spans += spans.spans().size();
            arm.criticalPath = timeline::summarise(spans);
        }
        haveRoutes = haveRoutes || (recording && finished);
        stopped    = stopped || !finished;
        return finished;
    };

    // Cold starts, measured apart: the model out of the page cache, the load, then the first token of the first prompt.
    for (std::size_t a = 0; a < arms.size() && !cancelled(); ++a) {
        Arm& arm = arms[a];
        stage    = std::string("cold start of ") + (a == 0 ? "A" : "B");
        tell();
        current.engine.reset();
        const bool   evicted = hooks.evict && hooks.evict();
        const double start   = util::seconds();
        loadArm(a);
        const double loadSeconds = util::seconds() - start;
        configure(arm);
        Level one = level;
        one.prompts.resize(1);
        Run cold;
        if (!readPrompts(*current.engine, one, sampling(arm), hooks.cancelled, step, cold)) stopped = true;
        arm.cold        = Json::object().set("loadSeconds", loadSeconds).set("firstTokenSeconds", percentile(cold.firstToken, 0.5)).set("droppedFromPageCache", evicted);
        arm.inUse       = current.inUse;
        arm.description = current.engine->description();
    }
    // Runs that warm an engine before what is measured on it.
    const auto warm = [&](std::size_t a) {
        for (unsigned w = 0; w < protocol.warmups && !cancelled(); ++w) {
            stage = std::string("warm-up of ") + (a == 0 ? "A" : "B");
            tell();
            Run ignored;
            run(a, ignored, false);
        }
        return !stopped;
    };
    // With one engine for the two arms, once it is loaded they share what these warm.
    for (std::size_t a = 0; shared && a < arms.size(); ++a) warm(a);
    for (unsigned pair = 0; pair < protocol.pairs && !cancelled(); ++pair) {
        const std::size_t lead = paired::secondArmFirst(pair) ? 1 : 0;
        Run               results[2];
        for (const std::size_t a : {lead, 1 - lead}) {
            if (cancelled()) break;
            // Every measured run of arms loaded apart follows a new load and the same warm-ups. The arm that
            // leads a pair was the last to run: left loaded, half its runs would start from another cache of experts.
            if (!shared) {
                loadArm(a);
                if (!warm(a)) break;
            }
            stage = "pair " + std::to_string(pair + 1) + "/" + std::to_string(protocol.pairs) + ", " + (a == 0 ? "A" : "B");
            tell();
            MemoryWatch                   watch;
            const timeline::DeviceActivity before = current.engine->deviceActivity();
            const double                  began  = util::seconds();
            if (!run(a, results[a], true)) break;
            timeline::DeviceActivity spent = current.engine->deviceActivity();
            spent -= before;
            arms[a].activity += spent;
            arms[a].activitySeconds += util::seconds() - began;
            arms[a].peak = std::max(arms[a].peak, watch.stop());
        }
        if (stopped) break;
        for (std::size_t a = 0; a < arms.size(); ++a) {
            if (!arms[a].runs.empty()) arms[a].stable = arms[a].stable && arms[a].runs.front().outputs == results[a].outputs;
            arms[a].runs.push_back(std::move(results[a]));
        }
    }

    const bool drafting = arms[0].description["drafter"].asBool(false) || arms[1].description["drafter"].asBool(false);
    // Declared before any run: with a drafter the tokens come in bursts, and the gap between two says nothing.
    const std::string primaryName = drafting ? "secondsPerToken" : "tokenGapP50Seconds";
    Json              comparison  = Json::object();
    paired::Estimate  primary;
    std::vector<paired::Estimate> guards;
    for (const auto& metric : metrics) {
        std::vector<double> a, b;
        for (const auto& r : arms[0].runs) a.push_back(metric.of(r));
        for (const auto& r : arms[1].runs) b.push_back(metric.of(r));
        const auto e = paired::estimate(a, b);
        if (primaryName == metric.name) primary = e;
        else if (std::string_view(metric.name) == "firstTokenSeconds" || (!drafting && std::string_view(metric.name) == "tokenGapP95Seconds")) guards.push_back(e);
        comparison.set(metric.name, Json::object()
                                        .set("a", percentile(a, 0.5))
                                        .set("b", percentile(b, 0.5))
                                        .set("ratio", e.pairs > 0 ? Json(e.ratio) : Json())
                                        .set("low", e.pairs > 0 ? Json(e.low) : Json())
                                        .set("high", e.pairs > 0 ? Json(e.high) : Json())
                                        .set("pairs", static_cast<std::uint64_t>(e.pairs))
                                        .set("higherIsBetter", metric.higher));
    }

    Json described = Json::array();
    for (auto& arm : arms) {
        std::uint64_t drafted = 0, accepted = 0, answered = 0, storage = 0;
        double        draftSeconds = 0;
        Json          runs         = Json::array();
        for (const auto& r : arm.runs) {
            Json one = Json::object();
            for (const auto& metric : metrics) one.set(metric.name, metric.of(r));
            runs.push(std::move(one));
            drafted += r.drafted, accepted += r.accepted, answered += r.answered, storage += r.storageBytes, draftSeconds += r.draftSeconds;
        }
        Json out = Json::object()
                       .set("settings", arm.values.toJson())
                       .set("inUse", arm.inUse)
                       .set("engine", arm.description)
                       .set("cold", arm.cold)
                       .set("stable", arm.stable)
                       .set("peakRamBytes", arm.peak)
                       .set("vramBytes", arm.description["vramBytes"])
                       .set("storageReadBytesPerRun", arm.runs.empty() ? 0 : storage / arm.runs.size())
                       .set("runs", std::move(runs));
        if (drafted > 0)
            out.set("speculation", Json::object()
                                       .set("acceptedDraftRate", static_cast<double>(accepted) / static_cast<double>(drafted))
                                       .set("draftSecondsPerToken", answered > 0 ? draftSeconds / static_cast<double>(answered) : 0));
        if (const auto& d = arm.activity; d.programs + d.expertBatches + d.immediate > 0)
            out.set("device", Json::object()
                                  .set("programs", d.programs)
                                  .set("expertBatches", d.expertBatches)
                                  .set("immediate", d.immediate)
                                  .set("steps", d.steps)
                                  .set("barriers", d.barriers)
                                  .set("reused", d.reused)
                                  .set("recordingSeconds", d.recording)
                                  .set("programWaitSeconds", d.programWait)
                                  .set("expertWaitSeconds", d.expertWait)
                                  .set("immediateWaitSeconds", d.immediateWait)
                                  .set("expertsPassed", d.passed)
                                  .set("copyWaitSeconds", d.copyWait)
                                  .set("readbackSeconds", d.readback)
                                  .set("idleSeconds", d.idle)
                                  .set("seconds", arm.activitySeconds));
        if (protocol.fixedRoutes)
            out.set("routes", Json::object().set("imposed", arm.imposed).set("sameAsItsRouter", arm.sameExperts).set("unrecorded", arm.unrecorded));
        if (protocol.traceSecond) out.set("spansRecorded", arm.spans).set("criticalPath", arm.criticalPath);
        described.push(std::move(out));
    }

    // Where the recording has no route an arm followed its own router: the two did not necessarily do the same work.
    const bool incomplete = protocol.fixedRoutes && arms[0].unrecorded + arms[1].unrecorded > 0;

    Json names = Json::array();
    for (const auto& prompt : level.prompts) names.push(prompt.name);
    const std::size_t measured = arms[0].runs.size();
    const Json        apart    = measured > 0 ? divergences(level, arms[0].runs.front().outputs, arms[1].runs.front().outputs) : Json::array();
    // A faster configuration that writes something else, or not the same twice, is not the same work done faster.
    const bool  sameOutputs = apart.items().empty() && arms[0].stable && arms[1].stable;
    std::string verdict     = incomplete ? std::string("inconclusive") : paired::verdict(primary, guards);
    if (verdict == "adopt" && !sameOutputs) verdict = "inconclusive";
    return Json::object()
        .set("protocol", Json::object()
                             .set("pairs", protocol.pairs)
                             .set("warmups", protocol.warmups)
                             .set("primary", primaryName)
                             .set("adoptBelow", paired::adoptBelow)
                             .set("rejectAbove", paired::rejectAbove)
                             .set("image", protocol.withImage)
                             .set("fixedRoutes", protocol.fixedRoutes)
                             .set("tracedSecond", protocol.traceSecond))
        .set("level", level.name)
        .set("promptSet", promptSet)
        .set("prompts", std::move(names))
        .set("tokens", level.tokens)
        .set("measuredPairs", static_cast<std::uint64_t>(measured))
        .set("cancelled", stopped)
        .set("arms", std::move(described))
        .set("comparison", std::move(comparison))
        .set("incompleteRoutes", incomplete)
        .set("sameOutputs", sameOutputs)
        .set("verdict", verdict)
        .set("divergences", apart);
}

std::string longPrompt(std::size_t tokens) {
    std::vector<std::string> words;
    for (const auto& prompt : level("thorough").prompts) {
        std::size_t at = 0;
        while (at < prompt.text.size()) {
            const std::size_t end = std::min(prompt.text.find(' ', at), prompt.text.size());
            if (end > at) words.push_back(prompt.text.substr(at, end - at));
            at = end + 1;
        }
    }
    // A generator of our own: the distributions of the standard library differ from one to the next.
    std::uint32_t state = 2463534242U;
    const auto    drawn = [&](std::size_t below) {
        state ^= state << 13, state ^= state >> 17, state ^= state << 5;
        return static_cast<std::size_t>(state) % below;
    };
    std::string text = "Read these notes, then answer with one word.\n\n";
    while (text.size() < tokens * 4) {   // about four characters a token
        for (std::size_t left = 6 + drawn(12); left > 0; --left) text += words[drawn(words.size())] + ' ';
        text += drawn(6) == 0 ? "\n\n" : "\n";
    }
    return text;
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
