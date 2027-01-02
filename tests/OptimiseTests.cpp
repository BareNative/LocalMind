// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: Scenarios of the automatic choice: what a search keeps of an engine whose speeds are decided by its settings, and when a measured choice applies to a load.
// Thread: main thread | Alloc: heap
// LLM: The engine here computes nothing: its speeds are exact, so that each rule of the search can be checked alone

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.bench;
import lm.engine;
import lm.json;
import lm.optimise;
import lm.score;
import lm.settings;
import lm.tokenizer;

using namespace webfront::bdd;
using lm::Json;
namespace bench    = lm::bench;
namespace engine   = lm::engine;
namespace optimise = lm::optimise;
namespace settings = lm::settings;

namespace {

struct Speeds {
    double prompt = 100, generation = 10;
};

/// An engine that only says how long it took.
class TimedEngine : public engine::Engine {
public:
    TimedEngine(std::function<Speeds(const settings::Values&, std::size_t promptChunk)> speeds, settings::Values values)
        : speeds(std::move(speeds)), values(std::move(values)) {}
    void                      reset() override {}
    const std::vector<float>* forward(std::int32_t, bool) override { return nullptr; }
    std::uint64_t             position() const override { return 0; }
    void                      setPromptChunk(std::size_t n) override { chunk = n; }
    void                      setThreads(unsigned) override {}
    engine::Stats             generate(const std::vector<lm::ChatMessage>&, const engine::SamplingOptions& options,
                                       const std::function<bool(const engine::TokenEvent&)>&) override {
        const Speeds  now = speeds(values, chunk);
        engine::Stats stats;
        stats.promptTokens      = 100;
        stats.promptSeconds     = 100 / now.prompt;
        stats.generatedTokens   = options.maxTokens;
        stats.generationSeconds = options.maxTokens / now.generation;
        stats.stopReason        = "length";
        return stats;
    }
    const lm::Tokenizer& tokenizer() const override { throw std::runtime_error("this engine reads nothing"); }
    engine::Stats            stats() const override { return {}; }
    Json                     description() const override { return Json::object().set("vramBytes", 0); }
    const std::vector<std::vector<std::uint32_t>>& expertUsage() const override { return none; }

private:
    std::function<Speeds(const settings::Values&, std::size_t)> speeds;
    settings::Values                                            values;
    std::size_t                                                 chunk = 32;
    std::vector<std::vector<std::uint32_t>>                     none;
};

const Scenario searching{"The automatic choice keeps the values that are clearly faster, one setting after the other", [] {
    given("an engine that drafts and reads in large chunks faster, and gains nothing worth it elsewhere", [&] {
        then("those are chosen with their reason, the rest is left alone and what changes the results is never tried", [&] {
            const auto speeds = [](const settings::Values& v, std::size_t chunk) {
                Speeds s;
                if (v.get("mtp").asString() == "on") s.generation = 16;
                if (chunk == 128) s.prompt = 250;
                if (chunk == 8) s.prompt = 40;
                if (!v.get("prefetch").isNull()) s.generation *= 1.01;   // within the margin
                return s;
            };
            std::size_t         loads = 0;
            const bench::Loader load  = [&](const settings::Values& values) {
                ++loads;
                Json inUse = Json::object().set("device", 0).set("threads", 0).set("promptChunk", 32).set("mtp", "off").set("draftTokens", 3).set("prefetch", true);
                return bench::Loaded{std::make_unique<TimedEngine>(speeds, values), std::move(inUse)};
            };
            settings::Context context;
            context.gpu     = true;
            context.adapter = 0;
            context.cores   = 4;
            context.threads = 8;
            bench::Session session({"tiny", {{"one", "?"}}, 8, 0, 2}, load);
            Json           measured = Json::array();
            const Json     choice   = optimise::search(session, context, {}, measured);
            const auto     firstLoads = loads;

            settings::Values held;
            held.parse("promptChunk=8");
            bench::Session again({"tiny", {{"one", "?"}}, 8, 0, 2}, load);
            Json           others = Json::array();
            const Json     kept   = optimise::search(again, context, held, others);
            bool           always = true;
            for (const auto& c : others.items()) always = always && c["settings"]["promptChunk"].asInt() == 8;
            expect(always && !kept["values"].contains("promptChunk") && kept["values"]["mtp"].asString() == "on", "a setting given to the search is held");

            // HIP and CUDA do not take the rows of a workgroup: two values of it would be the same thing measured twice.
            const auto triedRows = [](const Json& list) {
                return std::ranges::any_of(list.items(), [](const Json& c) { return c["settings"].contains("rowsPerGroup"); });
            };
            const auto searchedOn = [&](const char* api) {
                bench::Session other({"tiny", {{"one", "?"}}, 8, 0, 2}, [&](const settings::Values& values) {
                    auto loaded = load(values);
                    loaded.inUse.set("deviceApi", api);
                    return loaded;
                });
                Json tried = Json::array();
                (void)optimise::search(other, context, {}, tried);
                return tried;
            };
            expect(triedRows(measured) && !triedRows(searchedOn("hip")) && !triedRows(searchedOn("cuda")), "the rows of a workgroup are tried with Vulkan alone");

            expect(!choice.isNull(), "something was chosen");
            expect(choice["values"]["mtp"].asString() == "on" && choice["values"]["promptChunk"].asInt() == 128, "what is clearly faster");
            expect(!choice["values"].contains("prefetch") && !choice["values"].contains("device") && !choice["values"].contains("threads"), "nothing for a gain within the margin");
            expect(!choice["why"]["mtp"]["reason"].asString().empty() && choice["why"]["promptChunk"]["gain"].asNumber() > 1, "each value says what it gained");
            expect(choice["why"]["promptChunk"]["use"].asString() == "prompt", "and for which use");
            // Each value tried says why it was kept or not.
            const auto tried = [&](const char* id, const Json& value) {
                for (const auto& e : choice["effects"][id].items())
                    if (e["value"].dump() == value.dump()) return e;
                return Json();
            };
            const auto says = [](const Json& e, const char* what) { return e["reason"].asString().find(what) != std::string::npos; };
            expect(tried("promptChunk", 128)["kept"].asBool(false) && says(tried("promptChunk", 128), "plus rapide"), "the value kept says what it gained");
            expect(!tried("promptChunk", 8)["kept"].asBool(true) && says(tried("promptChunk", 8), "plus lente") && says(tried("promptChunk", 8), "une seule course"), "a slower one, and that it was given up");
            expect(!tried("prefetch", false)["kept"].asBool(true) && says(tried("prefetch", false), "moins de 2 %"), "one that changes nothing");
            expect(choice["under"]["device"].asInt() == 0 && !choice["under"]["integerExperts"].asBool(true), "under which conditions");
            bool neverDifferent = true, dropped = false;
            for (const auto& c : measured.items()) {
                neverDifferent = neverDifferent && !c["settings"].contains("integerExperts") && !c["settings"].contains("fp8Emulation");
                dropped        = dropped || c["dropped"].asBool(false);
            }
            expect(neverDifferent, "what changes the results is not tried");
            expect(dropped, "a chunk clearly slower is given up after one run");
            expect(firstLoads < measured.items().size(), "live settings reuse the loaded engine");
        });
    });
}};

const Scenario followingSearch{"A search tells each step as it takes it, and keeps the same values whether somebody listens", [] {
    given("an engine that drafts faster, reads faster in chunks of 128 and refuses to run without its programs", [&] {
        const bench::Loader load = [](const settings::Values& values) {
            if (!values.get("devicePrograms").isNull()) throw std::runtime_error("no such program");
            const auto speeds = [](const settings::Values& v, std::size_t chunk) { return Speeds{chunk == 128 ? 250.0 : 100.0, v.get("mtp").asString() == "on" ? 16.0 : 10.0}; };
            return bench::Loaded{std::make_unique<TimedEngine>(speeds, values), Json::object().set("device", 0).set("promptChunk", 32).set("mtp", "off")};
        };
        settings::Context context;
        context.gpu     = true;
        context.adapter = 0;
        context.cores   = 4;
        const auto searched = [&](const optimise::Observer& observe, const bench::Hooks& hooks = {}) {
            bench::Session session({"tiny", {{"one", "?"}}, 8, 0, 2}, load, hooks);
            Json           measured = Json::array();
            return optimise::search(session, context, {}, measured, observe);
        };
        then("each value is announced, then told with its verdict, and the document holds all of it", [&] {
            std::vector<Json>  steps;
            optimise::Followed followed;
            bool               announced = true;
            const Json         choice    = searched([&](const Json& step) {
                const auto kind = step["step"].asString();
                // What came out is that of the value announced just before.
                if (kind == "tried" || kind == "unmeasured")
                    announced = announced && steps.back()["step"].asString() == "trying" && steps.back()["id"].dump() == step["id"].dump() && steps.back()["value"].dump() == step["value"].dump();
                followed(step);
                announced = announced && followed.document()["current"].isNull() == (kind != "trying");
                steps.push_back(step);
            });
            expect(steps.size() > 5 && steps.front()["step"].asString() == "first" && steps.front()["generation"].asNumber() == 10, "the first measurement comes first, with its speeds");
            expect(announced, "a value is told after it was announced");
            const Json alone = searched({});
            expect(choice["values"].dump() == alone["values"].dump() && choice["why"].dump() == alone["why"].dump(), "nobody listening, the choice is the same");

            const auto& document = followed.document();
            const auto  kept     = [&](const char* id) {
                return std::ranges::any_of(document["steps"].items(), [&](const Json& s) { return s["id"].asString() == id && s["kept"].asBool(false) && s["gain"].asNumber() > 0.5; });
            };
            expect(kept("mtp") && kept("promptChunk"), "the steps say what was kept, and its gain");
            expect(document["best"]["prompt"].asNumber() == 250 && document["best"]["generation"].asNumber() == 16 && document["first"]["prompt"].asNumber() == 100, "the speeds before and after");
            expect(std::ranges::any_of(document["steps"].items(), [](const Json& s) { return s["step"].asString() == "unmeasured" && s["reason"].asString().find("no such program") != std::string::npos; }),
                   "a value that fails says why");
            bool planned = true;
            for (const auto& s : document["steps"].items())
                planned = planned && std::ranges::any_of(document["planned"].items(), [&](const Json& p) {
                    return p["id"].dump() == s["id"].dump() && std::ranges::any_of(p["values"].items(), [&](const Json& v) { return v.dump() == s["value"].dump(); });
                });
            expect(planned, "nothing is tried that was not planned");
        });
        then("the configuration it ended with has the first place, with its speeds and its memory", [&] {
            bench::Session session({"tiny", {{"one", "?"}}, 8, 0, 2}, load);
            Json           measured = Json::array();
            const Json     choice   = optimise::search(session, context, {}, measured);
            const Json     summary  = lm::score::summary(Json::object().set("configurations", measured).set("choice", choice));
            const Json&    winner   = summary["podium"].items().at(0);
            expect(winner["kept"].asBool(false) && winner["prompt"].asNumber() == 250 && winner["generation"].asNumber() == 16, "what the search kept");
            expect(winner["ramBytes"].asNumber() > 0 && !winner["vramBytes"].isNull(), "the figures are those the bench writes");
            expect(std::abs(summary["best"]["seconds"].asNumber() - (1000.0 / 250 + 500.0 / 16)) < 1e-9, "the score is that of these speeds");
        });
        then("a search stopped on its way leaves the value it was trying", [&] {
            optimise::Followed followed;
            bool               stop   = false;
            const Json         choice = searched([&](const Json& step) { followed(step), stop = step["step"].asString() == "trying"; }, {.progress = {}, .cancelled = [&] { return stop; }, .evict = {}});
            expect(choice.isNull() && !followed.document()["current"].isNull() && followed.document()["steps"].items().empty(), "no verdict was made up");
        });
        then("the speeds of each prompt are told as it ends", [&] {
            std::vector<std::pair<double, double>> told;
            (void)searched({}, {.progress = {}, .cancelled = {}, .evict = {}, .speeds = [&](double prompt, double generation) { told.emplace_back(prompt, generation); }});
            expect(!told.empty() && told.front() == std::pair{100.0, 10.0}, "those of the first prompt first");
            expect(std::ranges::find(told, std::pair{250.0, 16.0}) != told.end(), "then those of what is tried");
        });
    });
}};

const Scenario experiment{"A search tells what an experimental setting brings, on a long prompt too, and never keeps it", [] {
    given("an adapter whose driver hides its copy engines, that reads 2,000 tokens per second", [&] {
        struct Case {
            double reads;
            bool   clear;
        };
        static double factor = 1;
        const bench::Loader load = [](const settings::Values& values) {
            const auto speeds = [](const settings::Values& v, std::size_t) { return Speeds{2000 * (v.get("copyEngines").asBool(false) ? factor : 1), 10}; };
            return bench::Loaded{std::make_unique<TimedEngine>(speeds, values), Json::object().set("device", 0).set("promptChunk", 32).set("mtp", "off").set("copyEngines", values.get("copyEngines").asBool(false))};
        };
        settings::Context context;
        context.gpu           = true;
        context.adapter       = 0;
        context.cores         = 4;
        context.hidesEngines  = [](int adapter) { return adapter == 0; };
        const auto searched = [&](const std::vector<std::string>& altering) {
            bench::Session session({"tiny", {{"one", "?"}}, 8, 0, 2}, load);
            Json           measured = Json::array();
            return optimise::search(session, context, {}, measured, {}, altering);
        };
        then("its gain is told with whether it is a clear one, and it stays off", [&] {
            for (const auto& [reads, clear] : {Case{1.25, true}, Case{1, false}}) {
                factor             = reads;
                const Json choice  = searched({"copyEngines"});
                const auto offers  = choice["offers"].items();
                expect(offers.size() == 1 && offers.front()["experimental"].asBool(false), "it is offered as an experiment");
                if (offers.empty()) continue;
                const Json& offer = offers.front();
                expect(offer["clear"].asBool(!clear) == clear, "a gain within the spread of the runs is not called one");
                expect(std::abs(offer["reading"]["gain"].asNumber(-1) - (reads - 1)) < 0.05 && offer["reading"]["tokens"].asInt() == 100, "what a long prompt gains, of the tokens the engine read");
                expect(!choice["values"].contains("copyEngines") && !optimise::applied(choice, {}).has("copyEngines"), "it is not kept");
            }
        });
        then("it is not tried without asking, nor where the driver hides nothing", [&] {
            factor = 2;
            expect(searched({})["offers"].items().empty(), "none asked");
            context.hidesEngines = {};
            expect(searched({"copyEngines"})["offers"].items().empty(), "nothing to show");
        });
    });
}};

const Scenario offering{"A search measures the settings that change the answers only when asked, and offers them without keeping any", [] {
    given("an engine that drafts faster, computes twice as fast with integer experts and ignores six bits", [&] {
        const bench::Loader load = [](const settings::Values& values) {
            const auto speeds = [](const settings::Values& v, std::size_t) {
                const double factor = v.get("integerExperts").asBool(false) ? 2 : !v.get("fp8Emulation").asBool(true) ? 0.5 : 1;
                return Speeds{100 * factor, (v.get("mtp").asString() == "on" ? 16 : 10) * factor};
            };
            return bench::Loaded{std::make_unique<TimedEngine>(speeds, values), Json::object().set("device", 0).set("promptChunk", 32).set("mtp", "off").set("sixBitTrunk", "off").set("fp8Emulation", values.get("fp8Emulation").asBool(true)).set("integerExperts", values.get("integerExperts").asBool(false))};
        };
        settings::Context context;
        context.gpu     = true;
        context.adapter = 0;
        context.cores   = 4;
        const auto searched = [&](const std::vector<std::string>& altering, const settings::Values& fixed, optimise::Followed& followed) {
            bench::Session session({"tiny", {{"one", "?"}}, 8, 0, 2}, load);
            Json           measured = Json::array();
            return optimise::search(session, context, fixed, measured, [&](const Json& step) { followed(step); }, altering);
        };
        const auto offer = [](const Json& choice, const char* id) {
            for (const auto& o : choice["offers"].items())
                if (o["id"].asString() == id) return o;
            return Json();
        };
        then("each is measured over what was kept, with its gain and its cost", [&] {
            optimise::Followed followed;
            const Json         choice = searched({"integerExperts", "fp8Emulation", "sixBitTrunk"}, {}, followed);
            expect(choice["values"]["mtp"].asString() == "on", "the search comes first");
            const Json integer = offer(choice, "integerExperts"), full = offer(choice, "fp8Emulation");
            expect(integer["gain"].asNumber() > 0.99 && integer["generation"].asNumber() == 2, "what it gains over the values kept");
            expect(integer["changed"].asNumber() > 0 && !integer["source"].asString().empty(), "what it costs, and who says so");
            expect(full["gain"].asNumber() < -0.49, "a loss is one");
            expect(!choice["values"].contains("integerExperts") && !choice["under"]["integerExperts"].asBool(true), "none is kept");
            expect(!optimise::applied(choice, {}).has("integerExperts"), "nor applied by a later load");
            expect(offer(choice, "sixBitTrunk").isNull() && choice["unmeasured"]["sixBitTrunk"].items().size() == 1, "a value the engine ignores was not measured");
            const auto& steps = followed.document()["steps"].items();
            expect(std::ranges::any_of(steps, [](const Json& s) { return s["step"].asString() == "offered" && s["id"].asString() == "integerExperts"; }), "who follows is told");
            expect(followed.document()["best"]["generation"].asNumber() == 16, "the speeds shown stay those of what is kept");
        });
        then("a setting whose condition the device does not fulfil is not tried", [&] {
            bool           tried = false;
            bench::Session session({"tiny", {{"one", "?"}}, 8, 0, 2}, [&](const settings::Values& values) {
                tried       = tried || values.has("sixBitTrunk");
                auto loaded = load(values);
                loaded.inUse.set("wholeTrunk", false);   // this device has no kernel for it, whatever the default
                return loaded;
            });
            Json measured = Json::array();
            expect(optimise::search(session, context, {}, measured, {}, {"sixBitTrunk"})["offers"].items().empty() && !tried, "six bits need the trunk to be rounded");
        });
        then("nothing of it without asking, nor for a setting given to the search", [&] {
            optimise::Followed followed;
            expect(searched({}, {}, followed)["offers"].items().empty(), "none asked");
            settings::Values held;
            held.parse("integerExperts=on");
            expect(offer(searched({"integerExperts"}, held, followed), "integerExperts").isNull(), "held");
        });
    });
}};

/// One whose speed also depends on how long the prompt is.
class LengthEngine : public TimedEngine {
public:
    using Rate = std::function<double(std::size_t chunk, bool isLong)>;
    LengthEngine(Rate rate, std::size_t& longest) : TimedEngine([](const settings::Values&, std::size_t) { return Speeds{}; }, {}), rate(std::move(rate)), longest(longest) {}
    void          setPromptChunk(std::size_t n) override { chunk = n; }
    engine::Stats generate(const std::vector<lm::ChatMessage>& messages, const engine::SamplingOptions& options, const std::function<bool(const engine::TokenEvent&)>&) override {
        engine::Stats     stats;
        const std::size_t tokens = messages.front().content.size() / 4 + 1;
        longest                  = std::max(longest, tokens);
        stats.promptTokens       = tokens;
        stats.promptSeconds      = static_cast<double>(tokens) / rate(chunk, tokens > 500);
        stats.generatedTokens    = options.maxTokens;
        stats.generationSeconds  = options.maxTokens / 10.0;
        stats.stopReason         = "length";
        return stats;
    }

private:
    Rate         rate;
    std::size_t& longest;
    std::size_t  chunk = 0;
};

/// One that reads until it is told to stop, once it is given a limit it cannot hold.
class StoppedEngine : public LengthEngine {
public:
    StoppedEngine(std::size_t& longest, const bool& answers) : LengthEngine([](std::size_t, bool) { return 1e6; }, longest), answers(answers) {}
    std::uint64_t contextWindow() const override { return 5000; }
    engine::Stats generate(const std::vector<lm::ChatMessage>& messages, const engine::SamplingOptions& options, const std::function<bool(const engine::TokenEvent&)>& onToken) override {
        auto stats = LengthEngine::generate(messages, options, onToken);
        if (answers) onToken({});   // the prompt is read: what follows is not timed
        for (int i = 0; i < 20 && stats.stopReason != "cancelled"; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (options.cancelled()) stats.stopReason = "cancelled";
        }
        return stats;
    }

private:
    const bool& answers;
};

/// What a search chose, and the longest prompt it read. Out of the scenario: MSVC does not find a type of a lambda in those inside it.
struct Found {
    Json              choice;
    std::size_t       longest = 0;
    std::vector<Json> steps;
};

const Scenario searchingLong{"The automatic choice judges the settings of the prompt on a long one where the machine reads it quickly", [] {
    given("an engine whose chunk only shows on a long prompt", [&] {
        const auto searched = [](LengthEngine::Rate rate) {
            Found             found;
            settings::Context context;
            context.cores = 4;
            bench::Session session({"tiny", {{"one", "?"}}, 8, 0, 2}, [&](const settings::Values&) {
                return bench::Loaded{std::make_unique<LengthEngine>(rate, found.longest), Json::object().set("device", "cpu").set("promptChunk", 0)};
            });
            Json measured = Json::array();
            found.choice  = optimise::search(session, context, {}, measured, [&](const Json& step) { found.steps.push_back(step); });
            return found;
        };
        then("the chunk that reads it faster is kept, with the length it was judged on", [&] {
            const Found found = searched([](std::size_t chunk, bool isLong) { return isLong && chunk == 2048 ? 1500.0 : 1000.0; });
            expect(found.choice["values"]["promptChunk"].asInt() == 2048, "chosen from the long prompt");
            expect(found.longest > 3000 && found.longest < 5000, "of about four seconds of reading");
            const auto again = std::ranges::find(found.steps, "again", [](const Json& s) { return s["step"].asString(); });
            expect(again != found.steps.end() && (*again)["value"].asInt() == 0 && again + 1 != found.steps.end() && again[1]["step"].asString() == "trying", "the value in use is said to be measured again, before another is tried");
            const auto& effects = found.choice["effects"]["promptChunk"].items();
            expect(!effects.empty() && effects.back()["promptTokens"].asNumber() > 3000, "the effect says how long it was");
        });
        then("it is not kept when the short prompts lose by it", [&] {
            const Found found = searched([](std::size_t chunk, bool isLong) { return chunk != 2048 ? 1000.0 : isLong ? 1500.0 : 700.0; });
            expect(!found.choice.isNull() && !found.choice["values"].contains("promptChunk"), "the value holds for every prompt");
        });
        then("a machine that reads slowly keeps the prompts of the benchmark", [&] {
            const Found found = searched([](std::size_t, bool) { return 100.0; });
            expect(found.longest < 100, "no long prompt was read");
        });
        then("a chunk that reads it far too slowly is stopped, and said to be at least that slow", [&] {
            Json              found;
            std::size_t       longest = 0;
            bool              answers = false;
            bench::Session    session({"tiny", {{"one", "?"}}, 8, 0, 2}, [&](const settings::Values&) {
                return bench::Loaded{std::make_unique<StoppedEngine>(longest, answers), Json::object()};
            });
            const Json usual = session.read({}, 2000), slow = session.read({}, 2000, 0.01), other = session.read({}, 3000);
            expect(!usual["dropped"].asBool(false) && slow["dropped"].asBool(false) && slow["atMost"].asBool(false), "stopped");
            expect(slow["promptTokensPerSecond"]["median"].asNumber() == usual["promptTokens"].asNumber() / 0.01, "from the tokens the prompt really has");
            expect(optimise::whyNot(slow, usual, settings::Use::prompt, "0").find("au moins") != std::string::npos, "the reason says it is a bound");
            expect(!other.contains("divergences"), "an answer is not compared with that to another text");
            answers = true;
            expect(!session.read({}, 2000, 0.01)["dropped"].asBool(false), "the answer that follows does not count");
            longest = 0;
            (void)session.read({}, 8000);
            expect(longest > 2000 && longest < 3000, "the prompt keeps to half of the context");
        });
        then("an engine that refuses the long prompt is judged on those of the benchmark", [&] {
            const Found found = searched([](std::size_t chunk, bool isLong) -> double {
                if (isLong) throw std::runtime_error("too long");
                return chunk == 128 ? 2000.0 : 1000.0;
            });
            expect(found.choice["values"]["promptChunk"].asInt() == 128, "chosen from the short ones");
        });
        then("the long prompt is the same every time", [&] { expect(bench::longPrompt(2000) == bench::longPrompt(2000) && bench::longPrompt(2000).size() >= 8000, "same text"); });
    });
}};

const Scenario searchingApis{"The automatic choice tries the APIs that drive the adapter beside Vulkan", [] {
    given("an adapter HIP drives too, faster than Vulkan", [&] {
        const auto speeds = [](const settings::Values& v, std::size_t) {
            Speeds s;
            if (v.get("deviceApi").asString() == "hip") s.generation = 20;
            return s;
        };
        const auto searched = [&](int drivenByHip, bool fallsBack, Json& tried) {   // the adapter in use is 1, not the planner's
            settings::Context context;
            context.gpu        = true;
            context.adapter    = 0;
            context.cores      = 4;
            context.hip        = true;   // LocalMind was built with it
            context.nativeApis = [&](int adapter) { return adapter == drivenByHip ? std::vector<std::string>{"hip"} : std::vector<std::string>{}; };
            bench::Session session({"tiny", {{"one", "?"}}, 8, 0, 2}, [&](const settings::Values& values) {
                const bool hip = values.get("deviceApi").asString() == "hip" && !fallsBack;
                return bench::Loaded{std::make_unique<TimedEngine>(speeds, values), Json::object().set("device", 1).set("deviceApi", hip ? "hip" : "vulkan")};
            });
            return optimise::search(session, context, {}, tried);
        };
        const auto asksHip = [](const Json& tried) { return std::ranges::any_of(tried.items(), [](const Json& c) { return c["settings"]["deviceApi"].asString() == "hip"; }); };
        then("HIP is chosen, and what was measured with it is left out of a load that asks for Vulkan", [&] {
            Json       tried  = Json::array();
            const Json choice = searched(1, false, tried);
            expect(choice["values"]["deviceApi"].asString() == "hip" && choice["why"]["deviceApi"]["gain"].asNumber() > 0.02, "chosen, with what it gains");
            expect(choice["under"]["deviceApi"].asString() == "hip", "the other values were measured under it");
            settings::Values vulkan;
            vulkan.parse("deviceApi=vulkan");
            bool used = true;
            expect(optimise::applied(choice, vulkan, &used).get("deviceApi").asString() == "vulkan" && !used, "by hand wins");
        });
        then("Vulkan is tried where another API drives the adapter by default", [&] {
            settings::Context context;
            context.gpu = context.cuda = true;
            context.adapter            = 1;
            context.cores              = 4;
            context.nativeApis         = [](int) { return std::vector<std::string>{"cuda"}; };
            bench::Session session({"tiny", {{"one", "?"}}, 8, 0, 2}, [&](const settings::Values& values) {
                const auto api = values.get("deviceApi").asString("cuda");
                return bench::Loaded{std::make_unique<TimedEngine>([api](const settings::Values&, std::size_t) { return Speeds{100, api == "vulkan" ? 20.0 : 10.0}; }, values),
                                     Json::object().set("device", 1).set("deviceApi", api).set("sixBitTrunk", values.get("sixBitTrunk").asString(api == "cuda" ? "on" : "off"))};
            });
            Json       tried  = Json::array();
            const Json choice = optimise::search(session, context, {}, tried);
            expect(choice["values"]["deviceApi"].asString() == "vulkan" && choice["why"]["deviceApi"]["over"].asString() == "cuda", "and kept when it is faster");
            const auto rounded = std::ranges::find_if(tried.items(), [](const Json& c) { return c["settings"]["deviceApi"].asString() == "vulkan"; });
            expect(rounded != tried.items().end() && (*rounded)["inUse"]["sixBitTrunk"].asString() == "on" && choice["values"]["sixBitTrunk"].asString() == "on",
                   "with the rounding that CUDA had: an API does not change the answers that way");
        });
        then("a search that leaves the processor for the adapter says that its APIs will be tried", [&] {
            settings::Context context;
            context.gpu = context.hip = true;
            context.adapter           = 0;
            context.cores             = 4;
            context.nativeApis        = [](int) { return std::vector<std::string>{"hip"}; };
            bench::Session session({"tiny", {{"one", "?"}}, 8, 0, 2}, [&](const settings::Values& values) {
                const bool onDevice = values.get("device").isNumber();
                return bench::Loaded{std::make_unique<TimedEngine>([onDevice](const settings::Values&, std::size_t) { return Speeds{100, onDevice ? 20.0 : 10.0}; }, values),
                                     Json::object().set("device", onDevice ? Json(0) : Json("cpu")).set("deviceApi", "vulkan")};
            });
            optimise::Followed followed;
            const auto         plansApi = [&] { return std::ranges::any_of(followed.document()["planned"].items(), [](const Json& p) { return p["id"].asString() == "deviceApi"; }); };
            bool               before = true, announced = true;
            Json               tried = Json::array();
            (void)optimise::search(session, context, {}, tried, [&](const Json& step) {
                followed(step);
                if (step["step"].asString() == "first") before = plansApi();
                if (step["id"].asString() == "deviceApi") announced = announced && plansApi();
            });
            expect(!before && plansApi() && announced && asksHip(tried), "planned once the adapter was kept, before they are tried");
        });
        then("it is not chosen when Vulkan computed in its place, nor tried when its runtime shows another adapter", [&] {
            Json       tried  = Json::array();
            const Json choice = searched(1, true, tried);
            expect(asksHip(tried) && !choice["values"].contains("deviceApi") && !choice["effects"].contains("deviceApi"), "a fallback is no measurement of HIP");
            expect(choice["unmeasured"]["deviceApi"].items().size() == 1 && choice["unmeasured"]["deviceApi"].items()[0]["reason"].asString().find("Vulkan") != std::string::npos, "but the search says why it has none");
            Json none = Json::array();
            (void)searched(0, false, none);
            expect(!asksHip(none), "HIP drives another adapter than the one in use");
        });
    });
}};

const Scenario applying{"A measured choice applies to a load unless what was asked changes what it was measured under", [] {
    given("a choice made on the GPU", [&] {
        then("what was asked wins over it, and another device or context leaves it out", [&] {
            const Json measured = Json::parse(R"({"values":{"mtp":"on","promptChunk":128,"noSuchSetting":1},
                "under":{"device":0,"contextTokens":32768,"vramGiB":0,"expertRamGiB":null,"fp8Emulation":true,"integerExperts":false}})");
            bool             used = false;
            settings::Values asked;
            expect(optimise::applied(measured, asked, &used).get("mtp").asString() == "on" && used, "applied when nothing is asked");
            asked.parse("promptChunk=8");
            auto out = optimise::applied(measured, asked, &used);
            expect(out.get("promptChunk").asInt() == 8 && out.get("mtp").asString() == "on" && used, "what was asked wins");
            asked.parse("device=cpu");
            out = optimise::applied(measured, asked, &used);
            expect(!out.has("mtp") && out.get("promptChunk").asInt() == 8 && !used, "another device: nothing measured holds");
            const Json held = Json::parse(R"({"values":{"mtp":"on"},"under":{"device":"cpu","fixed":{"device":"cpu"}}})");
            expect(!optimise::applied(held, settings::Values{}, &used).has("mtp") && !used, "measured on a device that was given: a load that does not ask for it");
            settings::Values cpu;
            cpu.parse("device=cpu");
            expect(optimise::applied(held, cpu, &used).has("mtp") && used, "the same one asked");
            const Json threads = Json::parse(R"({"values":{"mtp":"on"},"under":{"fixed":{"threads":6}}})");
            expect(!optimise::applied(threads, settings::Values{}, &used).has("mtp"), "any setting that was held, not only a condition");
            expect(optimise::applied({}, asked, &used).get("promptChunk").asInt() == 8 && !used, "no measurement");
        });
    });
}};

}   // namespace
