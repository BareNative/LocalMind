// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: Scenarios of the automatic choice: what a search keeps of an engine whose speeds are decided by its settings, and when a measured choice applies to a load.
// Thread: main thread | Alloc: heap
// LLM: The engine here computes nothing: its speeds are exact, so that each rule of the search can be checked alone

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.bench;
import lm.engine;
import lm.json;
import lm.optimise;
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
