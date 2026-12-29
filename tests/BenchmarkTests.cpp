// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: Scenarios of the benchmark: the figures it gives of configurations of a synthetic checkpoint, from the same state each run.
// Thread: main thread | Alloc: heap
// LLM: The speeds of a tiny model mean nothing: a scenario checks what is measured, reused and compared, never a figure

// Every standard header TinyModel.hpp uses comes before the first import (GCC rejects them after it).
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "TinyModel.hpp"

import lm.bench;
import lm.engine;
import lm.hw;
import lm.json;
import lm.model;
import lm.records;
import lm.settings;

using namespace webfront::bdd;
using lm::Json;
namespace bench    = lm::bench;
namespace settings = lm::settings;

namespace {

settings::Values with(std::initializer_list<const char*> assignments) {
    settings::Values values;
    for (const auto* a : assignments) values.parse(a);
    return values;
}

/// A level small enough for the synthetic checkpoint, whose context is short.
bench::Level tinyLevel() { return {"tiny", {{"opening", "When is the library open?"}, {"loan", "How long may I keep a book?"}}, 8, 1, 2}; }

const Scenario levels{"A benchmark has a quick and a thorough level with a fixed set of prompts", [] {
    given("the two levels", [&] {
        then("the thorough one reads and generates more, another name is refused and the expected time grows with the work", [&] {
            const auto quick = bench::level("quick"), thorough = bench::level("thorough");
            expect(quick.prompts.size() < thorough.prompts.size() && quick.tokens < thorough.tokens && quick.runs < thorough.runs, "thorough is more");
            expect(quick.prompts.front().text == bench::level("quick").prompts.front().text, "the same prompts each time");
            bool threw = false;
            try {
                bench::level("endless");
            }
            catch (const std::invalid_argument&) {
                threw = true;
            }
            expect(threw, "an unknown level");
            expect(bench::expectedSeconds(thorough, 1, 10, 30) > bench::expectedSeconds(quick, 1, 10, 30), "more work, more time");
            expect(bench::expectedSeconds(quick, 2, 10, 30) > bench::expectedSeconds(quick, 1, 10, 30), "more configurations, more time");
        });
    });
}};

const Scenario figures{"Figures of several runs are given as their median, least and greatest", [] {
    given("values and two sets of token ids", [&] {
        then("the spread is theirs and the first difference of each prompt is told", [&] {
            expect(bench::spread({3, 1, 2}).dump() == R"({"median":2,"min":1,"max":3})", "an odd count");
            expect(bench::spread({4, 1, 2, 3})["median"].asNumber() == 2.5 && bench::spread({}).isNull(), "an even count, and none");
            expect(bench::percentile({4, 1, 3, 2}, 0.5) == 2.5 && bench::percentile({1, 2, 3, 4, 5}, 0.95) == 4.8 && bench::percentile({7}, 0.95) == 7 && bench::percentile({}, 0.5) == 0,
                   "percentiles, between the two nearest values");
            const auto level = tinyLevel();
            const auto found = bench::divergences(level, {{1, 2, 3}, {4, 5}}, {{1, 2, 3}, {4, 6}});
            expect(found.dump() == R"([{"prompt":"loan","token":1}])", "where the second prompt leaves the reference");
            expect(bench::divergences(level, {{1, 2}}, {{1}}).items().size() == 1, "a shorter answer is a divergence");
        });
    });
}};

const Scenario measuring{"A benchmark measures configurations one after the other", [] {
    given("a synthetic checkpoint, its experts read through an arena smaller than all of them", [&] {
        then("each configuration has its figures, live settings reuse the engine, a failing one says why and runs are repeatable", [&] {
            const tiny::Checkpoint checkpoint;
            const auto             info  = checkpoint.info();
            int                    loads = 0;
            const bench::Loader    load  = [&](const settings::Values& values) {
                if (values.get("fp8Emulation").isBool()) throw std::runtime_error("this one does not load");
                lm::engine::LoadOptions options;
                options.expertArenaBytes = 1;
                lm::engine::apply(values, options);
                ++loads;
                return bench::Loaded{lm::engine::load(info, options), lm::engine::inUse(options)};
            };
            std::vector<double> fractions;
            const auto          result = bench::measure({{}, with({"promptChunk=3"}), with({"fp8Emulation=off"}), with({"prefetch=off"})}, tinyLevel(), load,
                                                        {[&](double fraction, const std::string&) { fractions.push_back(fraction); }, {}});
            const auto& all = result["configurations"].items();
            expect(all.size() == 4 && !result["cancelled"].asBool(true), "every configuration has a result");
            expect(loads == 2, "a prompt chunk is applied to the loaded engine, a load setting takes a new one");
            expect(all[0]["tokensPerSecond"]["median"].asNumber() > 0 && all[0]["promptTokensPerSecond"]["min"].asNumber() > 0 && all[0]["peakRamBytes"].asNumber() > 0, "speeds and memory");
            expect(all[0]["firstTokenSeconds"]["median"].asNumber() > 0 && all[0]["tokenGapSeconds"]["p50"]["median"].asNumber() > 0 &&
                       all[0]["tokenGapSeconds"]["p95"]["median"].asNumber() >= all[0]["tokenGapSeconds"]["p50"]["median"].asNumber() && all[0]["usefulTokensPerSecond"]["median"].asNumber() > 0,
                   "what a caller waits for: the first token, the gaps between the others, and the tokens per second of the whole answer");
            expect(all[0]["generatedTokens"].asInt() > 0 && all[0]["promptTokens"].asInt() > 0, "the shape of what was measured");
            expect(all[0]["memory"]["storage"]["readBytes"].asNumber() > 0 && !all[0]["memory"]["ram"]["how"].asString().empty() && !all[0]["memory"]["vram"]["how"].asString().empty(),
                   "each memory domain says how its figure was had");
            expect(all[0]["stable"].asBool(false) && all[0]["loadSeconds"].isNumber() && all[1]["loadSeconds"].isNull(), "the same ids each run; only a load is timed");
            expect(all[1]["divergences"].items().empty() && all[3]["divergences"].items().empty(), "settings declared identical do not diverge");
            expect(!all[2]["error"].asString().empty(), "the configuration that does not load says why");
            expect(std::is_sorted(fractions.begin(), fractions.end()) && !fractions.empty() && fractions.back() <= 1, "the progress only grows");
            bench::Session session(tinyLevel(), load);
            const auto     dropped = session.measure({}, [](double, double) { return true; });
            expect(dropped["dropped"].asBool() && dropped["generatedTokens"].asInt() == all[0]["generatedTokens"].asInt() && dropped["promptTokens"].asInt() == all[0]["promptTokens"].asInt(),
                   "a configuration dropped after one run is averaged over that run");
        });
    });
}};

const Scenario sameState{"Each run of a benchmark starts from the same state of the expert caches", [] {
    given("an engine whose experts are read through an arena", [&] {
        then("after restartCaches the same generation reads the storage as much again", [&] {
            const tiny::Checkpoint  checkpoint;
            lm::engine::LoadOptions options;
            options.expertArenaBytes = 1;
            const auto engine        = lm::engine::load(checkpoint.info(), options);
            const auto reads         = [&] {
                engine->restartCaches();
                return engine->generate({{"user", "When is the library open?"}}, {.maxTokens = 4, .temperature = 0}, [](const lm::engine::TokenEvent&) { return true; });
            };
            const auto first = reads(), second = reads();
            expect(first.ssdReads > 0 && first.ssdReads == second.ssdReads && first.generatedTokens == second.generatedTokens, "the arena starts empty both times");
        });
    });
}};

const Scenario cancelling{"A benchmark that is cancelled stops and says so", [] {
    given("a cancellation that comes after the first configuration", [&] {
        then("the results so far are kept and marked cancelled", [&] {
            const tiny::Checkpoint checkpoint;
            const auto             info = checkpoint.info();
            const bench::Loader    load = [&](const settings::Values&) { return bench::Loaded{lm::engine::load(info), Json::object()}; };
            bool                   stop = false;
            const auto             result = bench::measure({{}, with({"promptChunk=3"})}, tinyLevel(), load,
                                                           {[&](double, const std::string& stage) { stop = stop || stage.starts_with("configuration 2"); }, [&] { return stop; }});
            expect(result["cancelled"].asBool(false) && result["configurations"].items().size() == 1, "one result, marked cancelled");
        });
    });
}};

}   // namespace
namespace {

const Scenario keptResults{"Benchmark results are kept, and those that no longer apply say why", [] {
    given("records written to a temporary directory, on a machine described by its inventory", [&] {
        then("they are read back after a restart, only the last are kept, and a change of machine, driver, model or version makes them stale", [&] {
            const auto directory = std::filesystem::temp_directory_path() / ("localmind-results-" + std::to_string(std::random_device{}()));
            const auto path      = lm::records::pathOf(directory, "mistralai/Some Model");
            expect(path.filename() == "mistralai--Some_Model.json" && lm::records::load(path).empty(), "nothing yet");

            lm::hw::Inventory inventory;
            inventory.cpu.name           = "a processor";
            inventory.cpu.physicalCores  = 8;
            inventory.memory.totalBytes  = (std::uint64_t{32} << 30) - 4096;
            inventory.gpus.resize(1);
            inventory.gpus[0].name   = "a card";
            inventory.gpus[0].driver = "driver 1";
            lm::model::ModelInfo model;
            model.repository          = "mistralai/Some Model";
            model.directory           = "/cache/snapshots/abc";
            model.weights.totalBytes  = 1000;
            const auto now            = lm::records::context(inventory, model, "0.2.0", 1);
            expect(now["machine"]["memoryGiB"].asInt() == 32, "the memory is rounded");

            for (int i = 0; i < 4; ++i) expect(lm::records::append(path, Json::object().set("date", std::to_string(i)).set("context", now), 3), "written");
            const auto back = lm::records::load(path);
            expect(back.size() == 3 && back.front()["date"].asString() == "1" && back.back()["date"].asString() == "3", "the last three, the oldest first");
            expect(lm::records::stale(back.front()["context"], now).empty(), "they apply");

            const auto why = [&](const lm::Json& later) { return lm::records::stale(now, later); };
            auto       changed = inventory;
            changed.gpus[0].driver = "driver 2";
            expect(why(lm::records::context(changed, model, "0.2.0", 1)) == std::vector<std::string>{"driver"}, "a new driver");
            const auto through = [&](const char* version) { return lm::Json(now).set("runtimes", lm::Json::object().set("hip", version)); };
            expect(lm::records::stale(through("7.1.1"), through("7.1.1")).empty() && lm::records::stale(now, through("7.1.1")).empty(), "the same HIP runtime, or a record made without one");
            expect(lm::records::stale(through("7.1.1"), through("7.2.0")) == std::vector<std::string>{"driver"} && lm::records::stale(through("7.1.1"), now) == std::vector<std::string>{"driver"},
                   "another HIP runtime, or none any more");
            std::size_t asked = 0;
            const auto  version = [&](const std::string& name) { ++asked; return name + " 8"; };
            expect(lm::records::runtimesOf({lm::Json::object().set("context", now)}, version).members().empty() && asked == 0, "a runtime no record names is not opened");
            const auto twice = lm::records::runtimesOf({lm::Json::object().set("context", through("7.1.1")), lm::Json::object().set("context", through("7.2.0"))}, version);
            expect(twice["hip"].asString() == "hip 8" && asked == 1, "one that several name is asked once");
            auto rebuilt = now;
            rebuilt.set("build", "another compiler");
            expect(!now["build"].asString().empty() && why(rebuilt) == std::vector<std::string>{"build"}, "another build");
            expect(now["build"].asString().find("native=") != std::string::npos, "with the type and the flags CMake built it with");
            changed.gpus[0].name = "another card";
            expect(why(lm::records::context(changed, model, "0.2.0", 1)) == std::vector<std::string>{"machine"}, "another card");
            auto other      = model;
            other.directory = "/cache/snapshots/def";
            auto  reloaded = model;
            const auto weights = directory / "weights.safetensors";
            std::filesystem::create_directories(directory);
            std::ofstream(weights) << "abc";
            reloaded.directory = directory.string();
            reloaded.shards    = {"weights.safetensors"};
            const auto before = lm::records::context(inventory, reloaded, "0.2.0", 1);
            std::filesystem::last_write_time(weights, std::filesystem::last_write_time(weights) + std::chrono::hours(1));
            expect(lm::records::stale(before, lm::records::context(inventory, reloaded, "0.2.0", 1)) == std::vector<std::string>{"model"}, "weights replaced by others of the same size");
            expect(why(lm::records::context(inventory, other, "0.3.0", 2)) == std::vector<std::string>({"model", "version", "prompts"}), "another revision, version and prompts");

            const auto marked = lm::records::withStaleness(back, lm::records::context(inventory, other, "0.2.0", 1));
            expect(marked.items().size() == 3 && marked.items().front()["stale"].dump() == R"(["model"])", "each record says it");

            std::ofstream(path, std::ios::trunc) << "not json";
            expect(lm::records::load(path).empty() && lm::records::append(path, Json::object()), "a damaged file is not read");
            expect(std::filesystem::exists(std::filesystem::path(path).concat(".unreadable")) && lm::records::load(path).size() == 1, "and is set aside, not overwritten");
            std::ofstream(path, std::ios::trunc) << "damaged again";
            expect(lm::records::append(path, Json::object()) && std::filesystem::exists(std::filesystem::path(path).concat(".unreadable.2")), "a second damage keeps the first copy");
            expect(lm::records::timestamp().size() == 20 && lm::records::timestamp().back() == 'Z', "a date in UTC");
            const auto chosen = lm::records::manualPathOf(directory, "mistralai/Some Model");
            expect(chosen.parent_path().filename() == "settings" && lm::records::loadManual(chosen).empty(), "no setting chosen by hand yet");
            settings::Values hand;
            hand.parse("threads=6");
            hand.parse("mtp=off");
            expect(lm::records::saveManual(chosen, hand), "saved");
            const auto read = lm::records::loadManual(chosen);
            expect(read.get("threads").asInt() == 6 && read.get("mtp").asString() == "off", "read back");
            std::ofstream(chosen, std::ios::trunc) << R"({"threads":4,"fromTheFuture":1})";
            expect(lm::records::loadManual(chosen).get("threads").asInt() == 4, "a setting this version does not know is left out, not fatal");
            std::filesystem::remove_all(directory);
        });
    });
}};

const Scenario callerMeter{"A run reports what its caller waited for: the first token, then the gaps between tokens", [] {
    given("a meter told of tokens at known times", [] {
        then("the first delay is apart from the gaps, whose percentiles are given", [] {
            lm::bench::CallerMeter meter{10.0};
            for (const double at : {12.0, 12.1, 12.3, 12.6, 13.6}) meter.token(at);
            const Json report = meter.report();
            const Json gaps   = report["tokenGapSeconds"];
            const auto near   = [](const Json& value, double expected) { return std::abs(value.asNumber() - expected) < 1e-9; };
            expect(near(report["firstTokenSeconds"], 2.0), "the delay to the first token");
            expect(gaps["count"].asInt() == 4, "one gap between each pair of tokens");
            expect(near(gaps["p50"], 0.25) && near(gaps["max"], 1.0), "the median and the greatest gap");
            expect(near(gaps["p95"], 0.895) && near(gaps["p99"], 0.979), "the tail, between the two greatest");
        });
        then("what could not be measured is null rather than zero", [] {
            lm::bench::CallerMeter none{0.0};
            const Json             empty = none.report();
            expect(empty["firstTokenSeconds"].isNull() && empty["tokenGapSeconds"].isNull(), "no token, no figure");
            lm::bench::CallerMeter one{0.0};
            one.token(1.0);
            expect(one.report()["tokenGapSeconds"].isNull(), "one token has no gap");
        });
    });
}};

}   // namespace
