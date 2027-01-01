// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of the recorded routes: the policy of the expert cache, and the replay of recordings, one checked in (made on a device) and those the engine makes here.
// Thread: main thread | Alloc: heap
// LLM: tests/data/routes_device.jsonl holds what a device cache of 5 slots and an arena of 2 decided on the tiny checkpoint: it replays without a GPU. LOCALMIND_TEST_WRITE_ROUTES=<file> records it again

// Every standard header TinyModel.hpp uses comes before the first import (GCC rejects them after it).
#include <algorithm>
#include <bit>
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
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "TinyDense.hpp"
#include "TinyModel.hpp"

import lm.compute;
import lm.engine;
import lm.expertcache;
import lm.cuda;
import lm.d3d12;
import lm.hip;
import lm.metal;
import lm.hw;
import lm.json;
import lm.model;
import lm.routes;
import lm.tokenizer;

using namespace webfront::bdd;

#include "Adapters.hpp"
#include "EngineOnAdapter.hpp"
namespace routes = lm::routes;

namespace {

/// A prompt read in chunks, then a few tokens, with multi-token prediction when the engine has its drafter.
std::vector<std::int32_t> converse(lm::engine::Engine& engine) {
    std::vector<std::int32_t>   ids;
    lm::engine::SamplingOptions sampling;
    sampling.temperature = 0;
    sampling.maxTokens   = 8;
    engine.setPromptChunk(7);
    engine.generate({{"user", "When is the library open?"}}, sampling, [&](const lm::engine::TokenEvent& event) {
        ids.push_back(event.id);
        return true;
    });
    return ids;
}

/// What the engine records of a conversation from a fresh state of its caches.
std::string record(lm::engine::Engine& engine) {
    routes::Recorder recorder;
    engine.restartCaches();
    engine.setRouteRecorder(&recorder);
    (void)converse(engine);
    engine.restartCaches();
    (void)converse(engine);
    engine.setRouteRecorder(nullptr);
    expect(recorder.dropped() == 0, "every event was kept");
    return recorder.text();
}

std::string read(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

const Scenario policy{"The device cache takes free slots first, then those of less used experts, within its allowance", [] {
    given("a cache of three slots over two layers of four experts", [] {
        then("an admission never takes an expert of the token, spends the allowance and depends on the draws alone", [] {
            lm::expertcache::DeviceCache cache;
            expect(!cache.enabled() && cache.slotOf(0, 1) == -1, "nothing is held before it is configured");
            cache.configure(2, 4, 3);
            const auto                        worth = [](std::uint32_t key) -> std::uint64_t { return key == 5 ? 100 : key; };
            const std::vector<std::uint32_t>  order{1, 2}, missed{0, 1};
            std::uint32_t                     allowance = 1;
            auto                              taken     = cache.admit(1, order, missed, allowance, worth);
            expect(taken.size() == 2 && taken[0].key == 5 && taken[1].key == 6 && taken[1].missed == 1 && allowance == 1, "free slots cost nothing");
            const std::vector<std::uint32_t> other{3, 0};
            taken = cache.admit(1, other, missed, allowance, worth);
            expect(cache.used() == 3 && taken.size() == 1 && taken[0].key == 7 && taken[0].evicted == lm::expertcache::noKey && allowance == 1,
                   "the last free slot, then nothing for a less worthy expert");
            const std::vector<std::uint32_t> later{2, 3};
            taken = cache.admit(0, later, missed, allowance, [](std::uint32_t key) -> std::uint64_t { return key < 4 ? 1000 : 1; });
            expect(taken.size() == 1 && allowance == 0 && taken[0].evicted != lm::expertcache::noKey, "one replacement, the allowance is spent");
            {   // Among many, the one given up is close to the least worthy.
                lm::expertcache::DeviceCache large;
                large.configure(1, 2000, 1000);
                for (std::uint32_t key = 0; key < 1000; ++key) large.put(key);
                std::uint32_t given = 0, plenty = 100;
                for (std::uint32_t e = 1000; e < 1100; ++e) {
                    const std::vector<std::uint32_t> one{e}, first{0};
                    const auto                       came = large.admit(0, one, first, plenty, [](std::uint32_t key) -> std::uint64_t { return key; });
                    given = std::max(given, came.at(0).evicted);
                }
                expect(plenty == 0 && given < 300, "a hundred replacements take none of the seven hundred worthiest of a thousand");
            }
            const auto drawn = cache.drawn();
            lm::expertcache::DeviceCache again;
            again.configure(2, 4, 3);
            again.restore(cache.owners(), cache.used(), drawn);
            expect(again.drawn() == drawn && again.owners() == cache.owners(), "it can be put back where it was");
        });
    });
}};

const Scenario resized{"A device cache that gives slots back forgets their experts alone, and takes them again as free ones", [] {
    given("a cache of four slots, all taken, over two layers of four experts", [&] {
        lm::expertcache::DeviceCache cache;
        cache.configure(2, 4, 4);
        for (const std::uint32_t key : {0U, 5U, 2U, 7U}) (void)cache.put(key);
        then("the experts of the slots left stay where they were", [&] {
            cache.resize(2);
            expect(cache.slots() == 2 && cache.used() == 2, "two slots, both taken");
            expect(cache.slotOf(0, 0) == 0 && cache.slotOf(1, 1) == 1, "the first two experts have not moved");
            expect(!cache.holds(2) && !cache.holds(7), "the last two are forgotten");
            cache.resize(3);
            expect(cache.slots() == 3 && cache.used() == 2 && cache.owners()[2] == lm::expertcache::noKey, "a slot given again is free");
            expect(cache.put(7) == 2 && cache.slotOf(1, 3) == 2, "and is the next one taken");
        });
    });
}};

const Scenario lastingExperts{"A device cache names an expert it will keep for long among those it is allowed to", [] {
    given("a cache of four slots, three of them taken, over a layer of eight experts", [&] {
        lm::expertcache::DeviceCache cache;
        cache.configure(1, 8, 4);
        for (const std::uint32_t key : {6U, 1U, 3U}) (void)cache.put(key);
        const auto worth = [](std::uint32_t key) -> std::uint64_t { return key == 3 ? 0 : key; };
        then("it is the worthiest of those held", [&] {
            const auto drawn = cache.drawn();
            expect(cache.lasting([](std::uint32_t) { return true; }, worth) == 6, "of all");
            expect(cache.lasting([](std::uint32_t key) { return key != 6; }, worth) == 1, "of those allowed");
            expect(cache.lasting([](std::uint32_t key) { return key == 3; }, worth) == 3, "even when it is worth nothing");
            expect(cache.lasting([](std::uint32_t) { return false; }, worth) == lm::expertcache::noKey, "none when none is allowed");
            expect(cache.drawn() == drawn, "and what admit() draws next does not change");
        });
    });
}};

const Scenario recentUses{"What generated tokens used of late weighs more than what a prompt used, and less with time", [] {
    given("a cache of one slot over a layer of four experts, one of which a prompt used often", [] {
        then("a recording replays its admissions, before and after the recent uses are halved", [] {
            routes::Start start;
            start.layers = 1, start.experts = 4, start.expertsPerToken = 1, start.expertBytes = 1;
            start.slots = 1, start.used = 1, start.owners = {0};
            start.usage = {routes::recentUse / 2 + 50, 0, 0, 0};
            const auto admitted = [&](bool ages) {
                lm::expertcache::DeviceCache cache;
                cache.configure(1, 4, 1);
                cache.restore(start.owners, 1, 0);
                routes::Recorder recorder;
                recorder.begin(start);
                const std::vector<std::uint32_t> order{2}, missed{0};
                recorder.use(0, order, true);
                if (ages) recorder.age();
                const std::uint64_t worth  = 1 + routes::recentUse / (ages ? 2 : 1);
                std::uint32_t       budget = 1;
                const auto          taken  = cache.admit(0, order, missed, budget, [&](std::uint32_t key) { return key == 2 ? worth : start.usage[key]; });
                recorder.admit(0, 0, order, missed, 1, taken);
                expect(routes::replay(recorder.text()).differences == 0, "the replay weighs the experts alike");
                return taken.size();
            };
            expect(admitted(false) == 1, "a fresh use outweighs them");
            expect(admitted(true) == 0, "and no longer does once halved");
        });
    });
}};

const Scenario fixture{"A recording made with a device cache replays without a GPU, decision for decision", [] {
    given("the recording of the tiny checkpoint in tests/data, made with five device slots and an arena", [] {
        then("every decision of both caches is reproduced, and a changed one is found", [] {
            const auto text    = read(std::filesystem::path(LOCALMIND_TEST_DATA) / "routes_device.jsonl");
            const auto outcome = routes::replay(text);
            std::printf("recorded routes: %s\n", outcome.toJson().dump().c_str());
            expect(outcome.differences == 0, "the policy decides what it decided then");
            expect(outcome.all.lookups == outcome.lookups && outcome.all.misses == outcome.misses, "the bound is on the same lookups");
            expect(outcome.all.optimalMisses == 98, "what an exhaustive search over every content of the five slots finds");
            expect(outcome.generated.misses <= outcome.misses && outcome.generated.optimalMisses <= outcome.generated.misses, "in the answers too");
            expect(outcome.hits > 0 && outcome.misses > 0 && outcome.uploads > 0 && outcome.evictions > 0, "the device cache was hit, missed and replaced");
            expect(outcome.arenaRequests > 0 && outcome.arenaReads > 0 && outcome.arenaEvictions > 0 && outcome.arenaBytes > 0, "and so was the arena");

            // The first admission that replaced an expert, recorded as if it had no allowance left.
            std::string changed = text;
            std::size_t at      = 0;
            bool        found   = false;
            while (!found && (at = changed.find("\"e\":\"admit\"", at)) != std::string::npos) {
                const auto begin = changed.rfind('\n', at) + 1, end = changed.find('\n', at);
                auto       line  = lm::Json::parse(changed.substr(begin, end - begin));
                for (const auto& taken : line["k"].items()) found = found || taken.items()[2].asInt() >= 0;
                if (found) changed.replace(begin, end - begin, line.set("b", 0).dump());
                at = end;
            }
            expect(found, "an admission replaced an expert");
            const auto other = routes::replay(changed);
            expect(other.differences > 0 && !other.mismatches.items().empty(), "another allowance gives other decisions, with their lines");

            const auto header = text.substr(0, text.find('\n') + 1);
            auto       bare   = lm::Json::parse(header.substr(0, header.size() - 1));
            bare.set("arena", lm::Json::object().set("slots", 0).set("used", 0).set("drawn", 0).set("experts", lm::Json::array()));
            // Nobody where an expert is expected, a layer the model has not, a request to an arena there is not.
            for (const std::string& broken : {std::string{}, std::string{"{\"format\":\"other\"}\n"}, header + "{\"e\":\"use\",\"l\":99,\"x\":[0,1]}\n",
                                              header + "{\"e\":\"use\",\"l\":0,\"x\":[-1,1]}\n", header + "{\"e\":\"arena\",\"k\":[-1],\"r\":[]}\n",
                                              header + "{\"e\":\"put\",\"k\":[-1]}\n", bare.dump() + "\n{\"e\":\"arena\",\"k\":[0],\"r\":[]}\n"}) {
                bool refused = false;
                try {
                    (void)routes::replay(broken);
                }
                catch (const std::runtime_error&) {
                    refused = true;
                }
                expect(refused, "no recording, or one that does not fit its model");
            }
        });
    });
}};

const Scenario optimalBound{"A replay says how few experts the best cache would have missed", [] {
    given("two slots and one expert per token, asked for in the order 0 1 2 0 1 2 0 as an answer, on a cache that keeps the first two", [] {
        const auto recording = [](const std::string& kindOfUse, const std::string& between, const std::vector<int>& experts) {
            std::string text = R"({"format":"localmind.routes","version":1,"model":{"layers":1,"experts":4,"expertsPerToken":1,"expertBytes":8},)"
                               R"("cache":{"slots":2,"used":2,"drawn":0,"owners":[0,1]},"arena":{"slots":0,"used":0,"drawn":0,"experts":[]},"usage":[9,9,0,0],"prior":[],"recent":[],"aged":0,"extents":[]})" "\n";
            for (std::size_t p = 0; p < experts.size(); ++p) {
                const auto x = std::to_string(experts[p]);
                if (p == 3) text += between;
                text += "{\"e\":\"lookup\",\"p\":" + std::to_string(p) + ",\"l\":0,\"x\":[" + x + "],\"h\":[" + (experts[p] < 2 ? "0" : "") + "]}\n";
                text += "{\"e\":\"use\",\"l\":0,\"x\":[" + x + "]" + kindOfUse + "}\n";
            }
            return text;
        };
        const std::vector<int> order{0, 1, 2, 0, 1, 2, 0};
        then("the optimum found by hand is reported, for the whole recording and for the answer", [&] {
            // 2 is missed twice whatever is kept: taking it for 1 at first would miss 1 instead.
            const auto kept = routes::replay(recording(",\"recent\":true", "", {0, 1, 2, 2, 2, 0, 1}));
            expect(kept.misses == 3 && kept.all.optimalMisses == 2, "three misses of the expert 2 become one, and one of the expert it replaced");
            const auto outcome = routes::replay(recording(",\"recent\":true", "", order));
            expect(outcome.misses == 2 && outcome.all.optimalMisses == 2, "the policy could not do better here");
            expect(outcome.generated.lookups == 7 && outcome.generated.misses == 2 && outcome.generated.optimalMisses == 2, "every lookup belongs to the answer");
        });
        then("a prompt is no part of the answers", [&] {
            const auto prompt = routes::replay(recording("", "", order));
            expect(prompt.all.lookups == 7 && prompt.generated.lookups == 0, "nothing was generated");
        });
        then("the best cache keeps no expert that the policy will be given before it is needed", [&] {
            const auto given = routes::replay(recording(",\"recent\":true", "{\"e\":\"resize\",\"n\":3}\n{\"e\":\"put\",\"k\":[2]}\n", {1, 0, 2, 2, 0, 1}));
            expect(given.all.optimalMisses == 1, "2 is missed once: 0 and 1 stay until it is given");
        });
        then("the best cache loses its experts too when the cache is emptied", [&] {
            const auto emptied = routes::replay(recording(",\"recent\":true", "{\"e\":\"forget\"}\n", order));
            expect(emptied.all.optimalMisses == 4, "2, then each of the three once more, and the last 0 is still there");
        });
    });
}};

const Scenario arenaRecording{"What the engine records with an arena replays identically, and holds no word of the conversation", [] {
    given("a synthetic checkpoint read through an arena far smaller than its experts", [] {
        then("two runs record the same routes and decisions, the replay reproduces them and recording changes no token", [] {
            const tiny::Checkpoint  checkpoint;
            lm::engine::LoadOptions options;
            options.expertArenaBytes = 1;
            for (int key = 0; key < 16; ++key) options.expertProfile.push_back(static_cast<float>(key % 7));
            const auto engine = loadAsAsked(checkpoint.info(), options);
            engine->restartCaches();
            const auto plain = converse(*engine);
            const auto text  = record(*engine);
            engine->restartCaches();
            expect(converse(*engine) == plain, "the same tokens after recording");
            const auto outcome = routes::replay(text);
            expect(outcome.differences == 0 && outcome.lookups > 0 && outcome.arenaReads > 0 && outcome.arenaEvictions > 0, "every read and eviction of the arena");
            expect(outcome.hits == 0 && outcome.uploads == 0, "there is no device cache");
            const auto withoutTimes = [](const std::string& s) {
                std::string out;
                for (std::size_t at = 0; at < s.size();) {
                    const auto end   = s.find('\n', at);
                    auto       line  = lm::Json::parse(s.substr(at, end - at));
                    line.set("t", 0);
                    out += line.dump() + "\n";
                    at = end + 1;
                }
                return out;
            };
            expect(withoutTimes(record(*engine)) == withoutTimes(text), "the same run records the same, times aside");
            expect(text.find("library") == std::string::npos, "no word of the prompt");
        });
    });
}};

const Scenario deviceRecording{"What the engine records on a device replays identically, with a partial cache and the drafter", [] {
    given("every Vulkan adapter of the machine and a NemoChonk checkpoint", [] {
        then("the decisions of the device cache and of the arena are reproduced", [] {
            const bool  softwareGpu    = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            const char* write          = std::getenv("LOCALMIND_TEST_WRITE_ROUTES");
            int         tested         = 0;
            int         softwareTested = 0;
            if (lm::compute::available()) {
                const tiny::Checkpoint checkpoint;
                const auto             info = checkpoint.info();
                for (const auto& gpu : adapters()) {
                    if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                    for (const bool drafter : {false, true}) {
                        lm::engine::LoadOptions options;
                        options.gpu              = gpu.vulkanIndex;
                        options.deviceApi        = gpu.api;
                        options.deviceExperts    = 5;
                        options.expertArenaBytes = 1;
                        options.drafter          = drafter;
                        // With a profile the caches are filled before anything is asked: the recording holds those experts too.
                        if (drafter)
                            for (int key = 0; key < 16; ++key) options.expertProfile.push_back(static_cast<float>(key % 7));
                        const auto text          = record(*loadAsAsked(info, options));
                        const auto outcome       = routes::replay(text);
                        std::printf("routes on %s: %s\n", gpu.name.c_str(), outcome.toJson().dump().c_str());
                        expect(outcome.differences == 0 && outcome.hits > 0 && outcome.uploads > 0 && outcome.arenaReads > 0, "both caches, decision for decision");
                        expect(outcome.generated.lookups > 0 && outcome.generated.lookups < outcome.lookups, "the tokens of the answer are told from those of the prompt");
                        expect(drafter == (text.find("\"e\":\"put\"") != std::string::npos), "experts put before they are asked for, with a profile only");
                        if (write != nullptr && !drafter && tested == 0) std::ofstream(write, std::ios::binary) << text;
                    }
                    {
                        lm::engine::LoadOptions options;
                        options.gpu        = gpu.vulkanIndex;
                        options.deviceApi  = gpu.api;
                        const auto outcome = routes::replay(record(*loadAsAsked(info, options)));
                        expect(outcome.differences == 0 && outcome.misses == 0 && outcome.hits > 0, "a device that holds every expert only hits, whole tokens included");
                    }
                    ++tested;
                    if (gpu.kind == lm::hw::GpuKind::software) ++softwareTested;
                }
            }
            if (softwareGpu) expect(softwareTested > 0, "a software rasteriser was tested (LOCALMIND_TEST_SOFTWARE_GPU is set)");
            else if (tested == 0) skip("no Vulkan adapter other than a software rasteriser");
        });
    });
}};

/// The routes of a recording, one line per lookup, without what the caches did.
std::vector<std::string> lookups(const std::string& text) {
    std::vector<std::string> out;
    for (std::size_t at = 0; at < text.size();) {
        const auto end  = text.find('\n', at);
        const auto line = lm::Json::parse(text.substr(at, end - at));
        if (line["e"].asString() == "lookup") out.push_back(line["p"].dump() + " " + line["l"].dump() + " " + line["x"].dump());
        at = end + 1;
    }
    return out;
}

const Scenario following{"A run that follows recorded routes computes them, and counts where its router would have differed", [] {
    given("the routes recorded on the processor", [] {
        then("the same run gives the same tokens, and other routes give their own experts to the recording", [] {
            const tiny::Checkpoint checkpoint;
            const auto             engine = loadAsAsked(checkpoint.info(), {});
            routes::Recorder       recorder;
            engine->setRouteRecorder(&recorder);
            const auto plain = converse(*engine);
            engine->setRouteRecorder(nullptr);
            const auto text = recorder.text();

            routes::FixedRoutes same(text);
            engine->restartCaches();
            engine->setFixedRoutes(&same);
            expect(converse(*engine) == plain, "its own routes change no token");
            const auto agreement = same.agreement();
            expect(agreement.lookups > 0 && agreement.sameOrder == agreement.lookups && agreement.unknown == 0, "and the router agrees everywhere");

            // The same recording with every first choice replaced by the next expert it has not chosen.
            std::string other;
            for (std::size_t at = 0; at < text.size();) {
                const auto end  = text.find('\n', at);
                auto       line = lm::Json::parse(text.substr(at, end - at));
                at              = end + 1;
                if (line["e"].asString() == "lookup") {
                    std::vector<std::int64_t> order;
                    for (const auto& e : line["x"].items()) order.push_back(e.asInt());
                    const auto experts = static_cast<std::int64_t>(same.experts());
                    auto       first   = order.front();
                    do first = (first + 1) % experts;
                    while (std::find(order.begin(), order.end(), first) != order.end());
                    order.front()  = first;
                    lm::Json swapped = lm::Json::array();
                    for (const auto e : order) swapped.push(e);
                    line.set("x", swapped);
                }
                other += line.dump() + "\n";
            }
            routes::FixedRoutes forced(other);
            routes::Recorder    followed;
            engine->restartCaches();
            engine->setFixedRoutes(&forced);
            engine->setRouteRecorder(&followed);
            (void)converse(*engine);
            engine->setRouteRecorder(nullptr);
            const auto differs = forced.agreement();
            expect(differs.lookups > 0 && differs.sameExperts < differs.lookups && differs.shared < differs.lookups * forced.expertsPerToken(), "the router would have chosen otherwise");
            const auto wanted = lookups(other), got = lookups(followed.text());
            expect(!got.empty() && got.size() <= wanted.size() && std::equal(got.begin(), got.begin() + 8, wanted.begin()), "and the imposed experts are the ones computed");

            engine->setFixedRoutes(nullptr);
            engine->restartCaches();
            expect(converse(*engine) == plain, "without them the router is back");
            auto header = lm::Json::parse(text.substr(0, text.find('\n')));
            header.set("model", lm::Json::object().set("layers", 1).set("experts", 2).set("expertsPerToken", 1));
            routes::FixedRoutes elsewhere(header.dump() + "\n");
            bool                refused = false;
            try {
                engine->setFixedRoutes(&elsewhere);
            }
            catch (const std::runtime_error&) {
                refused = true;
            }
            expect(refused, "the routes of another model are refused");
        });
    });
}};

const Scenario withoutExperts{"An engine without routed experts refuses to record or to follow routes", [] {
    given("a dense checkpoint", [] {
        then("both are refused, and withdrawing them is not", [] {
            const tiny::DenseCheckpoint checkpoint;
            const auto        engine = loadAsAsked(lm::model::inspectDirectory((checkpoint.directory / "bf16").string(), "test/tiny-dense"));
            routes::Recorder  recorder;
            routes::FixedRoutes fixed("{\"format\":\"localmind.routes\",\"version\":1,\"model\":{\"layers\":1,\"experts\":2,\"expertsPerToken\":1}}\n");
            const auto          refused = [](const auto& call) {
                try {
                    call();
                }
                catch (const std::runtime_error&) {
                    return true;
                }
                return false;
            };
            expect(refused([&] { engine->setRouteRecorder(&recorder); }) && refused([&] { engine->setFixedRoutes(&fixed); }), "there is nothing to record or follow");
            engine->setRouteRecorder(nullptr);
            engine->setFixedRoutes(nullptr);
        });
    });
}};

const Scenario followingOnDevice{"A device follows routes recorded on the processor whatever its cache holds", [] {
    given("every Vulkan adapter of the machine, with a partial cache and whole-token programs", [] {
        then("it routes the recorded experts at every position, and its cache decisions replay", [] {
            const bool softwareGpu    = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            int        tested         = 0;
            int        softwareTested = 0;
            if (lm::compute::available()) {
                const tiny::Checkpoint checkpoint;
                const auto             info = checkpoint.info();
                routes::Recorder       recorder;
                const auto             reference = loadAsAsked(info, {});
                reference->setRouteRecorder(&recorder);
                (void)converse(*reference);
                const auto wanted = recorder.text();
                for (const auto& gpu : adapters()) {
                    if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                    for (const std::size_t slots : {std::size_t{5}, static_cast<std::size_t>(-1)}) {
                        lm::engine::LoadOptions options;
                        options.gpu           = gpu.vulkanIndex;
                        options.deviceApi     = gpu.api;
                        options.deviceExperts = slots;
                        const auto          engine = loadAsAsked(info, options);
                        routes::FixedRoutes fixed(wanted);
                        routes::Recorder    followed;
                        engine->setFixedRoutes(&fixed);
                        engine->setRouteRecorder(&followed);
                        (void)converse(*engine);
                        engine->setRouteRecorder(nullptr);
                        const auto agreement = fixed.agreement();
                        std::printf("fixed routes on %s: %s\n", gpu.name.c_str(), agreement.toJson().dump().c_str());
                        const auto asked = lookups(wanted), got = lookups(followed.text());
                        // The prompt and the first token are read at the same positions whatever the arithmetic.
                        expect(agreement.lookups > 0 && !got.empty() && std::equal(got.begin(), got.begin() + 8, asked.begin()), "the recorded experts, position for position");
                        expect(routes::replay(followed.text()).differences == 0, "and what its cache did replays");
                        if (gpu.api == lm::compute::Api::vulkan) expect(engine->stats().tokenPrograms > 0, "in the programs of whole tokens, as without imposed routes");
                    }
                    ++tested;
                    if (gpu.kind == lm::hw::GpuKind::software) ++softwareTested;
                }
            }
            if (softwareGpu) expect(softwareTested > 0, "a software rasteriser was tested (LOCALMIND_TEST_SOFTWARE_GPU is set)");
            else if (tested == 0) skip("no Vulkan adapter other than a software rasteriser");
        });
    });
}};

}   // namespace
