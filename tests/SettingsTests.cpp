// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: Scenarios of the list of settings: what each accepts, that the engine or the planner reads it, and that those declared identical are.
// Thread: main thread | Alloc: heap
// LLM: A new setting enters `others` below: the scenarios then check that it is read and, when declared identical, that it keeps the ids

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
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "TinyModel.hpp"

import lm.engine;
import lm.json;
import lm.plan;
import lm.settings;

using namespace webfront::bdd;
using lm::Json;
namespace settings = lm::settings;

namespace {

/// A value of each setting that is not the one LocalMind would use.
const std::vector<std::pair<std::string, Json>> others = {{"device", "cpu"}, {"deviceApi", "hip"}, {"rowsPerGroup", 4}, {"threads", 2}, {"vramGiB", 3}, {"expertRamGiB", 2}, {"missingExperts", "link"}, {"contextTokens", 8192}, {"keptMiB", 64},
    {"promptChunk", 5}, {"promptThreads", 3}, {"mtp", "on"}, {"draftTokens", 1}, {"draftRepeats", false}, {"repeatTokens", 2}, {"prefetch", false}, {"packedTrunk", false}, {"wholeTrunk", true}, {"sixBitTrunk", "on"}, {"pairedExperts", "off"}, {"devicePrograms", false}, {"fp8Emulation", false},
    {"integerExperts", true}, {"copyEngines", true}};

bool refused(const std::string& assignment) {
    try {
        settings::Values().parse(assignment);
        return false;
    }
    catch (const std::invalid_argument&) {
        return true;
    }
}

/// Everything a setting may change in what the engine, the sampler and the planner are asked.
std::string asked(const settings::Values& values) {
    lm::engine::LoadOptions options;
    options.gpu     = 1;   // as the planner would have chosen
    options.drafter = false;
    lm::engine::SamplingOptions sampling;
    lm::plan::Request           request;
    lm::engine::apply(values, options);
    lm::engine::apply(values, sampling);
    lm::plan::apply(values, request);
    return lm::engine::inUse(options).dump() + " keptMiB=" + std::to_string(sampling.keptMiB) + " draftTokens=" + std::to_string(sampling.draftTokens) + " draftRepeats=" + std::to_string(sampling.draftRepeats) + " repeatTokens=" + std::to_string(sampling.repeatTokens) + " promptThreads=" + std::to_string(sampling.promptThreads) + " context=" + std::to_string(request.contextTokens) +
           " drafter=" + std::to_string(request.drafter) + " quantized=" + std::to_string(request.trainedQuantization) + " limit=" + std::to_string(request.vramLimitBytes);
}

const Scenario declarations{"Every setting is declared once, with what the command line and the interface need", [] {
    given("the list of settings", [&] {
        then("ids and flags are unique, each has its texts, its default is one of its values and it comes after what it depends on", [&] {
            std::set<std::string_view> ids, flags;
            for (const auto& setting : settings::all()) {
                expect(!setting.id.empty() && !setting.label.empty() && !setting.description.empty() && !setting.flag.empty() && !setting.flagHelp.empty(), "a setting has its texts");
                expect(ids.insert(setting.id).second && flags.insert(setting.flag).second, "ids and flags are unique");
                expect(setting.fallback.isNull() || settings::checked(setting, setting.fallback).dump() == setting.fallback.dump(), "the default is one of the values");
                if (setting.id == "deviceApi") expect(settings::toJson(setting)["default"].isNull(), "no API is announced before the machine has been looked at");
                expect(setting.dependsOn.empty() || ids.contains(setting.dependsOn), "a setting comes after the one it depends on");
            }
            expect(others.size() == settings::all().size(), "these scenarios give a value to every setting: add the new one");
        });
    });
}};

const Scenario values{"A setting takes its own values only, and auto gives it back to LocalMind", [] {
    given("values written as the command line writes them", [&] {
        then("good ones are kept with their type, bad ones are refused and nothing is chosen for auto", [&] {
            settings::Values chosen;
            chosen.parse("threads=8");
            chosen.parse("prefetch=off");
            chosen.parse("mtp=auto");
            chosen.parse("device=cpu");
            expect(chosen.get("threads").asInt() == 8 && !chosen.get("prefetch").asBool(true) && chosen.get("mtp").asString() == "auto", "typed values");
            expect(chosen.toJson().dump() == R"({"device":"cpu","threads":8,"mtp":"auto","prefetch":false})", "written in the order of the list");
            chosen.parse("threads=auto");
            chosen.set("device", {});
            expect(!chosen.has("threads") && !chosen.has("device"), "auto and null give a setting back");
            for (const auto* bad : {"threads=-1", "threads=2.5", "threads=many", "promptChunk=-1", "draftTokens=4", "mtp=maybe", "prefetch=2", "device=gpu", "vramGiB=nan", "noSuch=1", "threads"})
                expect(refused(bad), bad);
        });
    });
}};

const Scenario consumed{"Every setting is read by the engine or the planner", [] {
    given("another value of each setting in turn", [&] {
        then("what is asked of the engine, the sampler or the planner changes", [&] {
            const auto none = asked({});
            for (const auto& [id, value] : others) {
                settings::Values chosen;
                chosen.set(id, value);
                expect(asked(chosen) != none, id.c_str());
            }
        });
    });
}};

const Scenario availability{"A setting says why it cannot act", [] {
    given("a machine without a GPU, a dense model and multi-token prediction turned off", [&] {
        then("the settings that need what is missing give a reason, the others none", [&] {
            settings::Values chosen;
            chosen.set("mtp", "off");
            const auto why = [&](const char* id, settings::Context context) { return settings::unavailable(*settings::find(id), context, chosen); };
            expect(!why("vramGiB", {.gpu = false}).empty() && why("vramGiB", {.gpu = true}).empty(), "a GPU");
            expect(!why("expertRamGiB", {.experts = false}).empty() && why("expertRamGiB", {}).empty(), "a mixture of experts");
            expect(!why("mtp", {.drafter = false}).empty(), "a drafter");
            expect(!why("draftTokens", {}).empty(), "what it depends on");
            expect(why("threads", {.gpu = false, .experts = false, .drafter = false}).empty(), "the threads always act");
        });
    });
}};

const Scenario costs{"A setting that changes the answers says what each of its values costs in fidelity", [] {
    given("the list of settings", [&] {
        then("those alone have costs, for values of theirs, with where they were measured", [&] {
            for (const auto& setting : settings::all()) {
                expect((setting.results == settings::Results::different) == !setting.costs.empty(), (std::string(setting.id) + ": a cost if and only if the answers change").c_str());
                for (const auto& cost : setting.costs)
                    expect(settings::checked(setting, cost.value).dump() == cost.value.dump() && cost.changed > 0 && cost.changed < 1 && !cost.source.empty(), (std::string(setting.id) + ": a share, and its source").c_str());
            }
        });
        then("their other values are only given on request, and the automatic search has none", [&] {
            const auto& integer = *settings::find("integerExperts");
            const auto& six     = *settings::find("sixBitTrunk");
            expect(settings::candidates(integer, {.gpu = true}).empty() && settings::alternatives(*settings::find("prefetch"), true).empty(), "each list is for its own settings");
            const auto other = settings::alternatives(integer, false);
            expect(other.size() == 1 && other.front().asBool(false), "the value that is not in use");
            const auto& engines = *settings::find("copyEngines");
            expect(settings::candidates(engines, {.gpu = true}).empty() && settings::alternatives(engines, false).size() == 1, "an experiment of the driver is as one of them");
            settings::Context cards{.gpu = true, .adapter = 0};
            expect(!settings::unavailable(engines, cards).empty(), "no driver hides any");
            cards.hidesEngines = [](int adapter) { return adapter == 1; };
            settings::Values second, processor;
            second.parse("device=1");
            processor.parse("device=cpu");
            expect(!settings::unavailable(engines, cards).empty() && settings::unavailable(engines, cards, second).empty(), "the card that is chosen counts, not the first");
            expect(!settings::unavailable(engines, cards, processor).empty(), "nor the processor");
            const auto bits = settings::alternatives(six, "on");
            expect(bits.size() == 1 && bits.front().asString() == "off", "auto is no value to measure");
            expect(settings::costOf(integer, true) != nullptr && settings::costOf(integer, false) == nullptr, "the arithmetic of the model costs nothing");
            const auto& whole = *settings::find("wholeTrunk");
            const auto  used  = [](const char* bits) { return Json::object().set("wholeTrunk", true).set("sixBitTrunk", bits); };
            expect(settings::costOf(whole, true, used("on"))->changed == settings::costOf(six, "on")->changed && settings::costOf(whole, true, used("off"))->changed == settings::costOf(whole, true)->changed,
                   "what ran counts, when a setting that builds on it went further");
            expect(settings::costOf(whole, false, Json::object().set("sixBitTrunk", "off")) == nullptr, "which does nothing once the first is off");
        });
    });
    given("a configuration chosen at once", [&] {
        then("it is refused when one of its values cannot act with the others", [&] {
            settings::Values chosen;
            chosen.parse("mtp=off");
            chosen.parse("threads=4");
            expect(settings::refusal(chosen, {.gpu = true}).empty(), "these can");
            chosen.parse("draftTokens=2");
            expect(settings::refusal(chosen, {.gpu = true}).find("Longueur du brouillon") != std::string::npos, "the one that cannot is named");
            settings::Values processor;
            processor.parse("device=cpu");
            expect(settings::refusal(processor, {.gpu = true}).empty(), "the processor can be chosen");
            processor.parse("wholeTrunk=on");
            expect(!settings::refusal(processor, {.gpu = true}).empty(), "but not with what only acts on a GPU, even where there is one");
        });
    });
}};

const Scenario identicalResults{"The settings declared identical keep the ids of a generation", [] {
    given("a synthetic checkpoint read on the CPU", [&] {
        then("another value of each of them, one at a time, generates the same ids", [&] {
            const tiny::Checkpoint checkpoint;
            const auto             info = checkpoint.info();
            const auto             ask  = [&](const settings::Values& chosen) {
                lm::engine::LoadOptions options;
                lm::engine::apply(chosen, options);
                const auto                  engine = lm::engine::load(info, options);
                lm::engine::SamplingOptions sampling{.temperature = 0};
                lm::engine::apply(chosen, sampling);
                sampling.maxTokens = 12;
                std::vector<std::int32_t> ids;
                engine->generate({{"system", "You are the assistant of a small library. Answer briefly and plainly."}, {"user", "When is the library open?"}}, sampling, [&](const lm::engine::TokenEvent& event) {
                    ids.push_back(event.id);
                    return true;
                });
                return ids;
            };
            const auto reference = ask({});
            expect(!reference.empty(), "the reference generates");
            for (const auto& [id, value] : others) {
                const auto& setting = *settings::find(id);
                if (setting.results != settings::Results::identical) continue;
                settings::Values chosen;
                chosen.set(id, value);
                expect(ask(chosen) == reference, id.c_str());
            }
            settings::Values automatic;
            automatic.set("threads", 0);
            expect(ask(automatic) == reference, "back to the physical cores");
        });
    });
}};

}   // namespace
