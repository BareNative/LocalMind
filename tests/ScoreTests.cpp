// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2027-01-01
//
// LocalMind — tests
// Role: Scenarios of the score of a machine and of the ranking of its configurations, on results written by hand.
// Thread: main thread | Alloc: heap
// LLM: The expected points are the formula of docs/adr/0201 worked out by hand: if one changes, scores kept by users no longer compare

#include <cmath>
#include <string>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.json;
import lm.score;

using namespace webfront::bdd;
using lm::Json;
namespace score = lm::score;

namespace {

Json measured(const std::string& settings, double prompt, double generation) {
    const auto figure = [](double v) { return Json::object().set("median", v).set("min", v).set("max", v); };
    return Json::object().set("settings", Json::parse(settings)).set("promptTokensPerSecond", figure(prompt)).set("tokensPerSecond", figure(generation)).set("memory", Json::parse(R"({"ram":{"peakBytes":7},"vram":{"bytes":9}})"));
}

const Scenario formula{"The score is the speed of a typical exchange, and nothing without speeds", [] {
    given("a thousand tokens to read and five hundred to write", [&] {
        then("a hundred seconds are worth a thousand points, and half of them twice as many", [&] {
            const Json slow = score::of(20, 10), fast = score::of(40, 20);
            expect(slow["seconds"].asNumber() == 100 && slow["points"].asNumber() == 1000 && slow["readingSeconds"].asNumber() == 50, "50 s of each");
            expect(fast["points"].asNumber() == 2000, "twice as fast");
        });
        then("a speed that is not known gives no score", [&] { expect(score::of(0, 10).isNull() && score::of(20, 0).isNull() && score::of(std::nan(""), 10).isNull() && score::of(Json::object()).isNull(), "none"); });
    });
}};

const Scenario ranking{"The best configurations of a search are ranked, each with what it gains", [] {
    given("a reference, a first measurement, and what a search tried", [&] {
        Json configurations = Json::array();
        configurations.push(measured(R"({"device":"cpu","mtp":"off"})", 1000, 1000));   // the reference: no candidate, however fast
        configurations.push(measured(R"({"threads":4})", 20, 10));
        configurations.push(measured(R"({"threads":4,"mtp":"on"})", 20, 20));
        configurations.push(measured(R"({"threads":4,"mtp":"on","promptChunk":8})", 10, 20));
        configurations.push(measured(R"({"threads":4,"mtp":"on","promptChunk":128})", 20.2, 20));
        configurations.push(measured(R"({"threads":4,"mtp":"on","integerExperts":true})", 400, 200));   // changes the answers
        configurations.push(measured(R"({"threads":4,"prefetch":false})", 900, 900).set("dropped", true));
        configurations.push(Json::object().set("settings", Json::object().set("threads", 4)).set("error", "no memory"));
        configurations.push(measured(R"({"threads":4,"deviceApi":"hip"})", 800, 800).set("inUse", Json::object().set("deviceApi", "vulkan")));   // HIP did not compute
        Json result = Json::object().set("reference", true).set("configurations", configurations);
        result.set("choice", Json::parse(R"({"values":{"mtp":"on","promptChunk":128},"under":{"fixed":{"threads":4}}})"));
        then("the fastest comes first, with its gain, and those that do not compare are left out", [&] {
            const Json  summary = score::summary(result);
            const auto& podium  = summary["podium"].items();
            expect(podium.size() == 3, "three places");
            expect(podium[0]["settings"]["promptChunk"].asInt() == 128 && podium[0]["kept"].asBool(false) && !podium[1]["kept"].asBool(true), "the fastest, which the search kept");
            expect(podium[1]["close"].asBool(false) && !podium[2]["close"].asBool(true), "the second is as good within the margin, the third is not");
            expect(!podium[2]["settings"].contains("integerExperts") && podium[2]["settings"].dump() == R"({"threads":4})", "what changes the answers has no place");
            expect(summary["first"]["points"].asNumber() == 1000 && summary["best"]["points"].asNumber() == podium[0]["score"]["points"].asNumber(), "before and after");
            expect(std::abs(summary["gain"].asNumber() - podium[0]["gain"].asNumber()) < 1e-12 && std::abs(podium[1]["gain"].asNumber() - 1.0 / 3) < 1e-9, "the gain is that of the speed");
            expect(podium[0]["ramBytes"].asInt() == 7 && podium[0]["vramBytes"].asInt() == 9, "with what it takes");
        });
        then("a configuration measured twice takes one place, at its last figures", [&] {
            Json twice = Json::array();
            twice.push(measured("{}", 20, 10));
            twice.push(measured(R"({"mtp":"on"})", 20, 20));
            twice.push(measured(R"({"mtp":"on"})", 40, 20));
            const Json summary = score::summary(Json::object().set("configurations", twice));
            expect(summary["podium"].items().size() == 2 && summary["podium"].items()[0]["prompt"].asNumber() == 40, "once");
            expect(!summary["podium"].items()[0]["kept"].asBool(true), "without a search nothing was kept");
        });
        then("a result of another version, with a setting this one does not have, is still read", [&] {
            Json old = Json::array();
            old.push(measured(R"({"gone":1})", 20, 10));
            const Json summary = score::summary(Json::object().set("configurations", old).set("choice", Json::parse(R"({"values":{"gone":1},"under":{"fixed":{}}})")));
            expect(summary["podium"].items().size() == 1 && summary["podium"].items()[0]["kept"].asBool(false), "as it was");
        });
        then("a run where nothing could be measured has no summary", [&] {
            expect(score::summary(Json::object()).isNull(), "an empty result");
            Json alone = Json::array();
            alone.push(measured("{}", 20, 10));
            expect(score::summary(Json::object().set("reference", true).set("configurations", alone)).isNull(), "the reference alone");
        });
    });
}};

}   // namespace
