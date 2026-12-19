// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: Scenarios of the follow-up of a generation: phases, figures, budget warning, with a fake clock and the scripted model.
// Thread: main thread | Alloc: heap
// LLM: The scripted model needs LOCALMIND_TEST_TEKKEN

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.engine;
import lm.json;
import lm.tokenizer;
import lm.trace;

using namespace webfront::bdd;
using lm::Json;

namespace {

/// Runs the scripted model and gives every event of the recorder, with a clock that advances by `step` seconds at each reading.
std::vector<Json> follow(const char* tekken, const std::string& question, std::uint32_t maxTokens, double step, const Json& tools = {}) {
    const auto           mock = lm::engine::loadMock(tekken);
    double               now  = 0;
    lm::trace::Recorder  recorder("req-1", maxTokens, [&now, step] { return now += step; });
    std::vector<Json>    events = recorder.begin();
    lm::engine::SamplingOptions sampling;
    sampling.maxTokens = maxTokens;
    sampling.tools     = tools;
    const auto stats   = mock->generate({{"user", question}}, sampling, [&](const lm::engine::TokenEvent& event) {
        for (auto& e : recorder.feed(event, mock->tokenizer())) events.push_back(std::move(e));
        return true;
    });
    for (auto& e : recorder.finish(stats)) events.push_back(std::move(e));
    return events;
}

std::vector<std::string> phasesOf(const std::vector<Json>& events) {
    std::vector<std::string> phases;
    for (const auto& e : events)
        if (e["type"].asString() == "phase") phases.push_back(e["phase"].asString());
    return phases;
}

const Json* lastStats(const std::vector<Json>& events) {
    const Json* found = nullptr;
    for (const auto& e : events)
        if (e["type"].asString() == "stats") found = &e;
    return found;
}

const Scenario phases{"The follow-up of a generation tells its phases and figures", [] {
    const char* path = std::getenv("LOCALMIND_TEST_TEKKEN");
    if (!path) skip("LOCALMIND_TEST_TEKKEN is not set");
    given("the scripted model, which reasons then answers", [&] {
        then("the request goes through prompt, reasoning and answer, and the figures add up", [&] {
            const auto events = follow(path, "Hello there", 256, 0.1);
            const auto phases = phasesOf(events);
            expect(phases == std::vector<std::string>{"prompt", "reasoning", "answer", "done"}, "the phases come in order and end with done");
            const auto* last = lastStats(events);
            expect(last && (*last)["generatedTokens"].asInt() == (*last)["reasoningTokens"].asInt() + (*last)["answerTokens"].asInt() + (*last)["toolTokens"].asInt(), "the tokens of the phases add up to the total");
            expect(last && (*last)["reasoningTokens"].asInt() > 0 && (*last)["answerTokens"].asInt() > 0 && (*last)["reasoningSeconds"].asNumber() > 0, "reasoning and answer both produced tokens, and reasoning took time");
            expect(last && !(*last)["budgetWarning"].asBool(), "no warning when the budget is far");
        });
        then("a budget nearly spent before the answer has started raises the warning", [&] {
            // "Looking at: Hello there." is a handful of tokens: a limit inside them cuts the model off before the answer.
            const auto events = follow(path, "Hello there", 5, 0.1);
            bool       warned = false, answerStarted = false;
            for (const auto& e : events) {
                if (e["type"].asString() == "phase" && e["phase"].asString() == "answer") answerStarted = true;
                if (e["type"].asString() == "stats" && e["budgetWarning"].asBool()) warned = true;
            }
            expect(warned && !answerStarted, "the warning rose while the model was still reasoning");
            const auto* last = lastStats(events);
            expect(last && (*last)["budgetShare"].asNumber() >= lm::trace::budgetWarningShare, "the share of the budget is reported");
        });
        then("stats come at most four times a second, and at every change of phase", [&] {
            const auto events = follow(path, "Hello there", 256, 0.01);
            int        stats = 0, total = 0;
            for (const auto& e : events) stats += e["type"].asString() == "stats";
            const auto* last = lastStats(events);
            total            = last ? (*last)["generatedTokens"].asInt() : 0;
            expect(total > 8 && stats < total, "fewer stats events than tokens when tokens come fast");
            bool followed = true;   // the figures of a new phase are not left behind by the throttling
            for (std::size_t i = 0; i + 1 < events.size(); ++i)
                if (events[i]["type"].asString() == "phase" && (events[i]["phase"].asString() == "reasoning" || events[i]["phase"].asString() == "answer"))
                    followed = followed && events[i + 1]["type"].asString() == "stats" && events[i + 1]["phase"].asString() == events[i]["phase"].asString();
            expect(followed, "a change of phase is followed by stats, however soon the last ones came");
        });
        then("a call to a function is a phase of its own", [&] {
            const Json tools   = Json::parse(R"([{"type":"function","function":{"name":"get_weather","description":"","parameters":{}}}])");
            const auto events  = follow(path, "What is the weather?", 256, 0.1, tools);
            const auto phases  = phasesOf(events);
            expect(phases == std::vector<std::string>{"prompt", "reasoning", "tools", "done"}, "reasoning, then tools, then done");
            const auto* last = lastStats(events);
            expect(last && (*last)["toolTokens"].asInt() > 0, "the tokens of the call are counted apart");
        });
    });
}};

}   // namespace
