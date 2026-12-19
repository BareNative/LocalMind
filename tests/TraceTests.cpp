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
import lm.openai;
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

const Scenario toolCalls{"The follow-up shows the calls the model makes and their results", [] {
    const char* path = std::getenv("LOCALMIND_TEST_TEKKEN");
    if (!path) skip("LOCALMIND_TEST_TEKKEN is not set");
    given("the scripted model asked about the weather, with a function on offer", [&] {
        const Json tools = Json::parse(R"([{"type":"function","function":{"name":"get_weather","description":"","parameters":{}}}])");
        then("a call is announced with its name, then completed with its arguments, and matches what the API assembles", [&] {
            std::vector<Json> calls;
            for (const auto& e : follow(path, "What is the weather?", 256, 0.1, tools))
                if (e["type"].asString() == "tool_call") calls.push_back(e);
            expect(calls.size() == 2, "two events for one call: its name, then its arguments");
            expect(!calls[0]["complete"].asBool() && calls[0]["name"].asString() == "get_weather" && calls[0]["arguments"].asString().empty(), "first the name is known");
            expect(calls[1]["complete"].asBool() && calls[1]["state"].asString() == "requested" && calls[1]["arguments"].asString() == "{\"city\": \"Paris\"}" && calls[1]["callId"].asString() == calls[0]["callId"].asString(), "then the arguments are whole, the call is requested");
        });
        then("two assemblers under the same seed name the calls alike, so that a client's results find them", [&] {
            const auto mock = lm::engine::loadMock(path);
            lm::engine::SamplingOptions sampling;
            sampling.tools = tools;
            lm::openai::Assembler first("chatcmpl-seed"), second("chatcmpl-seed"), other("chatcmpl-other");
            (void)mock->generate({{"user", "What is the weather?"}}, sampling, [&](const lm::engine::TokenEvent& event) {
                (void)first.feed(event, mock->tokenizer());
                (void)second.feed(event, mock->tokenizer());
                (void)other.feed(event, mock->tokenizer());
                return true;
            });
            expect(first.calls().size() == 1 && first.calls()[0].id == second.calls()[0].id && first.calls()[0].id.size() == 9 && first.calls()[0].id != other.calls()[0].id, "same seed, same id; another request, another id");
        });
        then("a generation that throws in the middle of a call leaves it failed", [&] {
            const auto                  mock = lm::engine::loadMock(path);
            lm::trace::Recorder         recorder("req-err", 256, [] { return 0.0; });
            lm::engine::SamplingOptions sampling;
            sampling.tools = tools;
            std::vector<Json> events;
            std::uint32_t     seen = 0;
            bool              writing = false;
            (void)mock->generate({{"user", "What is the weather?"}}, sampling, [&](const lm::engine::TokenEvent& event) {
                for (auto& e : recorder.feed(event, mock->tokenizer())) events.push_back(std::move(e));
                writing = writing || recorder.writingCall();
                return ++seen < 12;   // the generation is interrupted before the arguments are whole
            });
            lm::engine::Stats failed;
            failed.stopReason = "error";
            for (auto& e : recorder.finish(failed)) events.push_back(std::move(e));
            bool failedCall = false;
            for (const auto& e : events) failedCall = failedCall || (e["type"].asString() == "tool_call" && e["complete"].asBool() && e["state"].asString() == "failed");
            expect(writing && failedCall, "an error while the call is written marks it failed, and the text of the call is told apart from the answer");
        });
        then("a generation cut short in the middle of a call makes it failed", [&] {
            // Control tokens count as tokens: a limit of three stops inside the call (two tokens of reasoning, then the call).
            for (std::uint32_t limit = 1; limit < 40; ++limit) {
                const auto events = follow(path, "What is the weather?", limit, 0.1, tools);
                for (const auto& e : events)
                    if (e["type"].asString() == "tool_call" && e["complete"].asBool() && e["arguments"].asString() != "{\"city\": \"Paris\"}")
                        expect(e["state"].asString() == "failed" && !e["error"].asString().empty(), "a call that was cut is marked failed, with the reason");
            }
        });
        then("the results the client sends back are matched with their calls", [&] {
            const auto events = lm::trace::Recorder::results("req-2", {{"user", "What is the weather?"}, {"assistant", "", {{"abc123xyz", "get_weather", "{}"}}, ""}, {"tool", "sunny", {}, "abc123xyz"}});
            expect(events.size() == 1 && events[0]["type"].asString() == "tool_result" && events[0]["callId"].asString() == "abc123xyz" && events[0]["content"].asString() == "sunny", "the trailing results are events");
            expect(lm::trace::Recorder::results("req-3", {{"user", "Hello"}}).empty(), "a request without results has none");
            std::string long_;   // a character of two bytes across the limit
            while (long_.size() < 19999) long_ += 'a';
            long_ += "\xC3\xA9 and more";
            const auto cut = lm::trace::Recorder::results("req-4", {{"tool", long_, {}, "x"}});
            expect(cut[0]["truncated"].asBool() && cut[0]["content"].asString().size() == 19999 && Json::parse(cut[0].dump())["content"].asString() == cut[0]["content"].asString(), "a long result is cut between characters, not inside one");
        });
    });
}};

const Scenario history{"The history keeps the last requests in memory and exports them as JSON lines", [] {
    const char* path = std::getenv("LOCALMIND_TEST_TEKKEN");
    if (!path) skip("LOCALMIND_TEST_TEKKEN is not set");
    given("requests followed by the recorder", [&] {
        const auto run = [&](const char* id, const std::string& question) {
            const auto                  mock = lm::engine::loadMock(path);
            double                      now  = 0;
            lm::trace::Recorder         recorder(id, 256, [&now] { return now += 0.1; });
            lm::engine::SamplingOptions sampling;
            const std::vector<lm::ChatMessage> messages{{"user", question}};
            recorder.describe("interface", "localmind/mock", messages, sampling);
            (void)recorder.begin();
            const auto stats = mock->generate(messages, sampling, [&](const lm::engine::TokenEvent& event) {
                recorder.observe(mock->stats());
                (void)recorder.feed(event, mock->tokenizer());
                return true;
            });
            (void)recorder.finish(stats);
            return std::pair{recorder.record(stats, false), recorder.record(stats, true)};
        };
        then("a record tells the timeline and the prompt, and holds the words of the user only when asked", [&] {
            const auto [light, full] = run("req-a", "Secret question");
            expect(light["requestId"].asString() == "req-a" && light["source"].asString() == "interface" && light["model"].asString() == "localmind/mock", "the request is identified");
            expect(light["prompt"]["tokens"].asInt() > 0 && light["prompt"]["reused"].asInt() + light["prompt"]["recomputed"].asInt() == light["prompt"]["tokens"].asInt(), "the prompt tokens are split into reused and recomputed");
            expect(light["timeline"].items().size() == 3 && light["timeline"].items()[1]["phase"].asString() == "reasoning", "the timeline has the prompt, the reasoning and the answer");
            expect(light["result"]["stopReason"].asString() == "eos" && !light["samples"].items().empty(), "the result and the samples are there");
            expect(light["messages"].isNull() && light["answer"].isNull() && light["reasoning"].isNull() && light.dump().find("Secret") == std::string::npos, "the words of the user and of the model are left out by default");
            expect(full["answer"].asString() == "You said: Secret question" && full["reasoning"].asString() == "Looking at: Secret question." && full["messages"].items().size() == 1, "and kept when asked for");
            expect(light["request"]["topP"].isNumber() && light["request"]["minP"].isNumber(), "the sampling parameters needed to replay a request are recorded");
            expect(light["toolCalls"].isNull() && full["toolCalls"].isString(), "the text of the calls follows the same rule");
        });
        then("only the last requests are kept, and the export has one line per request", [&] {
            lm::trace::History history(2);
            for (const char* id : {"r1", "r2", "r3"}) {
                const auto [light, full] = run(id, "Hello");
                history.add(light, full);
            }
            expect(history.size() == 2 && history.list(false).items()[0]["requestId"].asString() == "r2", "the oldest request is dropped when the memory is full");
            const auto text = history.jsonl(false);
            int        lines = 0;
            for (const char c : text) lines += c == '\n';
            expect(lines == 2 && Json::parse(text.substr(0, text.find('\n')))["requestId"].asString() == "r2", "one JSON document per line, oldest first");
            history.clear();
            expect(history.size() == 0 && history.jsonl(true).empty(), "the history can be cleared");
        });
    });
}};

}   // namespace
