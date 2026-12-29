// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — tests
// Role: Scenarios of the OpenAI protocol: requests, and the scripted model through the assembler.
// Thread: main thread | Alloc: heap
// LLM: The scripted model needs LOCALMIND_TEST_TEKKEN

#include <stdexcept>
#include <iterator>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.compute;
import lm.engine;
import lm.hub;
import lm.hw;
import lm.json;
import lm.kernels;
import lm.model;
import lm.openai;
import lm.plan;
import lm.tokenizer;
import lm.util;

using namespace webfront::bdd;
using lm::Json;

namespace {
const Scenario chatRequests{"OpenAI chat completions requests", [] {
    given("requests as clients write them, valid and not", [&] {
        then("valid requests are accepted and the others are refused with the status of the API", [&] {
            using lm::openai::Error;
            const auto refused = [](const char* body) {
                try {
                    (void)lm::openai::parseChatRequest(Json::parse(body));
                }
                catch (const Error& e) {
                    return e.status;
                }
                return 0;
            };
            const auto request = lm::openai::parseChatRequest(Json::parse(
                R"({"model":"m","messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":[{"type":"text","text":"Hel"},{"type":"text","text":"lo"}]}],
                    "stream":true,"stream_options":{"include_usage":true},"reasoning_effort":"medium","min_p":0.05,"temperature":0.2,"top_p":0.9,"seed":7,"max_completion_tokens":50})"));
            expect(request.messages.size() == 2 && request.messages[0].role == "system" && request.messages[1].content == "Hello", "messages: developer is system, text parts are joined");
            expect(request.stream && request.includeUsage && request.sampling.reasoningEffort == "high" && request.sampling.maxTokens == 50 && request.sampling.seed == 7, "stream, usage, effort, limits");
            expect(std::fabs(request.sampling.minP - 0.05F) < 1e-6F && std::fabs(request.sampling.temperature - 0.2F) < 1e-6F && std::fabs(request.sampling.topP - 0.9F) < 1e-6F, "sampling options");
            expect(lm::openai::parseChatRequest(Json::parse(R"({"messages":[{"role":"user","content":"x"}]})")).sampling.reasoningEffort.empty(), "no effort asked: the default of the model");
            expect(refused("[]") == 400 && refused(R"({"messages":[]})") == 400 && refused(R"({"messages":[{"role":"user","content":"x"}],"temperature":-1})") == 400 &&
                      refused(R"({"messages":[{"role":"user","content":"x"}],"min_p":1})") == 400 && refused(R"({"messages":[{"role":"user","content":"x"}],"n":2})") == 400 &&
                      refused(R"({"messages":[{"role":"user","content":"x"}],"reasoning_effort":"extreme"})") == 400 && refused(R"({"messages":[{"role":"assistant","content":"x"}]})") == 400 &&
                      refused(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})") == 400 && refused(R"({"messages":[{"role":"robot","content":"x"}]})") == 400,
                  "invalid requests are refused with 400");
            expect(refused(R"({"messages":[{"role":"user","content":"x"}]})") == 0, "a valid request is accepted");
            {   // tools: normalised as mistral-common writes them, tool_choice, tool messages
                const auto withTools = lm::openai::parseChatRequest(Json::parse(
                    R"({"messages":[{"role":"user","content":"Weather?"},{"role":"assistant","content":null,"tool_calls":[{"id":"abc123xyz","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\"}"}}]},
                        {"role":"tool","tool_call_id":"abc123xyz","content":"sunny"}],
                        "tools":[{"type":"function","function":{"parameters":{"type":"object"},"name":"get_weather","strict":false}},{"type":"function","function":{"name":"ping"}}]})"));
                expect(withTools.messages.size() == 3 && withTools.messages[1].toolCalls.size() == 1 && withTools.messages[1].toolCalls[0].name == "get_weather" &&
                          withTools.messages[1].toolCalls[0].arguments == "{\"city\": \"Paris\"}" && withTools.messages[2].role == "tool" && withTools.messages[2].toolCallId == "abc123xyz",
                      "assistant tool calls and tool results are read");
                expect(withTools.sampling.tools.dump() == R"([{"type":"function","function":{"name":"get_weather","description":"","parameters":{"type":"object"}}},{"type":"function","function":{"name":"ping","description":"","parameters":{}}}])",
                      "tools are normalised: name, description, parameters");
                expect(refused(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f","strict":true}}]})") == 400,
                      "a function that asks for strict schema adherence is refused: the server does not constrain the arguments");
                expect(lm::openai::parseChatRequest(Json::parse(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"none"})")).sampling.tools.isNull(), "tool_choice none offers no tool");
                expect(refused(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"})") == 400 &&
                          refused(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":{"type":"function","function":{"name":"f"}}})") == 400 &&
                          refused(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{}}]})") == 400 &&
                          refused(R"({"messages":[{"role":"tool","content":"x"}]})") == 400,
                      "a forced tool choice, a nameless function and a tool message without its call are refused");
                const char* calls = R"({"role":"assistant","content":null,"tool_calls":[{"id":"a1","function":{"name":"f","arguments":"{}"}},{"id":"b2","function":{"name":"g","arguments":"{}"}}]})";
                expect(refused((std::string(R"({"messages":[{"role":"user","content":"x"},)") + calls + R"(,{"role":"tool","tool_call_id":"b2","content":"r"},{"role":"tool","tool_call_id":"a1","content":"r"}]})").c_str()) == 0,
                      "results of parallel calls may come back in any order");
                expect(refused((std::string(R"({"messages":[{"role":"user","content":"x"},)") + calls + R"(,{"role":"tool","tool_call_id":"zz","content":"r"}]})").c_str()) == 400 &&
                          refused((std::string(R"({"messages":[{"role":"user","content":"x"},)") + calls + R"(,{"role":"tool","tool_call_id":"a1","content":"r"},{"role":"tool","tool_call_id":"a1","content":"r"}]})").c_str()) == 400 &&
                          refused(R"({"messages":[{"role":"user","content":"x"},{"role":"tool","tool_call_id":"a1","content":"r"}]})") == 400,
                      "a result for a call that is not waiting for one is refused");
                expect(refused((std::string(R"({"messages":[{"role":"user","content":"x"},)") + calls + R"(,{"role":"tool","tool_call_id":"b2","content":"r"}]})").c_str()) == 400 &&
                          refused((std::string(R"({"messages":[{"role":"user","content":"x"},)") + calls + R"(,{"role":"tool","tool_call_id":"a1","content":"r"},{"role":"user","content":"y"}]})").c_str()) == 400 &&
                          refused((std::string(R"({"messages":[{"role":"user","content":"x"},)") + calls + R"(,{"role":"user","content":"y"}]})").c_str()) == 400,
                      "a batch of calls with a result missing is refused, before the next message and at the end");
            }
        });
    });
}};

/// The data: URL of a file of tests/data/image.
std::string dataUrl(const std::string& name) {
    std::ifstream in(std::string(LOCALMIND_TEST_DATA) + "/image/" + name, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + name);
    const std::string     bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string           out        = "data:image/png;base64,";
    std::uint32_t         buffer     = 0;
    int                   bits       = 0;
    for (const unsigned char c : bytes) {
        buffer = buffer << 8 | c;
        bits += 8;
        while (bits >= 6) {
            bits -= 6;
            out += alphabet[buffer >> bits & 63];
        }
    }
    if (bits > 0) out += alphabet[buffer << (6 - bits) & 63];
    while (out.size() % 4 != 2) out += '=';   // the prefix is 22 characters long
    return out;
}

const Scenario imageParts{"The image parts of a request become pictures", [] {
    given("chat completion requests with image_url parts", [] {});
    then("data: URLs are decoded in place, and anything else is refused with a status", [] {
        const auto request = [](const std::string& role, const std::string& parts) {
            return lm::openai::parseChatRequest(Json::parse(R"({"messages":[{"role":")" + role + R"(","content":[)" + parts + "]}]}"));
        };
        const std::string image = R"({"type":"image_url","image_url":{"url":")" + dataUrl("c2d8.png") + R"("}})";
        const std::string text  = R"({"type":"text","text":"What is this?"})";
        const auto        shown = request("user", image + "," + text);
        const auto&       m     = shown.messages.at(0);
        expect(m.content == "What is this?" && m.parts.size() == 2 && m.parts[0].picture && !m.parts[1].picture && m.parts[1].text == "What is this?", "the parts keep their order");
        expect(m.parts.size() == 2 && m.parts[0].picture && m.parts[0].picture->width > 0 && m.parts[0].picture->rgb.size() == std::size_t{m.parts[0].picture->width} * m.parts[0].picture->height * 3,
               "the file is decoded");
        const auto texts = request("user", text + "," + text);
        expect(texts.messages.at(0).content == "What is this?What is this?" && texts.messages.at(0).parts.empty(), "texts alone stay one text");

        const auto status = [&](const std::string& role, const std::string& parts) {
            try {
                (void)request(role, parts);
                return 200;
            }
            catch (const lm::openai::Error& e) {
                return e.status;
            }
        };
        const auto url = [](const std::string& value) { return R"({"type":"image_url","image_url":{"url":")" + value + R"("}})"; };
        expect(status("user", url("https://example.org/cat.png")) == 400, "an address is not fetched");
        expect(status("user", url("data:image/png;base64,bm90IGFuIGltYWdl")) == 400, "bytes that are no image");
        expect(status("user", url("data:image/png,raw")) == 400, "a data: URL that is not base64");
        expect(status("system", image) == 400 && status("assistant", image) == 400, "only the user shows images");
        expect(status("user", R"({"type":"input_audio"})") == 400, "another kind of part");
    });
}};

const Scenario scriptedModel{"The scripted model through the assembler of the API", [] {
    const char* path = std::getenv("LOCALMIND_TEST_TEKKEN");
    if (!path) skip("LOCALMIND_TEST_TEKKEN is not set");
    const lm::Tokenizer tokenizer(path);
    given("the scripted model, which answers with the real tokenizer", [&] {
        then("the reasoning is kept apart from the answer, whole or in deltas, and the events are well formed", [&] {
            const auto                  mock = lm::engine::loadMock(path);
            lm::openai::Assembler       assembler;
            std::string                 streamedAnswer, streamedReasoning;
            const auto                  stats = mock->generate({{"user", "Hello there"}}, {}, [&](const lm::engine::TokenEvent& event) {
                for (const auto& delta : assembler.feed(event, mock->tokenizer())) {
                    streamedAnswer += delta["content"].asString();
                    streamedReasoning += delta["reasoning_content"].asString();
                }
                return true;
            });
            expect(assembler.content() == "You said: Hello there" && streamedAnswer == assembler.content(), "the answer is assembled from the deltas");
            expect(assembler.reasoning() == "Looking at: Hello there." && streamedReasoning == assembler.reasoning(), "the reasoning is kept apart");
            const auto whole = lm::openai::completion("chatcmpl-x", 1, "m", assembler, stats);
            expect(whole["choices"].items()[0]["message"]["reasoning_content"].asString() == assembler.reasoning() && whole["choices"].items()[0]["finish_reason"].asString() == "stop" &&
                      whole["usage"]["total_tokens"].asInt() == whole["usage"]["prompt_tokens"].asInt() + whole["usage"]["completion_tokens"].asInt() &&
                      whole["usage"]["prompt_tokens_details"]["cached_tokens"].isNumber(),
                  "the completion carries the message, the finish reason and the usage");
            lm::engine::SamplingOptions limited;
            limited.maxTokens = 3;
            lm::openai::Assembler cut;
            const auto            cutStats = mock->generate({{"user", "Hello there"}}, limited, [&](const lm::engine::TokenEvent& event) {
                (void)cut.feed(event, mock->tokenizer());
                return true;
            });
            expect(cutStats.generatedTokens == 3 && cut.finishReason(cutStats) == "length", "the token limit ends with finish_reason length");
            {   // the model calls a function: [TOOL_CALLS]name[ARGS]{arguments}
                const Json tools = Json::parse(R"([{"type":"function","function":{"name":"get_weather","description":"","parameters":{}}}])");
                lm::engine::SamplingOptions withTools;
                withTools.tools = tools;
                lm::openai::Assembler calling;
                std::vector<Json>     deltas;
                const auto            callStats = mock->generate({{"user", "What is the weather?"}}, withTools, [&](const lm::engine::TokenEvent& event) {
                    for (auto& delta : calling.feed(event, mock->tokenizer())) deltas.push_back(std::move(delta));
                    return true;
                });
                expect(calling.calls().size() == 1 && calling.calls()[0].name == "get_weather" && calling.calls()[0].arguments == "{\"city\": \"Paris\"}" && calling.calls()[0].id.size() == 9, "a function call is assembled");
                expect(calling.finishReason(callStats) == "tool_calls" && calling.message()["content"].isNull() && calling.message()["tool_calls"].items().size() == 1, "the message carries the call, finish_reason tool_calls");
                bool cutShortSaysLength = true;   // a limit reached anywhere in the call, control tokens included, is a length stop
                for (std::uint32_t limit = 1; limit < callStats.generatedTokens; ++limit) {
                    auto limited      = withTools;
                    limited.maxTokens = limit;
                    cutShortSaysLength = cutShortSaysLength && mock->generate({{"user", "What is the weather?"}}, limited, [](const lm::engine::TokenEvent&) { return true; }).stopReason == "length";
                }
                expect(cutShortSaysLength, "a call cut short by max_tokens is a length stop");
                std::string streamedArguments, announcedName;
                for (const auto& delta : deltas)
                    for (const auto& call : delta["tool_calls"].items()) {
                        streamedArguments += call["function"]["arguments"].asString();
                        announcedName += call["function"]["name"].asString();
                    }
                expect(streamedArguments == calling.calls()[0].arguments && announcedName == "get_weather", "the call is streamed: the name once, then the arguments piece by piece");
                // The result of the function goes back, and the model answers from it.
                lm::openai::Assembler answering;
                (void)mock->generate({{"user", "What is the weather?"}, {"assistant", "", {{calling.calls()[0].id, "get_weather", calling.calls()[0].arguments}}}, {"tool", "sunny", {}, calling.calls()[0].id}}, withTools,
                                     [&](const lm::engine::TokenEvent& event) {
                                         (void)answering.feed(event, mock->tokenizer());
                                         return true;
                                     });
                expect(answering.content() == "The function said: sunny" && answering.calls().empty(), "the model answers from the result of the function");
                // A call that stops after [ARGS], or before it, is completed with an empty object, whole and streamed alike.
                for (const bool withArgs : {false, true}) {
                    lm::openai::Assembler cutShort;
                    std::string           streamed;
                    const auto            feedControl = [&](const char* name) {
                        for (const auto& delta : cutShort.feed({mock->tokenizer().control(name), {}, false}, mock->tokenizer()))
                            for (const auto& call : delta["tool_calls"].items()) streamed += call["function"]["arguments"].asString();
                    };
                    feedControl("[TOOL_CALLS]");
                    for (const auto& delta : cutShort.feed({mock->tokenizer().encode("f")[0], "f", false}, mock->tokenizer())) (void)delta;
                    if (withArgs) feedControl("[ARGS]");
                    for (const auto& delta : cutShort.finish())
                        for (const auto& call : delta["tool_calls"].items()) streamed += call["function"]["arguments"].asString();
                    expect(cutShort.calls().size() == 1 && cutShort.calls()[0].arguments == "{}" && streamed == "{}", "an interrupted call has {} arguments, whole and streamed");
                }
            }
            expect(lm::openai::serverSentEvent(Json::object().set("a", 1)) == "data: {\"a\":1}\n\n", "server-sent event framing");
        });
    });
}};

}   // namespace
