// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — tests
// Role: Scenarios of the Tekken tokenizer: the pre-split, the real vocabulary and the comparison with mistral-common.
// Thread: main thread | Alloc: heap
// LLM: The scenarios that need tekken.json skip without LOCALMIND_TEST_TEKKEN; the CI sets it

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
const Scenario tekkenPreSplit{"Tekken pre-split", [] {
    given("the pattern published for the Tekken tokenizer", [&] {
        then("the pieces are those a backtracking regex engine gives", [&] {
            const auto same = [](std::string_view text, std::vector<std::string_view> expected) { return lm::tekkenSplit(text) == expected; };
            expect(same("Hello world", {"Hello", " world"}), "split words");
            expect(same("Hello, World!", {"Hello", ",", " World", "!"}), "split punctuation");
            expect(same("1234567", {"1", "234", "567"}), "split digits by thousands");
            expect(same("12345", {"12", "345"}), "split five digits");
            expect(same("12 345", {"12", " ", "345"}), "split digits around a space");
            expect(same("a  b", {"a", " ", " b"}), "split double space");
            expect(same("x\n\ny", {"x", "\n\n", "y"}), "split newlines");
            expect(same("a \n b", {"a", " \n", " b"}), "split whitespace up to its last newline");
            expect(same("foo_bar", {"foo", "_bar"}), "split identifier");
            expect(same("HTTPServer", {"HTTPServer"}), "split capitals then lower case");
            expect(same("ABC", {"ABC"}), "split capitals");
            expect(same("na\xc3\xafve caf\xc3\xa9", {"na\xc3\xafve", " caf\xc3\xa9"}), "split accented words");
            expect(same("end.\n", {"end", ".\n"}), "split symbol with trailing newline");
            expect(same("a ...", {"a", " ..."}), "split space before symbols");
            expect(same("tail  ", {"tail", "  "}), "split trailing spaces");
        });
    });
}};

const Scenario tekkenRoundTrips{"Tekken with the real vocabulary", [] {
    const char* path = std::getenv("LOCALMIND_TEST_TEKKEN");
    if (!path) skip("LOCALMIND_TEST_TEKKEN is not set");
    const lm::Tokenizer tokenizer(path);
    given("the tekken.json of the model", [&] {
        then("texts of several scripts round trip, common words are single tokens and a chat is framed by its control tokens", [&] {
            const lm::Tokenizer tokenizer(path);
            for (const char* text : {"Bonjour, qui es-tu ?", "Hello world!  Two  spaces\n\nNew para\r\n\tTab 1234567 12 345,67", "x = foo_bar(a[1], \"s\") // comment\n    return 3.14e-10;",
                                     "L'\xc3\xa9t\xc3\xa9 2026 \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e \xf0\x9f\x99\x82", "   leading and trailing   "}) {
                const auto ids = tokenizer.encode(text);
                expect(tokenizer.decode(ids) == text, "tokeniser round trip");
            }
            expect(tokenizer.encode("Hello").size() == 1 && tokenizer.encode(" world").size() == 1, "common words are single tokens");
            const auto chat = tokenizer.encodeChat({{"user", "Hi"}}, "low");
            expect(chat.front() == tokenizer.bos() && chat.back() == tokenizer.control("[/INST]"), "chat frame");
            std::printf("tokeniser %s, %zu tokens; chat:", tokenizer.version().c_str(), tokenizer.vocabularySize());
            for (const auto id : chat) std::printf(" %d", id);
            std::printf("\n  %s\n", tokenizer.decode(chat, true).c_str());

        });
    });
}};

const Scenario tekkenReference{"Tekken against mistral-common", [] {
    const char* path = std::getenv("LOCALMIND_TEST_TEKKEN");
    if (!path) skip("LOCALMIND_TEST_TEKKEN is not set");
    const lm::Tokenizer tokenizer(path);
    given("the ids that mistral-common gives for a corpus and for chat requests", [&] {
        then("every text and every chat request tokenises to the same ids", [&] {
            // Token by token against mistral-common (tools/gen_tokenizer_reference.py): the corpus of texts, then the chat requests.
            const auto referenceText = lm::util::readFile(std::string(LOCALMIND_TEST_DATA) + "/tokenizer_reference.json");
            expect(referenceText.has_value(), "tokeniser reference data is readable");
            const auto tekkenText = lm::util::readFile(path);
            const auto reference  = referenceText ? Json::parse(*referenceText) : Json();
            // The ids belong to one tekken.json; another valid vocabulary would fail the comparison for reasons that are not the tokenizer's.
            const bool sameFile = referenceText && tekkenText && sha256(*tekkenText) == reference["tekken_sha256"].asString();
            if (referenceText && !sameFile) std::printf("tokeniser reference skipped: %s is not the tekken.json it was made from (%s)\n", path, reference["tekken_sha256"].asString().c_str());
            if (sameFile) {
                const auto idsOf     = [](const Json& list) {
                    std::vector<std::int32_t> ids;
                    for (const auto& id : list.items()) ids.push_back(static_cast<std::int32_t>(id.asInt()));
                    return ids;
                };
                const auto show = [](const std::vector<std::int32_t>& ids) {
                    std::string out;
                    for (const auto id : ids) out += (out.empty() ? "" : " ") + std::to_string(id);
                    return out;
                };
                const auto firstDifference = [](const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b) {
                    std::size_t i = 0;
                    while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
                    return i;
                };
                std::size_t texts = 0, textMismatches = 0, chats = 0, chatMismatches = 0;
                for (const auto& entry : reference["texts"].items()) {
                    ++texts;
                    const auto expected = idsOf(entry["ids"]);
                    const auto actual   = tokenizer.encode(entry["text"].asString());
                    if (actual != expected) {
                        ++textMismatches;
                        std::printf("MISMATCH text %s\n  first difference at token %zu\n  expected %s\n  actual   %s\n", entry["text"].dump().c_str(), firstDifference(actual, expected),
                                    show(expected).c_str(), show(actual).c_str());
                    }
                }
                for (const auto& entry : reference["chats"].items()) {
                    ++chats;
                    std::vector<lm::ChatMessage> messages;
                    for (const auto& m : entry["messages"].items()) {
                        lm::ChatMessage message{m["role"].asString(), m["content"].asString(), {}, m["tool_call_id"].asString()};
                        for (const auto& call : m["tool_calls"].items()) message.toolCalls.push_back({call["id"].asString(), call["name"].asString(), call["arguments"].asString()});
                        messages.push_back(std::move(message));
                    }
                    const auto expected = idsOf(entry["ids"]);
                    const auto actual   = tokenizer.encodeChat(messages, entry["reasoning_effort"].asString(), entry["tools"]);
                    if (actual != expected) {
                        ++chatMismatches;
                        std::printf("MISMATCH chat %s\n  first difference at token %zu\n  expected %s\n  actual   %s\n", entry["text"].dump().c_str(), firstDifference(actual, expected),
                                    show(expected).c_str(), show(actual).c_str());
                    }
                }
                expect(texts >= 100 && textMismatches == 0, "texts tokenise as mistral-common does");
                expect(chats >= 20 && chatMismatches == 0, "chat requests tokenise as mistral-common does");
                std::printf("tokeniser reference (mistral-common %s): %zu texts, %zu mismatches; %zu chat requests, %zu mismatches\n", reference["mistral_common"].asString().c_str(), texts,
                            textMismatches, chats, chatMismatches);
            }
        });
    });
}};

}   // namespace
