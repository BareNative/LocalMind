// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — tests
// Role: Scenarios of the Tekken tokenizer: the pre-split, the real vocabulary, the comparison with mistral-common (v3 to v15) and the calls of the older formats.
// Thread: main thread | Alloc: heap
// LLM: The comparisons skip without LOCALMIND_TEST_TEKKEN (v15) or LOCALMIND_TEST_TEKKEN_DIR (v3 to v13); the CI sets both

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.compute;
import lm.engine;
import lm.hub;
import lm.hw;
import lm.image;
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

/// Compares `tokenizer`, loaded from `path`, with the ids that mistral-common gave for that very file (tests/data/`referenceName`).
/// False when the file is not the one the reference was made from.
bool compareWithReference(const lm::Tokenizer& tokenizer, const std::string& path, const std::string& referenceName) {
    bool compared = false;
            // Token by token against mistral-common (tools/gen_tokenizer_reference.py): the corpus of texts, then the chat requests.
            const auto referenceText = lm::util::readFile(std::string(LOCALMIND_TEST_DATA) + "/" + referenceName);
            expect(referenceText.has_value(), "tokeniser reference data is readable");
            const auto tekkenText = lm::util::readFile(path);
            const auto reference  = referenceText ? Json::parse(*referenceText) : Json();
            // The ids belong to one tekken.json; another valid vocabulary would fail the comparison for reasons that are not the tokenizer's.
            const bool sameFile = referenceText && tekkenText && sha256(*tekkenText) == reference["tekken_sha256"].asString();
            if (referenceText && !sameFile) std::printf("tokeniser reference skipped: %s is not the tekken.json it was made from (%s)\n", path.c_str(), reference["tekken_sha256"].asString().c_str());
            if (sameFile) {
                compared = true;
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
    return compared;
}

const Scenario tekkenReference{"Tekken against mistral-common", [] {
    const char* path = std::getenv("LOCALMIND_TEST_TEKKEN");
    if (!path) skip("LOCALMIND_TEST_TEKKEN is not set");
    const lm::Tokenizer tokenizer(path);
    given("the ids that mistral-common gives for a corpus and for chat requests", [&] {
        then("every text and every chat request tokenises to the same ids", [&] {
            compareWithReference(tokenizer, path, "tokenizer_reference.json");
        });
    });
}};

const Scenario tekkenImages{"Images are written in the prompt as mistral-common writes them", [] {
    const char* path = std::getenv("LOCALMIND_TEST_TEKKEN");
    if (!path) skip("LOCALMIND_TEST_TEKKEN is not set");
    given("the ids mistral-common gives for conversations that show images", [] {});
    then("they tokenise to the same ids, and the pictures come back in the order of their tokens", [] {
        const std::string path = std::getenv("LOCALMIND_TEST_TEKKEN");
        const auto        referenceText = lm::util::readFile(std::string(LOCALMIND_TEST_DATA) + "/tokenizer_reference_images.json");
        const auto        tekkenText    = lm::util::readFile(path);
        expect(referenceText.has_value() && tekkenText.has_value(), "the files are read");
        const auto reference = Json::parse(*referenceText);
        if (sha256(*tekkenText) != reference["tekken_sha256"].asString()) skip("not the tekken.json the reference was made from");
        const lm::Tokenizer tokenizer(path);
        expect(tokenizer.tiling().has_value(), "the tokeniser says how images are cut");
        std::size_t number = 0;
        for (const auto& chat : reference["chats"].items()) {
            std::vector<lm::ChatMessage> messages;
            for (const auto& entry : chat["messages"].items()) {
                lm::ChatMessage message{entry["role"].asString(), entry["content"].asString(), {}, {}};
                for (const auto& part : entry["parts"].items()) {
                    if (part.contains("image")) {
                        const auto picture = std::make_shared<lm::image::Picture>();
                        picture->width     = static_cast<std::uint32_t>(part["image"].items()[0].asInt());
                        picture->height    = static_cast<std::uint32_t>(part["image"].items()[1].asInt());
                        message.parts.push_back({{}, picture});
                    }
                    else
                        message.parts.push_back({part["text"].asString(), {}});
                }
                messages.push_back(std::move(message));
            }
            std::vector<std::shared_ptr<const lm::image::Picture>> pictures;
            const auto ids     = tokenizer.encodeChat(messages, {}, {}, &pictures);
            const auto context = info("conversation " + std::to_string(++number));
            std::vector<std::int32_t> expected;
            for (const auto& id : chat["ids"].items()) expected.push_back(static_cast<std::int32_t>(id.asInt()));
            expect(ids == expected, "the ids");
            std::size_t shown = 0, ends = 0;
            for (const auto& message : messages)
                for (const auto& part : message.parts) shown += part.picture != nullptr;
            for (const auto id : ids) ends += id == tokenizer.control("[IMG_END]");
            expect(pictures.size() == shown && ends == shown, "a picture for each image");
        }
        expect(number > 10, "the reference holds its conversations");
    });
}};

const Scenario olderTekkenReference{"Older Tekken versions against mistral-common", [] {
    const char* directory = std::getenv("LOCALMIND_TEST_TEKKEN_DIR");
    if (!directory) skip("LOCALMIND_TEST_TEKKEN_DIR is not set");
    given("the ids that mistral-common gives for the tekken.json of each version, v3 to v13", [] {});
    then("every text and every chat request tokenises to the same ids", [] {
        const char* directory = std::getenv("LOCALMIND_TEST_TEKKEN_DIR");
        for (const std::string version : {"v3", "v7", "v11", "v13"}) {
            const std::string   path = std::string(directory) + "/" + version + "/tekken.json";
            const lm::Tokenizer tokenizer(path);
            expect(tokenizer.version() == version, "the file is of the version its folder says");
            expect(compareWithReference(tokenizer, path, "tokenizer_reference_" + version + ".json"), "it is the file the reference was made from");
        }
    });
}};

const Scenario sentencePieceReference{"SentencePiece against mistral-common", [] {
    if (!std::getenv("LOCALMIND_TEST_SPM")) skip("LOCALMIND_TEST_SPM is not set");
    given("the ids that mistral-common gives for the tokenizer.model.v3 of Mistral 7B Instruct v0.3", [] {});
    then("every text and every chat request tokenises to the same ids", [] {
        const std::string   path = std::getenv("LOCALMIND_TEST_SPM");
        const lm::Tokenizer tokenizer(path);
        expect(tokenizer.version() == "v3" && tokenizer.vocabularySize() == 32768, "it is read as version 3");
        expect(compareWithReference(tokenizer, path, "tokenizer_reference_spm_v3.json"), "it is the file the reference was made from");
        for (const std::string text : {"", "Hello", " two  spaces ", "line\n\nbreaks\tand tabs", "é, 日本, 🙂", "<s> [INST] are plain text"})
            expect(tokenizer.decode(tokenizer.encode(text)) == text, "a text comes back from its ids");
    });
}};

/// A tekken.json of single bytes with the given control tokens, as much as the parsing of a reply needs.
std::string writeByteTokenizer(const std::string& version, const std::vector<std::string>& specials) {
    const auto base64 = [](unsigned char byte) {
        static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        return std::string{alphabet[byte >> 2], alphabet[(byte & 3) << 4], '=', '='};
    };
    std::string special, vocabulary;
    for (std::size_t i = 0; i < specials.size(); ++i) special += std::string(i ? "," : "") + "{\"rank\":" + std::to_string(i) + ",\"token_str\":\"" + specials[i] + "\"}";
    for (int byte = 0; byte < 256; ++byte) vocabulary += std::string(byte ? "," : "") + "{\"token_bytes\":\"" + base64(static_cast<unsigned char>(byte)) + "\"}";
    const auto path = std::filesystem::temp_directory_path() / ("localmind-tekken-" + version + "-" + std::to_string(std::random_device{}()) + ".json");
    std::ofstream(path, std::ios::binary) << "{\"config\":{\"version\":\"" + version + "\",\"default_num_special_tokens\":" + std::to_string(specials.size()) + ",\"default_vocab_size\":" +
                                                 std::to_string(specials.size() + 256) + "},\"special_tokens\":[" + special + "],\"vocab\":[" + vocabulary + "]}";
    return path.string();
}

const Scenario tekkenBlankStart{"A tekken.json that opens with blank lines is still read as one", [] {
    given("a tekken.json preceded by a new line, as the tag of a SentencePiece model reads", [] {});
    then("it loads as Tekken", [] {
        const auto path = writeByteTokenizer("v3", {"<unk>", "<s>", "</s>"});
        const auto text = lm::util::readFile(path);
        std::ofstream(path, std::ios::binary) << "\n  " << text.value_or(std::string{});
        expect(lm::Tokenizer(path).vocabularySize() == 259, "every token is there");
        std::filesystem::remove(path);
    });
}};

const Scenario olderToolCalls{"The calls of the older formats are read back", [] {
    given("a reply with a list of calls (v3, v7), and one with call ids (v11)", [] {});
    then("both give the functions, their arguments and their ids", [] {
        const auto reply = [](const lm::Tokenizer& tokenizer, const std::vector<std::string>& parts) {
            lm::openai::Assembler assembler;
            for (const auto& part : parts) {
                const auto id = tokenizer.control(part);
                (void)assembler.feed({id >= 0 ? id : 1000, id >= 0 ? std::string() : part, false}, tokenizer);
            }
            (void)assembler.finish();
            return assembler;
        };
        const auto          older = writeByteTokenizer("v3", {"<unk>", "<s>", "</s>", "[TOOL_CALLS]"});
        const lm::Tokenizer v3(older);
        const auto          listed = reply(v3, {"Looking.", "[TOOL_CALLS]", "[{\"name\": \"a\", \"arguments\": {\"x\": 1}, \"id\": \"abc123xyz\"}, ", "{\"name\": \"b\", \"arguments\": {}}]"});
        expect(listed.content() == "Looking.", "the text before the calls is the answer");
        expect(listed.calls().size() == 2 && listed.calls()[0].name == "a" && listed.calls()[0].id == "abc123xyz" && listed.calls()[0].arguments == "{\"x\":1}", "the first call");
        expect(listed.calls().size() == 2 && listed.calls()[1].name == "b" && !listed.calls()[1].id.empty() && listed.calls()[1].arguments == "{}", "a call without an id gets one");
        const auto cut = reply(v3, {"[TOOL_CALLS]", "[{\"name\": \"a\", \"argu"});
        expect(cut.calls().empty() && cut.content() == "[{\"name\": \"a\", \"argu", "a list cut short stays text");

        const auto          newer = writeByteTokenizer("v11", {"<unk>", "<s>", "</s>", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"});
        const lm::Tokenizer v11(newer);
        const auto          identified = reply(v11, {"[TOOL_CALLS]", "get_time", "[CALL_ID]", "abc123", "xyz", "[ARGS]", "{}"});
        expect(identified.calls().size() == 1 && identified.calls()[0].name == "get_time" && identified.calls()[0].id == "abc123xyz" && identified.calls()[0].arguments == "{}", "name, id and arguments");
        std::filesystem::remove(older);
        std::filesystem::remove(newer);
    });
}};

}   // namespace
