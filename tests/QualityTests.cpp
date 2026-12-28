// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-26
//
// LocalMind — tests
// Role: Scenarios of the quality gates: the frozen workload, the figures of a position, the marking of answers and the verdict on configurations of a synthetic checkpoint.
// Thread: main thread | Alloc: heap
// LLM: The margins checked here are those of tests/data/quality/workload.json: a trial that fails them is a result, not a reason to change them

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
import lm.json;
import lm.quality;
import lm.settings;
import lm.tokenizer;
import lm.util;

using namespace webfront::bdd;
using lm::Json;
namespace bench    = lm::bench;
namespace quality  = lm::quality;
namespace settings = lm::settings;

namespace {

settings::Values with(std::initializer_list<const char*> assignments) {
    settings::Values values;
    for (const auto* a : assignments) values.parse(a);
    return values;
}

Json frozen() {
    const auto content = lm::util::readFile(std::string(LOCALMIND_TEST_DATA) + "/quality/workload.json");
    if (!content) throw std::runtime_error("the workload is not in tests/data");
    return Json::parse(*content);
}

std::string hashOf(const std::vector<std::int32_t>& ids) {
    std::string text;
    for (const auto id : ids) text += (text.empty() ? "" : ",") + std::to_string(id);
    return sha256(text);
}

/// A workload that fits the short context of the synthetic checkpoint. Its margins allow nothing: any difference shows.
quality::Workload tinyWorkload() {
    quality::Workload out;
    out.version   = 0;
    out.margins   = {.meanDivergence = 0, .p99Divergence = 0, .sameChoice = 1, .lossIncrease = 0, .drift = 0, .tasksLost = 0};
    out.maxTokens = 8, out.taskTokens = 4;
    out.prompts   = {{"opening", "prose", "When is the library open?", 0, {20, 21, 22, 23}, {}}, {"loan", "prose", "How long may I keep a book?", 0, {30, 31, 32}, {18, 19}}};
    out.tasks     = {{"sum", "prose", "What is 1 + 1?", {"2"}}};
    return out;
}

quality::Position compared(const std::vector<float>& reference, const std::vector<float>& candidate, std::int32_t next = 0) { return quality::compare(reference, candidate, next); }

const Scenario workload{"The workload of the quality gates is frozen", [] {
    given("the file in tests/data", [&] {
        then("it has every family at both lengths, the margins declared before any trial and greedy decoding", [&] {
            const auto document = frozen();
            const auto parsed   = quality::parse(document);
            expect(parsed.version == 2 && parsed.referenceRevision.size() == 40 && parsed.maxTokens == 256, "its version, the revision of the reference and the length of the answers");
            expect(parsed.prompts.size() == 6 && parsed.tasks.size() == 54, "the prompts and the questions");
            for (const char* family : {"french", "prose", "code"}) {
                for (const std::uint32_t tokens : {2077U, 11439U})
                    expect(std::ranges::count_if(parsed.prompts, [&](const quality::Prompt& p) { return p.family == family && p.tokens == tokens; }) == 1, "each family at each length");
                expect(std::ranges::count(parsed.tasks, std::string(family), &quality::Task::family) == 18, "eighteen questions of each family");
            }
            expect(std::ranges::all_of(parsed.prompts, [](const quality::Prompt& p) { return p.continuation.size() == 128; }), "what follows each prompt in its source");
            const auto& m = parsed.margins;
            expect(m.meanDivergence == 0.01 && m.p99Divergence == 0.2 && m.sameChoice == 0.97 && m.lossIncrease == 0.01 && m.drift == 0.01 && m.tasksLost == 1, "the margins of docs/inference/qualite.md");
        });
        then("a workload without a margin, or that samples, is refused", [&] {
            const auto refused = [](Json document) {
                try {
                    quality::parse(document);
                }
                catch (const std::invalid_argument&) {
                    return true;
                }
                return false;
            };
            const auto document = frozen();
            auto       margins = document["margins"], decoding = document["decoding"];
            expect(refused(Json(document).set("margins", Json::object())) && refused(Json(document).set("margins", margins.set("drift", "none"))), "a margin is a number");
            expect(refused(Json(document).set("decoding", decoding.set("temperature", 0.7))) && refused(Json::object()), "greedy only, and a workload only");
            auto fewer = Json::array();
            for (std::size_t i = 1; i < document["tasks"].items().size(); ++i) fewer.push(document["tasks"].items()[i]);
            expect(refused(Json(document).set("tasks", fewer)) && !refused(document) && refused(Json(document).set("version", 1)) && refused(Json(document).set("version", 3)), "a frozen version is whole, and a version nobody froze is none");
        });
    });
}};

const Scenario tokensOfWorkload{"The prompts of the quality gates have the tokens they were frozen with", [] {
    const char* path = std::getenv("LOCALMIND_TEST_TEKKEN");
    if (!path) skip("LOCALMIND_TEST_TEKKEN is not set");
    given("the tekken.json they were cut with", [&] {
        const std::string tekken = std::getenv("LOCALMIND_TEST_TEKKEN");
        then("each has its length and its ids, chat format included", [&] {
            const auto document = frozen();
            const auto content  = lm::util::readFile(tekken);
            if (!content || sha256(*content) != document["tekken_sha256"].asString()) skip("another tekken.json than that of the workload");
            const lm::Tokenizer tokenizer(tekken);
            for (const auto& prompt : document["prompts"].items()) {
                const auto ids = tokenizer.encodeChat({{"user", prompt["text"].asString()}});
                expect(static_cast<std::int64_t>(ids.size()) == prompt["tokens"].asInt() && hashOf(ids) == prompt["sha256"].asString() && quality::fingerprint(ids) == prompt["fingerprint"].asString(), prompt["name"].str().c_str());
            }
        });
    });
}};

const Scenario positions{"Two computations of the same logits are compared position by position", [] {
    given("logits made by hand", [&] {
        then("equal ones have no divergence, a constant changes nothing, and an error is measured", [&] {
            const std::vector<float> a{1, 2, 3, 0};
            const auto               same = compared(a, a, 2);
            expect(same.identical && same.sameChoice && same.divergence == 0 && same.largest == 0 && same.lossReference == same.lossCandidate, "the same bits");
            const auto shifted = compared(a, {2, 3, 4, 1}, 2);
            expect(!shifted.identical && shifted.sameChoice && shifted.divergence < 1e-12 && shifted.largest < 1e-12, "the same distribution with other bits");
            expect(!compared({0.0F, 1}, {-0.0F, 1}).identical, "a zero of the other sign is another result");
            // Two tokens: p = 1/2, 1/2 against q = 3/4, 1/4.
            const auto  other    = compared({0, 0}, {std::log(3.0F), 0}, 1);
            const double expected = 0.5 * std::log(0.5 / 0.75) + 0.5 * std::log(0.5 / 0.25);
            expect(std::abs(other.divergence - expected) < 1e-6, "the divergence of two known distributions");
            expect(std::abs(other.lossReference - std::log(2.0)) < 1e-6 && std::abs(other.lossCandidate - std::log(4.0)) < 1e-6, "the loss of the token that came");
            expect(std::abs(other.largest - std::log(3.0) / 2) < 1e-6 && std::abs(other.rms - std::log(3.0) / 2) < 1e-6, "the error of the logits, less their mean");
            expect(!compared({1, 2}, {2, 1}).sameChoice, "another preferred token");
        });
        then("a logit that is not a number never passes for a small error", [&] {
            const auto broken = compared({1, 2}, {1, std::numeric_limits<float>::quiet_NaN()});
            expect(std::isinf(broken.divergence) && std::isinf(broken.lossCandidate) && !broken.sameChoice && !broken.identical, "an infinite divergence");
            for (const auto& [candidate, next] : {std::pair{std::vector<float>{1}, 0}, std::pair{std::vector<float>{1, 2}, 2}}) {
                bool threw = false;
                try {
                    compared({1, 2}, candidate, next);
                }
                catch (const std::invalid_argument&) {
                    threw = true;
                }
                expect(threw, "other sizes, or a token outside the vocabulary");
            }
        });
    });
}};

const Scenario marking{"The answer to a question is read on the line that announces it", [] {
    given("replies of several forms", [&] {
        then("the right one counts however it is dressed, and a longer word or number does not", [&] {
            const quality::Task number{"n", "prose", "?", {"24"}}, decimal{"d", "french", "?", {"224,4", "224.4"}}, word{"w", "prose", "?", {"sunday"}};
            expect(quality::answers(number, "Each day...\nAnswer: 24") && quality::answers(number, "**Answer: 24 litres.**") && quality::answers(number, "Answer: 25\nAnswer: `24`."), "the last line that announces one");
            expect(!quality::answers(number, "Answer: 240") && !quality::answers(number, "Answer: 24.5") && !quality::answers(number, "24") && !quality::answers(number, ""), "another number, or no announcement");
            expect(quality::answers(decimal, "Réponse : 224,4 euros") && quality::answers(decimal, "Réponse\u00a0: «\u00a0224.4\u00a0»") && !quality::answers(decimal, "Réponse : 224"), "French punctuation");
            expect(quality::answers(word, "Answer: Sunday.") && !quality::answers(word, "Answer: Sundays") && !quality::answers(word, "Answer: not Sunday"), "a word");
            expect(!quality::answers(word, "Answer: Sunday, no, Monday") && !quality::answers(number, "Answer: 24 or 25") && !quality::answers(number, "Réponse : 24 ou 25") && !quality::answers(number, "Answer: 24 and 25") &&
                      !quality::answers(number, "Answer: 24 (25)") && !quality::answers(word, "Answer: Sunday Monday") && !quality::answers(number, "Answer: 24 Monday"), "one of several, or one taken back");
            expect(quality::answers(number, "ANSWER: 24 litres.") && quality::answers(number, "RÉPONSE : 24") && quality::answers({"v", "french", "?", {"écrire"}}, "Réponse : ÉCRIRE"), "a unit after it, or capitals");
            expect(quality::answers(number, "Answer: 24\n\n") && !quality::answers(number, "Answer: 24\nActually, 25"), "the last line");
        });
    });
}};

const Scenario policies{"What a candidate must keep depends on what its settings change", [] {
    given("settings compared with those of the reference", [&] {
        then("exact settings keep the bits, the drafter keeps the tokens and the others have the margins", [&] {
            using enum quality::Policy;
            expect(quality::policyOf({}, {}) == quality::Policy::identical && quality::policyOf({}, with({"prefetch=off"})) == quality::Policy::identical, "nothing changed, or a setting declared exact");
            expect(quality::policyOf({}, with({"mtp=on"})) == sameTokens && quality::policyOf({}, with({"mtp=on", "draftTokens=2"})) == sameTokens, "the drafter");
            expect(quality::policyOf({}, with({"deviceApi=hip"})) == margins && quality::policyOf({}, with({"mtp=on", "deviceApi=hip"})) == margins, "another arithmetic, with the drafter or without");
            expect(quality::policyOf({}, with({"mtp=on", "prefetch=off"})) == sameTokens, "an exact setting beside the drafter takes nothing from what it must keep");
        });
    });
}};

const Scenario judged{"The answers of any engine are judged by the choices of this one", [] {
    given("a synthetic checkpoint on the reference path, and answers as text", [&] {
        const tiny::Checkpoint checkpoint;
        const bench::Loader    load = [&](const settings::Values& values) {
            lm::engine::LoadOptions asked;
            lm::engine::apply(values, asked);
            return bench::Loaded{lm::engine::load(checkpoint.info(), asked), lm::engine::inUse(asked)};
        };
        const auto             workload = tinyWorkload();
        const auto             values   = with({"device=cpu", "mtp=off"});
        const auto             engine   = lm::engine::load(checkpoint.info(), {.drafter = false});
        const quality::Answer  long_{"a", "opening", "think", "The library", true, 0}, cut{"b", "opening", "", "The library", false, 9999}, question{"a", "sum", "", "Answer: 2", true, 0};
        then("the marks and the end of an answer are read with it, and the last token of a cut one is not", [&] {
            const auto& words = engine->tokenizer();
            const auto  whole = quality::idsOf(words, long_), part = quality::idsOf(words, cut);
            expect(whole.front() == words.control("[THINK]") && whole.back() == words.eos() && std::ranges::count(whole, words.control("[/THINK]")) == 1, "the marks and the end");
            expect(part.size() + 1 == words.encode("The library").size(), "a token less");
        });
        then("the regret is what the preferred token had more than the chosen one", [&] {
            const std::vector<quality::Answer> given{long_, cut, {"c", "opening", "think", "The library", true, 0}, question};
            const auto                         result = quality::judge(values, workload, given, load);
            const auto&                        texts  = result["texts"].items();
            expect(texts.size() == 4 && !result["cancelled"].asBool(true), "one entry per answer");
            lm::engine::SamplingOptions sampling;
            sampling.temperature = 0, sampling.maxTokens = 0;
            (void)engine->generate({{"user", workload.prompts[0].text, {}, {}}}, sampling, [](const lm::engine::TokenEvent&) { return true; });
            const auto  ids    = quality::idsOf(engine->tokenizer(), long_);
            double      regret = 0;
            std::size_t same   = 0;
            for (std::size_t i = 0; i < ids.size(); ++i) {
                const std::vector<float> logits = i == 0 ? std::vector<float>(engine->lastLogits().begin(), engine->lastLogits().end()) : *engine->forward(ids[i - 1], true);
                const double             gap    = static_cast<double>(std::ranges::max(logits)) - logits[static_cast<std::size_t>(ids[i])];
                regret += gap, same += gap == 0 ? 1 : 0;
            }
            expect(texts[0]["tokens"].asInt() == static_cast<std::int64_t>(ids.size()) && std::abs(texts[0]["regret"].asNumber() - regret) < 1e-9 && texts[0]["sameChoice"].asInt() == static_cast<std::int64_t>(same), "computed here token by token");
            expect(regret > 0 && texts[2]["regret"].asNumber() == texts[0]["regret"].asNumber() && texts[2]["arm"].asString() == "c", "the same answer, from another engine");
            expect(texts[0]["samePrompt"].asBool() && !texts[1]["samePrompt"].asBool(true), "an engine that read another prompt shows");
            expect(texts[3]["right"].asBool() && texts[3]["kind"].asString() == "question", "a question is marked");
        });
        then("an answer to nothing of the workload is refused, and a stopped run says so", [&] {
            bool refused = false;
            try {
                (void)quality::parseAnswers(Json::parse(R"({"workloadVersion":0,"answers":[{"arm":"a","name":"other","content":"x","finish":"stop"}]})"), workload);
            }
            catch (const std::invalid_argument&) {
                refused = true;
            }
            for (const char* other : {R"({"workloadVersion":2,"answers":[{"arm":"a","name":"sum","content":"x","finish":"stop"}]})", R"({"workloadVersion":0,"answers":[{"arm":"a","name":"sum","content":"x","finish":"content_filter"}]})"}) {
                bool threw = false;
                try {
                    (void)quality::parseAnswers(Json::parse(other), workload);
                }
                catch (const std::invalid_argument&) {
                    threw = true;
                }
                expect(threw, "answers to another version, or one that was interrupted");
            }
            const auto read = quality::parseAnswers(Json::parse(R"({"workloadVersion":0,"answers":[{"arm":"a","name":"sum","content":"x","finish":"stop","promptTokens":3}]})"), workload);
            expect(refused && read.size() == 1 && read[0].ended && read[0].promptTokens == 3, "read by name");
            expect(quality::judge(values, workload, read, load, {{}, [] { return true; }, {}})["cancelled"].asBool(), "a part is told");
        });
    });
}};

const Scenario verdicts{"The quality gates tell a path that keeps the results from one that does not", [] {
    given("a synthetic checkpoint, and another whose weights differ", [&] {
        const auto run = [](const settings::Values& candidate, bool otherWeights, const quality::Options& options = {}, const bench::Hooks& hooks = {}, const quality::Workload& workload = tinyWorkload()) {
            const tiny::Checkpoint checkpoint;
            tiny::Shape            changed;
            changed.variedScales = true;
            const tiny::Checkpoint other(changed);
            int                    loads = 0;
            const bench::Loader    load  = [&](const settings::Values& values) {
                lm::engine::LoadOptions asked;
                lm::engine::apply(values, asked);
                return bench::Loaded{lm::engine::load((++loads == 2 && otherWeights ? other : checkpoint).info(), asked), lm::engine::inUse(asked)};
            };
            return quality::compare(with({"device=cpu", "mtp=off"}), candidate, workload, load, hooks, options);
        };
        then("the same arithmetic passes with the bits of the reference at every position", [&] {
            const auto result = run(with({"device=cpu", "mtp=off", "prefetch=off"}), false);
            expect(result["verdict"].asString() == "pass" && result["policy"].asString() == "identical" && result["sameAnswers"].asBool(), "the verdict");
            // Each token is judged by what comes before it: the 8 of an answer, the 4 of a text, and 3 of one whose lead is not judged.
            expect(result["overall"]["positions"].asInt() == 8 + 8 + 4 + 3 && result["overall"]["identicalPositions"].asInt() == result["overall"]["positions"].asInt(), "every position");
            expect(result["overall"]["meanDivergence"].asNumber(1) == 0 && result["excluded"].items().empty() && result["prompts"].items().size() == 2 && result["tasks"].items().size() == 1, "nothing left out");
            expect(result["reference"]["restored"].asBool() && result["candidate"]["restored"].asBool(), "a prompt answered again from its checkpoint");
        });
        then("every token of a reply is told, those its reader never gets included", [&] {
            const tiny::Checkpoint checkpoint;
            const auto             engine = lm::engine::load(checkpoint.info(), {.drafter = false});
            const auto&            words  = engine->tokenizer();
            for (int question = 0; question < 8; ++question) {
                std::vector<std::int32_t>   chosen, handed;
                lm::engine::SamplingOptions sampling;
                sampling.temperature = 0, sampling.maxTokens = 16;
                sampling.chosen      = [&](std::int32_t id) { chosen.push_back(id); };
                const auto stats     = engine->generate({{"user", "Question " + std::to_string(question), {}, {}}}, sampling, [&](const lm::engine::TokenEvent& event) {
                    handed.push_back(event.id);
                    return true;
                });
                expect(chosen.size() == stats.generatedTokens, "as many as were generated");
                std::erase_if(chosen, [&](std::int32_t id) { return id == words.control("[THINK]") || id == words.control("[/THINK]") || id == words.eos(); });
                expect(chosen == handed, "the same, but for the marks");
            }
        });
        then("the drafter keeps the tokens", [&] {
            const auto result = run(with({"device=cpu", "mtp=on"}), false);
            expect(result["verdict"].asString() == "pass" && result["policy"].asString() == "sameTokens" && result["candidate"]["draftedTokens"].asInt() > 0, "proposals were judged");
        });
        then("other weights fail, whatever they are declared to keep, and say where the answers part", [&] {
            const auto exact = run(with({"device=cpu", "mtp=off"}), true), loose = run(with({"device=cpu", "mtp=off", "fp8Emulation=off"}), true);
            expect(exact["verdict"].asString() == "fail" && !exact["failures"].items().empty() && exact["overall"]["identicalPositions"].asInt() < exact["overall"]["positions"].asInt(), "against the bits");
            expect(loose["policy"].asString() == "margins" && loose["verdict"].asString() == "fail" && loose["overall"]["meanDivergence"].asNumber() > 0 && loose["excluded"].dump() == R"(["drift"])", "against the margins, but for the drift, which takes two lengths");
            expect(exact["sameAnswers"].asBool() == exact["divergences"].items().empty(), "the answers that part are listed");
        });
        then("a workload whose prompts have other tokens for this model is refused", [&] {
            const tiny::Checkpoint checkpoint;
            const bench::Loader    load = [&](const settings::Values& values) {
                lm::engine::LoadOptions asked;
                lm::engine::apply(values, asked);
                return bench::Loaded{lm::engine::load(checkpoint.info(), asked), lm::engine::inUse(asked)};
            };
            auto foreign                   = tinyWorkload();
            foreign.prompts[0].fingerprint = "0123456789abcdef";
            bool refused                   = false;
            try {
                (void)quality::compare(with({"device=cpu"}), with({"device=cpu"}), foreign, load, {}, {.only = {"opening"}, .tasks = false});
            }
            catch (const std::runtime_error&) {
                refused = true;
            }
            expect(refused, "whatever their number");
        });
        then("a part of the workload is never a pass", [&] {
            const auto part = run(with({"device=cpu", "mtp=off"}), false, {.only = {"loan"}, .tasks = false});
            expect(part["verdict"].asString() == "incomplete" && part["excluded"].dump() == R"(["opening","tasks"])" && !part["sameAnswers"].asBool(true) && part["failures"].items().empty(), "what was left out is listed");
            auto lacking = tinyWorkload();
            lacking.prompts[0].continuation.clear(), lacking.tasks.clear();
            const auto less = run(with({"device=cpu", "mtp=off"}), false, {}, {}, lacking);
            expect(less["verdict"].asString() == "incomplete" && less["excluded"].dump() == R"(["tasks","opening: source"])", "nor is a workload that lacks something");
            quality::Options sampled;
            sampled.positions = 1;
            const auto few    = run(with({"device=cpu", "mtp=off"}), false, sampled);
            expect(few["verdict"].asString() == "incomplete" && few["excluded"].dump() == R"(["opening: answer","loan: answer"])", "nor fewer positions than the gates ask for");
            int        asked   = 0;
            const auto stopped = run(with({"device=cpu", "mtp=off"}), false, {}, {{}, [&] { return ++asked > 5; }, {}});
            expect(stopped["verdict"].asString() == "incomplete" && stopped["cancelled"].asBool(), "nor one that was stopped");
        });
    });
}};

}   // namespace
