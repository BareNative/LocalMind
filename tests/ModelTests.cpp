// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — tests
// Role: Scenarios that need the real model: a long context beyond dsa.topk, the prompt in chunks, what the drafter proposes, the packed trunk, and
// the time per token of each part.
// Thread: main thread | Alloc: heap
// LLM: Skipped without LOCALMIND_TEST_MODEL; the model weighs 59 GB, run it only on a machine that has it

#include <algorithm>
#include <chrono>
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
import lm.insight;
import lm.hw;
import lm.json;
import lm.kernels;
import lm.model;
import lm.openai;
import lm.plan;
import lm.timeline;
import lm.tokenizer;
import lm.util;

using namespace webfront::bdd;
using lm::Json;

namespace {

// The routed experts of Mistral 5 Nano (some 59 GB) do not fit the memory of a small machine: mapped, the engine pages them in
// and out without end. LOCALMIND_TEST_ARENA_MIB=<MiB> reads them into an arena of that size, as the application does there
// (docs/adr/0013). What is computed does not change.
lm::engine::LoadOptions realModelOptions() {
    lm::engine::LoadOptions options;
    if (const char* mib = std::getenv("LOCALMIND_TEST_ARENA_MIB")) options.expertArenaBytes = std::strtoull(mib, nullptr, 10) << 20;
    return options;
}

// A long-context run with the real model (LOCALMIND_TEST_MODEL=<owner/name>; LOCALMIND_TEST_GPU=<Vulkan index>, default the CPU;
// LOCALMIND_TEST_CONTEXT=<tokens>, default 2600): the indexer path of the sparse attention layers, which a context of at most
// dsa.topk (2,048) tokens never takes. A fact is hidden near the end of a long text; the model must find it again.
const Scenario longContext{"Long context and prompt chunks with the real model", [] {
    const char* repository = std::getenv("LOCALMIND_TEST_MODEL");
    if (!repository) skip("LOCALMIND_TEST_MODEL is not set");
    given("Mistral 5 Nano on this machine and a long text with a fact hidden near its end", [&] {
        then("the indexer ran, the fact is found again, and a prompt read in chunks gives what token by token gives", [&] {
            const char*      gpu     = std::getenv("LOCALMIND_TEST_GPU");
            const char*      context = std::getenv("LOCALMIND_TEST_CONTEXT");
            const auto       target  = static_cast<std::size_t>(context ? std::atoi(context) : 2600);
            lm::hub::Hub     hub(lm::util::env("LOCALMIND_MODELS"));
            lm::model::ModelInfo info;
            expect(hub.findLocal(repository, info), "the model of the long-context run is on this machine");
            if (info.complete) {
                lm::engine::LoadOptions load = realModelOptions();
                load.gpu          = gpu ? std::atoi(gpu) : -1;
                auto engine = lm::engine::load(info, load);
                std::string text;
                for (int paragraph = 1; engine->tokenizer().encode(text).size() < target; ++paragraph) {
                    text += "Report " + std::to_string(paragraph) + ": the market of town " + std::to_string(paragraph * 7 % 101) + " opened at " + std::to_string(6 + paragraph % 4) +
                            " o'clock and sold " + std::to_string(100 + paragraph * 13 % 89) + " baskets of apples.\n";
                    if (engine->tokenizer().encode(text).size() + 200 >= target && text.find("vault") == std::string::npos) text += "Note: the access code of the vault is TULIP-4917.\n";
                }
                text += "\nWhat is the access code of the vault? Answer with the code only.";
                lm::engine::SamplingOptions sampling;
                sampling.temperature     = 0;
                sampling.maxTokens       = 400;
                sampling.reasoningEffort = "low";
                std::string answer;
                const auto  stats = engine->generate({{"user", text}}, sampling, [&](const lm::engine::TokenEvent& event) {
                    if (!event.reasoning) answer += event.text;
                    return true;
                });
                std::printf("long context: %u prompt tokens, %u generated, answer: %s\n  attention cache %.1f MiB (%.0f bytes per token), %llu indexer selections, %llu faults\n", stats.promptTokens,
                            stats.generatedTokens, answer.c_str(), static_cast<double>(stats.attentionCacheBytes) / (1 << 20),
                            static_cast<double>(stats.attentionCacheBytes) / static_cast<double>(engine->position()), static_cast<unsigned long long>(stats.indexerRuns),
                            static_cast<unsigned long long>(stats.selectionFaults));
                expect(stats.promptTokens > 2048, "the prompt is longer than dsa.topk");
                expect(stats.indexerRuns > 0, "the indexer ran");
                expect(stats.selectionFaults == 0, "every indexer selection is topK distinct cached positions");
                // 8 sparse layers x (keys + values: 2 x 258 bytes, indexer key: 129 bytes) per token, against 20 kB as 32-bit floats.
                expect(stats.attentionCacheBytes > 0 && stats.attentionCacheBytes < 6000 * engine->position(), "the attention cache is stored in FP8");
                expect(answer.find("4917") != std::string::npos, "the answer found the fact again");
                expect(stats.generatedTokens > 0 && answer.size() < 400, "the generation stayed on topic");

                // The comparisons below need the same bits from two readings, which a device expert cache does not give (#118, ADR 0035): the
                // engine is loaded again with every expert on the CPU. Greedy generation with a cache is the subject of the next scenario.
                engine.reset();
                load.deviceExperts = 0;
                engine             = lm::engine::load(info, load);
                // Prompts in chunks, and the prefix kept between conversations (#9). The same greedy generation is made with the prompt read
                // token by token (the reference), in chunks, and after another conversation with the same system prompt.
                const std::string system = "You are a careful assistant for a small library. Answer briefly and plainly. The opening hours are nine to five on weekdays "
                                           "and ten to two on Saturdays; the library is closed on Sundays and on public holidays. Borrowed books are due after three weeks.";
                const auto        ask    = [&](std::size_t chunk, const std::string& question) {
                    engine->setPromptChunk(chunk);
                    lm::engine::SamplingOptions options;
                    options.temperature     = 0;
                    options.maxTokens       = 6;
                    options.reasoningEffort = "low";
                    std::vector<std::int32_t> ids;
                    const auto                result = engine->generate({{"system", system}, {"user", question}}, options, [&](const lm::engine::TokenEvent& event) {
                        ids.push_back(event.id);
                        return true;
                    });
                    return std::make_pair(result, ids);
                };
                engine->reset();
                const auto reference = ask(1, "When is the library open on Saturday?");
                engine->reset();
                const char* chunkEnv = std::getenv("LOCALMIND_TEST_CHUNK");   // default 32; a larger one exercises the split of device submissions
                const std::size_t chunkSize = chunkEnv ? static_cast<std::size_t>(std::atoi(chunkEnv)) : 32;
                const auto chunked = ask(chunkSize, "When is the library open on Saturday?");
                expect(chunked.second == reference.second && !reference.second.empty(), "a prompt read in chunks gives the generation of the prompt read token by token");
                expect(chunked.first.expertReads == reference.first.expertReads && chunked.first.promptTokens == reference.first.promptTokens, "the chunks read the same tokens and route the same experts");
                std::printf("prompt of %u tokens: %.1f s token by token, %.1f s in chunks of %zu (%.2fx); %llu expert reads\n", reference.first.promptTokens, reference.first.promptSeconds,
                            chunked.first.promptSeconds, chunkSize, reference.first.promptSeconds / std::max(chunked.first.promptSeconds, 1e-9), static_cast<unsigned long long>(chunked.first.expertReads));
                {
                    std::string ids;
                    for (const auto id : reference.second) ids += std::to_string(id) + " ";
                    std::printf("  greedy ids: %s\n", ids.c_str());
                }
                for (const auto* r : {&reference, &chunked})
                    std::printf("  %s: linear attention %.1f s, sparse attention %.1f s, routed experts %.1f s, shared experts %.1f s, head %.1f s, residual %.1f s\n", r == &reference ? "one by one" : "in chunks",
                                r->first.linearAttentionSeconds, r->first.sparseAttentionSeconds, r->first.routedExpertSeconds, r->first.sharedExpertSeconds, r->first.headSeconds, r->first.residualSeconds);
                const auto another = ask(32, "How long can I keep a book?");   // the live state follows the other conversation: the kept prefix is used
                expect(another.first.reusedTokens > 16, "another conversation with the same system prompt starts from the kept prefix");
                engine->reset();
                const auto again = ask(1, "How long can I keep a book?");
                expect(another.second == again.second, "starting from the kept prefix gives the generation of a full reading");
                std::printf("kept system prompt: %u of %u tokens not read again\n", another.first.reusedTokens, another.first.promptTokens);
            }
        });
    });
}};

// Greedy generation at several sizes of the device expert cache (#118): LOCALMIND_TEST_CACHE_SIZES=<n>,<n>,... (default 0,2000,7230, then the
// whole free VRAM), LOCALMIND_TEST_DRAFT_TOKENS tokens generated (default 8). The prompt is read token by token and in chunks; both generate the same
// tokens, the same way, so that only the order in which the experts reach the cache differs between the two readings.
const Scenario cacheSizes{"Greedy generation at several sizes of the device expert cache", [] {
    const char* repository = std::getenv("LOCALMIND_TEST_MODEL");
    if (!repository) skip("LOCALMIND_TEST_MODEL is not set");
    given("Mistral 5 Nano on this machine, a short chat prompt read in two ways", [&] {
        then("the readings agree exactly without a cache, and with one the gap between them is measured", [&] {
            const char* gpu   = std::getenv("LOCALMIND_TEST_GPU");
            if (!gpu) skip("LOCALMIND_TEST_GPU is not set: there is no device expert cache to compare");
            const char* sizes = std::getenv("LOCALMIND_TEST_CACHE_SIZES");
            const char* count = std::getenv("LOCALMIND_TEST_DRAFT_TOKENS");
            const auto  wanted = static_cast<std::size_t>(count ? std::atoi(count) : 8);
            std::vector<std::size_t> budgets;
            for (std::string list = sizes ? sizes : "0,2000,7230,-1"; !list.empty();) {
                const auto comma = list.find(',');
                budgets.push_back(static_cast<std::size_t>(std::atoll(list.substr(0, comma).c_str())));
                list = comma == std::string::npos ? "" : list.substr(comma + 1);
            }
            lm::hub::Hub         hub(lm::util::env("LOCALMIND_MODELS"));
            lm::model::ModelInfo info;
            expect(hub.findLocal(repository, info), "the model is on this machine");
            if (!info.complete) return;
            for (const auto budget : budgets) {
                lm::engine::LoadOptions load = realModelOptions();
                load.gpu           = gpu ? std::atoi(gpu) : -1;
                load.deviceExperts = budget;
                const auto engine  = lm::engine::load(info, load);
                const auto prompt  = engine->tokenizer().encodeChat({{"system", "You are a careful assistant for a small library. Answer briefly and plainly. The opening hours are nine to five on weekdays and ten to two on Saturdays; the library is closed on Sundays and on public holidays. Borrowed books are due after three weeks."},
                                                                     {"user", "When is the library open on Saturday?"}}, "low", {});
                struct Reading {
                    std::vector<std::int32_t> ids;
                    std::vector<float>        margin, spread;   // best minus second best logit, at each generated token
                    std::vector<std::vector<float>> logits;
                    std::uint64_t hits = 0, misses = 0;
                    std::uint32_t slots = 0;
                };
                const auto read = [&](std::size_t chunk) {
                    engine->restartCaches();   // both readings start with an empty expert cache, so that only the reading differs
                    Reading r;
                    const std::vector<float>* last = nullptr;
                    std::vector<float>        held;
                    for (std::size_t at = 0; at < prompt.size(); at += chunk) {
                        const auto n = std::min(chunk, prompt.size() - at);
                        if (n == 1) { last = engine->forward(prompt[at], at + 1 == prompt.size()); if (at + 1 == prompt.size()) held = *last; }
                        else { auto out = engine->forwardMany(std::span<const std::int32_t>(prompt.data() + at, n)); held = out.back(); }
                    }
                    while (r.ids.size() < wanted) {
                        auto sorted = held;
                        std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<float>());
                        const auto next = static_cast<std::int32_t>(std::max_element(held.begin(), held.end()) - held.begin());
                        r.ids.push_back(next);
                        r.margin.push_back(sorted[0] - sorted[1]);
                        r.logits.push_back(held);
                        held = *engine->forward(next, true);
                    }
                    const auto s = engine->stats();
                    r.hits = s.expertHits; r.misses = s.expertMisses; r.slots = s.cacheSlots;
                    return r;
                };
                const auto one = read(1), many = read(32);
                std::size_t diverged = one.ids.size();
                for (std::size_t i = 0; i < one.ids.size(); ++i) if (one.ids[i] != many.ids[i]) { diverged = i; break; }
                float worst = 0;
                for (std::size_t i = 0; i < std::min(diverged + 1, one.ids.size()); ++i)
                    for (std::size_t k = 0; k < one.logits[i].size(); ++k) worst = std::max(worst, std::fabs(one.logits[i][k] - many.logits[i][k]));
                std::printf("cache %zu experts: first divergence at %zu (margin %.4f in the reading token by token, %.4f in chunks), largest logit difference up to it %.4f; hits/misses %llu/%llu and %llu/%llu\n", budget,
                            diverged, diverged < one.ids.size() ? one.margin[diverged] : 0.F, diverged < one.ids.size() ? many.margin[diverged] : 0.F, worst,
                            static_cast<unsigned long long>(one.hits), static_cast<unsigned long long>(one.misses), static_cast<unsigned long long>(many.hits), static_cast<unsigned long long>(many.misses));
                // Without a device cache the CPU computes every expert, whatever was read before: the readings are the same bits (ADR 0004).
                // With one, an expert is computed by the device or by the CPU according to what the reading held, and the two differ in the last
                // bits; the logits then move (by several units here) and the greedy choice may change where two candidates are close. No bound on
                // that is guaranteed (ADR 0035): the gap is printed, and only what cannot depend on it is checked.
                bool finite = true;
                for (const auto* r : {&one, &many})
                    for (const auto& logits : r->logits) finite = finite && std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); });
                expect(finite, "the logits of both readings are finite");
                if (budget == 0) expect(diverged == one.ids.size() && worst == 0, "without a device expert cache both readings give the same tokens and the same logits");
                else if (one.slots > 0) expect(one.hits + many.hits > 0, "the device expert cache served some reads");   // none when the card had no room for an expert
            }
        });
    });
}};

// The drafter of multi-token prediction on the real model (same variables; LOCALMIND_TEST_DRAFT_TOKENS, default 80): greedy tokens of
// the trunk, and before each of them what the drafter proposes after it. A drafter wired wrongly proposes noise, which the trunk
// almost never picks: the share of proposals the trunk agrees with is what shows the pass is the model's.
const Scenario drafterProposals{"The drafter of the real model proposes what the trunk then chooses", [] {
    const char* repository = std::getenv("LOCALMIND_TEST_MODEL");
    if (!repository) skip("LOCALMIND_TEST_MODEL is not set");
    given("Mistral 5 Nano on this machine with its drafter", [&] {
        then("many of the tokens it proposes are the ones the trunk chooses", [&] {
            const char*          gpu   = std::getenv("LOCALMIND_TEST_GPU");
            const char*          count = std::getenv("LOCALMIND_TEST_DRAFT_TOKENS");
            const auto           wanted = static_cast<std::size_t>(count ? std::atoi(count) : 80);
            lm::hub::Hub         hub(lm::util::env("LOCALMIND_MODELS"));
            lm::model::ModelInfo info;
            expect(hub.findLocal(repository, info), "the model of the drafter run is on this machine");
            if (!info.complete) return;
            lm::engine::LoadOptions load = realModelOptions();
            load.gpu          = gpu ? std::atoi(gpu) : -1;
            load.drafter      = true;
            const auto engine = lm::engine::load(info, load);
            expect(engine->description()["drafter"].asBool(false), "the checkpoint has a drafter and it is loaded");
            const auto prompts = {"Explain in a short paragraph why the sky is blue.",
                                  "Write a C++ function that returns the factorial of a number, then explain it.",
                                  "Raconte en quelques phrases l'histoire d'une bibliothèque de village.",
                                  "A train leaves at 9:40 and travels 210 km at 90 km/h. When does it arrive? Show your reasoning.",
                                  "Give a JSON object describing three planets, with their name, radius in kilometres and number of moons.",
                                  "What are the main differences between TCP and UDP? Answer with a list."};
            std::size_t positions = 0, first = 0, accepted = 0;
            std::size_t atDepth[3] = {};   // proposals right up to and including this depth
            for (const char* question : prompts) {
                const auto prompt = engine->tokenizer().encodeChat({{"user", question}}, "low", {});
                engine->reset();
                const std::vector<float>* logits = nullptr;
                for (const auto id : prompt) logits = engine->forward(id, true);
                std::vector<std::int32_t>              chosen;
                std::vector<std::vector<std::int32_t>> proposed;
                while (chosen.size() < wanted) {
                    const auto next = static_cast<std::int32_t>(std::max_element(logits->begin(), logits->end()) - logits->begin());
                    chosen.push_back(next);
                    if (next == engine->tokenizer().eos()) break;
                    proposed.push_back(engine->draft(next));
                    logits = engine->forward(next, true);
                }
                for (std::size_t i = 0; i < proposed.size() && i + 3 < chosen.size(); ++i) {
                    ++positions;
                    first += proposed[i][0] == chosen[i + 1] ? 1U : 0U;
                    for (std::size_t d = 0; d < proposed[i].size() && proposed[i][d] == chosen[i + 1 + d]; ++d) ++accepted, ++atDepth[d];
                }
            }
            const double firstRate = static_cast<double>(first) / static_cast<double>(std::max<std::size_t>(positions, 1));
            std::printf("drafter: %zu positions, first proposal right at %.1f %%, %.2f proposals in a row right on average\n", positions, 100 * firstRate,
                        static_cast<double>(accepted) / static_cast<double>(std::max<std::size_t>(positions, 1)));
            std::printf("  right up to depth 1, 2, 3: %zu, %zu, %zu of %zu\n", atDepth[0], atDepth[1], atDepth[2], positions);
            expect(positions > 20 && firstRate > 0.3, "the first proposal is often the token the trunk chooses");
        });
    });
}};

// Verification of drafted tokens on the real model (same variables): several tokens in one pass, against one by one, and what
// taking back the last ones costs next to a pass.
const Scenario verificationPass{"Several tokens in one pass of the real model, and back", [] {
    const char* repository = std::getenv("LOCALMIND_TEST_MODEL");
    if (!repository) skip("LOCALMIND_TEST_MODEL is not set");
    given("Mistral 5 Nano on this machine", [&] {
        then("four tokens read together give the logits of one by one, and taken back they leave the state they found", [&] {
            const char*          gpu = std::getenv("LOCALMIND_TEST_GPU");
            lm::hub::Hub         hub(lm::util::env("LOCALMIND_MODELS"));
            lm::model::ModelInfo info;
            expect(hub.findLocal(repository, info), "the model of the verification run is on this machine");
            if (!info.complete) return;
            lm::engine::LoadOptions load = realModelOptions();
            load.gpu          = gpu ? std::atoi(gpu) : -1;
            load.drafter      = true;   // the pass exists to judge its proposals: what they cost counts too (ADR 0036)
            const auto engine = lm::engine::load(info, load);
            const auto prompt = engine->tokenizer().encodeChat({{"user", "Name the planets of the solar system, from the closest to the Sun."}}, "low", {});
            const auto tail   = engine->tokenizer().encode(" Mercury, Venus, Earth, Mars and Jupiter");
            const char*                     width = std::getenv("LOCALMIND_TEST_PASS");   // tokens of the pass, default 4
            const std::vector<std::int32_t> together(tail.begin(), tail.begin() + std::clamp<std::size_t>(width ? static_cast<std::size_t>(std::max(std::atoi(width), 0)) : 4, 2, tail.size()));   // at least two: one token to keep, one to time alone
            for (const auto id : prompt) engine->forward(id, false);
            const auto timed = [](const auto& work) {
                const double start = lm::util::seconds();
                work();
                return lm::util::seconds() - start;
            };
            // Once before timing: the first reading of these experts fetches them from the file and fills the cache of the device.
            engine->forwardMany(together);
            engine->rollBack(1);
            std::vector<std::vector<float>> logits;
            double                          pass = 0, back = 0, single = 0;
            struct Parts { double linear = 0, sparse = 0, routed = 0, shared = 0, head = 0, residual = 0; } passParts, singleParts;
            std::vector<std::vector<float>> alone;
            for (int round = 0; round < 3; ++round) {
                engine->reset();
                for (const auto id : prompt) engine->forward(id, false);
                const auto before = engine->stats();
                pass += timed([&] { logits = engine->forwardMany(together); });
                const auto middle = engine->stats();
                back += timed([&] { engine->rollBack(1); });
                alone = {logits.front()};   // the token kept
                single += timed([&] {
                    for (std::size_t t = 1; t < together.size(); ++t) alone.push_back(*engine->forward(together[t], true));
                });
                const auto after = engine->stats();
                const auto add   = [](Parts& to, const lm::engine::Stats& from, const lm::engine::Stats& since) {
                    to.linear += from.linearAttentionSeconds - since.linearAttentionSeconds;
                    to.sparse += from.sparseAttentionSeconds - since.sparseAttentionSeconds;
                    to.routed += from.routedExpertSeconds - since.routedExpertSeconds;
                    to.shared += from.sharedExpertSeconds - since.sharedExpertSeconds;
                    to.head += from.headSeconds - since.headSeconds;
                    to.residual += from.residualSeconds - since.residualSeconds;
                };
                add(passParts, middle, before);
                add(singleParts, after, middle);
                if (round == 2)
                    std::printf("  last round: pass %llu hits, %llu misses, %llu uploads, %llu reads; alone %llu hits, %llu misses, %llu uploads, %llu token programs\n", (unsigned long long)(middle.expertHits - before.expertHits),
                                (unsigned long long)(middle.expertMisses - before.expertMisses), (unsigned long long)(middle.expertUploads - before.expertUploads), (unsigned long long)(middle.expertReads - before.expertReads),
                                (unsigned long long)(after.expertHits - middle.expertHits), (unsigned long long)(after.expertMisses - middle.expertMisses), (unsigned long long)(after.expertUploads - middle.expertUploads),
                                (unsigned long long)(after.tokenPrograms - middle.tokenPrograms));
            }
            std::size_t proposals = 0;
            double      drafting  = 0;
            engine->draft(tail.front());   // its experts, once before timing
            for (int round = 0; round < 3; ++round) drafting += timed([&] { proposals += engine->draft(tail.front()).size(); });
            if (proposals > 0) std::printf("  drafting: %.1f ms per proposal\n", 1000 * drafting / static_cast<double>(proposals));
            const auto show = [](const char* name, const Parts& p, double each) {
                std::printf("  %s (ms): linear attention %.0f, sparse attention %.0f, routed experts %.0f, shared experts %.0f, head %.0f, residual %.0f\n", name, 1000 * p.linear / each, 1000 * p.sparse / each,
                            1000 * p.routed / each, 1000 * p.shared / each, 1000 * p.head / each, 1000 * p.residual / each);
            };
            show("pass", passParts, 3);
            show("tokens after the first, alone", singleParts, 3);
            double worst = 0;
            for (std::size_t t = 0; t < together.size(); ++t)
                for (std::size_t i = 0; i < logits[t].size(); ++i) worst = std::max(worst, static_cast<double>(std::fabs(logits[t][i] - alone[t][i])));
            std::printf("verification: %zu tokens in one pass %.0f ms, one token alone %.0f ms, taking the %zu tokens after the first back %.1f ms; largest difference of logits %.3g\n", together.size(), 1000 * pass / 3,
                        1000 * single / (3.0 * static_cast<double>(together.size() - 1)), together.size() - 1, 1000 * back / 3, worst);
            // The CPU does the same arithmetic in the same order. With a device, an expert it holds is summed in another order
            // than on the CPU, which experts it holds depends on what was read before, and no bound on the logits follows (ADR 0035):
            // the figure above is only printed.
            if (load.gpu < 0) expect(worst == 0, "a pass gives the logits of the token-by-token path");
            else expect(std::isfinite(worst), "the logits of a pass and of the token-by-token path are finite");
        });
    });
}};

// Multi-token prediction on the real model (same variables): the greedy generation with and without the drafter.
const Scenario speculativeGeneration{"Greedy generation of the real model with multi-token prediction", [] {
    const char* repository = std::getenv("LOCALMIND_TEST_MODEL");
    if (!repository) skip("LOCALMIND_TEST_MODEL is not set");
    given("Mistral 5 Nano on this machine with its drafter", [&] {
        then("the tokens are the same with and without multi-token prediction", [&] {
            const char*          gpu    = std::getenv("LOCALMIND_TEST_GPU");
            const char*          count  = std::getenv("LOCALMIND_TEST_DRAFT_TOKENS");
            const auto           wanted = static_cast<std::uint32_t>(count ? std::atoi(count) : 80);
            lm::hub::Hub         hub(lm::util::env("LOCALMIND_MODELS"));
            lm::model::ModelInfo info;
            expect(hub.findLocal(repository, info), "the model of the speculative run is on this machine");
            if (!info.complete) return;
            lm::engine::LoadOptions load = realModelOptions();
            load.gpu          = gpu ? std::atoi(gpu) : -1;
            load.drafter      = true;
            // An expert computed by the device and by the CPU differ in the last bits, and drafting changes what the cache holds:
            // the same tokens are only guaranteed without one (#118).
            load.deviceExperts = 0;
            const auto engine  = lm::engine::load(info, load);
            const auto run     = [&](const std::string& question, std::uint32_t draftTokens) {
                lm::engine::SamplingOptions options;
                options.temperature     = 0;
                options.maxTokens       = wanted;
                options.reasoningEffort = "low";
                options.draftTokens     = draftTokens;
                std::vector<std::int32_t> ids;
                engine->reset();
                const auto stats = engine->generate({{"user", question}}, options, [&](const lm::engine::TokenEvent& event) {
                    ids.push_back(event.id);
                    return true;
                });
                return std::make_pair(stats, ids);
            };
            for (const char* question : {"Explain in a short paragraph why the sky is blue.", "Write a C++ function that returns the factorial of a number, then explain it."}) {
                run(question, 0);   // the first reading of the experts it uses fetches them from the file
                const auto alone = run(question, 0), with = run(question, 3);
                std::printf("speculation: %u tokens, %.2f tokens/s alone, %.2f with the drafter (%llu of %llu proposals accepted, %.1f s of drafting)\n", with.first.generatedTokens,
                            alone.first.generatedTokens / alone.first.generationSeconds, with.first.generatedTokens / with.first.generationSeconds,
                            static_cast<unsigned long long>(with.first.acceptedTokens), static_cast<unsigned long long>(with.first.draftedTokens), with.first.draftSeconds);
                expect(with.second == alone.second && !with.second.empty(), "the same tokens with and without multi-token prediction");
                expect(with.first.acceptedTokens > 0, "some proposals are accepted");
            }
        });
    });
}};

// The time per token and per part of the model, to compare before and after a change (same variables; LOCALMIND_TEST_PROGRAMS=0 keeps
// the steps between the products on the host, LOCALMIND_TEST_TOKENS=<n> sets how many tokens are generated).
const Scenario timePerPart{"Time per token of each part of the real model", [] {
    const char* repository = std::getenv("LOCALMIND_TEST_MODEL");
    if (!repository) skip("LOCALMIND_TEST_MODEL is not set");
    given("Mistral 5 Nano on this machine and a short question", [&] {
        then("a greedy answer is generated twice, and the second, its experts cached, is timed", [&] {
            const char*          gpu      = std::getenv("LOCALMIND_TEST_GPU");
            const char*          programs = std::getenv("LOCALMIND_TEST_PROGRAMS");
            const char*          count    = std::getenv("LOCALMIND_TEST_TOKENS");
            lm::hub::Hub         hub(lm::util::env("LOCALMIND_MODELS"));
            lm::model::ModelInfo info;
            expect(hub.findLocal(repository, info), "the model of the timed run is on this machine");
            if (!info.complete) return;
            lm::engine::LoadOptions load = realModelOptions();
            load.gpu            = gpu ? std::atoi(gpu) : -1;
            load.devicePrograms = !programs || std::atoi(programs) != 0;
            if (const char* cache = std::getenv("LOCALMIND_TEST_DEVICE_EXPERTS")) load.deviceExperts = static_cast<std::size_t>(std::atoll(cache));   // a fixed cache: timings that can be compared
            const auto engine   = lm::engine::load(info, load);
            lm::insight::Probe insight;
            if (std::getenv("LOCALMIND_TEST_PROBE")) engine->setProbe(&insight);   // what looking at the model costs
            lm::engine::SamplingOptions options;
            options.temperature     = 0;
            options.maxTokens       = static_cast<std::uint32_t>(count ? std::atoi(count) : 128);
            options.reasoningEffort = "low";
            std::vector<std::int32_t> ids;
            lm::engine::Stats         stats;
            lm::timeline::DeviceActivity spent;
            for (int run = 0; run < 2; ++run) {
                ids.clear();
                engine->reset();
                spent = engine->deviceActivity();
                stats = engine->generate({{"user", "Explain in a short paragraph why the sky is blue."}}, options, [&](const lm::engine::TokenEvent& event) {
                    ids.push_back(event.id);
                    return true;
                });
            }
            const auto   read = static_cast<double>(stats.promptTokens - stats.reusedTokens + stats.generatedTokens);
            const double each = 1000 / read;
            auto         now  = engine->deviceActivity();
            now -= spent;
            std::printf("%.1f steps and %.1f barriers per token\n", static_cast<double>(now.steps) / read, static_cast<double>(now.barriers) / read);
            std::printf("time per token (%.0f tokens, %s): linear attention %.2f ms, sparse attention %.2f, routed experts %.2f, shared experts and FFN %.2f, residual %.2f, head %.2f; %.2f tokens/s in generation; "
                        "%llu experts read from VRAM, %llu computed by the CPU; %llu token programs\nids:",
                        read, engine->description().dump().c_str(), stats.linearAttentionSeconds * each, stats.sparseAttentionSeconds * each, stats.routedExpertSeconds * each, stats.sharedExpertSeconds * each,
                        stats.residualSeconds * each, stats.headSeconds * each, stats.generatedTokens / stats.generationSeconds, static_cast<unsigned long long>(stats.expertHits),
                        static_cast<unsigned long long>(stats.expertMisses), static_cast<unsigned long long>(stats.tokenPrograms));
            for (std::size_t i = 0; i < std::min<std::size_t>(ids.size(), 12); ++i) std::printf(" %d", ids[i]);
            std::printf("\n");
            expect(!ids.empty(), "something was generated");
        });
    });
}};

}   // namespace

// The trunk on one byte per weight against its FP8 rounding in BF16, on the real weights: the same logits, less memory.
const Scenario packedTrunk{"The packed trunk of the real model gives the logits of the BF16 one", [] {
    const char* repository = std::getenv("LOCALMIND_TEST_MODEL");
    if (!repository) skip("LOCALMIND_TEST_MODEL is not set");
    given("Mistral 5 Nano on this machine and a short prompt", [&] {
        then("token by token and in one chunk, every logit is the same, and the matrices take less memory", [&] {
            const char*          gpu = std::getenv("LOCALMIND_TEST_GPU");
            lm::hub::Hub         hub(lm::util::env("LOCALMIND_MODELS"));
            lm::model::ModelInfo info;
            expect(hub.findLocal(repository, info), "the model of the packed-trunk run is on this machine");
            if (!info.complete) return;

            std::vector<std::vector<float>> single[2], chunk[2];
            std::int64_t                    onDevice[2] = {};
            for (const bool packed : {false, true}) {   // one engine at a time: two would not fit the device
                lm::engine::LoadOptions load = realModelOptions();
                load.gpu         = gpu ? std::atoi(gpu) : -1;
                load.packedTrunk = packed;
                // Without cached experts: the two trunks leave caches of different sizes, and which experts the CPU computes
                // then changes the last bits (#118).
                load.deviceExperts = 0;
                const auto engine = lm::engine::load(info, load);
                const auto prompt = engine->tokenizer().encodeChat({{"user", "Explain in a short paragraph why the sky is blue."}}, "low", {});
                const auto start  = std::chrono::steady_clock::now();
                for (const auto id : prompt) single[packed].push_back(*engine->forward(id, true));
                const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                engine->reset();
                chunk[packed]    = engine->forwardMany(prompt);
                onDevice[packed] = engine->description()["matrixBytes"].asInt();
                std::printf("%s trunk: %zu tokens one by one in %.1f s, %.1f MiB of matrices on the device\n", packed ? "packed" : "BF16", prompt.size(), seconds,
                            static_cast<double>(onDevice[packed]) / (1 << 20));
            }
            expect(single[1] == single[0], "token by token, the same logits");
            expect(chunk[1] == chunk[0], "in one chunk, the same logits");
            if (gpu) expect(onDevice[1] > 0 && onDevice[1] < onDevice[0], "the packed matrices take less of the device memory");
        });
    });
}};
