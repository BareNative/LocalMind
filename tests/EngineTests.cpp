// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: Scenarios of the NemoChonk engine on the synthetic checkpoint of TinyModel.hpp: the paths that must give the result of the token-by-token one, and the GPU engine against the CPU one.
// Thread: main thread | Alloc: heap
// LLM: The weights are random: a scenario compares paths of the engine with each other, never an answer with an expected text; LOCALMIND_TEST_SOFTWARE_GPU=1 runs the GPU one on lavapipe and fails when none is found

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
#include <stdexcept>
#include <system_error>
#include <string>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "TinyModel.hpp"

import lm.compute;
import lm.engine;
import lm.hw;
import lm.tokenizer;

using namespace webfront::bdd;

namespace {

const std::string tinySystem = "You are the assistant of a small library. Answer briefly and plainly.";

struct Generation {
    lm::engine::Stats         stats;
    std::vector<std::int32_t> ids;
};

/// A greedy generation of at most `tokens` tokens after the system prompt and a question.
Generation ask(lm::engine::Engine& engine, const std::string& question, std::uint32_t tokens = 12, lm::engine::SamplingOptions options = {.temperature = 0}) {
    Generation g;
    options.maxTokens = tokens;
    g.stats           = engine.generate({{"system", tinySystem}, {"user", question}}, options, [&](const lm::engine::TokenEvent& event) {
        g.ids.push_back(event.id);
        return true;
    });
    return g;
}

const Scenario tinyCheckpoint{"The engine on a synthetic checkpoint", [] {
    given("a NemoChonk checkpoint of random weights in a temporary directory", [&] {
        then("it loads, generates, and its faster paths give what the token-by-token path gives", [&] {
            const tiny::Checkpoint checkpoint;
            const auto             info = checkpoint.info();
            expect(info.complete && info.architecture.engineSupported, "the synthetic checkpoint is read as a complete NemoChonk model");
            const auto engine = lm::engine::load(info);

            engine->setPromptChunk(1);
            const auto reference = ask(*engine, "When is the library open?");
            std::printf("greedy ids of the synthetic model (%zu):", reference.ids.size());
            for (const auto id : reference.ids) std::printf(" %d", id);
            std::printf("\n");
            expect(reference.ids.size() >= 8 && reference.stats.indexerRuns > 0 && reference.stats.selectionFaults == 0, "the prompt is long enough for the indexer to select positions");
            expect(reference.stats.expertReads > 0, "the mixtures of experts route tokens");

            engine->reset();
            engine->setPromptChunk(7);
            const auto chunked = ask(*engine, "When is the library open?");
            expect(chunked.ids == reference.ids && chunked.stats.expertReads == reference.stats.expertReads, "a prompt read in chunks gives the generation of the prompt read token by token");

            const auto other = ask(*engine, "How long may I keep a book?");   // the live state follows the other conversation
            expect(other.stats.reusedTokens > 16, "another conversation with the same system prompt starts from the kept prefix");
            engine->reset();
            const auto again = ask(*engine, "How long may I keep a book?");
            expect(other.ids == again.ids, "starting from the kept prefix gives the generation of a full reading");
        });
    });
}};

/// Feeds `ids` one by one, asking the drafter for its proposals before each token from the second on when `drafting`.
std::pair<std::vector<std::vector<float>>, std::vector<std::vector<std::int32_t>>> feed(lm::engine::Engine& engine, const std::vector<std::int32_t>& ids, bool drafting) {
    std::vector<std::vector<float>>        logits;
    std::vector<std::vector<std::int32_t>> drafts;
    engine.reset();
    for (const auto id : ids) {
        if (drafting) drafts.push_back(engine.draft(id));
        logits.push_back(*engine.forward(id, true));
    }
    return {logits, drafts};
}

const Scenario tinyDrafter{"The drafter proposes three tokens after each position", [] {
    given("a synthetic checkpoint with a drafter, loaded on request", [&] {
        then("it proposes three tokens at every position, without changing what the trunk computes, however the prompt was read", [&] {
            const tiny::Checkpoint checkpoint;
            const auto             info  = checkpoint.info();
            const auto             plain = lm::engine::load(info);
            expect(plain->draft(1).empty() && !plain->description()["drafter"].asBool(true), "without asking for it there is no drafter");

            lm::engine::LoadOptions options;
            options.drafter    = true;
            const auto engine  = lm::engine::load(info, options);
            expect(engine->description()["drafter"].asBool(false), "the drafter is loaded");
            expect(engine->draft(1).empty(), "nothing is proposed before a token was fed");

            const auto ids       = engine->tokenizer().encode("A library opens at nine and closes at five.");
            const auto reference = feed(*plain, ids, false);
            const auto drafting  = feed(*engine, ids, true);
            expect(ids.size() > checkpoint.s.topK + 4, "the sequence goes beyond the positions the indexer keeps");
            expect(drafting.first == reference.first, "the trunk computes the same logits, bit for bit, with a drafter that is asked at every position");
            bool three = drafting.second.front().empty();
            for (std::size_t i = 1; i < drafting.second.size(); ++i) three = three && drafting.second[i].size() == 3;
            expect(three, "three tokens are proposed after each position");
            expect(engine->draft(ids.back()) == engine->draft(ids.back()), "drafting leaves the state of the drafter as it was");
            expect(drafting.second[5] != drafting.second[drafting.second.size() - 1], "what is proposed follows the context");

            // The drafter's cache follows the state through chunks, checkpoints and kept prefixes.
            const auto after = [&](std::size_t chunk, const std::string& question) {
                engine->setPromptChunk(chunk);
                const auto generation = ask(*engine, question, 1);
                return std::make_pair(generation.ids, engine->draft(generation.ids.front()));
            };
            engine->reset();
            const auto oneByOne = after(1, "When is the library open?");
            engine->reset();
            expect(after(7, "When is the library open?") == oneByOne, "a prompt read in chunks leaves the drafter as token by token does");
            expect(after(1, "When is the library open?") == oneByOne, "the same prompt again, from the checkpoint of the turn");
            const auto resumed = after(1, "How long may I keep a book?");
            engine->reset();
            expect(after(1, "How long may I keep a book?") == resumed, "starting from a kept prefix leaves the drafter as a full reading does");
        });
    });
}};

/// The largest difference between the logits of two readings of the same tokens, relative to the largest logit of the first.
double difference(const std::vector<std::vector<float>>& reference, const std::vector<std::vector<float>>& other) {
    double worst = 0, scale = 0;
    for (std::size_t t = 0; t < reference.size(); ++t)
        for (std::size_t i = 0; i < reference[t].size(); ++i) {
            // std::max would skip a NaN difference and let it pass as no difference at all.
            if (!std::isfinite(reference[t][i]) || !std::isfinite(other[t][i])) return std::numeric_limits<double>::infinity();
            worst = std::max(worst, static_cast<double>(std::fabs(reference[t][i] - other[t][i])));
            scale = std::max(scale, static_cast<double>(std::fabs(reference[t][i])));
        }
    return scale > 0 ? worst / scale : 1;
}

const Scenario tinyOnGpu{"The GPU engine against the CPU on a synthetic checkpoint", [] {
    given("every Vulkan adapter of the machine and a NemoChonk checkpoint of random weights", [&] {
        then("the engine on the adapter computes what the CPU computes, with every expert cached and with some of them", [&] {
            const bool softwareGpu    = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            int        tested         = 0;   // the adapters that went through the comparison
            int        softwareTested = 0;
            if (lm::compute::available()) {
                const tiny::Checkpoint checkpoint;
                const auto             info      = checkpoint.info();
                const auto             cpu       = lm::engine::load(info);
                const auto             ids       = cpu->tokenizer().encode("A library opens at nine and closes at five.");
                const auto             reference = feed(*cpu, ids, false).first;
                for (const auto& gpu : lm::hw::enumerateVulkan()) {
                    if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                    lm::engine::LoadOptions options;
                    options.gpu            = gpu.vulkanIndex;
                    const auto all         = lm::engine::load(info, options);
                    const auto description = all->description();
                    const auto slots       = description["expertSlots"].asNumber();
                    expect(description["backend"].asString() == "vulkan" && description["matricesOnDevice"].asNumber() > 0, "the trunk is on the adapter");
                    expect(slots > 0 && slots == description["expertsTotal"].asNumber(), "every expert is cached");

                    // A budget that the trunk and a few experts fill: the CPU computes the experts the cache does not hold.
                    const double expertBytes = static_cast<double>(checkpoint.s.hidden * checkpoint.s.latent) * 17 / 16;
                    options.vramBudgetBytes  = static_cast<std::uint64_t>(description["vramBytes"].asNumber() - (slots - 5) * expertBytes);
                    const auto some          = lm::engine::load(info, options);
                    const auto cached        = some->description()["expertSlots"].asNumber();
                    expect(cached > 0 && cached < slots, "only some experts have a place on the adapter");

                    const double differenceAll  = difference(reference, feed(*all, ids, false).first);
                    const double differenceSome = difference(reference, feed(*some, ids, false).first);
                    std::printf("GPU engine on %s: logits differ from the CPU's by %.2e (every expert cached), %.2e (%.0f of %.0f)\n", gpu.name.c_str(), differenceAll, differenceSome, cached, slots);
                    expect(differenceAll < 1e-3 && differenceSome < 1e-3, "the logits are those of the CPU engine");

                    // generate() reads the prompt in chunks, the device and the CPU working at once on the experts.
                    some->reset();
                    some->setPromptChunk(7);
                    const auto generation = ask(*some, "When is the library open?");
                    expect(generation.stats.expertHits > 0 && generation.stats.expertMisses > 0, "both the adapter and the CPU computed experts");
                    ++tested;
                    if (gpu.kind == lm::hw::GpuKind::software) ++softwareTested;
                }
            }
            if (softwareGpu) expect(softwareTested > 0, "a software rasteriser was tested (LOCALMIND_TEST_SOFTWARE_GPU is set)");
            else if (tested == 0) skip("no Vulkan adapter other than a software rasteriser");
        });
    });
}};

const Scenario tinyRollBack{"Tokens read together can be taken back", [] {
    given("a synthetic checkpoint and a sequence longer than the positions the indexer keeps", [&] {
        then("the logits and the state after a partly taken back pass are, bit for bit, those of the token-by-token path", [&] {
            const tiny::Checkpoint  checkpoint;
            lm::engine::LoadOptions options;
            options.drafter       = true;
            const auto engine     = lm::engine::load(checkpoint.info(), options);
            const auto prefix     = engine->tokenizer().encode("The library opens at nine.");
            const auto together   = engine->tokenizer().encode(" Shut");
            const auto afterwards = engine->tokenizer().encode("on Sunday.");
            expect(prefix.size() > checkpoint.s.topK && together.size() == 5, "a prefix beyond dsa.topk and five tokens to read together");

            for (std::size_t kept = 1; kept <= together.size(); ++kept) {
                // The reference: the prefix and the tokens kept, one by one, then what follows.
                auto reference = prefix;
                reference.insert(reference.end(), together.begin(), together.begin() + static_cast<std::ptrdiff_t>(kept));
                const auto oneByOne = feed(*engine, reference, false).first;
                std::vector<std::vector<float>> expectedAfter;
                const auto                      expectedDraft = engine->draft(afterwards.front());
                for (const auto id : afterwards) expectedAfter.push_back(*engine->forward(id, true));

                feed(*engine, prefix, false);
                const auto logits = engine->forwardMany(together);
                bool       same   = logits.size() == together.size();
                for (std::size_t t = 0; t < kept; ++t) same = same && logits[t] == oneByOne[prefix.size() + t];
                expect(same, "the pass gives after each token the logits of reading it alone");
                engine->rollBack(kept);
                expect(engine->position() == reference.size(), "the tokens taken back are forgotten");
                expect(engine->draft(afterwards.front()) == expectedDraft, "the drafter is where it was after the tokens kept");
                std::vector<std::vector<float>> after;
                for (const auto id : afterwards) after.push_back(*engine->forward(id, true));
                expect(after == expectedAfter, "what follows is computed as if the tokens taken back had never been read");
            }

            bool refused = false;
            try {
                engine->rollBack(1);
            }
            catch (const std::exception&) {
                refused = true;
            }
            expect(refused, "there is nothing to take back after a token read alone");
        });
    });
}};

const Scenario acceptanceRule{"The acceptance rule keeps the distribution of the trunk", [] {
    given("logits of the trunk and of a drafter that disagree, filtered as a request asks", [&] {
        then("a token drawn from the drafter and judged by the rule is distributed as one drawn from the trunk", [&] {
            const std::vector<float> trunkLogits{2.0F, 1.0F, 0.5F, 0.0F, -1.0F, -6.0F}, draftLogits{0.0F, 2.0F, -1.0F, 1.5F, 0.5F, 1.0F};
            for (const float temperature : {1.0F, 0.6F}) {
                lm::engine::SamplingOptions options;
                options.temperature = temperature;
                options.topP        = 0.98F;
                options.minP        = 0.01F;
                const auto          target = lm::engine::distribution(trunkLogits, options), proposal = lm::engine::distribution(draftLogits, options);
                std::mt19937_64     random(7);
                std::vector<double> seen(trunkLogits.size(), 0);
                constexpr int       draws    = 200000;
                int                 accepted = 0;
                bool                kept     = true;
                for (int i = 0; i < draws; ++i) {
                    const auto drafted = lm::engine::draw(proposal, random);
                    const auto verdict = lm::engine::speculate(drafted, proposal, target, random);
                    kept = kept && (!verdict.accepted || verdict.token == drafted);
                    accepted += verdict.accepted ? 1 : 0;
                    seen[static_cast<std::size_t>(verdict.token)] += 1.0 / draws;
                }
                double worst = 0;
                for (std::size_t t = 0; t < seen.size(); ++t) worst = std::max(worst, std::fabs(seen[t] - target.probability(static_cast<std::int32_t>(t))));
                expect(kept, "an accepted token is the drafted one");
                expect(worst < 0.006, "the frequencies are those of the trunk");
                expect(accepted > 0 && accepted < draws, "some proposals are accepted and some refused");
            }
            lm::engine::SamplingOptions greedy;
            greedy.temperature = 0;
            std::mt19937_64 random(7), untouched(7);
            const auto      target = lm::engine::distribution(trunkLogits, greedy);
            const auto      right = lm::engine::speculate(0, lm::engine::distribution(trunkLogits, greedy), target, random);
            const auto      wrong = lm::engine::speculate(1, lm::engine::distribution(draftLogits, greedy), target, random);
            expect(right.accepted && right.token == 0 && !wrong.accepted && wrong.token == 0, "greedy: accepted on an exact match, otherwise the choice of the trunk");
            expect(random() == untouched(), "a greedy verdict draws no random number");
        });
    });
}};

const Scenario tinySpeculation{"Greedy generation is the same with and without multi-token prediction", [] {
    given("a synthetic checkpoint with its drafter", [&] {
        then("whatever share of the proposals is accepted, the tokens are those of the trunk alone", [&] {
            const tiny::Checkpoint  checkpoint;
            lm::engine::LoadOptions load;
            load.drafter       = true;
            const auto plain   = lm::engine::load(checkpoint.info());
            const auto engine  = lm::engine::load(checkpoint.info(), load);
            const std::string question = "When is the library open?";
            const auto        reference = ask(*plain, question, 24);
            expect(reference.ids.size() == 24 && reference.stats.draftedTokens == 0, "without a drafter nothing is proposed");

            engine->reset();
            const auto drafted = ask(*engine, question, 24);
            expect(drafted.ids == reference.ids && drafted.stats.draftedTokens > 0, "with the drafter of the checkpoint");

            // Proposals taken from the reference: all right, then right up to a depth that changes from one pass to the next.
            const auto promptTokens = static_cast<std::size_t>(reference.stats.promptTokens);
            // A token the trunk does not choose here: what it does choose depends on the last bits of the platform's libm.
            std::int32_t wrong = 16;
            while (std::find(reference.ids.begin(), reference.ids.end(), wrong) != reference.ids.end()) ++wrong;
            for (const std::size_t pattern : {3U, 0U, 1U, 2U, 7U}) {
                lm::engine::SamplingOptions options;
                options.temperature = 0;
                std::size_t passes  = 0;
                options.reviseDraft = [&](std::vector<std::int32_t>& proposals) {
                    // The next token to choose follows the one the trunk is about to read.
                    const std::size_t next  = engine->position() - promptTokens + 2;
                    const std::size_t right = pattern == 7 ? passes++ % 4 : pattern;
                    for (std::size_t i = 0; i < proposals.size(); ++i)
                        proposals[i] = i < right && next - 1 + i < reference.ids.size() ? reference.ids[next - 1 + i] : wrong;
                };
                engine->reset();
                const auto judged = ask(*engine, question, 24, options);
                expect(judged.ids == reference.ids, "the tokens of the trunk alone");
                if (pattern == 3) expect(judged.stats.acceptedTokens > 12, "right proposals are accepted");
                if (pattern == 0) expect(judged.stats.acceptedTokens == 0, "wrong proposals are refused");
                if (pattern != 0) expect(judged.stats.acceptedTokens > 0 && judged.stats.acceptedTokens <= judged.stats.draftedTokens, "drafted and accepted tokens are counted");

                // The state after the turn serves the next one as a full reading does.
                const auto follow = ask(*engine, "How long may I keep a book?", 8);
                plain->reset();
                expect(follow.ids == ask(*plain, "How long may I keep a book?", 8).ids, "the next turn after a speculative one");
            }
            for (std::uint32_t tokens = 1; tokens <= 6; ++tokens) {
                engine->reset();
                const auto limited = ask(*engine, question, tokens);
                expect(limited.ids.size() == tokens && std::equal(limited.ids.begin(), limited.ids.end(), reference.ids.begin()) && limited.stats.generatedTokens == tokens,
                       "a limit on the length falls where it falls without the drafter");
            }
        });
    });
}};

}   // namespace
