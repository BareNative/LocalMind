// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: Scenarios of the NemoChonk engine on the synthetic checkpoint of TinyModel.hpp: the paths that must give the result of the token-by-token one.
// Thread: main thread | Alloc: heap
// LLM: The weights are random: a scenario compares paths of the engine with each other, never an answer with an expected text

// Every standard header TinyModel.hpp uses comes before the first import (GCC rejects them after it).
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <system_error>
#include <string>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "TinyModel.hpp"

import lm.engine;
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

}   // namespace
