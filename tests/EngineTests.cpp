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

}   // namespace
