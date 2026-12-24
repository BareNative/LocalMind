// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-24
//
// LocalMind — tests
// Role: Scenarios of the probe of a model: what it keeps of each token, on the paths of the CPU and of the device, and that looking changes nothing.
// Thread: main thread | Alloc: heap
// LLM: The bits of the logits with and without a probe are compared on one engine, from the same state of its caches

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
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "TinyModel.hpp"

import lm.compute;
import lm.engine;
import lm.insight;
import lm.cuda;
import lm.hip;
import lm.metal;
import lm.hw;
import lm.json;
import lm.model;
import lm.tokenizer;

using namespace webfront::bdd;

#include "Adapters.hpp"
#include "EngineOnAdapter.hpp"

namespace insight = lm::insight;

namespace {

/// The logits after each token, read one by one from a fresh state.
std::vector<std::vector<float>> oneByOne(lm::engine::Engine& engine, const std::vector<std::int32_t>& ids) {
    std::vector<std::vector<float>> logits;
    engine.restartCaches();
    for (const auto id : ids) logits.push_back(*engine.forward(id, true));
    return logits;
}

bool sameTokens(const std::vector<insight::Token>& a, const std::vector<insight::Token>& b) {
    return std::ranges::equal(a, b, [](const auto& x, const auto& y) { return x.position == y.position && x.norms == y.norms && x.experts == y.experts && x.weights == y.weights; });
}

/// Every figure of a token is there: a norm is positive, the weights of a layer are in (0, 1] and its experts differ.
bool filled(const std::vector<insight::Token>& tokens, const insight::Shape& shape) {
    return std::ranges::all_of(tokens, [&](const auto& token) {
        bool right = std::ranges::all_of(token.norms, [](float n) { return std::isfinite(n) && n > 0; });
        for (std::size_t l = 0; l < shape.routedLayers; ++l)
            for (std::size_t k = 0; k < shape.expertsPerToken; ++k) {
                const std::size_t at = l * shape.expertsPerToken + k;
                right = right && token.weights[at] > 0;
                for (std::size_t j = 0; j < k; ++j) right = right && ((token.experts[at] ^ token.experts[at - k + j]) & ~insight::notOnDevice) != 0;
            }
        return right;
    });
}

const Scenario keeping{"A probe keeps the last tokens and forgets those taken back", [] {
    given("a probe of three tokens over two layers of two streams", [] {
        then("positions follow each other, the oldest give way, and a position read again replaces what followed", [] {
            insight::Probe probe(3);
            probe.open({.layers = 2, .streams = 2, .routedLayers = 1, .expertsPerToken = 2});
            const std::vector<float>         streams{3, 4, 0, 2}, weights{0.75F, 0.25F};
            const std::vector<std::uint32_t> order{7, 1}, held{1};
            for (std::uint64_t p = 0; p < 4; ++p) {
                probe.begin(p, 1);
                probe.streams(p, 1, streams);
                probe.experts(p, 0, order, weights, held);
                probe.end();
            }
            auto tokens = probe.tokens();
            expect(tokens.size() == 3 && tokens.front().position == 1 && tokens.back().position == 3, "the last three are kept");
            expect(tokens.back().norms == std::vector<float>{0, 0, 5, 2}, "the norm of each stream, where its layer goes");
            expect(tokens.back().experts == std::vector<std::uint32_t>{7 | insight::notOnDevice, 1} && tokens.back().weights == weights, "the experts, and where they were computed");
            expect(probe.tokens(3).size() == 1, "a view asks for the tokens it does not have");
            probe.truncate(3);
            expect(probe.tokens().back().position == 2, "a token taken back is forgotten");
            probe.begin(2, 2);
            tokens = probe.tokens();
            expect(tokens.size() == 3 && tokens[1].norms == std::vector<float>(4, 0.0F), "a position read again starts afresh");
            probe.begin(9, 1);
            expect(probe.tokens().size() == 1, "after a gap, only what follows it");
        });
    });
}};

const Scenario telling{"A view of a probe hears of each token once, and of those that changed", [] {
    given("a probe of four tokens and a view that knows nothing", [] {
        then("it gets the complete tokens a few at a time, those read again once more, and starts again with another opening", [] {
            insight::Probe       probe(4);
            const insight::Shape shape{.layers = 1, .streams = 1, .routedLayers = 1, .expertsPerToken = 1, .experts = 8};
            probe.open(shape);
            const auto read = [&](std::uint64_t position, std::size_t count) {
                probe.begin(position, count);
                probe.end();
            };
            read(0, 3);
            auto news = probe.since(0, 0, 2);
            expect(news.tokens.size() == 2 && news.more && news.shape == shape && news.tokens[1].position == 1, "two at most, and it is told that others wait");
            const auto opened = news.opened;
            news              = probe.since(opened, news.serial, 2);
            expect(news.tokens.size() == 1 && !news.more && news.first == 0 && news.end == 3, "then the last, and the positions that are kept");
            auto known = news.serial;
            expect(probe.since(opened, known, 2).tokens.empty() && probe.since(opened, known, 2).serial == known, "nothing new is nothing to read");

            probe.begin(3, 1);
            news = probe.since(opened, known, 8);
            expect(news.tokens.empty() && !news.more && news.end == 3, "a token being read is not told");
            probe.end();
            read(1, 1);
            news = probe.since(opened, known, 8);
            expect(news.tokens.size() == 1 && news.tokens[0].position == 1 && news.end == 2, "a position read again is new, and what followed it is gone");
            known = news.serial;
            probe.truncate(1);
            news = probe.since(opened, known, 8);
            expect(news.tokens.empty() && news.end == 1, "a token taken back is told by the end alone");
            read(1, 6);
            news = probe.since(opened, known, 8);
            expect(news.tokens.size() == 4 && news.first == 3 && news.end == 7, "a view that comes late gets what is still kept");

            probe.open(shape);
            read(0, 1);
            news = probe.since(opened, news.serial, 8);
            expect(news.opened != opened && news.tokens.size() == 1, "after another opening, everything is new");
        });
    });
}};

const Scenario onCpu{"A probe on the CPU shows the same token by token and in one pass, and changes no logit", [] {
    given("a synthetic NemoChonk checkpoint", [] {
        then("the norms and the experts of every layer are there, and the bits are those of a generation without it", [] {
            const tiny::Checkpoint checkpoint;
            const auto             engine = loadAsAsked(checkpoint.info(), {});
            const auto             ids    = engine->tokenizer().encode("When is the library open?");
            const auto             plain  = oneByOne(*engine, ids);
            insight::Probe         probe;
            engine->setProbe(&probe);
            expect(oneByOne(*engine, ids) == plain, "token by token, the same logits bit for bit");
            const auto alone = probe.tokens();
            expect(alone.size() == ids.size() && filled(alone, probe.shape()), "every token has every figure");
            engine->restartCaches();
            expect(engine->forwardMany(ids) == plain, "in one pass, the same logits too");
            expect(sameTokens(probe.tokens(), alone), "and the same figures");
            engine->rollBack(2);
            expect(probe.tokens().size() == 2, "what is taken back is no longer shown");
            engine->setProbe(nullptr);
            (void)engine->forward(ids[2], true);
            expect(probe.tokens().size() == 2, "without a probe nothing is recorded");
        });
    });
}};

const Scenario onDevice{"A probe on a device shows what the CPU computes, and changes no logit", [] {
    given("every adapter of the machine, with a cache for every expert, for some and for none", [] {
        then("the bits are those of a run without a probe, and the figures are close to those of the CPU", [] {
            const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            int        tested      = 0;
            if (lm::compute::available()) {
                const tiny::Checkpoint checkpoint;
                const auto             info = checkpoint.info();
                const auto             cpu  = loadAsAsked(info, {});
                const auto             ids  = cpu->tokenizer().encode("When is the library open?");
                insight::Probe         reference;
                cpu->setProbe(&reference);
                (void)oneByOne(*cpu, ids);
                const auto expected = reference.tokens();
                for (const auto& gpu : adapters()) {
                    if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                    for (const std::int64_t experts : {-1, 5, 0}) {
                        lm::engine::LoadOptions options;
                        options.gpu           = gpu.vulkanIndex;
                        options.deviceApi     = gpu.api;
                        options.deviceExperts = experts;
                        const auto engine     = loadAsAsked(info, options);
                        (void)oneByOne(*engine, ids);   // the counts of use the cache reads are then the same for the two that follow
                        const auto     plain = oneByOne(*engine, ids);
                        insight::Probe probe;
                        engine->setProbe(&probe);
                        expect(oneByOne(*engine, ids) == plain, "the same logits, bit for bit, with a probe");
                        const auto tokens = probe.tokens();
                        expect(tokens.size() == expected.size() && filled(tokens, probe.shape()), "every token has every figure");
                        double      worst = 0;
                        std::size_t held  = 0;
                        bool        routed = true;
                        for (std::size_t t = 0; t < tokens.size() && t < expected.size(); ++t) {
                            for (std::size_t i = 0; i < tokens[t].norms.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(tokens[t].norms[i]) / expected[t].norms[i] - 1));
                            for (std::size_t i = 0; i < tokens[t].experts.size(); ++i) {
                                held += (tokens[t].experts[i] & insight::notOnDevice) == 0 ? 1 : 0;
                                routed = routed && (tokens[t].experts[i] & ~insight::notOnDevice) == (expected[t].experts[i] & ~insight::notOnDevice);
                            }
                        }
                        expect(worst < 1e-3 && routed, "the norms are close to those of the CPU, and the experts are the same");
                        expect((held > 0) == (experts != 0), "the experts the device computed are told apart");
                        ++tested;
                    }
                }
            }
            if (softwareGpu) expect(tested > 0, "a software rasteriser was tested (LOCALMIND_TEST_SOFTWARE_GPU is set)");
            else if (tested == 0) skip("no adapter other than a software rasteriser");
        });
    });
}};

}   // namespace
