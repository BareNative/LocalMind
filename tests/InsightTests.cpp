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
#include <numbers>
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
import lm.d3d12;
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

/// The token a softmax of the logits finds the most likely, and its probability.
std::pair<std::int32_t, double> likeliest(const std::vector<float>& logits) {
    const auto best = std::ranges::max_element(logits);
    double     sum  = 0;
    for (const float v : logits) sum += std::exp(static_cast<double>(v) - *best);
    return {static_cast<std::int32_t>(best - logits.begin()), 1 / sum};
}

/// Whether what the head reads after the last layer of each token is what the engine answered: the same first token, a close probability.
bool readsTheAnswers(lm::engine::Engine& engine, const insight::Probe& probe, const std::vector<std::vector<float>>& logits) {
    const auto shape  = probe.shape();
    const auto opened = probe.since(0, 0, 0).opened;
    for (std::size_t t = 0; t < logits.size(); ++t) {
        const auto states = probe.states(opened, t);
        if (states.size() != shape.layers * shape.width) return false;
        const auto read         = engine.readStates(states, 3);
        const auto [token, sure] = likeliest(logits[t]);
        if (read.size() != shape.layers || read.back().size() != 3 || read.back()[0].token != token || std::fabs(read.back()[0].probability - sure) > 1e-3) return false;
        for (const auto& layer : read)
            if (!(layer[0].probability >= layer[1].probability && layer[1].probability >= layer[2].probability && layer[2].probability > 0)) return false;
    }
    return true;
}

/// Whether an answer stays the same when a view reads the states of a token after each one that comes. The probe keeps the states.
bool answersWhileRead(lm::engine::Engine& engine, const insight::Probe& probe) {
    lm::engine::SamplingOptions options;
    options.maxTokens   = 12;
    options.temperature = 0;
    const auto answer   = [&](bool reading) {
        std::vector<std::int32_t> ids;
        bool                      whole = true;
        engine.restartCaches();
        engine.generate({{"user", "When is the library open?"}}, options, [&](const lm::engine::TokenEvent& event) {
            ids.push_back(event.id);
            const auto kept = probe.since(0, 0, 1U << 12);
            if (reading) whole = whole && !kept.tokens.empty() && engine.readStates(probe.states(kept.opened, kept.tokens.back().position), 3).size() == probe.shape().layers;
            return true;
        });
        return std::pair{ids, whole};
    };
    (void)answer(false);   // the counts of use the cache reads are then the same for the two that follow
    const auto alone = answer(false), read = answer(true);
    return alone.first.size() > 1 && read.first == alone.first && read.second;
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

const Scenario states{"A probe keeps the states of the last tokens within the memory it is given, and only when asked", [] {
    given("two layers of three values and room for two tokens", [] {
        then("the oldest states give way, a token read again starts afresh, and the end of the view forgets them all", [] {
            insight::Probe probe(8);
            expect(!probe.cloud(0).same, "a view that knows nothing is never told that nothing changed");
            probe.open({.layers = 2, .streams = 1, .routedLayers = 0, .expertsPerToken = 0, .experts = 0, .width = 3});
            const auto opened = probe.since(0, 0, 0).opened;
            const auto read   = [&](std::uint64_t position) {
                probe.begin(position, 1);
                probe.word(position, "word " + std::to_string(position));
                for (std::size_t l = 0; l < 2; ++l) probe.state(position, l, std::vector<float>{static_cast<float>(position), static_cast<float>(l), 1});
            };
            read(0);
            probe.end();
            expect(!probe.wantsStates() && probe.states(opened, 0).empty() && probe.cloud(0).positions.empty(), "nothing is kept that was not asked for");
            probe.keepStates(2 * 2 * 3 * sizeof(float) + 5);
            expect(probe.wantsStates() && probe.stateCapacity() == 2, "the memory says how many tokens");
            for (std::uint64_t p = 1; p < 4; ++p) read(p), probe.end();
            const auto cloud = probe.cloud(1);
            expect(cloud.positions == std::vector<std::uint64_t>{2, 3} && cloud.words == std::vector<std::string>{"word 2", "word 3"}, "the last two, with their text");
            expect(probe.cloud(1, cloud.opened, cloud.serial).same && !probe.cloud(1, cloud.opened, cloud.serial - 1).same, "a view that has it is told so");
            expect(probe.states(opened, 3) == std::vector<float>{3, 0, 1, 3, 1, 1} && probe.states(opened, 1).empty(), "layer after layer");
            expect(probe.states(opened + 1, 3).empty() && probe.cloud(7).positions.empty(), "nothing for another model, nor for a layer it does not have");
            read(4);
            expect(probe.states(opened, 4).empty() && probe.cloud(0).positions == std::vector<std::uint64_t>{3}, "a token being read is not told");
            probe.end();
            const auto five = probe.cloud(0);
            probe.truncate(4);
            expect(!probe.cloud(0, five.opened, five.serial).same, "nor does a view miss that one was taken back");
            probe.truncate(3);
            read(3), read(4), read(5);
            probe.end();
            expect(probe.cloud(0).positions == std::vector<std::uint64_t>{4, 5}, "after a token was taken back, the count is still right");
            const auto before = probe.cloud(0);
            probe.keepStates(2 * 3 * sizeof(float));
            expect(!probe.cloud(0, before.opened, before.serial).same, "a view hears that some left");
            expect(probe.cloud(0).positions == std::vector<std::uint64_t>{5}, "with less memory, the oldest leave at once");
            read(6);
            probe.end();
            expect(probe.cloud(0).positions == std::vector<std::uint64_t>{6}, "and the new limit holds");
            probe.keepStates(5);
            read(7);
            probe.end();
            expect(probe.stateCapacity() == 0 && probe.cloud(0).words.empty() && probe.states(opened, 7).empty(), "memory for no token keeps none, nor its text");
            probe.keepStates(0);
            probe.begin(8, 1);
            probe.word(8, "word 8");
            probe.keepStates(2 * 2 * 3 * sizeof(float));   // between the text of a token and its layers
            for (std::size_t l = 0; l < 2; ++l) probe.state(8, l, std::vector<float>{8, 0, 1});
            probe.end();
            expect(probe.states(opened, 8).empty() && probe.cloud(0).words.empty(), "a view that comes while a token is read does not see it without its text");
            probe.keepStates(0);
            expect(probe.states(opened, 5).empty() && probe.cloud(0).words.empty() && probe.tokens().size() == 8, "without a view the states and the words are forgotten, the figures stay");
        });
    });
}};

const Scenario plane{"The cloud of the states is seen from the plane that spreads it most", [] {
    given("points of a plane laid in a space of sixty values", [] {
        then("their distances are kept, the widest direction comes first, and the share says what is lost", [] {
            constexpr std::size_t count = 40, width = 60;
            std::mt19937                    random(7);
            std::normal_distribution<float> draw;
            std::vector<float>              rows(count * width), u(count), v(count), x, y;
            float                           share = 0;
            for (std::size_t i = 0; i < count; ++i) {
                u[i] = 5 * draw(random), v[i] = draw(random);
                for (std::size_t c = 0; c < width; ++c) rows[i * width + c] = 100 + (c % 2 == 0 ? u[i] : v[i]);
            }
            insight::project(rows, count, x, y, share);
            double worst = 0, spreadX = 0, spreadY = 0;
            for (std::size_t i = 0; i < count; ++i) {
                spreadX += x[i] * x[i], spreadY += y[i] * y[i];
                for (std::size_t j = 0; j < i; ++j) worst = std::max(worst, std::fabs(std::hypot(x[i] - x[j], y[i] - y[j]) - std::sqrt(30.0) * std::hypot(u[i] - u[j], v[i] - v[j])));
            }
            expect(worst < 0.02 && spreadX > spreadY, "the points are where they are in their plane");
            expect(share > 0.999F && share <= 1, "nothing is lost");
            expect(-std::ranges::min(x) <= std::ranges::max(x) && -std::ranges::min(y) <= std::ranges::max(y), "the sign of an axis is always chosen the same way");
            for (float& value : rows) value = draw(random);
            insight::project(rows, count, x, y, share);
            expect(share > 0 && share < 0.5F, "of points spread in every direction, a plane shows little");
            std::vector<float> cross(42 * width);   // one pair far away on a line, twenty pairs less far on another: these weigh more
            for (std::size_t i = 0; i < 42; ++i) cross[i * width + (i < 2 ? 1 : 0)] = (i % 2 == 0 ? 1.0F : -1.0F) * (i < 2 ? 3.0F : 1.0F);
            insight::project(cross, 42, x, y, share);
            expect(std::fabs(std::ranges::max(x) - 1) < 1e-3 && std::fabs(std::ranges::max(y) - 3) < 1e-3 && share > 0.999F, "the first direction is the one of the greatest variance, not the one of the farthest point");
            // Directions known beforehand, orthogonal and centred: the first two weigh almost the same, the third a little less.
            constexpr std::size_t many = 200;
            const auto wave = [](std::size_t k, std::size_t i) { return std::sqrt(2.0 / many) * std::cos(std::numbers::pi * (static_cast<double>(i) + 0.5) * static_cast<double>(k) / many); };
            const auto weight = [](std::size_t k) { return k == 1 ? 10.01 : k == 2 ? 10.0 : k == 3 ? 9.9 : 9.0 / std::sqrt(static_cast<double>(k)); };
            std::vector<float> close(many * width);
            double             all = 0, off = 0;
            for (std::size_t k = 1; k <= width; ++k) {
                all += weight(k) * weight(k);
                for (std::size_t i = 0; i < many; ++i) close[i * width + k - 1] = static_cast<float>(weight(k) * wave(k, i));
            }
            insight::project(close, many, x, y, share);
            for (std::size_t i = 0; i < many; ++i) off = std::max({off, std::fabs(std::fabs(x[i]) - std::fabs(weight(1) * wave(1, i))), std::fabs(std::fabs(y[i]) - std::fabs(weight(2) * wave(2, i)))});
            expect(off < 0.01 && std::fabs(share - (weight(1) * weight(1) + weight(2) * weight(2)) / all) < 1e-4, "directions of almost the same weight are told apart");
            insight::project(std::vector<float>(3 * width, 2.0F), 3, x, y, share);
            expect(x == std::vector<float>(3, 0.0F) && share == 0, "points that are all the same have no plane");
            insight::project({}, 0, x, y, share);
            expect(x.empty(), "nor does nothing");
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
            probe.keepStates(1U << 24);
            expect(oneByOne(*engine, ids) == plain, "with the states too, the same logits");
            const auto cloud = probe.cloud(0);
            std::string text;
            for (const auto& word : cloud.words) text += word;
            expect(cloud.positions.size() == ids.size() && text == "When is the library open?", "each token comes with its text");
            expect(readsTheAnswers(*engine, probe, plain), "what the head reads after the last layer is what the engine answers");
            expect(answersWhileRead(*engine, probe), "an answer is the same when its states are read as it comes");
            (void)oneByOne(*engine, ids);
            const auto opened = probe.since(0, 0, 0).opened;
            const auto last   = probe.states(opened, ids.size() - 1);
            engine->restartCaches();
            expect(engine->forwardMany(ids) == plain && probe.states(opened, ids.size() - 1) == last, "and the states are the same in one pass");
            engine->rollBack(2);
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
                        probe.keepStates(1U << 24);
                        expect(oneByOne(*engine, ids) == plain, "with the states too, the same logits");
                        expect(readsTheAnswers(*engine, probe, plain), "what the head reads after the last layer is what the engine answers");
                        expect(answersWhileRead(*engine, probe), "an answer is the same when its states are read as it comes");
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
