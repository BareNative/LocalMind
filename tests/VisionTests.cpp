// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: Scenarios of the vision tower: a tiny one with random weights against what the classes of the reference make of the same inputs,
//       the same tower with a GPU, and the engine that shows images to a tiny model.
// Thread: single | Alloc: heap
// LLM: tests/data/vision/tiny.safetensors comes from tools/gen_vision_reference.py, with the sizes of tinyTower()

// Every standard header TinyModel.hpp uses comes before the first import (GCC rejects them after it).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "TinyModel.hpp"

import lm.compute;
import lm.engine;
import lm.cuda;
import lm.d3d12;
import lm.hip;
import lm.metal;
import lm.hw;
import lm.image;
import lm.json;
import lm.kernels;
import lm.model;
import lm.tokenizer;
import lm.util;
import lm.vision;

using namespace webfront::bdd;

#include "Adapters.hpp"
using lm::Json;

namespace {

/// The tensors of a safetensors file held in memory.
struct Checkpoint {
    std::string                              data;
    std::map<std::string, lm::model::Tensor> tensors;

    explicit Checkpoint(const std::string& path) {
        auto text = lm::util::readFile(path);
        if (!text) throw std::runtime_error("cannot read " + path);
        data = std::move(*text);
        std::vector<lm::model::Tensor> list;
        lm::model::parseSafetensorsHeader(data, 0, list);
        for (auto& t : list) tensors.emplace(t.name, std::move(t));
    }

    std::vector<float> floats(const std::string& name) const {
        const auto&        t = tensors.at(name);
        std::vector<float> values(t.size / 4);
        std::memcpy(values.data(), data.data() + t.offset, t.size);
        return values;
    }
};

using Held = std::map<std::string, std::vector<std::uint16_t>>;

/// The weights of the tiny tower, copied into `held` where 16-bit values may be read.
lm::vision::Weights weightsOf(const Checkpoint& file, Held& held) {
    return [&file, &held](const std::string& name, const std::vector<std::uint64_t>& shape) {
        const auto& t = file.tensors.at(name);
        if (t.shape != shape || t.dtype != lm::model::DType::bf16) throw std::runtime_error("unexpected tensor " + name);
        auto& values = held[name];
        values.resize(t.size / 2);
        std::memcpy(values.data(), file.data.data() + t.offset, t.size);
        return static_cast<const std::uint16_t*>(values.data());
    };
}

lm::vision::Config tinyTower() {
    lm::vision::Config c;
    c.dim = 64, c.hidden = 96, c.layers = 2, c.heads = 4, c.textDim = 80;
    return c;
}

const Scenario visionReference{"The vision tower makes of an image what the classes of the reference make of it", [] {
    given("a tiny tower with random weights, and two inputs", [] {});
    then("the embeddings of the image tokens are those of the reference", [] {
        const Checkpoint file(std::string(LOCALMIND_TEST_DATA) + "/vision/tiny.safetensors");
        // The weights are copied where 16-bit values may be read.
        Held                    held;
        const lm::vision::Tower tower(tinyTower(), weightsOf(file, held));
        for (const auto& [number, height, width] : {std::tuple{0, 56U, 84U}, std::tuple{1, 28U, 28U}}) {
            const std::string which = std::to_string(number);
            const lm::image::Pixels pixels{width, height, file.floats("input." + which)};
            const auto output   = tower.encode(pixels);
            const auto expected = file.floats("output." + which);
            const auto context  = info("image " + which);
            expect(output.size() == expected.size() && output.size() == std::size_t{width / 28} * (height / 28) * 80, "one vector a token");
            double error = 0, largest = 0;
            for (std::size_t i = 0; i < std::min(output.size(), expected.size()); ++i) {
                error   = std::max(error, std::abs(static_cast<double>(output[i]) - expected[i]));
                largest = std::max(largest, std::abs(static_cast<double>(expected[i])));
            }
            // The output is rounded to BF16, a step of at most 1/128 of the value.
            expect(largest > 0.1 && error < 0.01 * largest, "the values");
            bool halves = true;
            for (const float value : output) halves &= value == lm::kernels::roundBf16(value);
            expect(halves, "they are BF16 values, as the trunk reads embeddings");
        }
        const lm::image::Pixels pixels{28, 28, file.floats("input.1")};
        expect(tower.encode(pixels, [] { return false; }).empty(), "an abandoned encoding gives nothing");
    });
}};

// The tolerance of ADR 0026: the device sums in another order, then both round to BF16, so a value may land one step apart.
const Scenario visionOnDevice{"The vision tower computed with a GPU gives the embeddings of the CPU", [] {
    given("every Vulkan adapter of the machine", [] {});
    then("each image gives the same embeddings, within a hundredth of the largest", [] {
        if (!lm::compute::available()) return skip("built without the GPU engine");
        const Checkpoint        file(std::string(LOCALMIND_TEST_DATA) + "/vision/tiny.safetensors");
        Held                    held;
        const lm::vision::Tower tower(tinyTower(), weightsOf(file, held));
        const bool              softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
        int                     tested      = 0;
        for (const auto& gpu : adapters()) {
            if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
            // Once as the memory is, once flushed and invalidated by hand, as memory that is not coherent asks.
            for (const auto host : {lm::compute::HostMemory::asFound, lm::compute::HostMemory::flushed}) {
                const auto device      = gpu.api != lm::compute::Api::vulkan ? gpu.open() : lm::compute::open(gpu.vulkanIndex, 0, host);
                auto       accelerator = lm::vision::acceleratorOf(*device);
                // Counted, so that a silent return to the CPU does not pass for the device.
                int        products = 0, attentions = 0;
                const auto matmul = accelerator.matmul;
                const auto attend = accelerator.attend;
                accelerator.matmul = [&](const std::uint16_t* w, std::size_t rows, std::size_t columns, const float* x, std::size_t count, float* y) {
                    matmul(w, rows, columns, x, count, y);
                    ++products;
                };
                accelerator.attend = [&](const float* q, const float* k, const float* v, std::size_t count, std::size_t width, std::size_t headDim, float* out) {
                    attend(q, k, v, count, width, headDim, out);
                    ++attentions;
                };
                ++tested;
                for (const auto& [number, height, width] : {std::tuple{0, 56U, 84U}, std::tuple{1, 28U, 28U}}) {
                    const lm::image::Pixels pixels{width, height, file.floats("input." + std::to_string(number))};
                    products = attentions = 0;
                    const auto onDevice = tower.encode(pixels, {}, accelerator), onCpu = tower.encode(pixels);
                    double     error = 0, largest = 0;
                    for (std::size_t i = 0; i < std::min(onDevice.size(), onCpu.size()); ++i) {
                        error   = std::max(error, std::abs(static_cast<double>(onDevice[i]) - onCpu[i]));
                        largest = std::max(largest, std::abs(static_cast<double>(onCpu[i])));
                    }
                    expect(onDevice.size() == onCpu.size() && error < 0.01 * largest, "the embeddings");
                    // The patch convolution, seven products and one attention in each of the two layers, then the merger and the adapter.
                    expect(products == 1 + 2 * 7 + 3 && attentions == 2, "the device computed every product and attention");
                }
            }
        }
        if (softwareGpu) expect(tested > 0, "a Vulkan adapter is found for the software job");
        else if (tested == 0) skip("no hardware GPU");
    });
}};

const Scenario visionFallback{"An image the GPU fails to encode is encoded by the CPU", [] {
    given("an accelerator that runs out of memory half way", [] {});
    then("the embeddings are those of the CPU, and the memory is given back", [] {
        const Checkpoint        file(std::string(LOCALMIND_TEST_DATA) + "/vision/tiny.safetensors");
        Held                    held;
        const lm::vision::Tower tower(tinyTower(), weightsOf(file, held));
        const lm::image::Pixels pixels{28, 28, file.floats("input.1")};
        int                     released = 0;
        lm::vision::Accelerator failing;
        failing.matmul  = [](const std::uint16_t*, std::size_t rows, std::size_t, const float*, std::size_t count, float* y) { std::fill(y, y + rows * count, 0.0F); };
        failing.attend  = [](const float*, const float*, const float*, std::size_t, std::size_t, std::size_t, float*) { throw std::runtime_error("out of device memory"); };
        failing.release = [&] { ++released; };
        expect(tower.encode(pixels, {}, failing) == tower.encode(pixels), "the CPU starts the image again");
        expect(released == 1, "what the device held is given back");
    });
}};

const Scenario visionConfiguration{"Only a vision encoder built as that of Mistral 5 is read", [] {
    given("the vision section of a params.json", [] {});
    then("its sizes are taken, and another arrangement is refused", [] {
        const std::string section = R"("vision_encoder":{"patch_size":14,"spatial_merge_size":2,"hidden_size":2048,"intermediate_size":6144,
            "num_hidden_layers":30,"num_attention_heads":16,"num_channels":3,"rope_theta":10000.0,"mm_projector_id":"patch_merge",
            "adapter_bias":false,"add_pre_mm_projector_layer_norm":true,"projector_gelu_tanh_approximate":)";
        const auto parameters = [&](const std::string& gelu) { return Json::parse(R"({"dim":3072,"norm_eps":1e-5,)" + section + gelu + "}}"); };
        const auto config     = lm::vision::configOf(parameters("true"));
        expect(config.dim == 2048 && config.layers == 30 && config.heads == 16 && config.textDim == 3072 && config.hidden == 6144, "the sizes");
        const auto refused = [](const Json& p) {
            try {
                lm::vision::configOf(p);
                return false;
            } catch (const std::runtime_error&) {
                return true;
            }
        };
        expect(refused(parameters("false")), "another activation");
        expect(refused(Json::parse(R"({"dim":3072})")), "no vision encoder");
    });
}};

/// A picture of noise: 12 x 8 pixels are 3 x 2 tokens of the tiny model.
std::shared_ptr<const lm::image::Picture> noise(std::uint32_t seed) {
    auto picture = std::make_shared<lm::image::Picture>(lm::image::Picture{12, 8, std::vector<std::uint8_t>(12 * 8 * 3)});
    std::mt19937 random(seed);
    for (auto& value : picture->rgb) value = static_cast<std::uint8_t>(random());
    return picture;
}

std::vector<lm::ChatMessage> showing(const std::shared_ptr<const lm::image::Picture>& picture) {
    return {{"system", "You are the assistant of a small library. Answer briefly."}, {"user", "What is this?", {}, {}, {{"What is this?", {}}, {{}, picture}}}};
}

struct Reading {
    lm::engine::Stats         stats;
    std::vector<std::int32_t> ids;
};

Reading look(lm::engine::Engine& engine, const std::vector<lm::ChatMessage>& messages, lm::engine::SamplingOptions options = {.temperature = 0}) {
    Reading r;
    options.maxTokens = 12;
    r.stats           = engine.generate(messages, options, [&](const lm::engine::TokenEvent& event) {
        r.ids.push_back(event.id);
        return true;
    });
    return r;
}

tiny::Shape seeing() {
    tiny::Shape shape;
    shape.vision     = true;
    shape.vocabulary = tiny::visionVocabulary;
    return shape;
}

const Scenario visionEngine{"An image changes what the engine answers, and is not taken for another", [] {
    given("a tiny model with a vision tower, and two pictures of the same size", [] {});
    then("each is answered for itself, whatever was read before, one token at a time or in chunks", [] {
        const tiny::Checkpoint checkpoint(seeing(), 2);   // a seed under which the random model writes
        const auto             engine = lm::engine::load(checkpoint.info());
        expect(engine->acceptsImages(), "the engine says it sees");
        const auto first = noise(1), second = noise(2);

        engine->setPromptChunk(1);
        const auto one = look(*engine, showing(first));
        engine->reset();
        const auto two = look(*engine, showing(second));
        expect(one.ids.size() >= 8 && one.ids != two.ids, "the pictures are answered differently");

        engine->reset();
        engine->setPromptChunk(7);
        const auto chunked = look(*engine, showing(first));
        expect(chunked.ids == one.ids, "a prompt with an image read in chunks gives the generation of the prompt read token by token");

        const auto after = look(*engine, showing(second));   // the state holds the conversation about the first picture
        expect(after.ids == two.ids, "the other picture is not taken for the first one");
        const auto again = look(*engine, showing(second));
        expect(again.ids == two.ids && again.stats.reusedTokens > after.stats.reusedTokens, "the same picture shown again is not read again");

        lm::engine::LoadOptions drafting;
        drafting.drafter    = true;
        const auto withMtp  = lm::engine::load(checkpoint.info(), drafting);
        const auto proposed = look(*withMtp, showing(first));
        expect(proposed.ids == one.ids, "the drafter reads the image tokens as the trunk does");

        for (std::uint32_t seed = 10; seed < 20; ++seed) (void)look(*engine, showing(noise(seed)));
        expect(look(*engine, showing(first)).ids == one.ids, "a picture that left the gallery is encoded again");
    });
}};

const Scenario visionRefusals{"Images are refused or abandoned without harm", [] {
    given("a tiny model that sees and one that does not", [] {});
    then("a cancelled reading of an image stops, and a blind model says so", [] {
        const tiny::Checkpoint checkpoint(seeing(), 2);   // a seed under which the random model writes
        const auto             engine = lm::engine::load(checkpoint.info());
        const auto             whole  = look(*engine, showing(noise(1)));
        engine->reset();
        lm::engine::SamplingOptions cancelled{.temperature = 0};
        cancelled.cancelled  = [] { return true; };
        const auto abandoned = look(*engine, showing(noise(1)), cancelled);
        expect(abandoned.stats.stopReason == "cancelled" && abandoned.ids.empty(), "it stops while the image is encoded");
        expect(look(*engine, showing(noise(1))).ids == whole.ids, "and the next request is answered as usual");

        const tiny::Checkpoint blind;
        const auto             without = lm::engine::load(blind.info());
        bool                   refused = false;
        try {
            (void)look(*without, showing(noise(1)));
        }
        catch (const std::runtime_error&) {
            refused = true;
        }
        expect(!without->acceptsImages() && refused, "a model without a vision tower refuses the image");
    });
}};

}   // namespace
