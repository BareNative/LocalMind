// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: The dense engine against the logits of transformers, in both layouts, and its own paths against each other.
// Thread: single | Alloc: heap
// LLM: tests/data/dense is written by tools/gen_dense_reference.py

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.compute;
import lm.engine;
import lm.cuda;
import lm.d3d12;
import lm.hip;
import lm.metal;
import lm.hw;
import lm.json;
import lm.model;
import lm.tokenizer;
import lm.util;

using namespace webfront::bdd;

#include "Adapters.hpp"
#include "EngineOnAdapter.hpp"

namespace {

struct DenseReference {
    std::vector<std::int32_t>       tokens;
    std::vector<std::vector<float>> logits;
};

DenseReference referenceOf(const std::string& checkpoint, const char* logits = "logits") {
    const auto text = lm::util::readFile(std::string(LOCALMIND_TEST_DATA) + "/dense/" + checkpoint + "/reference.json");
    expect(text.has_value(), "the reference is read");
    const auto     document = lm::Json::parse(*text);
    DenseReference r;
    for (const auto& id : document["tokens"].items()) r.tokens.push_back(static_cast<std::int32_t>(id.asInt()));
    for (const auto& row : document[logits].items()) {
        r.logits.emplace_back();
        for (const auto& value : row.items()) r.logits.back().push_back(static_cast<float>(value.asNumber()));
    }
    return r;
}

std::unique_ptr<lm::engine::Engine> denseEngine(const std::string& checkpoint, const std::string& layout, bool cacheAsServed = true) {
    const auto info = lm::model::inspectDirectory(std::string(LOCALMIND_TEST_DATA) + "/dense/" + checkpoint + "/" + layout);
    expect(info.complete, "the checkpoint is whole");
    lm::engine::LoadOptions options;
    options.trainedQuantization = cacheAsServed;
    return loadAsAsked(info, options);
}

/// The largest difference between two rows of logits.
float farthest(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    float worst = 0;
    for (std::size_t i = 0; i < a.size(); ++i) worst = std::isfinite(a[i]) ? std::max(worst, std::fabs(a[i] - b[i])) : INFINITY;
    return worst;
}

}   // namespace

const Scenario denseReference{"The dense engine computes the logits of the reference implementation, in both layouts", [] {
    given("tiny checkpoints with the logits transformers gives them", [] {});
    then("every position has the same logits, whichever layout is read", [] {
        for (const std::string checkpoint : {"window", "tied", "fp8", "mixture"}) {   // the last two, in the layout Mistral gives them: FP8, YaRN and scaled queries, then latent attention and routed experts too
            const auto reference = referenceOf(checkpoint);
            for (const std::string layout : checkpoint == "fp8" || checkpoint == "mixture" ? std::vector<std::string>{"mistral"} : std::vector<std::string>{"mistral", "hf"})
                for (const bool served : {false, true}) {
                    const auto engine = denseEngine(checkpoint, layout, served);
                    float      worst  = 0;
                    for (std::size_t i = 0; i < reference.tokens.size(); ++i) worst = std::max(worst, farthest(*engine->forward(reference.tokens[i], true), reference.logits[i]));
                    std::printf("dense %s/%s, %s cache: farthest logit %g\n", checkpoint.c_str(), layout.c_str(), served ? "BF16" : "FP32", worst);
                    // The reference keeps its attention cache in FP32. In BF16, the random weights of these checkpoints make
                    // the attention sharp enough for the rounding to show in logits of the order of 10. In FP8 a value that
                    // the cache moves may go to the next code, one part in eight away: more of it shows.
                    // Latent attention caches what its products read, already rounded: its cache loses nothing.
                    expect(worst < (!served || checkpoint == "mixture" ? 0.002F : checkpoint == "fp8" ? 1.5F : 0.5F), "the logits are those of the reference");
                }
        }
    });
}};

const Scenario denseScoreScale{"The attention scores of a latent attention follow `apply_scale`", [] {
    given("the checkpoint with latent attention, whose parameters stretch RoPE and refuse its scale, as those of Mistral Small 4", [] {});
    then("asking for the scale gives the logits transformers has with it", [] {
        const auto reference = referenceOf("mixture"), scaled = referenceOf("mixture", "scaled");
        auto       info      = lm::model::inspectDirectory(std::string(LOCALMIND_TEST_DATA) + "/dense/mixture/mistral");
        expect(!info.parameters["yarn"]["apply_scale"].asBool(true), "the checkpoint refuses it");
        info.parameters.set("yarn", lm::Json(info.parameters["yarn"]).set("apply_scale", true));
        const auto engine = loadAsAsked(info, {});
        float      worst = 0, apart = 0;
        for (std::size_t i = 0; i < scaled.tokens.size(); ++i) {
            worst = std::max(worst, farthest(*engine->forward(scaled.tokens[i], true), scaled.logits[i]));
            apart = std::max(apart, farthest(reference.logits[i], scaled.logits[i]));
        }
        std::printf("dense mixture, scaled scores: farthest logit %g, %g without the scale\n", worst, apart);
        expect(worst < 0.002F, "the logits are those of the reference with its scale");
        expect(apart > 0.1F, "which are not those without it");
    });
}};

const Scenario denseChunks{"The dense engine reads tokens in chunks and takes them back without changing a bit", [] {
    given("a checkpoint with a sliding window, one in FP8, and one with latent attention and routed experts", [] {});
    then("chunks, and a chunk partly taken back, give what reading one by one gives", [] {
        for (const std::string checkpoint : {"window", "fp8", "mixture"}) {
            const auto reference = referenceOf(checkpoint);
            const auto one       = denseEngine(checkpoint, "mistral");
            std::vector<std::vector<float>> expected;
            for (const auto token : reference.tokens) expected.push_back(*one->forward(token, true));

            const auto chunked = denseEngine(checkpoint, "mistral");
            const std::size_t half = reference.tokens.size() / 2;
            const auto first = chunked->forwardMany({reference.tokens.data(), half});
            for (std::size_t i = 0; i < half; ++i) expect(first[i] == expected[i], "a token of the first chunk");
            std::vector<std::int32_t> guessed(reference.tokens.begin() + static_cast<std::ptrdiff_t>(half), reference.tokens.end());
            guessed.back() = 5;
            chunked->forwardMany(guessed);
            chunked->rollBack(guessed.size() - 1);
            expect(chunked->position() == reference.tokens.size() - 1, "the wrong guess was taken back");
            expect(*chunked->forward(reference.tokens.back(), true) == expected.back(), "the token that follows");
        }
    });
}};

const Scenario denseConversation{"The dense engine keeps what a prompt shares with the conversation", [] {
    given("a conversation answered once", [] {});
    then("the next turn reads only what is new and answers as a full reading does", [] {
        const auto engine = denseEngine("window", "mistral");
        engine->setPromptChunk(4);
        lm::engine::SamplingOptions sampling;
        sampling.temperature = 0;
        sampling.maxTokens   = 8;
        const auto answer    = [&](lm::engine::Engine& e, const std::vector<lm::ChatMessage>& messages) {
            std::string text;
            const auto  stats = e.generate(messages, sampling, [&](const lm::engine::TokenEvent& t) { return text += t.text, true; });
            return std::pair{text, stats};
        };
        std::vector<lm::ChatMessage> messages{{"user", "abc"}};
        const auto first = answer(*engine, messages);
        messages.push_back({"assistant", first.first});
        messages.push_back({"user", "def"});
        const auto second = answer(*engine, messages);
        const auto fresh  = answer(*denseEngine("window", "mistral"), messages);
        expect(second.second.reusedTokens > 0, "the conversation is not read again");
        expect(second.first == fresh.first, "and the answer is the same");
    });
}};

const Scenario denseOnDevice{"A dense model split between the device and the CPU computes what the CPU computes", [] {
    const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
    bool       any         = false;
    for (const auto& gpu : adapters()) any = any || gpu.kind != lm::hw::GpuKind::software || softwareGpu;
    if (!any) skip("no Vulkan device (LOCALMIND_TEST_SOFTWARE_GPU=1 runs it on a software one)");
    given("a dense checkpoint in BF16, one in FP8, and one with routed experts, whole on the device, then short of a byte", [] {});
    then("the logits are close to those of the CPU and the greedy text is the same", [] {
        const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
        for (const std::string path : {"window/hf", "fp8/mistral", "mixture/mistral"}) {
            const bool mixture     = path.starts_with("mixture");
            const auto info        = lm::model::inspectDirectory(std::string(LOCALMIND_TEST_DATA) + "/dense/" + path);
            const auto reference   = referenceOf(path.substr(0, path.find('/')));
            const auto greedy      = [](lm::engine::Engine& engine) {
                engine.reset();
                lm::engine::SamplingOptions options;
                options.temperature = 0;
                options.maxTokens   = 12;
                std::string text;
                (void)engine.generate({{"user", "Hello", {}, {}}}, options, [&](const lm::engine::TokenEvent& event) {
                    text += std::to_string(event.id) + " ";
                    return true;
                });
                return text;
            };
            const auto readAll = [&](lm::engine::Engine& engine) {
                engine.reset();
                std::vector<std::vector<float>> logits = engine.forwardMany(std::span(reference.tokens).first(reference.tokens.size() / 2));
                for (std::size_t i = reference.tokens.size() / 2; i < reference.tokens.size(); ++i) logits.push_back(*engine.forward(reference.tokens[i], true));
                return logits;
            };
            const auto cpu      = loadAsAsked(info);
            const auto expected = readAll(*cpu);
            const auto text     = greedy(*cpu);
            std::size_t devices = 0;
            for (const auto& gpu : adapters()) {
                if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                lm::engine::LoadOptions onGpu;
                onGpu.gpu              = gpu.vulkanIndex;
                onGpu.deviceApi        = gpu.api;
                const auto all         = loadAsAsked(info, onGpu);
                const auto description = all->description();
                expect(description["layersOnDevice"].asInt() == 3 && description["expertsOnDevice"].asInt() == (mixture ? 24 : 0), "every layer is on the device, with its experts");
                onGpu.vramBudgetBytes = static_cast<std::uint64_t>(description["matrixBytes"].asNumber()) - 1;
                const auto some       = loadAsAsked(info, onGpu);
                if (mixture) expect(some->description()["layersOnDevice"].asInt() == 3 && some->description()["expertsOnDevice"].asInt() == 23, "one expert stays on the CPU when the budget lacks a byte");
                else expect(some->description()["layersOnDevice"].asInt() == 2, "one layer stays on the CPU when the budget lacks a byte");
                if (mixture) {   // the experts the profile ranks first are those the device holds
                    onGpu.vramBudgetBytes = 0;
                    onGpu.deviceExperts   = 2;
                    onGpu.expertProfile.assign(24, 0.0F);
                    onGpu.expertProfile[1 * 8 + 5] = 3, onGpu.expertProfile[2 * 8 + 1] = 2;
                    const auto ranked = loadAsAsked(info, onGpu);
                    expect(ranked->description()["expertsOnDevice"].asInt() == 2 && greedy(*ranked) == text, "two experts of a profile on the device, the same text");
                    onGpu.expertProfile.clear();
                    onGpu.deviceExperts = static_cast<std::size_t>(-1);
                }
                // The device adds the terms of a product in another order than the CPU: close, not the same bits.
                float largest = 0, worst = 0;
                for (auto* engine : {all.get(), some.get()}) {
                    const auto logits = readAll(*engine);
                    for (std::size_t t = 0; t < expected.size(); ++t)
                        for (std::size_t i = 0; i < expected[t].size(); ++i) {
                            largest = std::max(largest, std::fabs(expected[t][i]));
                            worst   = std::max(worst, std::fabs(logits[t][i] - expected[t][i]));
                        }
                }
                std::printf("dense logits on the device differ from the CPU by %.2e, the largest logit being %.2e\n", worst, largest);
                expect(largest > 0 && worst / largest < 1e-3F, "the logits are those of the CPU");
                expect(greedy(*all) == text && greedy(*some) == text, "the same greedy text");
                std::printf("GPU dense on %s: the greedy text of the CPU\n", gpu.name.c_str());
                ++devices;
            }
            expect(devices > 0, "a device was compared");
        }
    });
}};

const Scenario denseRefusals{"The dense engine refuses a model it would compute wrongly", [] {
    given("a checkpoint with a scaled RoPE, and one that misses its output weights without being tied", [] {});
    then("neither loads", [] {
        const auto whole = lm::model::inspectDirectory(std::string(LOCALMIND_TEST_DATA) + "/dense/window/hf");
        const auto refused = [](const lm::model::ModelInfo& info) {
            try {
                loadAsAsked(info);
            }
            catch (const std::runtime_error&) {
                return true;
            }
            return false;
        };
        const auto offered = [](const lm::model::ModelInfo& info) { return lm::model::detectArchitecture(info.parameters, info.files).engineSupported; };
        expect(!refused(whole) && offered(whole), "the checkpoint itself loads, and is offered to the engine");
        for (const char* scaled : {R"({"rope_scaling":{"rope_type":"yarn","factor":4}})", R"({"rope_scaling":{"type":"linear","factor":2}})", R"({"rope_parameters":{"rope_type":"yarn","rope_theta":10000}})"}) {
            auto info = whole;
            for (const auto& [key, value] : lm::Json::parse(scaled).members()) info.parameters.set(key, value);
            expect(refused(info) && !offered(info), "a scaled RoPE is refused, and the model not offered");
        }
        auto plain = whole;
        plain.parameters.set("rope_parameters", lm::Json::parse(R"({"rope_type":"default","rope_theta":10000})"));
        expect(!refused(plain) && offered(plain), "the unscaled parameters of recent transformers are read");
        auto gguf = whole;
        std::erase_if(gguf.files, [](const lm::model::File& f) { return f.name.ends_with(".safetensors"); });
        gguf.files.push_back({"model-q4.gguf", 1});
        expect(offered(gguf), "a model with GGUF weights only is offered (tests/GgufEngineTests.cpp runs them)");
        std::erase_if(gguf.files, [](const lm::model::File& f) { return f.name == "tekken.json"; });
        expect(!offered(gguf), "and not without a tokeniser to read");
        const auto eight = lm::model::inspectDirectory(std::string(LOCALMIND_TEST_DATA) + "/dense/fp8/mistral");
        expect(!refused(eight) && offered(eight), "FP8 weights and YaRN are read in the Mistral layout");
        for (const char* other : {R"({"quantization":{"qformat_weight":"fp8_e4m3","qscheme_act":"BLOCK"}})", R"({"quantization":{"qformat_weight":"nvfp4","qscheme_act":"TENSOR"}})", R"({"q_lora_rank":1024})"}) {
            auto info = eight;
            for (const auto& [key, value] : lm::Json::parse(other).members()) info.parameters.set(key, value);
            expect(refused(info) && !offered(info), "another quantisation, or a latent attention, is not");
        }
        const auto mixture = lm::model::inspectDirectory(std::string(LOCALMIND_TEST_DATA) + "/dense/mixture/mistral");
        expect(!refused(mixture) && offered(mixture), "latent attention and routed experts are read together");
        for (const char* other : {R"({"moe":null})", R"({"kv_lora_rank":null})", R"({"n_kv_heads":2})", R"({"sliding_window":8})"}) {
            auto info = mixture;
            for (const auto& [key, value] : lm::Json::parse(other).members()) info.parameters.set(key, value);
            expect(refused(info), "one without the other, or with grouped queries or a window, is not");
        }
        auto grouped = mixture;
        grouped.parameters.set("moe", lm::Json(mixture.parameters["moe"]).set("num_expert_groups", 2));
        expect(refused(grouped), "nor experts chosen by groups");
        auto unscaled = eight;
        std::erase_if(unscaled.tensors, [](const lm::model::Tensor& t) { return t.name == "layers.1.attention.wk.qscale_act"; });
        expect(refused(unscaled), "nor FP8 weights without a scale");
        auto headless = whole;
        std::erase_if(headless.tensors, [](const lm::model::Tensor& t) { return t.name == "lm_head.weight"; });
        expect(refused(headless), "a missing head is not replaced by the embeddings");
    });
}};
