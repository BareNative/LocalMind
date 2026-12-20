// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: The dense engine on GGUF files: the same model as a BF16 checkpoint, the weights it refuses, and the real file (LOCALMIND_TEST_GGUF).
// Thread: single | Alloc: heap
// LLM: tests/TinyDense.hpp writes the files; the engine that reads the BF16 checkpoint is the reference (docs/adr/0004, 0030)

#include <algorithm>
#include <bit>
#include <cstring>
#include <filesystem>
#include <random>
#include <system_error>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "GgufWriter.hpp"   // headers of the standard library come before the first import, here and in TinyDense.hpp
#include "Support.hpp"
#include "TinyDense.hpp"

import lm.engine;
import lm.hw;
import lm.json;
import lm.model;
import lm.util;

using namespace webfront::bdd;

namespace {

const std::vector<std::int32_t> tokens{1, 72, 101, 108, 111, 44, 200, 33, 90, 17, 250, 3, 64, 128, 4, 42};

std::vector<std::vector<float>> logitsOf(lm::engine::Engine& engine) {
    std::vector<std::vector<float>> logits;
    for (const auto token : tokens) logits.push_back(*engine.forward(token, true));
    return logits;
}

/// Ids of a greedy answer to a short question.
std::vector<std::int32_t> greedy(lm::engine::Engine& engine, std::uint32_t count = 12) {
    engine.reset();
    lm::engine::SamplingOptions options;
    options.temperature = 0;
    options.maxTokens   = count;
    std::vector<std::int32_t> ids;
    (void)engine.generate({{"user", "Hello", {}, {}}}, options, [&](const lm::engine::TokenEvent& event) {
        ids.push_back(event.id);
        return true;
    });
    return ids;
}

bool refused(const lm::model::ModelInfo& info) {
    try {
        lm::engine::load(info);
    }
    catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

}   // namespace

const Scenario ggufInspection{"A directory with a GGUF file is read as a dense model", [] {
    given("a GGUF file of Q4_K, Q6_K and Q8_0 weights and the tokeniser of the original repository", [] {});
    then("its tensors have the Mistral names and its parameters come from its metadata", [] {
        const tiny::DenseCheckpoint checkpoint;
        const auto                  info = checkpoint.gguf();
        const auto&                 a    = info.architecture;
        expect(info.complete && a.family == lm::model::Family::mistralDense && a.engineSupported, "the engine runs it");
        expect(a.weightFormat == "GGUF Q4_K_M" && a.layers == 3 && a.dim == 256 && a.vocabulary == 273, "the architecture is the one of the metadata");
        expect(info.parameters["n_heads"].asInt() == 4 && info.parameters["n_kv_heads"].asInt() == 2 && info.parameters["head_dim"].asInt() == 64 && info.parameters["hidden_dim"].asInt() == 512, "the geometry");
        const auto has = [&](const char* name) { return std::any_of(info.tensors.begin(), info.tensors.end(), [&](const lm::model::Tensor& t) { return t.name == name; }); };
        expect(has("tok_embeddings.weight") && has("layers.2.attention.wq.weight") && has("layers.1.feed_forward.w3.weight") && has("norm.weight") && has("output.weight"), "the names are those of the Mistral layout");
        const auto& w = info.weights;
        expect(w.layerBytes.size() == 3 && w.layerBytes[0] > 0 && w.headBytes > 0 && w.embeddingBytes > 0, "the layers, head and embeddings are counted");
        // The Q4_K layer is the smallest: the same weights take fewer bytes than in Q6_K or Q8_0, and far fewer than in BF16.
        expect(w.layerBytes[0] < w.layerBytes[1] && w.layerBytes[1] < w.layerBytes[2] && w.layerBytes[2] < checkpoint.bf16().weights.layerBytes[2], "the bytes follow the formats");
        const auto lone = [&](const tiny::DenseCheckpoint& c) { return lm::model::inspectDirectory((c.directory / "gguf").string()); };
        expect(lone(checkpoint).architecture.engineSupported, "the repository name is not needed");
    });
}};

const Scenario ggufEngine{"The dense engine computes with the weights of a GGUF file what it computes with those weights in BF16", [] {
    given("the same model as a GGUF file and as a BF16 checkpoint", [] {});
    then("the logits are those of the BF16 engine up to the order of the sums, and the greedy text the same", [] {
        for (const bool tied : {false, true}) {
            for (const char* window : {"", "[null,4,4]", "4"}) {
                const auto context = webfront::bdd::info(std::string(tied ? "tied" : "own head").append(*window != 0 ? ", windows" : ", full").c_str());
                tiny::DenseShape shape;
                shape.tied             = tied;
                shape.window           = window;
                shape.windowInMetadata = std::string(window) == "4";   // a number: from the metadata, with no params.json beside the file
                const tiny::DenseCheckpoint checkpoint(shape);
                const auto                  reference = lm::engine::load(checkpoint.bf16());
                const auto                  quantised = lm::engine::load(checkpoint.gguf());
                const auto                  expected  = logitsOf(*reference);
                const auto                  got       = logitsOf(*quantised);
                float largest = 0, worst = 0;
                for (std::size_t t = 0; t < expected.size(); ++t)
                    for (std::size_t i = 0; i < expected[t].size(); ++i) {
                        largest = std::max(largest, std::fabs(expected[t][i]));
                        worst   = std::max(worst, std::fabs(got[t][i] - expected[t][i]));
                    }
                std::printf("GGUF engine (%s): logits differ from the BF16 engine by %.2e, the largest being %.2e\n", tied ? "tied" : "own head", worst, largest);
                expect(largest > 0.1F && worst / largest < 1e-4F, "the logits are those of the BF16 engine");
                expect(greedy(*quantised) == greedy(*reference), "the same greedy text");
            }
        }
    });
}};

const Scenario ggufChunks{"The dense engine reads a GGUF file in chunks and takes tokens back without changing a bit", [] {
    given("a GGUF file", [] {});
    then("chunks give what reading one token at a time gives, and so does a conversation taken up again", [] {
        const tiny::DenseCheckpoint checkpoint;
        const auto                  one = lm::engine::load(checkpoint.gguf());
        const auto                  expected = logitsOf(*one);
        const auto                  chunked  = lm::engine::load(checkpoint.gguf());
        const std::size_t           half     = tokens.size() / 2;
        const auto                  first    = chunked->forwardMany(std::span(tokens).first(half));
        for (std::size_t i = 0; i < half; ++i) expect(first[i] == expected[i], "a token of the first chunk");
        std::vector<std::int32_t> guessed(tokens.begin() + static_cast<std::ptrdiff_t>(half), tokens.end());
        guessed.back() = 5;
        chunked->forwardMany(guessed);
        chunked->rollBack(guessed.size() - 1);
        expect(*chunked->forward(tokens.back(), true) == expected.back(), "a token after a chunk partly taken back");
        const auto again = lm::engine::load(checkpoint.gguf());
        expect(greedy(*again) == greedy(*again), "a second turn gives the answer of a full reading");
    });
}};

const Scenario ggufRefusals{"A GGUF file the engine would compute wrongly is not offered and does not load", [] {
    given("files of another architecture, with a format that is not read, with a scaled RoPE, in several parts, or cut short", [] {});
    then("each says why", [] {
        expect(!refused(tiny::DenseCheckpoint().gguf()), "a whole file loads");
        const auto check = [](const char* what, const std::function<void(tiny::DenseShape&)>& change, const char* reason) {
            const auto       context = webfront::bdd::info(what);
            tiny::DenseShape shape;
            change(shape);
            const tiny::DenseCheckpoint checkpoint(shape);
            const auto                  info = checkpoint.gguf();
            expect(!info.architecture.engineSupported && refused(info), "it is not offered and does not load");
            expect(info.architecture.supportNote.find(reason) != std::string::npos, "and says why");
        };
        check("another architecture", [](tiny::DenseShape& s) { s.architecture = "qwen2"; }, "qwen2");
        check("a format that is not read", [](tiny::DenseShape& s) { s.outputType = 6; }, "Q5_0");
        check("a scaled RoPE", [](tiny::DenseShape& s) { s.ropeScaling = "yarn"; }, "RoPE");
        check("a RoPE that turns a part of the heads", [](tiny::DenseShape& s) { s.ropeDimension = 32; }, "RoPE");
        check("a file in several parts", [](tiny::DenseShape& s) { s.fileName = "tiny-Q4_K_M-00001-of-00002.gguf"; }, "plusieurs");
        {
            const tiny::DenseCheckpoint two;
            std::filesystem::copy_file(two.ggufFile(), two.directory / "gguf" / "tiny-Q6_K.gguf");
            const auto info = two.gguf();
            expect(!info.architecture.engineSupported && refused(info) && info.architecture.supportNote.find("2 fichiers GGUF") != std::string::npos, "two quantisations in a directory: none is chosen for the user");
        }
        // A file cut short is a download in progress: no tensor table is trusted, and nothing loads.
        tiny::DenseShape shape;
        shape.cut = 100;
        const tiny::DenseCheckpoint cut(shape);
        expect(!cut.gguf().complete && cut.gguf().tensors.empty() && refused(cut.gguf()), "a file that stops early is not complete");
    });
}};

const Scenario ggufOnDevice{"A GGUF model on the device computes what the CPU computes with the same blocks", [] {
    const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
    bool       any         = false;
    for (const auto& gpu : lm::hw::enumerateVulkan()) any = any || gpu.kind != lm::hw::GpuKind::software || softwareGpu;
    if (!any) skip("no Vulkan device (LOCALMIND_TEST_SOFTWARE_GPU=1 runs it on a software one)");
    given("a GGUF file of Q4_K, Q6_K and Q8_0 matrices, all of its layers on the device, then all but one", [] {});
    then("the logits are close to those of the CPU and the greedy text is the same", [] {
        const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
        for (const bool tied : {false, true}) {
            tiny::DenseShape shape;
            shape.tied = tied;
            const tiny::DenseCheckpoint checkpoint(shape);
            const auto                  info     = checkpoint.gguf();
            const auto                  cpu      = lm::engine::load(info);
            const auto                  expected = logitsOf(*cpu);
            const auto                  text     = greedy(*cpu);
            std::size_t                 devices  = 0;
            for (const auto& gpu : lm::hw::enumerateVulkan()) {
                if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                lm::engine::LoadOptions onGpu;
                onGpu.gpu              = gpu.vulkanIndex;
                const auto all         = lm::engine::load(info, onGpu);
                const auto description = all->description();
                expect(description["layersOnDevice"].asInt() == 3, "every layer is on the device");
                // The device holds the blocks as they are in the file: far fewer bytes than the same weights in BF16.
                expect(description["matrixBytes"].asNumber() < 0.75 * static_cast<double>(lm::engine::load(checkpoint.bf16(), onGpu)->description()["matrixBytes"].asNumber()), "the device holds the blocks");
                onGpu.vramBudgetBytes = static_cast<std::uint64_t>(description["matrixBytes"].asNumber()) - 1;
                const auto some       = lm::engine::load(info, onGpu);
                expect(some->description()["layersOnDevice"].asInt() == 2, "one layer stays on the CPU when the budget lacks a byte");
                float largest = 0, worst = 0;
                for (auto* engine : {all.get(), some.get()}) {
                    const auto logits = logitsOf(*engine);
                    for (std::size_t t = 0; t < expected.size(); ++t)
                        for (std::size_t i = 0; i < expected[t].size(); ++i) {
                            largest = std::max(largest, std::fabs(expected[t][i]));
                            worst   = std::max(worst, std::fabs(logits[t][i] - expected[t][i]));
                        }
                }
                std::printf("GGUF logits on %s differ from the CPU by %.2e, the largest logit being %.2e\n", gpu.name.c_str(), worst, largest);
                expect(largest > 0.1F && worst / largest < 1e-3F, "the logits are those of the CPU");
                expect(greedy(*all) == text && greedy(*some) == text, "the same greedy text");
                ++devices;
            }
            expect(devices > 0, "a device was compared");
        }
    });
}};
