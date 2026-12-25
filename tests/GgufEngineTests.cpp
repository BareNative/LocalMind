// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: The dense engine on GGUF files: the same model as a BF16 checkpoint, the weights it refuses, and the real file (LOCALMIND_TEST_GGUF).
// Thread: single | Alloc: heap
// LLM: tests/TinyDense.hpp writes the files; the engine that reads the BF16 checkpoint is the reference (docs/adr/0004, 0030)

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
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "GgufWriter.hpp"   // headers of the standard library come before the first import, here and in TinyDense.hpp
#include "Support.hpp"
#include "TinyDense.hpp"

import lm.compute;
import lm.engine;
import lm.cuda;
import lm.d3d12;
import lm.hip;
import lm.metal;
import lm.hub;
import lm.hw;
import lm.json;
import lm.model;
import lm.util;

using namespace webfront::bdd;

#include "Adapters.hpp"
#include "EngineOnAdapter.hpp"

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
        loadAsAsked(info);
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
                const auto                  reference = loadAsAsked(checkpoint.bf16());
                const auto                  quantised = loadAsAsked(checkpoint.gguf());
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
        const auto                  one = loadAsAsked(checkpoint.gguf());
        const auto                  expected = logitsOf(*one);
        const auto                  chunked  = loadAsAsked(checkpoint.gguf());
        const std::size_t           half     = tokens.size() / 2;
        const auto                  first    = chunked->forwardMany(std::span(tokens).first(half));
        for (std::size_t i = 0; i < half; ++i) expect(first[i] == expected[i], "a token of the first chunk");
        std::vector<std::int32_t> guessed(tokens.begin() + static_cast<std::ptrdiff_t>(half), tokens.end());
        guessed.back() = 5;
        chunked->forwardMany(guessed);
        chunked->rollBack(guessed.size() - 1);
        expect(*chunked->forward(tokens.back(), true) == expected.back(), "a token after a chunk partly taken back");
        const auto again = loadAsAsked(checkpoint.gguf());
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
    for (const auto& gpu : adapters()) any = any || gpu.kind != lm::hw::GpuKind::software || softwareGpu;
    if (!any) skip("no Vulkan device (LOCALMIND_TEST_SOFTWARE_GPU=1 runs it on a software one)");
    given("a GGUF file of Q4_K, Q6_K and Q8_0 matrices, all of its layers on the device, then all but one", [] {});
    then("the logits are close to those of the CPU and the greedy text is the same", [] {
        const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
        for (const bool tied : {false, true}) {
            tiny::DenseShape shape;
            shape.tied = tied;
            const tiny::DenseCheckpoint checkpoint(shape);
            const auto                  info     = checkpoint.gguf();
            const auto                  cpu      = loadAsAsked(info);
            const auto                  expected = logitsOf(*cpu);
            const auto                  text     = greedy(*cpu);
            std::size_t                 devices  = 0;
            for (const auto& gpu : adapters()) {
                if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                lm::engine::LoadOptions onGpu;
                onGpu.gpu              = gpu.vulkanIndex;
                onGpu.deviceApi        = gpu.api;
                const auto all         = loadAsAsked(info, onGpu);
                const auto description = all->description();
                expect(description["layersOnDevice"].asInt() == 3, "every layer is on the device");
                // The device holds the blocks as they are in the file: far fewer bytes than the same weights in BF16.
                expect(description["matrixBytes"].asNumber() < 0.75 * static_cast<double>(loadAsAsked(checkpoint.bf16(), onGpu)->description()["matrixBytes"].asNumber()), "the device holds the blocks");
                onGpu.vramBudgetBytes = static_cast<std::uint64_t>(description["matrixBytes"].asNumber()) - 1;
                const auto some       = loadAsAsked(info, onGpu);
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

const Scenario ggufRepositories{"A repository of GGUF files is named with its quantisation and takes its tokenizer from the original model", [] {
    given("the names of repositories and files of the hub, and a directory of the models of the machine", [] {});
    then("the names are told apart, the original repository is found, and a downloaded file is listed", [] {
        using namespace lm::model;
        const auto ref = splitRepository("bartowski/Mistral-7B-Instruct-v0.3-GGUF:Q4_K_M");
        expect(ref.repository == "bartowski/Mistral-7B-Instruct-v0.3-GGUF" && ref.quantisation == "Q4_K_M", "a quantisation follows the colon");
        expect(splitRepository("mistralai/Mistral-7B-Instruct-v0.3").quantisation.empty(), "and is not required");
        expect(originalRepository("bartowski/Mistral-7B-Instruct-v0.3-GGUF") == "mistralai/Mistral-7B-Instruct-v0.3", "the original of a Mistral repository");
        expect(originalRepository("bartowski/Ministral-8B-Instruct-2410-GGUF") == "mistralai/Ministral-8B-Instruct-2410", "and of a Ministral one");
        expect(originalRepository("someone/Other-Model-GGUF").empty(), "no guess for another family");
        expect(quantisationOf("Mistral-7B-Instruct-v0.3-Q4_K_M.gguf") == "Q4_K_M" && quantisationOf("mistral-7b-instruct-v0.3.Q8_0.gguf") == "Q8_0", "the quantisation of a file name");
        expect(quantisationOf("model-Q4_K_M-00001-of-00002.gguf").empty() && quantisationOf("tekken.json").empty(), "none for a part of several files, nor for another file");
        const std::vector<File> files{{"a-Q4_K_M.gguf", 4}, {"a-Q6_K.gguf", 6}, {"a-Q6_K-00001-of-00002.gguf", 3}, {"tekken.json", 1}};
        expect(ggufFile(files, "q6_k").size() == 1 && ggufFile(files, "q6_k").front().name == "a-Q6_K.gguf", "the file of a quantisation, whatever the case");
        expect(ggufFile(files, "Q5_K_M").empty() && ggufFile(files, "").empty(), "none for another quantisation");

        // What a download leaves: one directory per quantisation, with the configuration of the original model beside the file.
        const tiny::DenseCheckpoint checkpoint;
        const auto                  models = checkpoint.directory / "models";
        const auto                  target = models / "some-one--Mistral-Tiny-GGUF--Q4_K_M";
        std::filesystem::create_directories(models);
        std::filesystem::copy(checkpoint.directory / "gguf", target, std::filesystem::copy_options::recursive);
        std::filesystem::copy_file(checkpoint.directory / "bf16" / "params.json", target / "params.json");
        lm::hub::Hub hub(models.string());
        auto         local = hub.localModels();
        std::erase_if(local, [](const ModelInfo& m) { return !m.repository.starts_with("some-one/"); });   // the Hugging Face cache of the machine is listed too
        expect(local.size() == 1 && local.front().repository == "some-one/Mistral-Tiny-GGUF:Q4_K_M", "the directory is listed under the name that downloads it");
        expect(local.front().complete && local.front().architecture.engineSupported, "complete, and the engine runs it");
        lm::model::ModelInfo found;
        expect(hub.findLocal("some-one/Mistral-Tiny-GGUF:Q4_K_M", found) && !hub.findLocal("some-one/Mistral-Tiny-GGUF:Q8_0", found), "found by that name only");
        expect(hub.findLocal("some-one/mistral-tiny-gguf:q4_k_m", found), "whatever the case of the name and of the quantisation");
    });
}};

const Scenario ggufRealModel{"A real GGUF model answers on the CPU and on the device", [] {
    const auto wanted = lm::util::env("LOCALMIND_TEST_GGUF");
    if (wanted.empty()) skip("LOCALMIND_TEST_GGUF is not set (<owner/repository:quantisation>, downloaded to LOCALMIND_MODELS when absent)");
    given("the file " + wanted + " of the hub", [] {});
    then("both answer a question with the same words", [] {
        const auto   wanted = lm::util::env("LOCALMIND_TEST_GGUF");
        lm::hub::Hub hub(lm::util::env("LOCALMIND_MODELS"));
        lm::model::ModelInfo info;
        // What the hub says before anything is downloaded: the table of tensors from the header of the file, the tokenizer of the original model.
        const auto remote = hub.remoteInfo(wanted);
        std::printf("%s: %s, %llu bytes to download, %zu tensors\n", wanted.c_str(), remote.architecture.weightFormat.c_str(), static_cast<unsigned long long>(remote.downloadBytes), remote.tensors.size());
        expect(remote.architecture.engineSupported && remote.tensors.size() == 291, remote.architecture.supportNote.c_str());
        if (!hub.findLocal(wanted, info) || !info.complete) {
            hub.startDownload(wanted);
            for (;;) {
                const auto downloads = hub.downloads();
                if (!downloads.empty() && downloads.front().state != "running" && downloads.front().state != "queued") {
                    expect(downloads.front().state == "done", downloads.front().error.c_str());
                    break;
                }
                std::this_thread::sleep_for(std::chrono::seconds(2));
            }
            expect(hub.findLocal(wanted, info) && info.complete, "the download is complete");
        }
        const auto cpu = loadAsAsked(info);
        lm::engine::SamplingOptions options;
        options.temperature = 0;
        options.maxTokens   = 40;
        const auto ask = [&](lm::engine::Engine& engine) {
            engine.reset();
            std::string text;
            (void)engine.generate({{"user", "Name the capital of France and say one thing about it.", {}, {}}}, options, [&](const lm::engine::TokenEvent& event) {
                text += event.text;
                return true;
            });
            return text;
        };
        const auto onCpu = ask(*cpu);
        std::printf("CPU: %s\n", onCpu.c_str());
        expect(onCpu.find("Paris") != std::string::npos, "the CPU names Paris");
        for (const auto& gpu : adapters()) {
            if (gpu.kind == lm::hw::GpuKind::software) continue;
            lm::engine::LoadOptions onDevice;
            onDevice.gpu       = gpu.vulkanIndex;
            onDevice.deviceApi = gpu.api;
            const auto device  = loadAsAsked(info, onDevice);
            const auto onGpu   = ask(*device);
            std::printf("%s (%lld layers on the device): %s\n", gpu.name.c_str(), static_cast<long long>(device->description()["layersOnDevice"].asInt()), onGpu.c_str());
            expect(onGpu.find("Paris") != std::string::npos, "the device names Paris");
        }
    });
}};
