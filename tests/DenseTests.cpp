// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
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
#include <memory>
#include <string>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.engine;
import lm.json;
import lm.model;
import lm.tokenizer;
import lm.util;

using namespace webfront::bdd;

namespace {

struct DenseReference {
    std::vector<std::int32_t>       tokens;
    std::vector<std::vector<float>> logits;
};

DenseReference referenceOf(const std::string& checkpoint) {
    const auto text = lm::util::readFile(std::string(LOCALMIND_TEST_DATA) + "/dense/" + checkpoint + "/reference.json");
    expect(text.has_value(), "the reference is read");
    const auto     document = lm::Json::parse(*text);
    DenseReference r;
    for (const auto& id : document["tokens"].items()) r.tokens.push_back(static_cast<std::int32_t>(id.asInt()));
    for (const auto& row : document["logits"].items()) {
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
    return lm::engine::load(info, options);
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
        for (const std::string checkpoint : {"window", "tied"}) {
            const auto reference = referenceOf(checkpoint);
            for (const std::string layout : {"mistral", "hf"})
                for (const bool served : {false, true}) {
                    const auto engine = denseEngine(checkpoint, layout, served);
                    float      worst  = 0;
                    for (std::size_t i = 0; i < reference.tokens.size(); ++i) worst = std::max(worst, farthest(*engine->forward(reference.tokens[i], true), reference.logits[i]));
                    std::printf("dense %s/%s, %s cache: farthest logit %g\n", checkpoint.c_str(), layout.c_str(), served ? "BF16" : "FP32", worst);
                    // The reference keeps its attention cache in FP32. In BF16, the random weights of these checkpoints make
                    // the attention sharp enough for the rounding to show in logits of the order of 10.
                    expect(worst < (served ? 0.5F : 0.002F), "the logits are those of the reference");
                }
        }
    });
}};

const Scenario denseChunks{"The dense engine reads tokens in chunks and takes them back without changing a bit", [] {
    given("a checkpoint with a sliding window", [] {});
    then("chunks, and a chunk partly taken back, give what reading one by one gives", [] {
        const auto reference = referenceOf("window");
        const auto one       = denseEngine("window", "mistral");
        std::vector<std::vector<float>> expected;
        for (const auto token : reference.tokens) expected.push_back(*one->forward(token, true));

        const auto chunked = denseEngine("window", "mistral");
        const std::size_t half = reference.tokens.size() / 2;
        const auto first = chunked->forwardMany({reference.tokens.data(), half});
        for (std::size_t i = 0; i < half; ++i) expect(first[i] == expected[i], "a token of the first chunk");
        std::vector<std::int32_t> guessed(reference.tokens.begin() + static_cast<std::ptrdiff_t>(half), reference.tokens.end());
        guessed.back() = 5;
        chunked->forwardMany(guessed);
        chunked->rollBack(guessed.size() - 1);
        expect(chunked->position() == reference.tokens.size() - 1, "the wrong guess was taken back");
        expect(*chunked->forward(reference.tokens.back(), true) == expected.back(), "the token that follows");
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

const Scenario denseRefusals{"The dense engine refuses a model it would compute wrongly", [] {
    given("a checkpoint with a scaled RoPE, and one that misses its output weights without being tied", [] {});
    then("neither loads", [] {
        const auto whole = lm::model::inspectDirectory(std::string(LOCALMIND_TEST_DATA) + "/dense/window/hf");
        const auto refused = [](const lm::model::ModelInfo& info) {
            try {
                lm::engine::load(info);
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
        expect(!offered(gguf), "a model with GGUF weights only is not offered");
        auto headless = whole;
        std::erase_if(headless.tensors, [](const lm::model::Tensor& t) { return t.name == "lm_head.weight"; });
        expect(refused(headless), "a missing head is not replaced by the embeddings");
    });
}};
