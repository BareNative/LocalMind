// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Scripted engine: the real tokeniser and an answer made from the question, so that the interface, the HTTP API and their tests run without a 60 GB model.
// Thread: single (one generation at a time) | Alloc: heap
// LLM: The tests and the CI client (tools/check_openai_client.py) depend on its exact answers ("You said: ..."): change them together

module;
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>
module lm.engine;
import lm.json;
import lm.tokenizer;
import lm.image;
import lm.insight;

namespace lm::engine {

namespace {

    class Mock final : public Engine {
    public:
        /// LOCALMIND_MOCK_DELAY_MS: a pause before every token, to play a slow model (the tests of cancellation).
        explicit Mock(const std::string& tekkenPath) : tokens(tekkenPath) {
            if (const char* delay = std::getenv("LOCALMIND_MOCK_DELAY_MS")) pause = std::chrono::milliseconds(std::atoi(delay));
            if (const char* window = std::getenv("LOCALMIND_MOCK_CONTEXT")) context = static_cast<std::uint64_t>(std::atoll(window));
        }

        void setProbe(insight::Probe* to) override {
            probe = to;
            if (probe != nullptr) probe->open(shape);
        }

        void                      reset() override { fed = 0; }
        const std::vector<float>* forward(std::int32_t, bool) override {
            ++fed;
            return nullptr;
        }
        std::uint64_t    position() const override { return fed; }
        const Tokenizer& tokenizer() const override { return tokens; }
        Stats            stats() const override { return counters; }
        std::uint64_t    contextWindow() const override { return context; }
        bool             acceptsImages() const override { return tokens.tiling().has_value(); }
        Json             description() const override { return Json::object().set("backend", "mock").set("device", "scripted").set("vramBytes", 0).set("threads", 1); }
        const std::vector<std::vector<std::uint32_t>>& expertUsage() const override { return usage; }

        Stats generate(const std::vector<ChatMessage>& messages, const SamplingOptions& options, const std::function<bool(const TokenEvent&)>& onToken) override {
            reset();
            counters               = Stats{};
            const auto prompt      = tokens.encodeChat(messages, options.reasoningEffort, options.tools);
            counters.promptTokens  = static_cast<std::uint32_t>(prompt.size());
            look(0, prompt.size());
            fed                    = prompt.size();
            counters.stopReason    = "eos";
            if (options.cancelled && options.cancelled()) {
                counters.stopReason = "cancelled";
                return counters;
            }
            std::string question, shown;   // the pictures of the last question are named in the answer
            for (auto it = messages.rbegin(); it != messages.rend(); ++it)
                if (it->role == "user") {
                    question = it->content;
                    for (const auto& part : it->parts)
                        if (part.picture) shown += " an image of " + std::to_string(part.picture->width) + "x" + std::to_string(part.picture->height) + " pixels,";
                    break;
                }
            // The reasoning, then the answer, token by token as the real engine hands them over.
            bool open = true;
            const auto say = [&](const std::string& text, bool reasoning) {
                for (const auto id : tokens.encode(text)) {
                    if (options.cancelled && options.cancelled()) {
                        counters.stopReason = "cancelled";
                        open                = false;
                        return;
                    }
                    if (counters.generatedTokens >= options.maxTokens) {
                        counters.stopReason = "length";
                        open                = false;
                        return;
                    }
                    if (pause.count() > 0) std::this_thread::sleep_for(pause);
                    ++counters.generatedTokens;
                    look(fed++, 1);
                    if (onToken && !onToken({id, tokens.piece(id), reasoning})) {
                        counters.stopReason = "cancelled";
                        open                = false;
                        return;
                    }
                }
            };
            // The last message decides: a result of a function is answered from, a question about the weather calls the first
            // function offered, anything else is repeated.
            const bool afterTool = !messages.empty() && messages.back().role == "tool";
            say("Looking at: " + (afterTool ? messages.back().content : question).substr(0, 40) + ".", true);
            if (!open) return counters;
            if (afterTool) say("The function said: " + messages.back().content, false);
            else if (!options.tools.items().empty() && question.find("weather") != std::string::npos) {
                const auto emit = [&](const char* control, const std::string& text) {
                    const auto id = tokens.control(control);
                    if (!open || id < 0) return;
                    if (counters.generatedTokens >= options.maxTokens) {   // cut short before the call is whole
                        counters.stopReason = "length";
                        open                = false;
                        return;
                    }
                    ++counters.generatedTokens;
                    look(fed++, 1);
                    if (onToken && !onToken({id, {}, false})) open = false;
                    if (open && !text.empty()) say(text, false);
                };
                emit("[TOOL_CALLS]", options.tools.items()[0]["function"]["name"].asString());
                emit("[ARGS]", "{\"city\": \"Paris\"}");
            }
            else say(shown.empty() ? "You said: " + question : "You showed" + shown + " and said: " + question, false);
            return counters;
        }

    private:
        /// Figures for the view of the model: made up, always the same, each expert of a layer named once.
        void look(std::uint64_t position, std::size_t count) {
            if (probe == nullptr) return;
            probe->begin(position, count);
            for (std::uint64_t p = position; p < position + count; ++p) {
                for (std::size_t l = 0; l < shape.layers; ++l) {
                    const float grown = static_cast<float>(l + 1) * (1.0F + 0.1F * static_cast<float>(p % 7));
                    probe->streams(p, l, std::vector<float>{20 * grown, 9 * grown, 4 * grown});
                }
                for (std::size_t l = 0; l < shape.routedLayers; ++l) {
                    const auto                       from = static_cast<std::uint32_t>((p * p * 7 + l * 13) % shape.experts);
                    const std::vector<std::uint32_t> order{from, (from + 11) % 64, (from + 24) % 64, (from + 41) % 64}, held{0, 1, 3};
                    probe->experts(p, l, order, std::vector<float>{0.5F, 0.25F, 0.15F, 0.1F}, held);
                }
            }
            probe->end();
        }

        static constexpr insight::Shape         shape{.layers = 12, .streams = 3, .routedLayers = 10, .expertsPerToken = 4, .experts = 64};
        insight::Probe*                         probe = nullptr;
        Tokenizer                               tokens;
        std::chrono::milliseconds               pause{0};
        std::uint64_t                           context = 0;   // LOCALMIND_MOCK_CONTEXT: a context window, to play a model that has one
        Stats                                   counters;
        std::uint64_t                           fed = 0;
        std::vector<std::vector<std::uint32_t>> usage;
    };

}   // namespace

std::unique_ptr<Engine> loadMock(const std::string& tekkenPath) {
    return std::make_unique<Mock>(tekkenPath);
}

}   // namespace lm::engine
