// LocalMind - a scripted engine: the real tokeniser, and an answer made from the question. It lets the interface, the HTTP
// API and their tests run without a 60 GB model (localmind --mock-model <tekken.json>).
module;
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
module lm.engine;
import lm.json;
import lm.tokenizer;

namespace lm::engine {

namespace {

    class Mock final : public Engine {
    public:
        explicit Mock(const std::string& tekkenPath) : tokens(tekkenPath) {}

        void                      reset() override { fed = 0; }
        const std::vector<float>* forward(std::int32_t, bool) override {
            ++fed;
            return nullptr;
        }
        std::uint64_t    position() const override { return fed; }
        const Tokenizer& tokenizer() const override { return tokens; }
        Stats            stats() const override { return counters; }
        Json             description() const override { return Json::object().set("backend", "mock").set("device", "scripted").set("vramBytes", 0).set("threads", 1); }
        const std::vector<std::vector<std::uint32_t>>& expertUsage() const override { return usage; }

        Stats generate(const std::vector<ChatMessage>& messages, const SamplingOptions& options, const std::function<bool(const TokenEvent&)>& onToken) override {
            reset();
            counters               = Stats{};
            const auto prompt      = tokens.encodeChat(messages, options.reasoningEffort);
            counters.promptTokens  = static_cast<std::uint32_t>(prompt.size());
            fed                    = prompt.size();
            counters.stopReason    = "eos";
            std::string question;
            for (auto it = messages.rbegin(); it != messages.rend(); ++it)
                if (it->role == "user") {
                    question = it->content;
                    break;
                }
            // The reasoning, then the answer, token by token as the real engine hands them over.
            bool open = true;
            const auto say = [&](const std::string& text, bool reasoning) {
                for (const auto id : tokens.encode(text)) {
                    if (counters.generatedTokens >= options.maxTokens) {
                        counters.stopReason = "length";
                        open                = false;
                        return;
                    }
                    ++counters.generatedTokens;
                    ++fed;
                    if (onToken && !onToken({id, tokens.piece(id), reasoning})) {
                        counters.stopReason = "cancelled";
                        open                = false;
                        return;
                    }
                }
            };
            say("Looking at: " + question.substr(0, 40) + ".", true);
            if (open) say("You said: " + question, false);
            return counters;
        }

    private:
        Tokenizer                               tokens;
        Stats                                   counters;
        std::uint64_t                           fed = 0;
        std::vector<std::vector<std::uint32_t>> usage;
    };

}   // namespace

std::unique_ptr<Engine> loadMock(const std::string& tekkenPath) {
    return std::make_unique<Mock>(tekkenPath);
}

}   // namespace lm::engine
