// LocalMind - the OpenAI chat completions protocol: a request into messages and sampling options, what the model says into
// the JSON of a completion or of a stream of chunks. No network here (the HTTP side is in Api.cpp and Main.cpp), so that
// every rule can be tested with a scripted model.
module;
#include <chrono>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
export module lm.openai;
import lm.engine;
import lm.json;
import lm.tokenizer;

export namespace lm::openai {

/// A request the API refuses: the HTTP status, and the type, message and parameter of the OpenAI error object.
struct Error : std::runtime_error {
    int         status;
    std::string type, param;
    Error(int httpStatus, std::string errorType, const std::string& message, std::string parameter = {})
        : std::runtime_error(message), status(httpStatus), type(std::move(errorType)), param(std::move(parameter)) {}
};

/// {"error": {"message", "type", "param", "code"}}
Json errorBody(const Error& error);
Json errorBody(const std::string& message, const std::string& type);

/// What a chat completion request asks for, checked. Throws Error (400) for what the model cannot do.
struct ChatRequest {
    std::string              model;
    std::vector<ChatMessage> messages;
    engine::SamplingOptions  sampling;
    bool                     stream       = false;
    bool                     includeUsage = false;   // stream_options.include_usage
};
ChatRequest parseChatRequest(const Json& body);

/// Assembles what the model says. Feed it the events of the engine: it returns the deltas to stream, and keeps the
/// totals for the final message. Reasoning (inside [THINK]) is kept apart from the answer, in `reasoning_content`.
class Assembler {
public:

    /// The deltas (objects for the `delta` field of a chunk) this event produces, none for a control token.
    std::vector<Json> feed(const engine::TokenEvent& event, const Tokenizer& tokenizer);

    /// {role, content, reasoning_content (when there is some)}
    Json message() const;
    /// stop, or length when the generation was cut by the token limit.
    std::string finishReason(const engine::Stats& stats) const;

    const std::string& content() const { return answer; }
    const std::string& reasoning() const { return thought; }

private:
    std::string answer, thought;
};

/// A chunk of a stream: {id, object: "chat.completion.chunk", created, model, choices: [{index, delta, finish_reason}]}.
/// `finishReason` empty: null. `delta` null: no choices (the closing chunk that carries the usage).
Json chunk(const std::string& id, std::int64_t created, const std::string& model, const Json& delta, const std::string& finishReason);
Json usageChunk(const std::string& id, std::int64_t created, const std::string& model, const engine::Stats& stats);
/// {prompt_tokens, completion_tokens, total_tokens}
Json usage(const engine::Stats& stats);
/// The whole answer: {id, object: "chat.completion", created, model, choices: [{index, message, finish_reason}], usage}.
Json completion(const std::string& id, std::int64_t created, const std::string& model, const Assembler& assembler, const engine::Stats& stats);
/// One server-sent event: `data: <json>` and a blank line.
std::string serverSentEvent(const Json& value);
inline const std::string serverSentDone = "data: [DONE]\n\n";

/// "chatcmpl-" and a random suffix.
std::string newCompletionId();
std::int64_t now();

}   // namespace lm::openai

// --- Implementation --------------------------------------------------------------------------------------------------

namespace lm::openai {

Json errorBody(const Error& error) {
    Json inner = Json::object();
    inner.set("message", error.what()).set("type", error.type).set("param", error.param.empty() ? Json() : Json(error.param)).set("code", Json());
    return Json::object().set("error", std::move(inner));
}

Json errorBody(const std::string& message, const std::string& type) {
    return errorBody(Error(500, type, message));
}

namespace {

    /// A message `content`: a string, or a list of parts of which the text ones are taken.
    std::string textOf(const Json& content, const std::string& param) {
        if (content.isNull()) return {};
        if (content.isString()) return content.str();
        if (!content.isArray()) throw Error(400, "invalid_request_error", "content must be a string or a list of parts", param);
        std::string text;
        for (const auto& part : content.items()) {
            const auto type = part["type"].asString("text");
            if (type != "text") throw Error(400, "invalid_request_error", "LocalMind answers text only: a '" + type + "' part is not supported", param);
            text += part["text"].asString();
        }
        return text;
    }

    std::string reasoningEffortOf(const Json& value) {
        const auto effort = value.asString();
        if (effort.empty() || effort == "none" || effort == "minimal" || effort == "low") return effort.empty() ? effort : "low";
        if (effort == "medium" || effort == "high") return "high";
        if (effort == "xhigh" || effort == "max") return "max";
        throw Error(400, "invalid_request_error", "reasoning_effort must be low, medium, high or max", "reasoning_effort");
    }

}   // namespace

ChatRequest parseChatRequest(const Json& body) {
    if (!body.isObject()) throw Error(400, "invalid_request_error", "the body must be a JSON object");
    ChatRequest request;
    request.model = body["model"].asString();
    if (!body["messages"].isArray() || body["messages"].items().empty()) throw Error(400, "invalid_request_error", "messages must be a non-empty list", "messages");
    for (const auto& m : body["messages"].items()) {
        auto role = m["role"].asString();
        if (role == "developer") role = "system";
        if (role != "system" && role != "user" && role != "assistant")
            throw Error(400, "invalid_request_error", "unsupported role '" + role + "'", "messages");
        request.messages.push_back({role, textOf(m["content"], "messages")});
    }
    if (request.messages.back().role == "assistant") throw Error(400, "invalid_request_error", "the last message must come from the user", "messages");
    if (body.contains("tools") && !body["tools"].isNull() && !body["tools"].items().empty()) throw Error(400, "invalid_request_error", "tools are not supported yet", "tools");
    if (body.contains("n") && body["n"].asInt(1) != 1) throw Error(400, "invalid_request_error", "only one choice (n = 1) can be generated", "n");

    auto& s = request.sampling;
    // The token limit of OpenAI is optional; a generation at 4 to 14 tokens per second needs a bound of its own.
    s.maxTokens = 4096;
    for (const char* key : {"max_completion_tokens", "max_tokens"})
        if (body[key].isNumber()) {
            if (body[key].asInt() < 1) throw Error(400, "invalid_request_error", std::string(key) + " must be at least 1", key);
            s.maxTokens = static_cast<std::uint32_t>(body[key].asInt());
            break;
        }
    if (body["temperature"].isNumber()) {
        if (body["temperature"].asNumber() < 0 || body["temperature"].asNumber() > 2) throw Error(400, "invalid_request_error", "temperature must be between 0 and 2", "temperature");
        s.temperature = static_cast<float>(body["temperature"].asNumber());
    }
    if (body["top_p"].isNumber()) {
        if (body["top_p"].asNumber() <= 0 || body["top_p"].asNumber() > 1) throw Error(400, "invalid_request_error", "top_p must be in ]0, 1]", "top_p");
        s.topP = static_cast<float>(body["top_p"].asNumber());
    }
    if (body["min_p"].isNumber()) {
        if (body["min_p"].asNumber() < 0 || body["min_p"].asNumber() >= 1) throw Error(400, "invalid_request_error", "min_p must be in [0, 1[", "min_p");
        s.minP = static_cast<float>(body["min_p"].asNumber());
    }
    if (body["seed"].isNumber()) s.seed = static_cast<std::uint64_t>(std::max<std::int64_t>(0, body["seed"].asInt()));
    s.reasoningEffort = reasoningEffortOf(body["reasoning_effort"]);
    request.stream       = body["stream"].asBool(false);
    request.includeUsage = body["stream_options"]["include_usage"].asBool(false);
    return request;
}

std::vector<Json> Assembler::feed(const engine::TokenEvent& event, const Tokenizer&) {
    std::vector<Json> deltas;
    if (event.text.empty()) return deltas;
    if (event.reasoning) {
        thought += event.text;
        deltas.push_back(Json::object().set("reasoning_content", event.text));
    }
    else {
        answer += event.text;
        deltas.push_back(Json::object().set("content", event.text));
    }
    return deltas;
}

Json Assembler::message() const {
    Json message = Json::object();
    message.set("role", "assistant").set("content", answer);
    if (!thought.empty()) message.set("reasoning_content", thought);
    return message;
}

std::string Assembler::finishReason(const engine::Stats& stats) const {
    return stats.stopReason == "length" ? "length" : "stop";
}

Json usage(const engine::Stats& stats) {
    return Json::object()
        .set("prompt_tokens", stats.promptTokens)
        .set("completion_tokens", stats.generatedTokens)
        .set("total_tokens", static_cast<std::uint64_t>(stats.promptTokens) + stats.generatedTokens);
}

Json chunk(const std::string& id, std::int64_t created, const std::string& model, const Json& delta, const std::string& finishReason) {
    Json choices = Json::array();
    choices.push(Json::object().set("index", 0).set("delta", delta).set("finish_reason", finishReason.empty() ? Json() : Json(finishReason)));
    return Json::object().set("id", id).set("object", "chat.completion.chunk").set("created", created).set("model", model).set("choices", std::move(choices));
}

Json usageChunk(const std::string& id, std::int64_t created, const std::string& model, const engine::Stats& stats) {
    return Json::object().set("id", id).set("object", "chat.completion.chunk").set("created", created).set("model", model).set("choices", Json::array()).set("usage", usage(stats));
}

Json completion(const std::string& id, std::int64_t created, const std::string& model, const Assembler& assembler, const engine::Stats& stats) {
    Json choices = Json::array();
    choices.push(Json::object().set("index", 0).set("message", assembler.message()).set("finish_reason", assembler.finishReason(stats)));
    return Json::object().set("id", id).set("object", "chat.completion").set("created", created).set("model", model).set("choices", std::move(choices)).set("usage", usage(stats));
}

std::string serverSentEvent(const Json& value) {
    return "data: " + value.dump() + "\n\n";
}

std::string newCompletionId() {
    static constexpr char alphabet[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    thread_local std::mt19937_64 random{std::random_device{}()};
    std::string id = "chatcmpl-";
    for (int i = 0; i < 24; ++i) id += alphabet[random() % (sizeof alphabet - 1)];
    return id;
}

std::int64_t now() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

}   // namespace lm::openai
