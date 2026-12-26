// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: The OpenAI chat completions protocol: a request into messages and sampling options, what the model says into the JSON of a completion or of a stream of chunks.
// Thread: any (pure; one Assembler per request) | Alloc: heap
// LLM: No network here (the HTTP side is in Api.cpp and Main.cpp), so that every rule can be tested with the scripted model

module;
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
export module lm.openai;
import lm.engine;
import lm.image;
import lm.json;
import lm.tokenizer;
import lm.util;

export namespace lm::openai {

/// A request the API refuses: the HTTP status, and the type, message and parameter of the OpenAI error object.
struct Error : std::runtime_error {
    int         status;
    std::string type, param;
    Error(int httpStatus, std::string errorType, const std::string& message, std::string parameter = {})
        : std::runtime_error(message), status(httpStatus), type(std::move(errorType)), param(std::move(parameter)) {}
};

/// Reads a message `content` into `message`: a string, or a list of text parts and, for a user, of image_url parts holding
/// data: URLs of PNG or JPEG files. An address to fetch is refused: the server calls nobody for its clients. `pixels` counts
/// those of the images decoded for the request so far. Throws Error (400).
void readContent(const Json& content, ChatMessage& message, std::uint64_t& pixels);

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
    /// With a seed, the identifiers of the calls follow from it (and from the rank of the call): two assemblers that read the same
    /// events under the same seed name the calls alike, which is how the panels follow the calls a client of the API receives.
    explicit Assembler(std::string idSeed = {}) : seed(std::move(idSeed)) {}

    /// The deltas (objects for the `delta` field of a chunk) this event produces, none for a control token.
    std::vector<Json> feed(const engine::TokenEvent& event, const Tokenizer& tokenizer);
    /// The deltas that close the message: a call whose arguments never came is completed with `{}`.
    std::vector<Json> finish();

    /// {role, content (null when the model only called tools), reasoning_content (when there is some), tool_calls (when there are some)}
    Json message() const;
    /// stop, length when the generation was cut by the token limit, tool_calls when the model asked for functions.
    std::string finishReason(const engine::Stats& stats) const;

    const std::string&           content() const { return answer; }
    const std::string&           reasoning() const { return thought; }
    const std::vector<ToolCall>& calls() const { return toolCalls; }

private:
    // list: the JSON list of calls of the formats before v11, read whole; id: the call id of v11, between [CALL_ID] and [ARGS].
    enum class Part { text, name, id, arguments, list };
    std::string           seed, answer, thought;
    std::vector<ToolCall> toolCalls;   // the calls the model makes: one [TOOL_CALLS]name[ARGS]{arguments} block each, or one list
    std::string           list;
    Part                  part = Part::text;
    std::int32_t          callsId = -2, argsId = -2, callIdId = -2;   // control tokens of the tokeniser, looked up once
    Json                  announce(std::size_t index) const;
    /// Reads the list of calls once it is whole; what is not one stays in the answer.
    void                  readList(std::vector<Json>& deltas);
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

    /// What the images of one request may hold together, decoded: two of the largest that are read.
    constexpr std::uint64_t maxRequestPixels = 2 * image::maxPixels;

    std::shared_ptr<const image::Picture> pictureOf(const Json& part) {
        const auto refuse = [](const std::string& why) { return Error(400, "invalid_request_error", why, "messages"); };
        const auto url    = part["image_url"].isString() ? part["image_url"].str() : part["image_url"]["url"].asString();
        const auto comma  = url.find(',');
        if (!url.starts_with("data:") || comma == std::string::npos || !std::string_view(url).substr(0, comma).ends_with(";base64"))
            throw refuse("an image is given as a data: URL in base64: LocalMind fetches no address");
        try {
            return std::make_shared<const image::Picture>(image::decode(util::base64Decode(std::string_view(url).substr(comma + 1))));
        }
        catch (const std::runtime_error& e) {
            throw refuse(std::string("the image cannot be read: ") + e.what());
        }
    }

    std::string reasoningEffortOf(const Json& value) {
        const auto effort = value.asString();
        if (effort.empty() || effort == "none" || effort == "minimal" || effort == "low") return effort.empty() ? effort : "low";
        if (effort == "medium" || effort == "high") return "high";
        if (effort == "xhigh" || effort == "max") return "max";
        throw Error(400, "invalid_request_error", "reasoning_effort must be low, medium, high or max", "reasoning_effort");
    }

}   // namespace

void readContent(const Json& content, ChatMessage& message, std::uint64_t& pixels) {
    const auto refuse = [](const std::string& why) { return Error(400, "invalid_request_error", why, "messages"); };
    if (content.isNull()) return;
    if (content.isString()) {
        message.content = content.str();
        return;
    }
    if (!content.isArray()) throw refuse("content must be a string or a list of parts");
    bool shows = false;
    for (const auto& part : content.items()) {
        const auto type = part["type"].asString("text");
        if (type == "text") {
            message.content += part["text"].asString();
            message.parts.push_back({part["text"].asString(), {}});
            continue;
        }
        if (type != "image_url") throw refuse("a '" + type + "' part is not supported");
        if (message.role != "user") throw refuse("only a user message can show images");
        auto picture = pictureOf(part);
        pixels += std::uint64_t{picture->width} * picture->height;
        if (pixels > maxRequestPixels) throw refuse("the images of the request hold too many pixels");
        message.parts.push_back({{}, std::move(picture)});
        shows = true;
    }
    if (!shows) message.parts.clear();   // texts alone are one text
}

ChatRequest parseChatRequest(const Json& body) {
    if (!body.isObject()) throw Error(400, "invalid_request_error", "the body must be a JSON object");
    ChatRequest request;
    request.model = body["model"].asString();
    if (!body["messages"].isArray() || body["messages"].items().empty()) throw Error(400, "invalid_request_error", "messages must be a non-empty list", "messages");
    std::vector<std::string> awaited;   // the calls of the last assistant message that have no result yet
    std::uint64_t            pixels = 0;
    for (const auto& m : body["messages"].items()) {
        auto role = m["role"].asString();
        if (role == "developer") role = "system";
        if (role != "system" && role != "user" && role != "assistant" && role != "tool")
            throw Error(400, "invalid_request_error", "unsupported role '" + role + "'", "messages");
        ChatMessage message{role, {}, {}, {}};
        readContent(m["content"], message, pixels);
        if (role == "assistant")
            for (const auto& call : m["tool_calls"].items()) {
                const auto& function = call["function"];
                if (function["name"].asString().empty()) throw Error(400, "invalid_request_error", "a tool call needs a function name", "messages");
                // The arguments are JSON text; an object is accepted and written as Python writes it.
                const auto arguments = function["arguments"].isString() ? function["arguments"].str() : function["arguments"].isNull() ? std::string("{}") : function["arguments"].dumpSpaced();
                message.toolCalls.push_back({call["id"].asString(), function["name"].asString(), arguments});
            }
        if (role == "tool") {
            message.toolCallId = m["tool_call_id"].asString();
            if (message.toolCallId.empty()) throw Error(400, "invalid_request_error", "a tool message needs the tool_call_id of the call it answers", "messages");
            // It answers one of the calls of the assistant message before it (or before the other results), once.
            if (std::find(awaited.begin(), awaited.end(), message.toolCallId) == awaited.end())
                throw Error(400, "invalid_request_error", "the tool message answers '" + message.toolCallId + "', which is not a call waiting for its result", "messages");
            awaited.erase(std::find(awaited.begin(), awaited.end(), message.toolCallId));
        }
        else {
            // The results of a batch of calls come before anything else: the format carries no call id, so a result that is missing
            // would be taken for the one of the call before it.
            if (!awaited.empty()) throw Error(400, "invalid_request_error", "the tool call '" + awaited.front() + "' has no result: every call of an assistant message needs one before the next message", "messages");
            for (const auto& call : message.toolCalls) awaited.push_back(call.id);
        }
        request.messages.push_back(std::move(message));
    }
    if (!awaited.empty()) throw Error(400, "invalid_request_error", "the tool call '" + awaited.front() + "' has no result: every call of an assistant message needs one", "messages");
    if (request.messages.back().role == "assistant") throw Error(400, "invalid_request_error", "the last message must come from the user or a tool", "messages");
    // The functions the model may call, in the shape its chat format writes them (as mistral-common does).
    Json tools = Json::array();
    for (const auto& tool : body["tools"].items()) {
        const auto& function = tool["function"];
        if (tool["type"].asString("function") != "function" || function["name"].asString().empty())
            throw Error(400, "invalid_request_error", "a tool is {\"type\": \"function\", \"function\": {\"name\", \"description\", \"parameters\"}}", "tools");
        // The model is not constrained to the schema: a client that relies on strict adherence must not believe it has it.
        if (function["strict"].asBool())
            throw Error(400, "invalid_request_error", "strict function schemas are not supported: the arguments are not constrained to the schema", "tools");
        tools.push(Json::object()
                       .set("type", "function")
                       .set("function", Json::object().set("name", function["name"].asString()).set("description", function["description"].asString()).set("parameters", function["parameters"].isObject() ? function["parameters"] : Json::object())));
    }
    // The model decides when to call a function: it cannot be forced to, or to call a given one.
    const auto& choice = body["tool_choice"];
    if (choice.isString() && choice.str() == "none") tools = Json::array();
    else if (!choice.isNull() && !(choice.isString() && choice.str() == "auto")) throw Error(400, "invalid_request_error", "tool_choice must be \"auto\" or \"none\": the model decides when to call a function", "tool_choice");
    request.sampling.tools = tools.items().empty() ? Json() : std::move(tools);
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

namespace {
    /// An identifier of nine letters and digits, as Mistral's models name their calls.
    std::string newCallId(const std::string& seed, std::size_t rank) {
        static constexpr char alphabet[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        thread_local std::mt19937_64 random{std::random_device{}()};
        if (!seed.empty()) random.seed(std::hash<std::string>{}(seed + "/" + std::to_string(rank)));
        std::string id;
        for (int i = 0; i < 9; ++i) id += alphabet[random() % (sizeof alphabet - 1)];
        return id;
    }
}   // namespace

Json Assembler::announce(std::size_t index) const {
    const auto& call = toolCalls[index];
    Json        entry = Json::object();
    entry.set("index", index).set("id", call.id).set("type", "function").set("function", Json::object().set("name", call.name).set("arguments", ""));
    return Json::object().set("tool_calls", Json::array().push(std::move(entry)));
}

std::vector<Json> Assembler::feed(const engine::TokenEvent& event, const Tokenizer& tokenizer) {
    std::vector<Json> deltas;
    if (callsId == -2) {
        callsId = tokenizer.control("[TOOL_CALLS]");
        argsId  = tokenizer.control("[ARGS]");
        callIdId = tokenizer.control("[CALL_ID]");
    }
    if (callsId >= 0 && event.id == callsId) {   // a call begins; the previous one, if it had no arguments, is completed
        for (auto& delta : finish()) deltas.push_back(std::move(delta));
        if (argsId < 0) {   // no [ARGS] token: the calls come as one list
            part = Part::list;
            return deltas;
        }
        toolCalls.push_back({newCallId(seed, toolCalls.size()), {}, {}});
        part = Part::name;
        return deltas;
    }
    if (part == Part::list) {
        list += event.text;
        return deltas;
    }
    if (part != Part::text) {
        if (part == Part::name && callIdId >= 0 && event.id == callIdId) {
            part = Part::id;
            toolCalls.back().id.clear();
        }
        else if (part == Part::id && event.id != argsId)
            toolCalls.back().id += event.text;
        else if ((part == Part::name || part == Part::id) && event.id == argsId) {
            part = Part::arguments;
            deltas.push_back(announce(toolCalls.size() - 1));
        }
        else if (part == Part::name)
            toolCalls.back().name += event.text;
        else if (!event.text.empty()) {
            toolCalls.back().arguments += event.text;
            Json entry = Json::object();
            entry.set("index", toolCalls.size() - 1).set("function", Json::object().set("arguments", event.text));
            deltas.push_back(Json::object().set("tool_calls", Json::array().push(std::move(entry))));
        }
        return deltas;
    }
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

void Assembler::readList(std::vector<Json>& deltas) {
    std::vector<ToolCall> read;
    try {
        const Json calls = Json::parse(list);
        for (const auto& call : calls.items()) {
            const Json&       arguments = call["arguments"];
            const std::string name      = call["name"].asString();
            if (name.empty()) throw std::runtime_error("a call without a name");
            read.push_back({call["id"].asString(), name, arguments.isNull() ? std::string("{}") : arguments.isString() ? arguments.asString() : arguments.dump()});
        }
    }
    catch (const std::exception&) {
        read.clear();
    }
    if (read.empty()) {   // cut short or not a list of calls: the text the model wrote is its answer
        if (!list.empty()) {
            answer += list;
            deltas.push_back(Json::object().set("content", list));
        }
    }
    for (auto& call : read) {
        if (call.id.empty()) call.id = newCallId(seed, toolCalls.size());
        toolCalls.push_back(call);
        deltas.push_back(announce(toolCalls.size() - 1));
        Json entry = Json::object();
        entry.set("index", toolCalls.size() - 1).set("function", Json::object().set("arguments", call.arguments));
        deltas.push_back(Json::object().set("tool_calls", Json::array().push(std::move(entry))));
    }
    list.clear();
}

std::vector<Json> Assembler::finish() {
    std::vector<Json> deltas;
    if (part == Part::list) {
        readList(deltas);
        part = Part::text;
    }
    // The name came and the arguments did not, or [ARGS] came and nothing after it: the arguments are an empty object, the same
    // whole or streamed.
    if (part != Part::text && !toolCalls.empty() && toolCalls.back().arguments.empty()) {
        if (part == Part::name || part == Part::id) deltas.push_back(announce(toolCalls.size() - 1));
        toolCalls.back().arguments = "{}";
        Json entry = Json::object();
        entry.set("index", toolCalls.size() - 1).set("function", Json::object().set("arguments", "{}"));
        deltas.push_back(Json::object().set("tool_calls", Json::array().push(std::move(entry))));
    }
    part = Part::text;
    return deltas;
}

Json Assembler::message() const {
    Json message = Json::object();
    message.set("role", "assistant").set("content", answer.empty() && !toolCalls.empty() ? Json() : Json(answer));
    if (!thought.empty()) message.set("reasoning_content", thought);
    if (!toolCalls.empty()) {
        Json calls = Json::array();
        for (const auto& call : toolCalls)
            calls.push(Json::object().set("id", call.id).set("type", "function").set("function", Json::object().set("name", call.name).set("arguments", call.arguments.empty() ? "{}" : call.arguments)));
        message.set("tool_calls", std::move(calls));
    }
    return message;
}

std::string Assembler::finishReason(const engine::Stats& stats) const {
    if (stats.stopReason == "length") return "length";
    return toolCalls.empty() ? "stop" : "tool_calls";
}

Json usage(const engine::Stats& stats) {
    return Json::object()
        .set("prompt_tokens", stats.promptTokens)
        .set("completion_tokens", stats.generatedTokens)
        .set("total_tokens", static_cast<std::uint64_t>(stats.promptTokens) + stats.generatedTokens)
        .set("prompt_tokens_details", Json::object().set("cached_tokens", stats.reusedTokens));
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
