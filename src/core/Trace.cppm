// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — core
// Role: Follows a generation: the phases it goes through (prompt, reasoning, tools, answer) and the figures of each, as the events the interface panels draw.
// Thread: any (one Recorder per request, used from the thread that generates) | Alloc: heap
// LLM: Pure, no engine call and no network: every rule is tested with a fake clock and the scripted model. The events are the contract with ui/app.js (see Api.hpp)

module;
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
export module lm.trace;
import lm.engine;
import lm.json;
import lm.openai;
import lm.tokenizer;

export namespace lm::trace {

enum class Phase { prompt, reasoning, tools, answer };

inline const char* name(Phase phase) {
    switch (phase) {
    case Phase::prompt: return "prompt";
    case Phase::reasoning: return "reasoning";
    case Phase::tools: return "tools";
    case Phase::answer: return "answer";
    }
    return "";
}

/// A stretch of a request spent in one phase: seconds since the request began, and the tokens the model produced in it.
struct Segment {
    Phase         phase = Phase::prompt;
    double        start = 0, end = 0;
    std::uint32_t tokens = 0;
};

/// The share of `maxTokens` from which the interface warns that the budget is nearly spent before the answer has started.
inline constexpr double budgetWarningShare = 0.8;

/// Follows one request. begin() when the model is about to work, feed() with each event of the engine, finish() with the
/// statistics it returns. Each call returns the events to hand to the interface:
///   {"type":"phase","requestId","phase","t"}                 a phase begins, `t` seconds after the request
///   {"type":"stats","requestId","t","phase","generatedTokens","reasoningTokens","answerTokens","toolTokens","maxTokens",
///    "budgetShare","reasoningSeconds","budgetWarning"}      the figures so far, at most four times a second and at each phase change
///   {"type":"tool_call","requestId","index","callId","name","arguments","complete","state","t"}
///                                                            the model calls a function: once when its name is known (complete false), once
///                                                            when its arguments are whole (state "requested", or "failed" when they are not
///                                                            valid JSON or the generation was cut before the end)
///   {"type":"tool_result","requestId","callId","content"}    a request that carries the result of a call (see results())
class Recorder {
public:
    using Clock = std::function<double()>;   // seconds, from any origin, never going back

    /// The calls are named after `callSeed`, or after the request when it is empty (the API names them as the panels do). A
    /// request id its client may use again gives a seed of its own, so that no two calls share a name.
    Recorder(std::string requestId, std::uint32_t maxTokens, Clock clock = {}, const std::string& callSeed = {})
        : id(std::move(requestId)), limit(maxTokens), clock(clock ? std::move(clock) : Clock(steady)), assembler(callSeed.empty() ? id : callSeed) {
        origin = this->clock();
    }

    std::vector<Json> begin() {
        std::vector<Json> events;
        if (began) return events;
        began = true;
        open(Phase::prompt, 0, events);
        return events;
    }

    std::vector<Json> feed(const engine::TokenEvent& event, const Tokenizer& tokenizer) {
        std::vector<Json> events = begin();
        const double      t      = elapsed();
        if (callsId == -2) callsId = tokenizer.control("[TOOL_CALLS]");
        // A control token has no text: it does not change the phase, except to end the prompt (the first token of the answer).
        Phase next = current;
        if (callsId >= 0 && event.id == callsId) next = Phase::tools;
        else if (current == Phase::tools) next = Phase::tools;   // the calls end the turn
        else if (event.reasoning) next = Phase::reasoning;
        else if (!event.text.empty() || current == Phase::prompt) next = Phase::answer;
        const bool changed = next != current;
        if (changed) {
            close(t);
            open(next, t, events);
        }
        // The calls come from the parser of the HTTP API: what the panel shows is what a client of the API receives.
        const auto deltas = assembler.feed(event, tokenizer);
        const auto& calls = assembler.calls();
        for (std::size_t i = completed; i + 1 < calls.size(); ++i) events.push_back(callEvent(i, true, false, t));   // a call that a new one has closed
        completed = calls.empty() ? 0 : std::max(completed, calls.size() - 1);
        for (const auto& delta : deltas)
            for (const auto& entry : delta["tool_calls"].items())
                if (!entry["function"]["name"].asString().empty()) events.push_back(callEvent(static_cast<std::size_t>(entry["index"].asInt()), false, false, t));
        ++segments.back().tokens;
        ++generated;
        if (current == Phase::reasoning) thoughtText += event.text;
        else if (current == Phase::answer) answerText += event.text;
        else if (current == Phase::tools) toolText += event.text;
        if (current == Phase::reasoning) ++reasoningTokens;
        else if (current == Phase::tools) ++toolTokens;
        else ++answerTokens;
        if (changed || t - lastStats >= 0.25 || generated == 1) events.push_back(statsEvent(t));
        return events;
    }

    /// The last events: the segment in progress is closed, and the figures are final.
    std::vector<Json> finish(const engine::Stats& stats) {
        std::vector<Json> events = begin();
        const double      t      = elapsed();
        if (stats.generatedTokens > 0 || stats.promptTokens > 0) latest = stats;   // the final figures, which may come after the last token
        (void)assembler.finish();   // a call whose arguments never came is completed with {}
        const bool cut = stats.stopReason == "length" || stats.stopReason == "cancelled" || stats.stopReason == "error";
        cutShort = cut && completed < assembler.calls().size();
        for (std::size_t i = completed; i < assembler.calls().size(); ++i) events.push_back(callEvent(i, true, cut && i + 1 == assembler.calls().size(), t));
        completed = assembler.calls().size();
        close(t);
        closed = true;
        events.push_back(statsEvent(t));
        events.push_back(Json::object().set("type", "phase").set("requestId", id).set("phase", "done").set("t", t).set("stopReason", stats.stopReason));
        return events;
    }

    /// The `tool_result` events of a request whose last messages are results of calls (the client answers the calls of the previous
    /// request): the panel matches them with the calls by `callId`.
    static std::vector<Json> results(const std::string& requestId, const std::vector<ChatMessage>& messages) {
        std::vector<Json> events;
        std::size_t       first = messages.size();
        while (first > 0 && messages[first - 1].role == "tool") --first;
        for (std::size_t i = first; i < messages.size(); ++i) {
            const auto&       content = messages[i].content;
            constexpr std::size_t limit = 20000;
            std::size_t           cut   = std::min(content.size(), limit);
            while (cut > 0 && cut < content.size() && (static_cast<unsigned char>(content[cut]) & 0xC0) == 0x80) --cut;   // not inside a UTF-8 character
            events.push_back(Json::object().set("type", "tool_result").set("requestId", requestId).set("callId", messages[i].toolCallId).set("content", content.substr(0, cut))
                                 .set("truncated", cut < content.size()));
        }
        return events;
    }

    /// The calls that are whole and can be answered, once finish() has run: not those with arguments that are no JSON, nor the
    /// one the generation was cut in.
    std::vector<ToolCall> readyCalls() const {
        std::vector<ToolCall> ready;
        const auto&           calls = assembler.calls();
        for (std::size_t i = 0; i < calls.size(); ++i) {
            if (cutShort && i + 1 == calls.size()) break;
            try {
                (void)Json::parse(calls[i].arguments.empty() ? "{}" : calls[i].arguments);
                ready.push_back(calls[i]);
            }
            catch (const std::exception&) {
            }
        }
        return ready;
    }

    /// What the engine reports while it works (its running statistics): the next stats events carry the prompt tokens reused and
    /// recomputed and the expert cache hits, which is what the timeline of the interface draws over time.
    void observe(const engine::Stats& live) { latest = live; }

    /// What the request asked for, kept with its record. The conversation itself is kept only when `keepText` is set.
    void describe(std::string source, std::string model, const std::vector<ChatMessage>& messages, const engine::SamplingOptions& sampling) {
        origin_    = std::move(source);
        modelName  = std::move(model);
        startedAt  = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        params     = Json::object().set("maxTokens", sampling.maxTokens).set("temperature", sampling.temperature).set("topP", sampling.topP).set("minP", sampling.minP).set("seed", sampling.seed).set("reasoningEffort", sampling.reasoningEffort);
        offered = sampling.tools;
        conversation = Json::array();
        for (const auto& m : messages) {
            Json entry = Json::object().set("role", m.role).set("content", m.content);
            if (!m.toolCallId.empty()) entry.set("toolCallId", m.toolCallId);
            if (!m.toolCalls.empty()) {
                Json calls = Json::array();
                for (const auto& call : m.toolCalls) calls.push(Json::object().set("id", call.id).set("name", call.name).set("arguments", call.arguments));
                entry.set("toolCalls", std::move(calls));
            }
            conversation.push(std::move(entry));
        }
    }

    /// The record of the request, for the history: the timeline, the samples of the cache, the result. With `includeText`, the
    /// conversation and what the model said too (they hold the user's words: the history leaves them out unless asked).
    Json record(const engine::Stats& result, bool includeText) const {
        Json timelineJson = Json::array();
        for (const auto& segment : segments) timelineJson.push(Json::object().set("phase", name(segment.phase)).set("start", segment.start).set("end", segment.end).set("tokens", segment.tokens));
        Json sampleJson = Json::array();
        for (const auto& sample : samples)
            sampleJson.push(Json::object().set("t", sample.t).set("generatedTokens", sample.generated).set("expertHits", sample.hits).set("expertMisses", sample.misses));
        const double total = segments.empty() ? 0 : segments.back().end;
        Json         prompt = Json::object();
        prompt.set("tokens", result.promptTokens).set("reused", result.reusedTokens).set("recomputed", result.promptTokens - std::min(result.promptTokens, result.reusedTokens));
        prompt.set("seconds", segments.empty() ? 0 : segments.front().end - segments.front().start);
        Json out = Json::object();
        out.set("requestId", id).set("source", origin_).set("model", modelName).set("startedAt", startedAt).set("durationSeconds", total);
        out.set("request", params).set("prompt", std::move(prompt)).set("timeline", std::move(timelineJson)).set("samples", std::move(sampleJson));
        out.set("result", Json::object().set("generatedTokens", result.generatedTokens).set("stopReason", result.stopReason).set("expertHits", result.expertHits).set("expertMisses", result.expertMisses)
                              .set("expertBytesVram", result.expertBytesVram).set("expertBytesRam", result.expertBytesRam).set("expertBytesSsd", result.expertBytesSsd).set("ssdReadSeconds", result.ssdReadSeconds)
                              .set("tokensPerSecond", result.generationSeconds > 0 ? result.generatedTokens / result.generationSeconds : 0.0));
        if (!criticalPath.isNull()) out.set("criticalPath", criticalPath);
        if (includeText) out.set("messages", conversation).set("tools", offered).set("reasoning", thoughtText).set("answer", answerText).set("toolCalls", toolText);
        return out;
    }

    /// Where the time of the request went, as lm::timeline::summarise gives it of the spans of the engine: the record then
    /// carries it as `criticalPath`. It holds no word of the request.
    void attach(Json summary) { criticalPath = std::move(summary); }

    const std::vector<Segment>& timeline() const { return segments; }
    const std::string&          requestId() const { return id; }
    /// True while the model writes a call: its text belongs to the call, not to the answer.
    bool writingCall() const { return current == Phase::tools; }
    std::uint32_t               generatedTokens() const { return generated; }

    /// Seconds spent reasoning so far (the stretch in progress counts up to now).
    double reasoningSeconds() const { return reasoned + (current == Phase::reasoning && !segments.empty() && !closed ? elapsed() - segments.back().start : 0); }

private:
    static double steady() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    double        elapsed() const { return clock() - origin; }

    void open(Phase phase, double t, std::vector<Json>& events) {
        current = phase;
        segments.push_back({phase, t, t, 0});
        events.push_back(Json::object().set("type", "phase").set("requestId", id).set("phase", name(phase)).set("t", t));
    }
    void close(double t) {
        if (segments.empty()) return;
        segments.back().end = t;
        if (segments.back().phase == Phase::reasoning) reasoned += t - segments.back().start;
    }

    Json callEvent(std::size_t index, bool complete, bool cut, double t) const {
        const auto& call  = assembler.calls()[index];
        bool        valid = true;
        if (complete) {
            try {
                (void)Json::parse(call.arguments.empty() ? "{}" : call.arguments);
            }
            catch (const std::exception&) {
                valid = false;
            }
        }
        Json event = Json::object();
        event.set("type", "tool_call").set("requestId", id).set("index", index).set("callId", call.id).set("name", call.name).set("arguments", call.arguments).set("complete", complete);
        event.set("state", complete && (!valid || cut) ? "failed" : "requested").set("t", t);
        if (complete && !valid) event.set("error", "the arguments are not valid JSON");
        else if (complete && cut) event.set("error", "the generation stopped before the call was whole");
        return event;
    }

    Json statsEvent(double t) {
        lastStats = t;
        // The engine counts the tokens it consumed that it does not hand over (the delimiters of the reasoning, the end of sequence).
        const std::uint32_t total = std::max(generated, latest.generatedTokens);
        const double share = limit > 0 ? static_cast<double>(total) / limit : 0;
        Json         event = Json::object();
        event.set("type", "stats").set("requestId", id).set("t", t).set("phase", name(current));
        event.set("generatedTokens", total).set("reasoningTokens", reasoningTokens).set("answerTokens", answerTokens).set("toolTokens", toolTokens).set("maxTokens", limit);
        event.set("budgetShare", share).set("reasoningSeconds", reasoningSeconds());
        event.set("promptTokens", latest.promptTokens).set("reusedTokens", latest.reusedTokens).set("expertHits", latest.expertHits).set("expertMisses", latest.expertMisses);
        event.set("expertBytesVram", latest.expertBytesVram).set("expertBytesRam", latest.expertBytesRam).set("expertBytesSsd", latest.expertBytesSsd).set("ssdReadSeconds", latest.ssdReadSeconds);
        samples.push_back({t, generated, latest.expertHits, latest.expertMisses});
        if (samples.size() > 1200) samples.erase(samples.begin());   // a long answer keeps its last five minutes at four a second
        event.set("budgetWarning", current == Phase::reasoning && share >= budgetWarningShare);
        return event;
    }

    std::string          id;
    std::uint32_t        limit;
    Clock                clock;
    double               origin = 0, lastStats = 0, reasoned = 0;   // reasoned: seconds of the reasoning stretches already closed
    bool                 began = false, closed = false, cutShort = false;
    Phase                current = Phase::prompt;
    std::vector<Segment> segments;
    std::uint32_t        generated = 0, reasoningTokens = 0, answerTokens = 0, toolTokens = 0;
    std::int32_t         callsId = -2;
    struct Sample {
        double        t;
        std::uint32_t generated;
        std::uint64_t hits, misses;
    };
    std::vector<Sample> samples;
    engine::Stats       latest;
    openai::Assembler   assembler;
    std::size_t         completed = 0;   // calls whose complete event has been sent
    std::string         origin_, modelName, thoughtText, answerText, toolText;  // toolText: names and arguments of the calls, as the model wrote them
    double              startedAt = 0;
    Json                params, conversation, offered, criticalPath;
};

/// The last requests, in memory only: the conversations they hold are never written to disk by LocalMind (docs/adr/0008).
/// Each request is kept in two forms, with and without the words of the user and of the model, so that the text only leaves
/// the memory when it is asked for.
class History {
public:
    explicit History(std::size_t capacity = 50) : limit(capacity) {}

    void add(Json withoutText, Json withText) {
        const std::scoped_lock lock(mutex);
        records.push_back({std::move(withoutText), std::move(withText)});
        while (records.size() > limit) records.pop_front();
    }
    /// Oldest first.
    Json list(bool includeText) const {
        const std::scoped_lock lock(mutex);
        Json                   all = Json::array();
        for (const auto& r : records) all.push(includeText ? r.full : r.light);
        return all;
    }
    /// One record per line, oldest first: the format `jq` and the data tools read.
    std::string jsonl(bool includeText) const {
        const std::scoped_lock lock(mutex);
        std::string            text;
        for (const auto& r : records) text += (includeText ? r.full : r.light).dump() + "\n";
        return text;
    }
    void clear() {
        const std::scoped_lock lock(mutex);
        records.clear();
    }
    std::size_t size() const {
        const std::scoped_lock lock(mutex);
        return records.size();
    }

private:
    struct Entry {
        Json light, full;
    };
    mutable std::mutex mutex;
    std::deque<Entry>  records;
    std::size_t        limit;
};

}   // namespace lm::trace
