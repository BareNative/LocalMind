// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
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
#include <functional>
#include <string>
#include <utility>
#include <vector>
export module lm.trace;
import lm.engine;
import lm.json;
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
class Recorder {
public:
    using Clock = std::function<double()>;   // seconds, from any origin, never going back

    Recorder(std::string requestId, std::uint32_t maxTokens, Clock clock = {}) : id(std::move(requestId)), limit(maxTokens), clock(clock ? std::move(clock) : Clock(steady)) {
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
        ++segments.back().tokens;
        ++generated;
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
        close(t);
        closed = true;
        events.push_back(statsEvent(t));
        events.push_back(Json::object().set("type", "phase").set("requestId", id).set("phase", "done").set("t", t).set("stopReason", stats.stopReason));
        return events;
    }

    const std::vector<Segment>& timeline() const { return segments; }
    const std::string&          requestId() const { return id; }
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

    Json statsEvent(double t) {
        lastStats = t;
        const double share = limit > 0 ? static_cast<double>(generated) / limit : 0;
        Json         event = Json::object();
        event.set("type", "stats").set("requestId", id).set("t", t).set("phase", name(current));
        event.set("generatedTokens", generated).set("reasoningTokens", reasoningTokens).set("answerTokens", answerTokens).set("toolTokens", toolTokens).set("maxTokens", limit);
        event.set("budgetShare", share).set("reasoningSeconds", reasoningSeconds());
        event.set("budgetWarning", current == Phase::reasoning && share >= budgetWarningShare);
        return event;
    }

    std::string          id;
    std::uint32_t        limit;
    Clock                clock;
    double               origin = 0, lastStats = 0, reasoned = 0;   // reasoned: seconds of the reasoning stretches already closed
    bool                 began = false, closed = false;
    Phase                current = Phase::prompt;
    std::vector<Segment> segments;
    std::uint32_t        generated = 0, reasoningTokens = 0, answerTokens = 0, toolTokens = 0;
    std::int32_t         callsId = -2;
};

}   // namespace lm::trace
