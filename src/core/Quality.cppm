// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-26
//
// LocalMind — core
// Role: The quality gates a faster path passes before its speed is compared: what two configurations compute on the same tokens of a frozen workload, against margins the workload declares.
// Thread: the caller's, one engine at a time | Alloc: heap (the logits of the reference, about 256 MiB per prompt of Mistral 5 Nano)
// LLM: The margins and the prompts come from the workload file and from nowhere else: a trial never chooses its own. Both arms are fed the tokens of the reference, so that a position compares two computations of the same thing

module;
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module lm.quality;
import lm.bench;
import lm.engine;
import lm.json;
import lm.settings;
import lm.tokenizer;

export namespace lm::quality {

/// What a change of arithmetic may cost. Divergences are those of Kullback-Leibler from the reference, in nats per position.
struct Margins {
    double      meanDivergence = 0, p99Divergence = 0;
    double      sameChoice     = 1;   // the share of positions where both prefer the same token, at least
    double      lossIncrease   = 0;   // of the loss on what follows a prompt in its source, nats per token
    double      drift          = 0;   // of the mean divergence, from the shortest prompts to the longest
    std::size_t tasksLost      = 0;   // questions the reference answers and the candidate does not, less the reverse
};

struct Prompt {
    std::string               name, family, text;
    std::uint32_t             tokens = 0;     // of the whole prompt, chat format included
    std::vector<std::int32_t> continuation;   // what follows the text in its source
    std::vector<std::int32_t> lead;           // fed before the continuation, and not judged: the format of an answer
    std::string               fingerprint;    // of the ids of the whole prompt; empty: not verified
};
struct Task {
    std::string              name, family, question;
    std::vector<std::string> answers;   // any of them is right
};
struct Workload {
    int                 version = 0;
    std::string         referenceRevision;
    Margins             margins;
    std::uint32_t       maxTokens = 0, taskTokens = 0;
    std::string         effort, taskEffort;
    std::vector<Prompt> prompts;
    std::vector<Task>   tasks;
};
/// Reads a workload (tests/data/quality/workload.json); throws std::invalid_argument when it is not one, or lacks a margin.
Workload parse(const Json& document);

/// FNV-1a of 64 bits over the ids, four bytes each from the lowest, in hexadecimal: the ids of a workload mean nothing to another tokenizer.
std::string fingerprint(std::span<const std::int32_t> ids);

/// Two computations of the logits that follow the same tokens.
struct Position {
    double divergence = 0;                       // from the reference to the candidate
    double largest = 0, rms = 0;                 // of the errors of the logits, each side taken less its mean
    double lossReference = 0, lossCandidate = 0;   // of the token that came next
    bool   sameChoice = false, identical = false;  // the same preferred token; the same bits
};
/// Throws std::invalid_argument when the sizes differ or `next` is not a token. A logit that is not finite gives an infinite divergence.
Position compare(std::span<const float> reference, std::span<const float> candidate, std::int32_t next);

/// What is required of a candidate, by what its settings change.
enum class Policy {
    identical,    // nothing of the arithmetic: the same bits
    sameTokens,   // only the drafter: the same greedy tokens
    margins,      // the order of the sums or the arithmetic: the margins of the workload
};
inline constexpr const char* policyNames[] = {"identical", "sameTokens", "margins"};
Policy policyOf(const settings::Values& reference, const settings::Values& candidate);

/// Whether a reply ends with one of the answers of a task, on the line that announces it.
bool answers(const Task& task, std::string_view reply);

struct Options {
    std::vector<std::string> only;            // names of prompts; empty: all of them. The report lists what is left out
    bool                     tasks = true;
    std::size_t              positions = 128;   // tokens of the answer of the reference that both arms are fed again
};

/// An answer some engine gave to a prompt or a question of the workload, as text: that is all another program tells.
struct Answer {
    std::string   arm, name;                 // who gave it, and the prompt or the question
    std::string   reasoning, content;
    bool          ended = false;             // by itself, not at the limit of tokens
    std::uint32_t promptTokens = 0;          // as its engine counted them; 0: not told
};
/// Reads the "answers" of a file of tools/bench/engine_pairs.py; throws std::invalid_argument when one names nothing of the workload, when they were given to another version of it, or when one ended otherwise than by itself or at the limit of tokens.
std::vector<Answer> parseAnswers(const Json& document, const Workload& workload);

/// The ids of an answer: its marks of reasoning, and the end of sequence when it ended. The last token of one that was cut is left out, as it
/// may be the start of a longer one.
std::vector<std::int32_t> idsOf(const Tokenizer& tokenizer, const Answer& answer);

/// Reads greedy answers again, one token at a time, and tells for each how far its choices are from those of this engine: at a position, the
/// regret is the log probability of the token preferred here less that of the token chosen there, so zero when the two agree. Says nothing of who is
/// right when the judge is not the reference of the arithmetic.
Json judge(const settings::Values& values, const Workload& workload, std::span<const Answer> given, const bench::Loader& load, const bench::Hooks& hooks = {});

/// Runs both arms over the workload, the reference first, and returns the figures of each prompt, the answers and the verdict:
/// "pass", "fail" with the reasons in `failures`, or "incomplete" when something was left out or stopped.
Json compare(const settings::Values& reference, const settings::Values& candidate, const Workload& workload, const bench::Loader& load, const bench::Hooks& hooks = {}, const Options& options = {});

}   // namespace lm::quality

namespace lm::quality {

namespace {

    /// Sums of the figures of some positions.
    struct Summary {
        std::vector<double> divergences;
        double              largest = 0, squares = 0, lossReference = 0, lossCandidate = 0;
        std::size_t         same = 0, identical = 0;

        void add(const Position& p) {
            divergences.push_back(p.divergence);
            largest = std::max(largest, p.largest);
            squares += p.rms * p.rms;
            lossReference += p.lossReference, lossCandidate += p.lossCandidate;
            same += p.sameChoice ? 1 : 0, identical += p.identical ? 1 : 0;
        }
        void add(const Summary& other) {
            divergences.insert(divergences.end(), other.divergences.begin(), other.divergences.end());
            largest = std::max(largest, other.largest);
            squares += other.squares, lossReference += other.lossReference, lossCandidate += other.lossCandidate;
            same += other.same, identical += other.identical;
        }
        std::size_t count() const { return divergences.size(); }
        double      over(double sum) const { return count() > 0 ? sum / static_cast<double>(count()) : 0; }
        double      mean() const {
            double sum = 0;
            for (const double d : divergences) sum += d;
            return over(sum);
        }
        double p99() const { return bench::percentile(divergences, 0.99); }
        double choice() const { return count() > 0 ? static_cast<double>(same) / static_cast<double>(count()) : 1; }
        double lossIncrease() const { return over(lossCandidate - lossReference); }
        Json   toJson() const {
            const auto finite = [](double value) { return std::isfinite(value) ? Json(value) : Json("infinite"); };   // JSON has no infinity
            return Json::object()
                .set("positions", static_cast<std::uint64_t>(count()))
                .set("identicalPositions", static_cast<std::uint64_t>(identical))
                .set("meanDivergence", finite(mean()))
                .set("p99Divergence", finite(p99()))
                .set("maxDivergence", finite(count() > 0 ? std::ranges::max(divergences) : 0))
                .set("sameChoice", choice())
                .set("logitRms", finite(std::sqrt(over(squares))))
                .set("logitMaxError", finite(largest))
                .set("lossReference", finite(over(lossReference)))
                .set("lossCandidate", finite(over(lossCandidate)));
        }
    };

    struct Reply {
        std::vector<std::int32_t> ids;      // all of them, marks of the reasoning and end of sequence included
        std::string               text;     // without the reasoning
        bool                      stopped = false;
        std::uint32_t             promptTokens = 0;
        std::uint64_t             drafted = 0, accepted = 0;
    };

    Reply ask(engine::Engine& engine, const settings::Values& values, const std::string& question, std::uint32_t tokens, const std::string& effort, const bench::Hooks& hooks) {
        engine::SamplingOptions sampling;
        engine::apply(values, sampling);
        sampling.temperature     = 0;
        sampling.maxTokens       = tokens;
        sampling.reasoningEffort = effort;
        sampling.cancelled       = hooks.cancelled;
        Reply out;
        sampling.chosen  = [&](std::int32_t id) { out.ids.push_back(id); };
        const auto stats = engine.generate({{"user", question, {}, {}}}, sampling, [&](const engine::TokenEvent& event) {
            if (!event.reasoning) out.text += event.text;
            return true;
        });
        out.stopped      = stats.stopReason == "cancelled";
        out.promptTokens = stats.promptTokens;
        out.drafted = stats.draftedTokens, out.accepted = stats.acceptedTokens;
        return out;
    }

    /// What one arm did of the workload.
    struct Arm {
        Json               inUse, description;
        std::vector<Reply> replies, tasks;     // of the prompts, then of the questions
        std::vector<bool>  right;
        std::uint64_t      drafted = 0, accepted = 0;
        bool               restored = true;    // a prompt answered again from its checkpoint gave the same tokens
        Json toJson(const settings::Values& values) const {
            return Json::object()
                .set("settings", values.toJson())
                .set("inUse", inUse)
                .set("engine", description)
                .set("restored", restored)
                .set("draftedTokens", drafted)
                .set("acceptedTokens", accepted)
                .set("tasksRight", static_cast<std::uint64_t>(std::ranges::count(right, true)));
        }
    };

}   // namespace

/// Of the whole file of versions 1 and 2, as this program writes them back.
constexpr std::string_view frozenVersions[] = {"9aab7ac800b12b6a", "0542239edd10ae17"};

std::string fingerprint(std::span<const std::int32_t> ids) {
    std::uint64_t hash = 0xcbf29ce484222325;
    for (const std::int32_t id : ids)
        for (int byte = 0; byte < 4; ++byte) hash = (hash ^ ((static_cast<std::uint32_t>(id) >> (8 * byte)) & 255U)) * 0x100000001b3;
    std::string out;
    for (int digit = 15; digit >= 0; --digit) out += "0123456789abcdef"[(hash >> (4 * digit)) & 15U];
    return out;
}

Workload parse(const Json& document) {
    if (document["format"].asString() != "localmind.quality" || !document["version"].isNumber()) throw std::invalid_argument("this is not a workload of the quality gates");
    const auto number = [](const Json& from, const char* name) {
        const Json& value = from[name];
        if (!value.isNumber() || !std::isfinite(value.asNumber()) || value.asNumber() < 0) throw std::invalid_argument(std::string("the workload has no ") + name);
        return value.asNumber();
    };
    Workload    out;
    const Json& margins   = document["margins"];
    const Json& decoding  = document["decoding"];
    out.version           = static_cast<int>(document["version"].asInt());
    out.referenceRevision = document["referenceRevision"].asString();
    out.margins           = {number(margins, "meanDivergence"), number(margins, "p99Divergence"), number(margins, "sameChoice"), number(margins, "lossIncrease"), number(margins, "drift"),
                             static_cast<std::size_t>(number(margins, "tasksLost"))};
    if (number(decoding, "temperature") != 0) throw std::invalid_argument("the gates compare greedy answers: the workload asks for another temperature");
    out.maxTokens  = static_cast<std::uint32_t>(number(decoding, "maxTokens"));
    out.taskTokens = static_cast<std::uint32_t>(number(decoding, "taskTokens"));
    out.effort     = decoding["reasoningEffort"].asString();
    out.taskEffort = decoding["taskReasoningEffort"].asString();
    for (const auto& p : document["prompts"].items()) {
        Prompt prompt{p["name"].asString(), p["family"].asString(), p["text"].asString(), static_cast<std::uint32_t>(number(p, "tokens")), {}, {}, p["fingerprint"].asString()};
        for (const auto& id : p["lead"].items()) prompt.lead.push_back(static_cast<std::int32_t>(id.asInt()));
        for (const auto& id : p["continuation"].items()) prompt.continuation.push_back(static_cast<std::int32_t>(id.asInt()));
        if (prompt.name.empty() || prompt.text.empty()) throw std::invalid_argument("a prompt of the workload has no name or no text");
        out.prompts.push_back(std::move(prompt));
    }
    for (const auto& t : document["tasks"].items()) {
        Task task{t["name"].asString(), t["family"].asString(), t["question"].asString(), {}};
        for (const auto& answer : t["answers"].items()) task.answers.push_back(answer.asString());
        if (task.question.empty() || task.answers.empty()) throw std::invalid_argument("a question of the workload has no text or no answer");
        out.tasks.push_back(std::move(task));
    }
    if (out.prompts.empty()) throw std::invalid_argument("the workload has no prompt");
    // A file that says it is a frozen version is that version, whole: a prompt, a question or a margin less is another workload.
    if (out.version < 1 || out.version > static_cast<int>(std::size(frozenVersions))) throw std::invalid_argument("this LocalMind does not know version " + std::to_string(out.version) + " of the frozen workload");
    const std::string text = document.dump();
    std::vector<std::int32_t> bytes;
    for (const char c : text) bytes.push_back(static_cast<unsigned char>(c));   // `char` has no sign on some processors
    const std::string seen = fingerprint(bytes);
    if (seen != frozenVersions[out.version - 1]) throw std::invalid_argument("this is not version " + std::to_string(out.version) + " of the frozen workload: its content is " + seen);
    return out;
}

Position compare(std::span<const float> reference, std::span<const float> candidate, std::int32_t next) {
    if (reference.empty() || reference.size() != candidate.size()) throw std::invalid_argument("two sets of logits of different sizes");
    if (next < 0 || static_cast<std::size_t>(next) >= reference.size()) throw std::invalid_argument("the next token is not one of the vocabulary");
    Position   out;
    const auto finite = [](std::span<const float> values) { return std::ranges::all_of(values, [](float v) { return std::isfinite(v); }); };
    out.identical     = std::ranges::equal(reference, candidate, [](float a, float b) { return a == b && std::signbit(a) == std::signbit(b); });
    if (!finite(reference) || !finite(candidate)) {
        out.divergence = out.largest = out.rms = out.lossCandidate = std::numeric_limits<double>::infinity();
        out.identical = false;
        return out;
    }
    struct Side {
        std::size_t best;
        double      logSum, mean;   // log of the sum of the exponentials
    };
    const auto side = [](std::span<const float> values) {
        const auto   best = static_cast<std::size_t>(std::ranges::max_element(values) - values.begin());
        const double top  = values[best];
        double       sum = 0, total = 0;
        for (const float v : values) sum += std::exp(static_cast<double>(v) - top), total += v;
        return Side{best, top + std::log(sum), total / static_cast<double>(values.size())};
    };
    const Side a = side(reference), b = side(candidate);
    double     squares = 0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        const double p = reference[i] - a.logSum, q = candidate[i] - b.logSum;   // log probabilities
        out.divergence += std::exp(p) * (p - q);
        const double error = std::abs((candidate[i] - b.mean) - (reference[i] - a.mean));   // a constant added to all changes nothing
        out.largest        = std::max(out.largest, error);
        squares += error * error;
    }
    out.divergence    = std::max(out.divergence, 0.0);   // the rounding of equal distributions
    out.rms           = std::sqrt(squares / static_cast<double>(reference.size()));
    out.lossReference = a.logSum - reference[static_cast<std::size_t>(next)];
    out.lossCandidate = b.logSum - candidate[static_cast<std::size_t>(next)];
    out.sameChoice    = a.best == b.best;
    return out;
}

Policy policyOf(const settings::Values& reference, const settings::Values& candidate) {
    bool changed = false, onlyDrafter = true;   // of the settings that are not declared exact
    for (const auto& setting : settings::all()) {
        const std::string id(setting.id);
        if (reference.get(id).dump() == candidate.get(id).dump() || setting.results == settings::Results::identical) continue;
        changed     = true;
        onlyDrafter = onlyDrafter && (id == "mtp" || id == "draftTokens" || id == "draftRepeats" || id == "repeatTokens");
    }
    return !changed ? Policy::identical : onlyDrafter ? Policy::sameTokens : Policy::margins;
}

bool answers(const Task& task, std::string_view reply) {
    const auto lower = [](std::string_view text) {
        std::string out;
        for (const char c : text)
            if (std::string_view("*`\"'$").find(c) == std::string_view::npos) out += c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
        for (const std::string_view mark : {"«", "»", "\u00a0", "\u202f", "“", "”"})
            for (std::size_t at = 0; (at = out.find(mark, at)) != std::string::npos;) out.replace(at, mark.size(), " ");
        // The capitals of French beyond ASCII: À to Þ, but for the multiplication sign, and Œ.
        for (std::size_t i = 0; i + 1 < out.size(); ++i) {
            const auto lead = static_cast<unsigned char>(out[i]), next = static_cast<unsigned char>(out[i + 1]);
            if (lead == 0xC3 && next >= 0x80 && next <= 0x9E && next != 0x97) out[i + 1] = static_cast<char>(next + 0x20);
            else if (lead == 0xC5 && next == 0x92) out[i + 1] = static_cast<char>(0x93);
        }
        const auto first = out.find_first_not_of(" \t\r");
        return first == std::string::npos ? std::string() : out.substr(first);
    };
    // The last line, which has to announce the answer, whatever surrounds it: "**Réponse : 265 minutes.**" What comes after an answer could take it back.
    std::string line;
    for (std::size_t at = 0; at <= reply.size();) {
        const std::size_t end  = std::min(reply.find('\n', at), reply.size());
        auto              here = lower(reply.substr(at, end - at));
        if (!here.empty()) line = std::move(here);
        at = end + 1;
    }
    const auto colon = line.find(':');
    if (colon == std::string::npos || !(line.contains("ponse") || line.contains("nswer"))) return false;
    const std::string given  = lower(std::string_view(line).substr(colon + 1));
    const auto        digit  = [](char c) { return c >= '0' && c <= '9'; };
    const auto        letter = [](char c) { return (c >= 'a' && c <= 'z') || static_cast<unsigned char>(c) >= 0x80 || c == '_'; };
    return std::ranges::any_of(task.answers, [&](const std::string& answer) {
        const std::string wanted = lower(answer);
        if (wanted.empty() || !given.starts_with(wanted)) return false;
        // The whole answer: not the start of a longer word or number.
        const std::string_view rest = std::string_view(given).substr(wanted.size());
        const auto             at   = [&](std::size_t i) { return i < rest.size() ? rest[i] : ' '; };
        if (digit(at(0)) || letter(at(0))) return false;
        if (std::string_view(".,-/").contains(at(0)) && (digit(at(1)) || letter(at(1)))) return false;
        // Nor one of several, nor one taken back: the unit of a number may follow, and nothing else.
        constexpr std::string_view units[] = {"€", "euro", "euros", "minute", "minutes", "min", "hour", "hours", "h", "gram", "grams", "g", "litre", "litres", "liter", "liters", "l", "fois", "time", "times", "chaussettes", "socks"};
        bool                       unit    = false;
        for (std::size_t from = 0; from < rest.size();) {
            if (!letter(rest[from])) {
                if (!std::string_view(" .)\t\r").contains(rest[from])) return false;
                ++from;
                continue;
            }
            std::size_t end = from;
            while (end < rest.size() && letter(rest[end])) ++end;
            if (unit || !digit(wanted.front()) || !std::ranges::contains(units, rest.substr(from, end - from))) return false;
            unit = true;
            from = end;
        }
        return true;
    });
}

std::vector<Answer> parseAnswers(const Json& document, const Workload& workload) {
    if (document["workloadVersion"].asInt(-1) != workload.version) throw std::invalid_argument("these answers are to another workload");
    std::vector<Answer> out;
    for (const auto& a : document["answers"].items()) {
        Answer answer{a["arm"].asString(), a["name"].asString(), a["reasoning"].asString(), a["content"].asString(), a["finish"].asString() == "stop", static_cast<std::uint32_t>(a["promptTokens"].asInt(0))};
        if (std::ranges::find(workload.prompts, answer.name, &Prompt::name) == workload.prompts.end() && std::ranges::find(workload.tasks, answer.name, &Task::name) == workload.tasks.end())
            throw std::invalid_argument("the workload has nothing named " + answer.name);
        if (!answer.ended && a["finish"].asString() != "length") throw std::invalid_argument(answer.arm + " did not finish its answer to " + answer.name);
        out.push_back(std::move(answer));
    }
    if (out.empty()) throw std::invalid_argument("there is no answer to judge");
    return out;
}

std::vector<std::int32_t> idsOf(const Tokenizer& tokenizer, const Answer& answer) {
    std::vector<std::int32_t> ids;
    const auto                add = [&](const std::string& text) {
        const auto more = tokenizer.encode(text);
        ids.insert(ids.end(), more.begin(), more.end());
    };
    if (!answer.reasoning.empty()) {
        ids.push_back(tokenizer.control("[THINK]"));
        add(answer.reasoning);
        if (!answer.content.empty() || answer.ended) ids.push_back(tokenizer.control("[/THINK]"));
    }
    add(answer.content);
    if (answer.ended) ids.push_back(tokenizer.eos());
    else if (!ids.empty()) ids.pop_back();
    return ids;
}

Json judge(const settings::Values& values, const Workload& workload, std::span<const Answer> given, const bench::Loader& load, const bench::Hooks& hooks) {
    struct Question {
        std::string   name, text, effort;
        const Prompt* prompt = nullptr;
        const Task*   task   = nullptr;
    };
    std::vector<Question> questions;
    for (const auto& p : workload.prompts) questions.push_back({p.name, p.text, workload.effort, &p, nullptr});
    for (const auto& t : workload.tasks) questions.push_back({t.name, t.question, workload.taskEffort, nullptr, &t});
    bool       stopped = false;
    const auto over    = [&] { return stopped = stopped || (hooks.cancelled && hooks.cancelled()); };
    const auto tell    = [&](std::size_t done, const std::string& what) {
        if (hooks.progress) hooks.progress(static_cast<double>(done) / static_cast<double>(given.size()), what);
    };
    tell(0, "loading the model");
    bench::Loaded current = load(values);
    auto&         engine  = *current.engine;
    engine.setThreads(static_cast<unsigned>(values.get("threads").asInt(0)));
    engine.setPromptChunk(static_cast<std::size_t>(values.get("promptChunk").asInt(static_cast<std::int64_t>(settings::defaultPromptChunk))));
    engine.restartCaches();

    Json        texts = Json::array();
    std::size_t done  = 0;
    for (const auto& question : questions) {
        std::vector<std::pair<std::vector<std::int32_t>, Json>> seen;   // engines that agree give the same answer: it is read once
        bool                                                    first = true;
        for (const Answer& answer : given) {
            if (answer.name != question.name) continue;
            if (over()) break;
            tell(done++, question.name + ": " + answer.arm);
            const auto ids   = idsOf(engine.tokenizer(), answer);
            const auto known = std::ranges::find(seen, ids, &std::pair<std::vector<std::int32_t>, Json>::first);
            Json       figures;
            if (known != seen.end()) figures = known->second;
            else {
                if (std::exchange(first, false)) {
                    if (question.prompt != nullptr && !question.prompt->fingerprint.empty() &&
                        fingerprint(engine.tokenizer().encodeChat({{"user", question.text, {}, {}}}, question.effort)) != question.prompt->fingerprint)
                        throw std::runtime_error(question.name + " has other tokens for this model: the workload is for another tokenizer");
                    engine.reset();
                }
                const auto read = ask(engine, values, question.text, 0, question.effort, hooks);   // from the checkpoint, but for the first
                stopped         = stopped || read.stopped;
                double      regret = 0, loss = 0, worst = 0;
                std::size_t same = 0;
                for (std::size_t i = 0; i < ids.size() && !over(); ++i) {
                    const auto logits = i == 0 ? engine.lastLogits() : std::span<const float>(*engine.forward(ids[i - 1], true));
                    if (logits.empty()) throw std::runtime_error("this engine does not give the logits that follow a prompt");
                    if (!std::ranges::all_of(logits, [](float v) { return std::isfinite(v); })) throw std::runtime_error("the judge has logits that are not numbers");
                    const double top = std::ranges::max(logits), here = top - logits[static_cast<std::size_t>(ids[i])];
                    double       sum = 0;
                    for (const float v : logits) sum += std::exp(static_cast<double>(v) - top);
                    regret += here, worst = std::max(worst, here), loss += here + std::log(sum);
                    same += here == 0 ? 1 : 0;
                }
                if (stopped) break;
                figures = Json::object()
                              .set("tokens", static_cast<std::uint64_t>(ids.size()))
                              .set("sameChoice", static_cast<std::uint64_t>(same))
                              .set("regret", regret)
                              .set("worstRegret", worst)
                              .set("loss", loss)
                              .set("promptTokens", read.promptTokens);
                seen.emplace_back(ids, figures);
            }
            figures.set("arm", answer.arm).set("name", answer.name).set("kind", question.task != nullptr ? "question" : "prompt").set("samePrompt", answer.promptTokens == 0 || answer.promptTokens == figures["promptTokens"].asInt());
            if (question.task != nullptr) figures.set("right", answers(*question.task, answer.content));
            texts.push(std::move(figures));
        }
    }
    return Json::object()
        .set("format", "localmind.judged-answers")
        .set("workload", Json::object().set("version", workload.version).set("referenceRevision", workload.referenceRevision))
        .set("judge", Json::object().set("settings", values.toJson()).set("inUse", current.inUse).set("engine", engine.description()))
        .set("texts", std::move(texts))
        .set("cancelled", stopped);
}

Json compare(const settings::Values& reference, const settings::Values& candidate, const Workload& workload, const bench::Loader& load, const bench::Hooks& hooks, const Options& options) {
    std::vector<const Prompt*> prompts;
    Json                       excluded = Json::array();
    for (const auto& name : options.only)
        if (std::ranges::find(workload.prompts, name, &Prompt::name) == workload.prompts.end()) throw std::invalid_argument("the workload has no prompt named " + name);
    for (const auto& prompt : workload.prompts)
        if (options.only.empty() || std::ranges::find(options.only, prompt.name) != options.only.end()) prompts.push_back(&prompt);
        else excluded.push(prompt.name);
    const std::size_t questions = options.tasks ? workload.tasks.size() : 0;
    // What a workload lacks is not measured either: no figure must not pass for a good one.
    if (questions < workload.tasks.size() || workload.tasks.empty() || workload.taskTokens == 0) excluded.push("tasks");
    for (const auto* prompt : prompts) {
        if (prompt->continuation.empty()) excluded.push(prompt->name + ": source");
        if (workload.maxTokens == 0 || options.positions < std::min<std::size_t>(workload.maxTokens, Options{}.positions)) excluded.push(prompt->name + ": answer");
    }

    const settings::Values* const values[2] = {&reference, &candidate};
    Arm                           arms[2];
    struct Fed {
        std::vector<std::int32_t> ids;
        std::size_t               lead = 0;   // the first of them, which nobody chose
        std::vector<float>        logits;     // of the reference, position after position
    };
    std::vector<Fed>     answersFed(prompts.size()), sourcesFed(prompts.size());
    std::vector<Summary> onAnswers(prompts.size()), onSources(prompts.size());
    const std::size_t    each = 2 * (prompts.size() + questions);
    std::size_t          done = 0;
    bool                 stopped = false;
    const auto           over    = [&] { return stopped = stopped || (hooks.cancelled && hooks.cancelled()); };

    for (std::size_t a = 0; a < 2 && !over(); ++a) {
        const std::string who  = a == 0 ? "reference: " : "candidate: ";
        const auto        tell = [&](const std::string& what) {
            if (hooks.progress) hooks.progress(static_cast<double>(done) / static_cast<double>(each), who + what);
        };
        tell("loading the model");
        Arm&          arm     = arms[a];
        bench::Loaded current = load(*values[a]);
        auto&         engine  = *current.engine;
        engine.setThreads(static_cast<unsigned>(values[a]->get("threads").asInt(0)));
        engine.setPromptChunk(static_cast<std::size_t>(values[a]->get("promptChunk").asInt(static_cast<std::int64_t>(settings::defaultPromptChunk))));
        engine.restartCaches();
        arm.inUse       = current.inUse;
        arm.description = engine.description();

        /// Reads the prompt again (from its checkpoint) and then `ids`, one by one. The logits after the prompt judge the first of them; those
        /// after the last are not looked at, as nothing follows.
        const auto feed = [&](const Prompt& prompt, Fed& fed, Summary& summary) {
            if (ask(engine, *values[a], prompt.text, 0, workload.effort, hooks).stopped) stopped = true;
            for (std::size_t i = 0; i < fed.ids.size() && !over(); ++i) {   // the logits that judge token i
                const auto logits = i == 0 ? engine.lastLogits() : std::span<const float>(*engine.forward(fed.ids[i - 1], true));
                if (logits.empty()) throw std::runtime_error("this engine does not give the logits that follow a prompt");
                if (i < fed.lead) continue;
                if (a == 0) fed.logits.insert(fed.logits.end(), logits.begin(), logits.end());
                else summary.add(compare(std::span(fed.logits).subspan((i - fed.lead) * logits.size(), logits.size()), logits, fed.ids[i]));
            }
        };
        for (std::size_t p = 0; p < prompts.size() && !over(); ++p, ++done) {
            const Prompt& prompt = *prompts[p];
            tell(prompt.name);
            if (!prompt.fingerprint.empty() && fingerprint(engine.tokenizer().encodeChat({{"user", prompt.text, {}, {}}}, workload.effort)) != prompt.fingerprint)
                throw std::runtime_error(prompt.name + " has other tokens for this model: the workload is for another tokenizer");
            engine.reset();
            auto reply = ask(engine, *values[a], prompt.text, workload.maxTokens, workload.effort, hooks);
            if (reply.stopped) stopped = true;
            if (stopped) break;
            if (prompt.tokens != 0 && reply.promptTokens != prompt.tokens)
                throw std::runtime_error(prompt.name + " has " + std::to_string(reply.promptTokens) + " tokens for this model, not " + std::to_string(prompt.tokens) + ": the workload is for another tokenizer");
            arm.drafted += reply.drafted, arm.accepted += reply.accepted;
            const std::uint32_t wanted = std::min<std::uint32_t>(workload.maxTokens, 64);
            const auto          again  = ask(engine, *values[a], prompt.text, wanted, workload.effort, hooks);
            arm.restored = arm.restored && again.ids.size() == std::min<std::size_t>(reply.ids.size(), wanted) && std::equal(again.ids.begin(), again.ids.end(), reply.ids.begin());
            if (a == 0) {
                answersFed[p].ids.assign(reply.ids.begin(), reply.ids.begin() + static_cast<std::ptrdiff_t>(std::min(reply.ids.size(), options.positions)));
                sourcesFed[p].ids  = prompt.lead;
                sourcesFed[p].lead = prompt.lead.size();
                sourcesFed[p].ids.insert(sourcesFed[p].ids.end(), prompt.continuation.begin(), prompt.continuation.end());
            }
            feed(prompt, answersFed[p], onAnswers[p]);
            feed(prompt, sourcesFed[p], onSources[p]);
            if (a == 1) answersFed[p].logits = {}, sourcesFed[p].logits = {};
            arm.replies.push_back(std::move(reply));
        }
        for (std::size_t t = 0; t < questions && !over(); ++t, ++done) {
            const Task& task = workload.tasks[t];
            tell(task.name);
            engine.reset();
            auto reply = ask(engine, *values[a], task.question, workload.taskTokens, workload.taskEffort, hooks);
            if (reply.stopped) stopped = true;
            if (stopped) break;
            arm.drafted += reply.drafted, arm.accepted += reply.accepted;
            arm.right.push_back(answers(task, reply.text));
            arm.tasks.push_back(std::move(reply));
        }
    }

    const Policy             policy = policyOf(reference, candidate);
    const Margins&           limits = workload.margins;
    std::vector<std::string> failures;
    const auto               require = [&](bool holds, const std::string& otherwise) {
        if (!holds) failures.push_back(otherwise);
    };

    Summary                          all, sources;
    std::map<std::uint32_t, Summary> byLength;
    Json                             described = Json::array(), divergences = Json::array();
    bool                             sameAnswers = true;
    const std::size_t                compared = std::min(arms[0].replies.size(), arms[1].replies.size());
    const auto                       leave    = [&](const std::string& name, const Reply& a, const Reply& b) {
        const auto [here, there] = std::ranges::mismatch(a.ids, b.ids);
        if (here == a.ids.end() && there == b.ids.end()) return;
        sameAnswers = false;
        divergences.push(Json::object().set("name", name).set("token", static_cast<std::uint64_t>(here - a.ids.begin())));
    };
    for (std::size_t p = 0; p < compared; ++p) {
        all.add(onAnswers[p]), all.add(onSources[p]), sources.add(onSources[p]);
        byLength[prompts[p]->tokens].add(onAnswers[p]), byLength[prompts[p]->tokens].add(onSources[p]);
        leave(prompts[p]->name, arms[0].replies[p], arms[1].replies[p]);
        described.push(Json::object()
                           .set("name", prompts[p]->name)
                           .set("family", prompts[p]->family)
                           .set("tokens", prompts[p]->tokens)
                           .set("onReferenceAnswer", onAnswers[p].toJson())
                           .set("onSource", onSources[p].toJson()));
    }
    Json        tasks = Json::array();
    std::size_t lost = 0, won = 0;
    for (std::size_t t = 0; t < std::min(arms[0].right.size(), arms[1].right.size()); ++t) {
        lost += arms[0].right[t] && !arms[1].right[t] ? 1 : 0, won += !arms[0].right[t] && arms[1].right[t] ? 1 : 0;
        leave(workload.tasks[t].name, arms[0].tasks[t], arms[1].tasks[t]);
        tasks.push(Json::object().set("name", workload.tasks[t].name).set("reference", static_cast<bool>(arms[0].right[t])).set("candidate", static_cast<bool>(arms[1].right[t])));
    }
    for (std::size_t p = 0; p < compared; ++p)
        if (arms[0].replies[p].ids.empty() && workload.maxTokens > 0 && options.positions >= std::min<std::size_t>(workload.maxTokens, Options{}.positions)) excluded.push(prompts[p]->name + ": answer");
    if (policy == Policy::margins && byLength.size() < 2) excluded.push("drift");
    const double drift = byLength.size() > 1 ? byLength.rbegin()->second.mean() - byLength.begin()->second.mean() : 0;

    switch (policy) {
    case Policy::identical:
        require(all.identical == all.count(), "the logits do not have the bits of the reference");
        require(sameAnswers, "the answers are not those of the reference");
        break;
    case Policy::sameTokens:
        require(sameAnswers, "the drafter changes the greedy answers");
        require(std::isfinite(all.mean()), "some logits are not numbers");   // equal answers do not make up for them
        break;
    case Policy::margins:
        // Written so that a figure that is not a number fails.
        require(all.mean() <= limits.meanDivergence, "the mean divergence is above its margin");
        require(all.p99() <= limits.p99Divergence, "the 99th percentile of the divergence is above its margin");
        require(all.choice() >= limits.sameChoice, "the preferred token changes more often than its margin allows");
        require(sources.lossIncrease() <= limits.lossIncrease, "the loss on the held-out texts grows more than its margin allows");
        require(drift <= limits.drift, "the divergence grows with the length of the context more than its margin allows");
        require(lost <= won + limits.tasksLost, "the candidate answers fewer questions than its margin allows");
        break;
    }
    if (policy == Policy::margins) require(!arms[0].restored || arms[1].restored, "a prompt answered again from its checkpoint gives other tokens");
    else require(arms[0].restored && arms[1].restored, "a prompt answered again from its checkpoint gives other tokens");

    const bool partial = stopped || excluded.size() > 0;
    Json       reasons = Json::array();
    for (auto& failure : failures) reasons.push(std::move(failure));
    return Json::object()
        .set("workload", Json::object().set("version", workload.version).set("referenceRevision", workload.referenceRevision))
        .set("policy", policyNames[static_cast<std::size_t>(policy)])
        .set("margins", Json::object()
                            .set("meanDivergence", limits.meanDivergence)
                            .set("p99Divergence", limits.p99Divergence)
                            .set("sameChoice", limits.sameChoice)
                            .set("lossIncrease", limits.lossIncrease)
                            .set("drift", limits.drift)
                            .set("tasksLost", static_cast<std::uint64_t>(limits.tasksLost)))
        .set("reference", arms[0].toJson(reference))
        .set("candidate", arms[1].toJson(candidate))
        .set("prompts", std::move(described))
        .set("overall", all.toJson())
        .set("lossIncrease", std::isfinite(sources.lossIncrease()) ? Json(sources.lossIncrease()) : Json("infinite"))
        .set("drift", std::isfinite(drift) ? Json(drift) : Json("infinite"))
        .set("tasks", std::move(tasks))
        .set("tasksLost", static_cast<std::uint64_t>(lost))
        .set("tasksWon", static_cast<std::uint64_t>(won))
        // Only a candidate that writes the same thing may be compared for speed as the same work done faster.
        .set("sameAnswers", compared > 0 && sameAnswers && !partial)
        .set("divergences", std::move(divergences))
        .set("excluded", std::move(excluded))
        .set("cancelled", stopped)
        .set("failures", std::move(reasons))
        .set("verdict", !failures.empty() ? "fail" : partial ? "incomplete" : "pass");
}

}   // namespace lm::quality
