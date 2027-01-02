// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — core
// Role: Choice of a token from logits, the acceptance rule of multi-token prediction (docs/spec, F.6) and the delivery of a reply.
// Thread: any (pure functions, the caller owns the generator; a Reply belongs to one generation) | Alloc: heap
// LLM: What speculate() returns must be distributed as the target alone; a greedy choice draws no random number

module;
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <random>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>
module lm.engine;
import lm.json;
import lm.kernels;
import lm.settings;
import lm.tokenizer;
import lm.util;

namespace lm::engine {

void Engine::setThreads(unsigned count) {
    kernels::setThreads(count);
}

void Engine::serve(Desk& desk) {
    while (Request* const request = desk.waiting()) {
        desk.taken();
        Stats              stats;
        std::exception_ptr failure;
        try {
            stats = generate(request->messages, request->options, request->onToken);
        }
        catch (...) {
            failure = std::current_exception();
        }
        desk.answered(*request, stats, failure);
    }
}

PromptThreads::PromptThreads(unsigned count) {
    if (count == 0) return;
    before = kernels::threads();
    kernels::setThreads(count);
}
PromptThreads::~PromptThreads() {
    if (before != 0) kernels::setThreads(before);
}

static_assert(settings::maxRowsPerGroup == compute::maxRowsPerGroup);

void apply(const settings::Values& values, LoadOptions& options) {
    const auto boolean = [&](const char* id, bool& out) { out = values.get(id).asBool(out); };
    const auto gib     = [&](const char* id, std::uint64_t& out) {
        if (const auto v = values.get(id); v.isNumber()) out = static_cast<std::uint64_t>(v.asNumber() * static_cast<double>(std::uint64_t{1} << 30));
    };
    if (const auto v = values.get("device"); v.isString()) options.gpu = -1;
    else if (v.isNumber()) options.gpu = static_cast<int>(v.asInt());
    if (const auto v = values.get("deviceApi"); v.isString()) options.deviceApi = compute::apiNamed(v.str());
    options.rowsPerGroup = static_cast<std::uint32_t>(values.get("rowsPerGroup").asInt(options.rowsPerGroup));
    options.threads     = static_cast<unsigned>(values.get("threads").asInt(options.threads));
    options.promptChunk = static_cast<std::size_t>(values.get("promptChunk").asInt(static_cast<std::int64_t>(options.promptChunk)));
    gib("vramGiB", options.vramBudgetBytes);
    // A plan for a short context gives its room to the weights, but a conversation that outgrows the device is many times slower.
    if (const auto v = values.get("contextTokens"); v.isNumber()) options.deviceCachePositions = std::max(static_cast<std::size_t>(v.asInt()), LoadOptions::usualCachePositions);
    gib("expertRamGiB", options.expertArenaBytes);
    if (const auto v = values.get("missingExperts"); v.isString())
        for (std::size_t m = 0; m < std::size(missingExpertsNames); ++m)
            if (v.str() == missingExpertsNames[m]) options.missingExperts = static_cast<MissingExperts>(m);
    if (const auto v = values.get("mtp"); v.isString() && v.str() != "auto") options.drafter = v.str() == "on";
    boolean("prefetch", options.prefetch);
    boolean("packedTrunk", options.packedTrunk);
    boolean("wholeTrunk", options.wholeTrunk);
    if (const auto v = values.get("sixBitTrunk"); v.isString()) options.sixBitTrunk = v.str() == "auto" ? std::nullopt : std::optional(v.str() == "on");
    if (const auto v = values.get("pairedExperts"); v.isString() && v.str() != "auto") options.pairedExperts = v.str() == "on";
    boolean("copyEngines", options.copyEngines);
    boolean("devicePrograms", options.devicePrograms);
    boolean("fp8Emulation", options.trainedQuantization);
    boolean("integerExperts", options.integerExperts);
}

void apply(const settings::Values& values, SamplingOptions& options) {
    options.keptMiB       = static_cast<std::uint32_t>(values.get("keptMiB").asInt(options.keptMiB));
    options.draftTokens   = static_cast<std::uint32_t>(values.get("draftTokens").asInt(options.draftTokens));
    options.draftRepeats  = values.get("draftRepeats").asBool(options.draftRepeats);
    options.repeatTokens  = static_cast<std::uint32_t>(values.get("repeatTokens").asInt(options.repeatTokens));
    options.promptThreads = static_cast<unsigned>(values.get("promptThreads").asInt(options.promptThreads));
}

Json inUse(const LoadOptions& options) {
    const double gib = static_cast<double>(std::uint64_t{1} << 30);
    return Json::object()
        .set("device", options.gpu < 0 ? Json("cpu") : Json(options.gpu))
        .set("deviceApi", std::string(compute::nameOf(options.deviceApi)))
        .set("rowsPerGroup", options.rowsPerGroup)
        .set("threads", options.threads)
        .set("vramGiB", static_cast<double>(options.vramBudgetBytes) / gib)
        .set("expertRamGiB", static_cast<double>(options.expertArenaBytes) / gib)
        .set("missingExperts", missingExpertsNames[static_cast<std::size_t>(options.missingExperts)])
        .set("promptChunk", options.promptChunk)
        .set("mtp", options.drafter ? "on" : "off")
        .set("prefetch", options.prefetch)
        .set("packedTrunk", options.packedTrunk)
        .set("wholeTrunk", options.wholeTrunk)
        .set("sixBitTrunk", !options.sixBitTrunk ? "auto" : *options.sixBitTrunk ? "on" : "off")
        .set("pairedExperts", !options.pairedExperts ? "auto" : *options.pairedExperts ? "on" : "off")
        .set("copyEngines", options.copyEngines)
        .set("devicePrograms", options.devicePrograms)
        .set("fp8Emulation", options.trainedQuantization)
        .set("integerExperts", options.integerExperts);
}

Json inUse(const LoadOptions& options, const Engine& engine) {
    LoadOptions actual = options;
    if (const auto api = engine.description()["backend"].asString(); compute::nameOf(compute::apiNamed(api)) == api) actual.deviceApi = compute::apiNamed(api);
    actual.rowsPerGroup = static_cast<std::uint32_t>(engine.description()["rowsPerGroup"].asInt(actual.rowsPerGroup));
    if (const auto paired = engine.description()["pairedExperts"]; paired.isBool()) actual.pairedExperts = paired.asBool();
    if (const auto copies = engine.description()["copyEngines"]; copies.isBool()) actual.copyEngines = actual.copyEngines && copies.asBool();   // a driver may show them by itself: that is not this setting
    if (const auto whole = engine.description()["wholeTrunk"]; whole.isBool()) actual.wholeTrunk = whole.asBool();
    if (const auto six = engine.description()["sixBitTrunk"]; six.isBool()) actual.sixBitTrunk = six.asBool();
    for (std::size_t m = 0; m < std::size(missingExpertsNames); ++m)
        if (engine.description()["missingExperts"].asString() == missingExpertsNames[m]) actual.missingExperts = static_cast<MissingExperts>(m);
    if (actual.promptChunk == 0) actual.promptChunk = static_cast<std::size_t>(engine.description()["promptChunk"].asInt(static_cast<std::int64_t>(settings::usualPromptChunk)));
    return inUse(actual);
}

double Distribution::probability(std::int32_t token) const {
    for (const auto& [weight, candidate] : candidates)
        if (candidate == token) return weight / total;
    return 0;
}

std::size_t placeOfLargest(std::span<const float> values) {
    if (values.empty() || std::isnan(values.front())) return 0;   // as a search from first to last: nothing is found larger than it
    constexpr std::size_t lanes = 32;
    float                 largest[lanes];
    std::fill_n(largest, lanes, values.front());   // so that a NaN further on is passed over, in every lane
    std::size_t i = 0;
    for (; i + lanes <= values.size(); i += lanes)
        for (std::size_t l = 0; l < lanes; ++l) largest[l] = values[i + l] > largest[l] ? values[i + l] : largest[l];
    float best = *std::max_element(largest, largest + lanes);
    for (; i < values.size(); ++i) best = values[i] > best ? values[i] : best;
    return static_cast<std::size_t>(std::find(values.begin(), values.end(), best) - values.begin());
}

double likelihoodOfBest(std::span<const float> logits) {
    if (logits.empty()) return 0;
    const float           best  = logits[placeOfLargest(logits)];
    constexpr std::size_t lanes = 32;
    // e^(l - best), many at a time: std::exp of a whole vocabulary took as long as a quarter of the drafter's pass. 2^n from the exponent of a
    // float, 2^f for f between -1/2 and 1/2 from a polynomial. From 80 below the best on, and for a NaN, the weight is that of 80, which is
    // nothing: a zero chosen at the end kept GCC from computing several at a time.
    const auto weight = [best](float logit) {
        constexpr float     least = -80.0F, whole = 12582912.0F;   // 1.5 x 2^23: a small number added to it is rounded to a whole one, in its last bits
        const float         below = logit - best > least ? logit - best : least;
        const float         power = below * 1.44269504F;
        const float         moved = power + whole;
        const std::int32_t  n     = std::bit_cast<std::int32_t>(moved) - std::bit_cast<std::int32_t>(whole);
        const float         f     = (power - (moved - whole)) * 0.693147181F;
        const float         part  = 1.0F + f * (1.0F + f * (0.5F + f * (0.166666667F + f * (0.0416666667F + f * (0.00833333333F + f * 0.00138888889F)))));
        return part * std::bit_cast<float>((n + 127) << 23);
    };
    float       sums[lanes]{};
    std::size_t i = 0;
    for (; i + lanes <= logits.size(); i += lanes)
        for (std::size_t l = 0; l < lanes; ++l) sums[l] += weight(logits[i + l]);
    double sum = 0;
    for (; i < logits.size(); ++i) sum += static_cast<double>(weight(logits[i]));
    for (const float s : sums) sum += static_cast<double>(s);
    return 1 / sum;
}

std::optional<float> reachOf(const SamplingOptions& options) {
    if (options.temperature <= 0) return 0.0F;
    if (!(options.minP > 0)) return std::nullopt;
    return std::max(0.0F, -std::log(options.minP) * options.temperature);
}

namespace {

/// `each` calls what it is given with every token that may be drawn and its logit, in increasing order of the tokens.
Distribution drawnFrom(std::int32_t best, float peak, const SamplingOptions& options, const auto& each) {
    Distribution d;
    if (options.temperature <= 0) {
        d.greedy     = true;
        d.candidates = {{1.0F, best}};
        d.total      = 1;
        return d;
    }
    // Candidates within min_p of the most likely token (in probability), then nucleus.
    const float floor = options.minP > 0 ? std::log(options.minP) * options.temperature : -INFINITY;
    each([&](std::int32_t token, float logit) {
        if (logit - peak >= floor) d.candidates.emplace_back(std::exp((logit - peak) / options.temperature), token);
    });
    std::sort(d.candidates.begin(), d.candidates.end(), [](const auto& l, const auto& r) { return l.first > r.first; });
    for (const auto& c : d.candidates) d.total += c.first;
    if (options.topP < 1.0F) {
        double      kept = 0;
        std::size_t keep = 0;
        while (keep < d.candidates.size() && kept < options.topP * d.total) kept += d.candidates[keep++].first;
        d.candidates.resize(std::max<std::size_t>(1, keep));
        d.total = kept;
    }
    return d;
}

}   // namespace

Distribution distribution(const std::vector<float>& logits, const SamplingOptions& options) {
    const std::size_t best = placeOfLargest(logits);
    return drawnFrom(static_cast<std::int32_t>(best), logits[best], options, [&](const auto& take) {
        for (std::size_t i = 0; i < logits.size(); ++i) take(static_cast<std::int32_t>(i), logits[i]);
    });
}

Distribution distribution(std::span<const std::pair<std::int32_t, float>> some, const SamplingOptions& options) {
    const auto best = std::ranges::max_element(some, {}, &std::pair<std::int32_t, float>::second);   // the first of the largest
    return drawnFrom(best->first, best->second, options, [&](const auto& take) {
        for (const auto& [token, logit] : some) take(token, logit);
    });
}

std::int32_t draw(const Distribution& d, std::mt19937_64& random) {
    if (d.greedy) return d.candidates.front().second;
    double left = std::uniform_real_distribution<double>(0.0, d.total)(random);
    for (const auto& c : d.candidates) {
        left -= c.first;
        if (left <= 0) return c.second;
    }
    return d.candidates.back().second;
}

std::vector<std::int32_t> afterRepeat(std::span<const std::int32_t> read, std::int32_t next, std::size_t most, std::size_t vocabulary, std::size_t least) {
    // Measured on four answers of 700 tokens (docs/adr/0145): after four tokens already met, what followed them is right three times out of
    // four, after six or more nine times out of ten.
    constexpr std::size_t enough = 16;
    const std::size_t     n     = read.size();
    std::size_t           same = 0, after = 0;
    for (std::size_t i = n; i-- > 0 && same < enough;) {   // the latest of the longest passages
        if (read[i] != next) continue;
        std::size_t length = 1;
        while (length < enough && length <= i && read[i - length] == read[n - length]) ++length;
        if (length > same) same = length, after = i + 1;
    }
    std::vector<std::int32_t> out;
    if (same == 0 || same < least) return out;
    while (out.size() < std::min(most, least == 0 ? most : same - least + 1)) {
        const std::size_t  i     = after + out.size();   // past what is read, the passage goes on into itself: a row of dashes
        const std::int32_t token = i < n ? read[i] : i == n ? next : out[i - n - 1];
        if (token < 0 || static_cast<std::size_t>(token) >= vocabulary) break;
        out.push_back(token);
    }
    return out;
}

Speculation speculate(std::int32_t drafted, const Distribution& draft, const Distribution& target, std::mt19937_64& random) {
    // Rejection sampling: keep a token drawn from the draft with probability min(1, p / q) ...
    const double p = target.probability(drafted), q = draft.probability(drafted);
    if (p >= q && p > 0) return {true, drafted};
    if (p > 0 && std::uniform_real_distribution<double>(0.0, q)(random) < p) return {true, drafted};
    // ... and otherwise draw from what the target has beyond the draft, max(p - q, 0): together, exactly p.
    std::unordered_map<std::int32_t, double> proposed;
    for (const auto& [weight, token] : draft.candidates) proposed.emplace(token, weight / draft.total);
    Distribution residual;
    residual.greedy = target.greedy;
    for (const auto& [weight, token] : target.candidates) {
        const auto   found = proposed.find(token);
        const double more  = weight / target.total - (found == proposed.end() ? 0.0 : found->second);
        if (more <= 0) continue;
        residual.candidates.emplace_back(static_cast<float>(more), token);
        residual.total += static_cast<float>(more);
    }
    return {false, draw(residual.candidates.empty() ? target : residual, random)};
}

std::uint64_t seedOf(const SamplingOptions& options) {
    return options.seed != 0 ? options.seed : static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
}

Reply::Reply(const Tokenizer& tokenizer, const SamplingOptions& options, Stats& stats, const std::function<bool(const TokenEvent&)>& onToken)
    : tokenizer(tokenizer), options(options), stats(stats), onToken(onToken), thinkBegin(tokenizer.control("[THINK]")), thinkEnd(tokenizer.control("[/THINK]")), start(util::seconds()) {
    stats.stopReason = "length";
}

bool Reply::cancelled() {
    if (!options.cancelled || !options.cancelled()) return false;
    stats.stopReason = "cancelled";
    return true;
}

bool Reply::emit(std::int32_t id) {
    ++stats.generatedTokens;
    close();
    if (options.chosen) options.chosen(id);
    if (id == tokenizer.eos()) {
        stats.stopReason = "eos";
        return false;
    }
    if (id == thinkBegin) reasoning = true;
    else if (id == thinkEnd) reasoning = false;
    else {
        std::string text = tokenizer.piece(id);
        if (!wrote && !text.empty()) {
            wrote = true;
            if (tokenizer.startsWithSpace() && text.front() == ' ') text.erase(0, 1);
        }
        if (onToken && !onToken({id, std::move(text), reasoning})) {
            stats.stopReason = "cancelled";
            return false;
        }
    }
    return stats.generatedTokens < options.maxTokens;
}

void Reply::close() {
    stats.generationSeconds = util::seconds() - start;
}

}   // namespace lm::engine
