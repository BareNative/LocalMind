// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — core
// Role: Choice of a token from logits, the acceptance rule of multi-token prediction (docs/spec, F.6) and the delivery of a reply.
// Thread: any (pure functions, the caller owns the generator; a Reply belongs to one generation) | Alloc: heap
// LLM: What speculate() returns must be distributed as the target alone; a greedy choice draws no random number

module;
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>
module lm.engine;
import lm.tokenizer;
import lm.util;

namespace lm::engine {

double Distribution::probability(std::int32_t token) const {
    for (const auto& [weight, candidate] : candidates)
        if (candidate == token) return weight / total;
    return 0;
}

Distribution distribution(const std::vector<float>& logits, const SamplingOptions& options) {
    Distribution d;
    const auto   best = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    if (options.temperature <= 0) {
        d.greedy     = true;
        d.candidates = {{1.0F, best}};
        d.total      = 1;
        return d;
    }
    const float peak = logits[static_cast<std::size_t>(best)];
    // Candidates within min_p of the most likely token (in probability), then nucleus.
    const float floor = options.minP > 0 ? std::log(options.minP) * options.temperature : -INFINITY;
    for (std::size_t i = 0; i < logits.size(); ++i)
        if (logits[i] - peak >= floor) d.candidates.emplace_back(std::exp((logits[i] - peak) / options.temperature), static_cast<std::int32_t>(i));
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

std::int32_t draw(const Distribution& d, std::mt19937_64& random) {
    if (d.greedy) return d.candidates.front().second;
    double left = std::uniform_real_distribution<double>(0.0, d.total)(random);
    for (const auto& c : d.candidates) {
        left -= c.first;
        if (left <= 0) return c.second;
    }
    return d.candidates.back().second;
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
