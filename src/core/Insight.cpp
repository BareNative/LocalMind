// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-24
//
// LocalMind — core
// Role: Implementation of lm.insight.
// Thread: any | Alloc: heap
// LLM: In a unit of its own: GCC 16 refuses to import the instantiations these bodies would leave in the interface

module;
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <span>
#include <utility>
#include <vector>
module lm.insight;

namespace lm::insight {

void Probe::open(const Shape& of) {
    const std::scoped_lock lock(mutex);
    form = of;
    kept.clear();
    ++openings;
    complete = begun;
}

void Probe::begin(std::uint64_t position, std::size_t count) {
    const std::scoped_lock lock(mutex);
    cut(position);
    if (!kept.empty() && kept.back().position + 1 != position) kept.clear();   // the engine started from a state kept earlier: positions follow each other
    for (std::size_t t = 0; t < count; ++t) {
        Token token;
        token.position = position + t;
        token.serial   = ++begun;
        token.norms.resize(form.layers * form.streams);
        token.experts.resize(form.routedLayers * form.expertsPerToken);
        token.weights.resize(form.routedLayers * form.expertsPerToken);
        kept.push_back(std::move(token));
    }
}

void Probe::streams(std::uint64_t position, std::size_t layer, std::span<const float> values) {
    const std::size_t  width = values.size() / std::max<std::size_t>(form.streams, 1);
    std::vector<float> norms(form.streams);
    for (std::size_t s = 0; s < form.streams; ++s) {
        double sum = 0;
        for (const float v : values.subspan(s * width, width)) sum += static_cast<double>(v) * v;
        norms[s] = static_cast<float>(std::sqrt(sum));
    }
    const std::scoped_lock lock(mutex);
    if (Token* token = find(position)) std::ranges::copy(norms, token->norms.begin() + static_cast<std::ptrdiff_t>(layer * form.streams));
}

void Probe::experts(std::uint64_t position, std::size_t routedLayer, std::span<const std::uint32_t> order, std::span<const float> weights, std::span<const std::uint32_t> held) {
    const std::scoped_lock lock(mutex);
    Token*                 token = find(position);
    if (token == nullptr) return;
    const std::size_t first = routedLayer * form.expertsPerToken;
    for (std::size_t k = 0; k < order.size(); ++k) token->experts[first + k] = order[k] | notOnDevice, token->weights[first + k] = weights[k];
    for (const auto k : held) token->experts[first + k] &= ~notOnDevice;
}

void Probe::truncate(std::uint64_t position) {
    const std::scoped_lock lock(mutex);
    cut(position);
}

void Probe::end() {
    const std::scoped_lock lock(mutex);
    while (kept.size() > limit) kept.pop_front();
    complete = begun;
}

std::vector<Token> Probe::tokens(std::uint64_t position) const {
    const std::scoped_lock lock(mutex);
    std::vector<Token>     out;
    for (const auto& token : kept)
        if (token.position >= position) out.push_back(token);
    return out;
}

News Probe::since(std::uint64_t opened, std::uint64_t serial, std::size_t limit) const {
    const std::scoped_lock lock(mutex);
    News                   news;
    news.opened = openings;
    news.shape  = form;
    news.serial = opened == openings ? serial : 0;
    if (!kept.empty()) {
        // The serials follow the positions: a token read again leaves with all that followed it.
        const auto whole = std::ranges::upper_bound(kept, complete, {}, &Token::serial);
        const auto from  = std::ranges::upper_bound(kept.begin(), whole, news.serial, {}, &Token::serial);
        const auto to    = from + std::min(static_cast<std::ptrdiff_t>(limit), whole - from);
        news.first       = kept.front().position;
        news.end         = whole == kept.begin() ? news.first : std::prev(whole)->position + 1;
        news.more        = to != whole;
        news.tokens.assign(from, to);
        if (!news.tokens.empty()) news.serial = news.tokens.back().serial;
    }
    return news;
}

void Probe::cut(std::uint64_t position) {
    while (!kept.empty() && kept.back().position >= position) kept.pop_back();
}

Token* Probe::find(std::uint64_t position) {   // positions follow each other
    if (kept.empty() || position < kept.front().position || position > kept.back().position) return nullptr;
    return &kept[static_cast<std::size_t>(position - kept.front().position)];
}

}   // namespace lm::insight
