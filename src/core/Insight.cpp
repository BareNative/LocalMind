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
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>
module lm.insight;

namespace lm::insight {

namespace {

/// The sum of products, by lanes that the compiler can hold in registers: a plain float sum is added in order.
float dot(const float* a, const float* b, std::size_t count) {
    std::array<float, 16> lanes{};
    std::size_t           i = 0;
    for (; i + lanes.size() <= count; i += lanes.size())
        for (std::size_t l = 0; l < lanes.size(); ++l) lanes[l] += a[i + l] * b[i + l];
    float sum = 0;
    for (; i < count; ++i) sum += a[i] * b[i];
    for (const float lane : lanes) sum += lane;
    return sum;
}

/// The eigenvectors of a small symmetric matrix, as the columns of `vectors`, by Jacobi rotations; `matrix` ends with the values on its diagonal.
template <std::size_t N>
void diagonalise(std::array<std::array<double, N>, N>& matrix, std::array<std::array<double, N>, N>& vectors) {
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j) vectors[i][j] = i == j ? 1 : 0;
    for (int sweep = 0; sweep < 30; ++sweep) {
        double off = 0, on = 0;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < N; ++j) (i == j ? on : off) += matrix[i][j] * matrix[i][j];
        if (off <= 1e-28 * on) return;
        for (std::size_t p = 0; p < N; ++p)
            for (std::size_t q = p + 1; q < N; ++q) {
                if (matrix[p][q] == 0) continue;
                const double angle = 0.5 * std::atan2(2 * matrix[p][q], matrix[q][q] - matrix[p][p]), c = std::cos(angle), s = std::sin(angle);
                const auto   turn  = [&](double& a, double& b) {
                    const double was = a;
                    a = c * was - s * b;
                    b = s * was + c * b;
                };
                for (std::size_t k = 0; k < N; ++k) turn(matrix[k][p], matrix[k][q]);
                for (std::size_t k = 0; k < N; ++k) turn(matrix[p][k], matrix[q][k]);
                for (std::size_t k = 0; k < N; ++k) turn(vectors[k][p], vectors[k][q]);
            }
    }
}

struct Component {
    double              value = 0;
    std::vector<double> vector;   // of length 1; all zeros when the value is 0
};

/// The two largest eigenvalues of a symmetric matrix that has no negative one, largest first, with their vectors. Eight directions are
/// followed at once: the first two can be close to each other, or to the third, without slowing the search.
std::array<Component, 2> leading(const std::vector<double>& matrix, std::size_t n) {
    constexpr std::size_t width = 8;
    using Small                 = std::array<std::array<double, width>, width>;
    std::array<std::vector<double>, width> basis, image;
    // Always the same start, drawn at random: one taken from the matrix can be orthogonal to the vectors that are looked for.
    std::uint32_t draw = 1;
    for (auto& direction : basis) {
        direction.resize(n);
        for (double& v : direction) v = static_cast<double>((draw = draw * 1664525U + 1013904223U) >> 8) / (1U << 23) - 1;
    }
    const auto product = [n](const std::vector<double>& a, const std::vector<double>& b) {
        double sum = 0;
        for (std::size_t i = 0; i < n; ++i) sum += a[i] * b[i];
        return sum;
    };
    std::array<Component, 2> found;
    for (int turn = 0; turn < 200; ++turn) {
        for (std::size_t d = 0; d < width; ++d) {
            const double before = std::sqrt(product(basis[d], basis[d]));
            for (int again = 0; again < 2; ++again)   // once leaves the rounding of what was taken away
                for (std::size_t e = 0; e < d; ++e) {
                    const double along = product(basis[d], basis[e]);
                    for (std::size_t i = 0; i < n; ++i) basis[d][i] -= along * basis[e][i];
                }
            const double size = std::sqrt(product(basis[d], basis[d]));
            for (double& v : basis[d]) v = size > 1e-10 * before ? v / size : 0;   // the matrix may have fewer directions than are followed
            image[d].assign(n, 0);
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j) image[d][j] += matrix[i * n + j] * basis[d][i];
        }
        Small small{}, turned{};
        for (std::size_t d = 0; d < width; ++d)
            for (std::size_t e = 0; e <= d; ++e) small[d][e] = small[e][d] = product(basis[d], image[e]);
        diagonalise(small, turned);
        std::array<std::size_t, width> order{};
        for (std::size_t d = 0; d < width; ++d) order[d] = d;
        std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return small[a][a] > small[b][b]; });
        const auto combined = [&](const std::array<std::vector<double>, width>& of, std::size_t rank) {
            std::vector<double> out(n);
            for (std::size_t d = 0; d < width; ++d)
                for (std::size_t i = 0; i < n; ++i) out[i] += of[d][i] * turned[d][order[rank]];
            return out;
        };
        bool settled = turn > 0;
        for (std::size_t rank = 0; rank < found.size(); ++rank) {
            const double value = std::max(small[order[rank]][order[rank]], 0.0);
            settled            = settled && std::fabs(value - found[rank].value) <= 1e-12 * found[0].value;
            found[rank].value  = value;
        }
        if (settled || turn == 199) {
            for (std::size_t rank = 0; rank < found.size(); ++rank) found[rank].vector = combined(basis, rank);
            break;
        }
        std::array<std::vector<double>, width> next;
        for (std::size_t rank = 0; rank < width; ++rank) next[rank] = combined(image, rank);
        basis = std::move(next);
    }
    return found;
}

}   // namespace

void project(std::span<const float> rows, std::size_t count, std::vector<float>& x, std::vector<float>& y, float& share) {
    x.assign(count, 0);
    y.assign(count, 0);
    share = 0;
    if (count < 2) return;
    const std::size_t  width = rows.size() / count;
    std::vector<float> centred(rows.begin(), rows.end()), mean(width);
    for (std::size_t r = 0; r < count; ++r)
        for (std::size_t c = 0; c < width; ++c) mean[c] += rows[r * width + c] / static_cast<float>(count);
    for (std::size_t r = 0; r < count; ++r)
        for (std::size_t c = 0; c < width; ++c) centred[r * width + c] -= mean[c];
    // There are fewer tokens than values in a state: the products of the rows have the same components as the covariance, in a smaller matrix.
    std::vector<double> products(count * count);
    double              total = 0, shown = 0;
    for (std::size_t i = 0; i < count; ++i)
        for (std::size_t j = 0; j <= i; ++j) products[i * count + j] = products[j * count + i] = dot(&centred[i * width], &centred[j * width], width);
    for (std::size_t i = 0; i < count; ++i) total += products[i * count + i];
    if (total <= 0) return;
    const auto components = leading(products, count);
    for (std::size_t c = 0; c < components.size(); ++c) {
        const auto& [value, vector] = components[c];
        if (value <= 1e-9 * total) break;   // the points are on a line
        shown += value;
        const double farthest = *std::ranges::max_element(vector, {}, [](double v) { return std::fabs(v); });
        const double scale    = std::sqrt(value) * (farthest < 0 ? -1 : 1);
        auto&        axis     = c == 0 ? x : y;
        for (std::size_t i = 0; i < count; ++i) axis[i] = static_cast<float>(vector[i] * scale);
    }
    share = static_cast<float>(std::min(shown / total, 1.0));
}

void Probe::open(const Shape& of) {
    const std::scoped_lock lock(mutex);
    form = of;
    kept.clear();
    holding = 0;
    ++openings;
    complete = begun;
}

void Probe::begin(std::uint64_t position, std::size_t count) {
    const std::scoped_lock lock(mutex);
    cut(position);
    if (!kept.empty() && kept.back().token.position + 1 != position) kept.clear(), holding = 0, ++changes;   // the engine started from a state kept earlier: positions follow each other
    for (std::size_t t = 0; t < count; ++t) {
        Token token;
        token.position = position + t;
        token.serial   = ++begun;
        token.norms.resize(form.layers * form.streams);
        token.experts.resize(form.routedLayers * form.expertsPerToken);
        token.weights.resize(form.routedLayers * form.expertsPerToken);
        kept.push_back({.token = std::move(token)});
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
    if (Kept* of = find(position)) std::ranges::copy(norms, of->token.norms.begin() + static_cast<std::ptrdiff_t>(layer * form.streams));
}

void Probe::experts(std::uint64_t position, std::size_t routedLayer, std::span<const std::uint32_t> order, std::span<const float> weights, std::span<const std::uint32_t> held) {
    const std::scoped_lock lock(mutex);
    Kept*                  of = find(position);
    if (of == nullptr) return;
    Token* const      token = &of->token;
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
    while (kept.size() > limit) {
        holding -= kept.front().states.empty() ? 0 : 1;
        kept.pop_front();
    }
    complete = begun;
    ++changes;
}

std::vector<Token> Probe::tokens(std::uint64_t position) const {
    const std::scoped_lock lock(mutex);
    std::vector<Token>     out;
    for (const auto& of : kept)
        if (of.token.position >= position) out.push_back(of.token);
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
        const auto serialOf = [](const Kept& of) { return of.token.serial; };
        const auto whole    = std::ranges::upper_bound(kept, complete, {}, serialOf);
        const auto from     = std::ranges::upper_bound(kept.begin(), whole, news.serial, {}, serialOf);
        const auto to    = from + std::min(static_cast<std::ptrdiff_t>(limit), whole - from);
        news.first       = kept.front().token.position;
        news.end         = whole == kept.begin() ? news.first : std::prev(whole)->token.position + 1;
        news.more        = to != whole;
        for (auto of = from; of != to; ++of) news.tokens.push_back(of->token);
        if (!news.tokens.empty()) news.serial = news.tokens.back().serial;
    }
    return news;
}

void Probe::keepStates(std::uint64_t bytes) {
    if (stateBytes.load() == bytes) return;
    const std::scoped_lock lock(mutex);
    stateBytes = bytes;
    makeRoom(holdable());
    // A token being read may have its text and no state yet.
    for (auto& of : kept)
        if (of.states.empty()) of.named = false, of.word = {};
}

/// Forgets the states of the oldest tokens until `most` of them have some.
void Probe::makeRoom(std::size_t most) {
    for (auto of = kept.begin(); holding > most && of != kept.end(); ++of) {
        if (of->states.empty()) continue;
        of->word   = {};
        of->states = {};
        --holding;
        ++changes;
    }
}

std::size_t Probe::holdable() const {
    const std::uint64_t each = std::uint64_t{form.layers} * form.width * sizeof(float);
    return each == 0 ? 0 : static_cast<std::size_t>(std::min<std::uint64_t>(stateBytes / each, limit));
}

std::size_t Probe::stateCapacity() const {
    const std::scoped_lock lock(mutex);
    return holdable();
}

void Probe::word(std::uint64_t position, std::string text) {
    const std::scoped_lock lock(mutex);
    if (Kept* of = find(position); of != nullptr && holdable() > 0) of->named = true, of->word = std::move(text);
}

void Probe::state(std::uint64_t position, std::size_t layer, std::span<const float> values) {
    const std::scoped_lock lock(mutex);
    Kept*                  of = find(position);
    if (of == nullptr || values.size() != form.width || holdable() == 0) return;
    if (layer == 0 && of->named && of->states.empty()) {   // a token that was being read when the view came lacks its text or its first layer: it stays without
        makeRoom(holdable() - 1);
        of->states.resize(form.layers * form.width);
        ++holding;
    }
    if (!of->states.empty()) std::ranges::copy(values, of->states.begin() + static_cast<std::ptrdiff_t>(layer * form.width));
}

std::vector<float> Probe::states(std::uint64_t opened, std::uint64_t position) const {
    const std::scoped_lock lock(mutex);
    const Kept*            of = opened == openings ? find(position) : nullptr;
    return of != nullptr && of->token.serial <= complete ? of->states : std::vector<float>{};
}

Cloud Probe::cloud(std::size_t layer, std::uint64_t opened, std::uint64_t serial) const {
    Cloud              out;
    std::vector<float> rows;
    {
        const std::scoped_lock lock(mutex);
        out.opened       = openings;
        const auto shown = [&](const Kept& of) { return !of.states.empty() && of.token.serial <= complete && layer < form.layers; };
        out.serial       = changes;
        out.same         = opened == openings && serial == changes;
        if (out.same) return out;
        for (const auto& of : kept) {
            if (!shown(of)) continue;
            out.positions.push_back(of.token.position);
            out.words.push_back(of.word);
            const auto from = of.states.begin() + static_cast<std::ptrdiff_t>(layer * form.width);
            rows.insert(rows.end(), from, from + static_cast<std::ptrdiff_t>(form.width));
        }
    }
    project(rows, out.positions.size(), out.x, out.y, out.share);   // without the lock: the engine does not wait for it
    return out;
}

void Probe::cut(std::uint64_t position) {
    while (!kept.empty() && kept.back().token.position >= position) {
        holding -= kept.back().states.empty() ? 0 : 1;
        kept.pop_back();
        ++changes;
    }
}

const Probe::Kept* Probe::find(std::uint64_t position) const {   // positions follow each other
    if (kept.empty() || position < kept.front().token.position || position > kept.back().token.position) return nullptr;
    return &kept[static_cast<std::size_t>(position - kept.front().token.position)];
}

Probe::Kept* Probe::find(std::uint64_t position) { return const_cast<Kept*>(std::as_const(*this).find(position)); }

}   // namespace lm::insight
