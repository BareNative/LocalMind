// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — core
// Role: The sparse attention on the CPU over tiles of cached rows: the scores and the selection of the indexer, and the attention of every head from one reading of the cache.
// Thread: worker-safe; the public functions use the pool of lm.kernels | Alloc: heap (the scores and the decoded rows of one call)
// LLM: Every result has the bits of the plain kernels of Kernels.cppm (indexerScoresPlain, attendHead), which stay the reference: the order of each sum is that of dotApart() (docs/adr/0071). CMakeLists.txt compiles this unit with -ffp-contract=off: GCC fuses a product and a sum even across statements

module;
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <numeric>
#include <vector>
// As in Kernels.cppm: the order of dotApart() is chosen by the same macro.
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define LM_AVX2 1
#endif
module lm.kernels;

namespace lm::kernels {

namespace {

    /// Rows of the cache read together, and the heads one row is applied to at a time.
    constexpr std::size_t tileRows = 16, headLanes = 4;

    /// Queries laid out for dotTile(): by groups of headLanes heads, completed with heads of zeros.
    class Queries {
    public:
        Queries(const float* queries, std::size_t heads, std::size_t width) : groups((heads + headLanes - 1) / headLanes), width(width), laid(groups * headLanes * width) {
            for (std::size_t h = 0; h < heads; ++h) {
                float* const group = laid.data() + h / headLanes * headLanes * width;
                for (std::size_t i = 0; i < width; ++i) {
#if defined(LM_AVX2)
                    group[h % headLanes * width + i] = queries[h * width + i];
#else
                    group[i * headLanes + h % headLanes] = queries[h * width + i];   // a value of each head after the other
#endif
                }
            }
        }
        std::size_t  lanes() const { return groups * headLanes; }
        const float* group(std::size_t g) const { return laid.data() + g * headLanes * width; }

        std::size_t groups, width;

    private:
        std::vector<float> laid;
    };

    /// out[r * stride + h] = dotApart(query h, row r) for one group of heads and N rows: the sums of dotApart(), in its order, side by side.
    template <std::size_t N>
    void dotRows(const float* group, const float* rows, std::size_t width, float* out, std::size_t stride) {
#if defined(LM_AVX2)
        for (std::size_t r = 0; r < N; ++r) {
            const float* row = rows + r * width;
            __m256       acc[headLanes][2];
            for (auto& pair : acc) pair[0] = pair[1] = _mm256_setzero_ps();
            std::size_t i = 0;
            for (; i + 16 <= width; i += 16) {
                const __m256 first = _mm256_loadu_ps(row + i), second = _mm256_loadu_ps(row + i + 8);
                for (std::size_t h = 0; h < headLanes; ++h) {
                    acc[h][0] = _mm256_fmadd_ps(first, _mm256_loadu_ps(group + h * width + i), acc[h][0]);
                    acc[h][1] = _mm256_fmadd_ps(second, _mm256_loadu_ps(group + h * width + i + 8), acc[h][1]);
                }
            }
            for (std::size_t h = 0; h < headLanes; ++h) {
                const __m256 sum = _mm256_add_ps(acc[h][0], acc[h][1]);
                __m128       low = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
                low              = _mm_add_ps(low, _mm_movehl_ps(low, low));
                float total      = _mm_cvtss_f32(_mm_add_ss(low, _mm_shuffle_ps(low, low, 1)));
                for (std::size_t j = i; j < width; ++j) {
                    const float product = group[h * width + j] * row[j];
                    total += product;
                }
                out[r * stride + h] = total;
            }
        }
#else
        float acc[N][headLanes] = {};
        for (std::size_t i = 0; i < width; ++i)
            for (std::size_t r = 0; r < N; ++r) {
                const float value = rows[r * width + i];
                for (std::size_t h = 0; h < headLanes; ++h) {
                    const float product = group[i * headLanes + h] * value;
                    acc[r][h] += product;
                }
            }
        for (std::size_t r = 0; r < N; ++r)
            for (std::size_t h = 0; h < headLanes; ++h) out[r * stride + h] = acc[r][h];
#endif
    }

    /// The dot products of `count` rows, tileRows at most, with every head: out[r * queries.lanes() + h].
    void dotTile(const Queries& queries, const float* rows, std::size_t count, float* out) {
        for (std::size_t g = 0; g < queries.groups; ++g) {
            float* const to = out + g * headLanes;
            std::size_t  r  = 0;
            const auto   by = [&]<std::size_t N>() {
                for (; r + N <= count; r += N) dotRows<N>(queries.group(g), rows + r * queries.width, queries.width, to + r * queries.lanes(), queries.lanes());
            };
            by.template operator()<tileRows>();
            by.template operator()<4>();
            by.template operator()<1>();
        }
    }

}   // namespace

float dotApart(const float* a, const float* b, std::size_t count) {
#if defined(LM_AVX2)
    std::size_t i     = count / 16 * 16;
    float       total = i == 0 ? 0.0F : dot(a, b, i);
#else
    std::size_t i     = 0;
    float       total = 0;
#endif
    for (; i < count; ++i) {
        const float product = a[i] * b[i];
        total += product;
    }
    return total;
}

void indexerScoresPlain(const float* queries, const float* weights, std::size_t heads, const QuantizedRows& keys, float* scores) {
    const std::size_t  width = keys.width();
    std::vector<float> key(width);
    for (std::size_t j = 0; j < keys.rows(); ++j) {
        keys.decode(j, key.data());
        float score = 0;
        for (std::size_t h = 0; h < heads; ++h) score += weights[h] * std::max(0.0F, dotApart(queries + h * width, key.data(), width));
        scores[j] = score;
    }
}

void indexerScores(const float* queries, const float* weights, std::size_t heads, const QuantizedRows& keys, float* scores) {
    const std::size_t width = keys.width();
    const Queries laid(queries, heads, width);
    parallelFor(keys.rows(), 2048, [&](std::size_t begin, std::size_t end) {
        std::vector<float> rows(tileRows * width), dots(tileRows * laid.lanes());
        for (std::size_t first = begin; first < end; first += tileRows) {
            const std::size_t count = std::min(tileRows, end - first);
            for (std::size_t r = 0; r < count; ++r) keys.decode(first + r, rows.data() + r * width);
            dotTile(laid, rows.data(), count, dots.data());
            std::fill_n(scores + first, count, 0.0F);
            for (std::size_t h = 0; h < heads; ++h)
                for (std::size_t r = 0; r < count; ++r) scores[first + r] += weights[h] * std::max(0.0F, dots[r * laid.lanes() + h]);
        }
    });
}

std::vector<std::uint32_t> indexerSelect(const float* queries, const float* weights, std::size_t heads, const QuantizedRows& keys, std::size_t topK) {
    const std::size_t          positions = keys.rows();
    std::vector<float>         scores(positions > topK ? positions : 0);
    if (positions > topK) indexerScores(queries, weights, heads, keys, scores.data());
    return positions > topK ? selectTop(scores.data(), positions, topK) : selectTop(nullptr, positions, positions);
}

std::vector<std::uint32_t> selectTopPlain(const float* scores, std::size_t positions, std::size_t topK) {
    std::vector<std::uint32_t> selected(positions);
    std::iota(selected.begin(), selected.end(), 0U);
    if (positions <= topK) return selected;
    std::nth_element(selected.begin(), selected.begin() + static_cast<std::ptrdiff_t>(topK), selected.end(),
                     [&](std::uint32_t l, std::uint32_t r) { return scores[l] != scores[r] ? scores[l] > scores[r] : l < r; });
    selected.resize(topK);
    std::sort(selected.begin(), selected.end());
    return selected;
}

std::vector<std::uint32_t> selectTop(const float* scores, std::size_t positions, std::size_t topK) {
    if (positions <= topK || topK == 0) return selectTopPlain(scores, positions, topK);
    // The bucket of a score grows with it, whatever the roundings: every operation below keeps the order of its operands.
    constexpr std::size_t buckets = 2048;
    float                 least = scores[0], most = scores[0];
    for (std::size_t j = 1; j < positions; ++j) least = std::min(least, scores[j]), most = std::max(most, scores[j]);
    const float factor = static_cast<float>(buckets - 1) / (most - least);
    if (!(factor > 0.0F) || !std::isfinite(factor)) return selectTopPlain(scores, positions, topK);   // one value for all, or no numbers
    std::vector<std::uint16_t> bucket(positions);
    std::vector<std::uint32_t> held(buckets);
    for (std::size_t j = 0; j < positions; ++j) bucket[j] = static_cast<std::uint16_t>(static_cast<std::int32_t>((scores[j] - least) * factor));
    for (std::size_t j = 0; j < positions; ++j) ++held[bucket[j]];
    // Every bucket above `threshold` is kept whole; some of the scores of that one are.
    std::size_t threshold = buckets, above = 0;
    while (above + held[threshold - 1] < topK) above += held[--threshold];
    --threshold;
    std::vector<std::uint32_t> border;
    border.reserve(held[threshold]);
    for (std::size_t j = 0; j < positions; ++j)
        if (bucket[j] == threshold) border.push_back(static_cast<std::uint32_t>(j));
    const auto better = [&](std::uint32_t l, std::uint32_t r) { return scores[l] != scores[r] ? scores[l] > scores[r] : l < r; };
    const auto last   = border.begin() + static_cast<std::ptrdiff_t>(topK - above - 1);   // the least of those kept
    std::nth_element(border.begin(), last, border.end(), better);
    const std::uint32_t        edge = *last;
    std::vector<std::uint32_t> selected(positions);   // written without a branch: which position is kept cannot be predicted
    std::size_t                kept = 0;
    for (std::size_t j = 0; j < positions; ++j) {
        selected[kept] = static_cast<std::uint32_t>(j);
        const int higher = bucket[j] > threshold, atBorder = bucket[j] == threshold, best = scores[j] > scores[edge], tied = scores[j] == scores[edge] && j <= edge;
        kept += static_cast<std::size_t>(higher | (atBorder & (best | tied)));
    }
    selected.resize(kept);
    return selected;
}

void attendHeads(const float* queries, std::size_t heads, const QuantizedRows& keys, const QuantizedRows& values, const std::uint32_t* selected, std::size_t count, float* room, float* out) {
    const std::size_t  width = keys.width();
    const float        scale = 1.0F / std::sqrt(static_cast<float>(width));
    const Queries      laid(queries, heads, width);
    float* const       rows = room, *const weights = room + count * width;   // the values decoded, and the scaled products of each head
    const std::size_t  tiles = (count + tileRows - 1) / tileRows;
    parallelFor(tiles, 8, [&](std::size_t begin, std::size_t end) {
        std::vector<float> tile(tileRows * width), dots(tileRows * laid.lanes());
        for (std::size_t t = begin; t < end; ++t) {
            const std::size_t first = t * tileRows, number = std::min(tileRows, count - first);
            for (std::size_t r = 0; r < number; ++r) {
                keys.decode(selected[first + r], tile.data() + r * width);
                values.decode(selected[first + r], rows + (first + r) * width);
            }
            dotTile(laid, tile.data(), number, dots.data());
            for (std::size_t h = 0; h < heads; ++h)
                for (std::size_t r = 0; r < number; ++r) weights[h * count + first + r] = dots[r * laid.lanes() + h] * scale;
        }
    });
    parallelFor(heads, count > 256 ? 1 : heads, [&](std::size_t begin, std::size_t end) {
        for (std::size_t h = begin; h < end; ++h) attendWeighted(weights + h * count, rows, count, width, out + h * width);
    });
}

}   // namespace lm::kernels
