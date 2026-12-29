// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: The statistics of paired runs: the median of the ratios of two arms, its bootstrap interval, and the verdict of the protocol (docs/inference/mesures.md).
// Thread: any | Alloc: heap
// LLM: The resampling is seeded and uses std::mt19937 alone: the same runs give the same interval on every standard library. The thresholds are declared by the protocol before any run

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <vector>
export module lm.paired;

export namespace lm::paired {

/// B against A: the median of b[i] / a[i] and the bounds of its 95 % bootstrap interval. `pairs` counts those where both
/// figures are positive; without one, everything is zero.
struct Estimate {
    double      ratio = 0, low = 0, high = 0;
    std::size_t pairs = 0;
};

/// Below this median ratio of the primary metric, a cost, B is worth adopting when the interval excludes 1.
inline constexpr double adoptBelow = 0.95;
/// Above this median ratio of a guarded cost, B is rejected.
inline constexpr double      rejectAbove  = 1.05;
inline constexpr std::size_t minimumPairs = 10;

/// Which arm of a pair runs first: they alternate, so that a drift of the machine falls on both alike.
constexpr bool secondArmFirst(std::size_t pair) { return pair % 2 == 1; }

Estimate estimate(std::span<const double> a, std::span<const double> b, unsigned resamples = 10000, std::uint32_t seed = 1) {
    std::vector<double> ratios;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        if (a[i] > 0 && b[i] > 0) ratios.push_back(b[i] / a[i]);
    if (ratios.empty()) return {};
    const auto median = [](std::vector<double>& values) {
        std::ranges::sort(values);
        const std::size_t half = values.size() / 2;
        return values.size() % 2 != 0 ? values[half] : (values[half - 1] + values[half]) / 2;
    };
    std::mt19937        random(seed);
    std::vector<double> medians(std::max(resamples, 1U)), sample(ratios.size());
    for (auto& m : medians) {
        for (auto& value : sample) value = ratios[random() % ratios.size()];
        m = median(sample);
    }
    std::ranges::sort(medians);
    const auto at = [&](double q) { return medians[static_cast<std::size_t>(q * static_cast<double>(medians.size() - 1))]; };
    Estimate   out{0, at(0.025), at(0.975), ratios.size()};
    out.ratio = median(ratios);
    return out;
}

/// "reject" when a guarded cost degrades past rejectAbove; else "adopt" when the primary cost improves past adoptBelow with
/// an interval below 1; else "inconclusive", as with fewer than minimumPairs.
std::string verdict(const Estimate& primary, std::span<const Estimate> guards) {
    if (primary.pairs < minimumPairs) return "inconclusive";
    for (const auto& guard : guards)
        if (guard.pairs > 0 && guard.ratio > rejectAbove) return "reject";
    return primary.ratio <= adoptBelow && primary.high < 1 ? "adopt" : "inconclusive";
}

}   // namespace lm::paired
