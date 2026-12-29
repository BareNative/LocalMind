// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — tests
// Role: What the scenarios that time a product share: the fastest of several passes, and how many copies of its weights keep them out of the caches.
// Thread: any | Alloc: none
// LLM: A pass gets its number, so that it can read another copy of the weights each time; copies are walked in turn, never at random: that is what makes a cache of the last use forget them

#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>

/// More than the last level of cache of the processors and cards LocalMind is measured on (64 MiB on a Ryzen 9 3900X and on a Radeon AI
/// PRO R9700). A model reads each of its matrices once per token, long after the caches have forgotten it.
inline constexpr std::size_t outOfCache = std::size_t{256} << 20;

/// How many groups of `bytes` of weights to read in turn for each to have left the caches when it is read again.
constexpr std::size_t groupsOutOfCache(std::size_t bytes) { return (outOfCache + bytes - 1) / bytes + 1; }

/// The fastest of `passes` calls of pass(number), in microseconds: a disturbance can only slow one down.
template <typename Pass>
double fastestOf(int passes, const Pass& pass) {
    double fastest = 1e15;
    for (int i = 0; i < passes; ++i) {
        const auto start = std::chrono::steady_clock::now();
        pass(static_cast<std::size_t>(i));
        fastest = std::min(fastest, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
    }
    return fastest;
}
