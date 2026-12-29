// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — tests
// Role: Loads an engine and makes sure it runs on what was asked: the engine goes from HIP to Vulkan by itself, and a comparison must not then pass for HIP.
// Thread: main thread | Alloc: heap
// LLM: Include it after the imports (lm.compute, lm.engine). The scenario of the fallback itself calls lm::engine::load

#pragma once

#include <memory>
#include <stdexcept>
#include <string>

inline std::unique_ptr<lm::engine::Engine> loadAsAsked(const lm::model::ModelInfo& info, const lm::engine::LoadOptions& options = {}) {
    auto       engine = lm::engine::load(info, options);
    const auto runs   = engine->description()["backend"].asString();
    if (options.gpu >= 0 && runs != lm::compute::nameOf(options.deviceApi))
        throw std::runtime_error("the engine runs on " + runs + ": " + engine->description()["deviceFallback"].asString());
    return engine;
}

/// A budget of device memory that holds the trunk and about five experts. The engine gives back working memory when the budget shrinks, and
/// takes experts in its place: what it really used decides, not what it used with all of its memory.
inline std::uint64_t budgetOfFewExperts(const lm::model::ModelInfo& info, lm::engine::LoadOptions options, double expertBytes) {
    for (int attempt = 0; attempt < 4; ++attempt) {
        const auto   description = loadAsAsked(info, options)->description();
        const double slots       = description["expertSlots"].asNumber();
        if (attempt > 0 && slots < description["expertsTotal"].asNumber()) break;
        options.vramBudgetBytes = static_cast<std::uint64_t>(description["vramBytes"].asNumber() - (slots - 5) * expertBytes);
    }
    return options.vramBudgetBytes;
}
