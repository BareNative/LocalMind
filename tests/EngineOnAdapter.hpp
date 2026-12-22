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
    if (options.gpu >= 0 && runs != (options.deviceApi == lm::compute::Api::hip ? "hip" : "vulkan"))
        throw std::runtime_error("the engine runs on " + runs + ": " + engine->description()["deviceFallback"].asString());
    return engine;
}
