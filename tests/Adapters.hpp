// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — tests
// Role: The adapters of the machine, once for each API that drives them, for the scenarios that compare a device with the CPU.
// Thread: main thread | Alloc: heap
// LLM: Include it after the imports (lm.compute, lm.hip, lm.hw), the standard headers it lists being included before them. A card HIP takes comes twice, Vulkan first; a card only HIP shows does not come: the engine names its device by a Vulkan index

#pragma once

#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct Adapter : lm::hw::Gpu {
    lm::compute::Api api = lm::compute::Api::vulkan;

    std::unique_ptr<lm::compute::Device> open() const {
        auto opened = lm::compute::openWith(api, vulkanIndex);
        // A silent return to Vulkan must not pass for HIP.
        if (opened.api != api) throw std::runtime_error("HIP did not open " + name + ": " + opened.instead);
        return std::move(opened.device);
    }
};

/// The reason HIP cannot open a card of its runtime (kernels that do not compile, for one); empty when it can. Asked once: opening takes time.
inline const std::string& refusalOf(int hipIndex) {
    static std::map<int, std::string> known;
    const auto [at, first] = known.try_emplace(hipIndex);
    if (first) try {
            (void)lm::compute::openHip(hipIndex);
        }
        catch (const std::exception& error) {
            at->second = error.what();
            std::printf("no HIP scenario on device %d: %s\n", hipIndex, error.what());
        }
    return at->second;
}

inline std::vector<Adapter> adapters() {
    std::vector<Adapter> out;
    for (const auto& gpu : lm::hw::enumerateVulkan()) {
        out.push_back({gpu, lm::compute::Api::vulkan});
        const auto& runtime = lm::hip::runtime();
        const auto* card    = runtime.unavailable.empty() ? lm::hip::at(runtime, gpu.pciAddress) : nullptr;
        if (card == nullptr || !card->unsupported.empty() || !refusalOf(card->index).empty()) continue;
        out.push_back({gpu, lm::compute::Api::hip});
        out.back().name = card->name + " (HIP " + card->instructionSet + ")";
    }
    return out;
}
