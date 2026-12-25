// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — tests
// Role: The adapters of the machine, once for each API that drives them, for the scenarios that compare a device with the CPU.
// Thread: main thread | Alloc: heap
// LLM: Include it after the imports (lm.compute, lm.cuda, lm.d3d12, lm.hip, lm.metal, lm.hw), the standard headers it lists being included before them. A card HIP, CUDA or Direct3D 12 takes comes again for each, Vulkan first; a card Vulkan does not show does not come: the engine names its device by a Vulkan index

#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct Adapter : lm::hw::Gpu {
    lm::compute::Api api = lm::compute::Api::vulkan;

    std::unique_ptr<lm::compute::Device> open() const {
        auto opened = lm::compute::openWith(api, vulkanIndex);
        // A silent return to Vulkan must not pass for the API asked for.
        if (opened.api != api) throw std::runtime_error(std::string(lm::compute::nameOf(api)) + " did not open " + name + ": " + opened.instead);
        return std::move(opened.device);
    }
};

/// True when the machine has no compiler for the kernels: HIP cannot open a card then, which is no fault of LocalMind. Kernels that do not
/// compile, or a card that does not open for another reason, are failures: the scenarios open the card and say so.
inline bool withoutCompiler(const lm::hip::DeviceInfo& card) {
    const auto code = lm::hip::compile(card.instructionSet);   // kept by the process
    return !code && code.error().find("not installed") != std::string::npos;
}

inline std::vector<Adapter> adapters() {
    std::vector<Adapter> out;
    for (const auto& gpu : lm::hw::enumerateVulkan()) {
        out.push_back({gpu, lm::compute::Api::vulkan});
        const auto& metal = lm::metal::runtime();
        if (const auto* device = metal.unavailable.empty() ? lm::metal::named(metal, gpu.name) : nullptr; device != nullptr) {
            out.push_back({gpu, lm::compute::Api::metal});
            out.back().name += " (Metal)";
        }
        const auto& nvidia = lm::cuda::runtime();
        if (const auto* card = nvidia.unavailable.empty() ? lm::cuda::at(nvidia, gpu.pciAddress) : nullptr; card != nullptr && card->unsupported.empty()) {
            out.push_back({gpu, lm::compute::Api::cuda});
            out.back().name += " (CUDA)";
        }
        const auto& windows = lm::d3d12::runtime();
        if (const auto* card = lm::d3d12::hasKernels() ? lm::d3d12::at(windows, gpu.luid, gpu.nodeMask) : nullptr; card != nullptr && card->unsupported.empty()) {
            out.push_back({gpu, lm::compute::Api::d3d12});
            out.back().name += " (Direct3D 12)";
        }
        const auto& runtime = lm::hip::runtime();
        const auto* card    = runtime.unavailable.empty() ? lm::hip::at(runtime, gpu.pciAddress) : nullptr;
        if (card == nullptr || !card->unsupported.empty() || withoutCompiler(*card)) continue;
        out.push_back({gpu, lm::compute::Api::hip});
        out.back().name = card->name + " (HIP " + card->instructionSet + ")";
    }
    return out;
}
