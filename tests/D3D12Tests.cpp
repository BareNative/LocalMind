// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — tests
// Role: Scenarios of the Direct3D 12 adapters: those LocalMind refuses, libraries that are missing or are something else, a card that Vulkan shows too, linked cards, and the adapters of the machine.
// Thread: main thread | Alloc: heap
// LLM: Scenarios are capture-less lambdas; the one that needs an adapter is skipped without. None needs a GPU: Windows has a software adapter

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.d3d12;
import lm.hw;
import lm.json;

using namespace webfront::bdd;

namespace {

constexpr std::uint64_t GiB = std::uint64_t{1} << 30;

lm::d3d12::DeviceInfo device(int index, const char* luid, std::uint32_t nodeMask) {
    lm::d3d12::DeviceInfo d;
    d.index          = index;
    d.adapter        = 0;
    d.name           = "a card";
    d.vendorId       = 0x10de;
    d.deviceId       = 0x2803;
    d.luid           = luid;
    d.nodeMask       = nodeMask;
    d.dedicatedBytes = 16 * GiB;
    return d;
}

lm::hw::View vulkanView(const char* luid, std::uint32_t nodeMask) {
    lm::hw::View v;
    v.api = "vulkan", v.index = 0, v.name = "a card", v.driver = "NVIDIA 617.42", v.kind = lm::hw::GpuKind::discrete, v.localBytes = 16 * GiB;
    v.identity.luid = luid, v.identity.nodeMask = nodeMask, v.identity.pciAddress = "0000:01:00.0";
    v.identity.vendorId = 0x10de, v.identity.deviceId = 0x2803;
    return v;
}

lm::hw::Memory systemMemory() {
    lm::hw::Memory memory;
    memory.totalBytes = 64 * GiB;
    return memory;
}

const Scenario d3d12Refusals{"A Direct3D 12 adapter without what the kernels need is refused with the reason", [] {
    given("the capabilities an adapter gives", [&] {
        then("shader model 6.6 with the third binding tier is taken, and less has its reason", [&] {
            expect(lm::d3d12::refusalOf(0x66, 3).empty() && lm::d3d12::refusalOf(0x68, 3).empty(), "enough");
            expect(lm::d3d12::refusalOf(0x65, 3).find("6.5") != std::string::npos, "an older shader model");
            expect(lm::d3d12::refusalOf(0x66, 2).find("niveau 2") != std::string::npos, "a lower binding tier");
            expect(!lm::d3d12::refusalOf(0, 3).empty(), "a shader model that is not said");
        });
    });
}};

const Scenario d3d12Software{"The software adapter of Windows is never taken for a card", [] {
    given("the adapters DXGI describes, one of them listed a second time without its flag", [&] {
        then("the flag or the identifiers of Microsoft tell it", [&] {
            expect(lm::d3d12::isSoftware(true, 0x1414, 0x8c), "flagged");
            expect(lm::d3d12::isSoftware(false, 0x1414, 0x8c), "not flagged, as on a machine without a card");
            expect(lm::d3d12::isSoftware(true, 0x10de, 0x2803), "the flag is enough");
            expect(!lm::d3d12::isSoftware(false, 0x10de, 0x2803) && !lm::d3d12::isSoftware(false, 0x1414, 0x2803) && !lm::d3d12::isSoftware(false, 0x10de, 0x8c), "a card is not one");
        });
    });
}};

const Scenario d3d12Missing{"Without Direct3D 12 LocalMind says why and has no such adapter", [] {
    given("a library that is not installed, and one that is something else", [&] {
        then("both give a reason and no adapter", [&] {
            const auto missing = lm::d3d12::openRuntime("dxgi.dll", "localmind-no-such-library.dll");
            const auto other   = lm::d3d12::openRuntime("dxgi.dll", "kernel32.dll");
            expect(!missing.unavailable.empty() && missing.devices.empty(), "the missing one");
            expect(!other.unavailable.empty() && other.devices.empty(), "the other library");
            expect(!lm::d3d12::built() || (missing.unavailable != other.unavailable && missing.unavailable.find("no-such-library") != std::string::npos), "each for its own reason");
            const auto told = lm::d3d12::report(missing, {});
            expect(told["unavailable"].str() == missing.unavailable && told["devices"].items().empty(), "the report tells it");
        });
    });
}};

const Scenario d3d12Views{"A card that Vulkan and Direct3D 12 show is one accelerator with one memory", [] {
    given("a card that both show, and the software adapter of Windows", [&] {
        then("the catalogue pairs the views by their LUID and node, and keeps the software adapter apart", [&] {
            lm::d3d12::Runtime runtime;
            runtime.devices             = {device(0, "0100000000000000", 1), device(1, "0200000000000000", 1)};
            runtime.devices[1].software = true, runtime.devices[1].vendorId = 0x1414, runtime.devices[1].deviceId = 0x8c;
            auto views = lm::d3d12::views(runtime);
            views.push_back(vulkanView("0100000000000000", 1));
            const auto found = lm::hw::catalogue(views, systemMemory());
            expect(found.accelerators.size() == 2 && found.domains.size() == 2, "the card and the software adapter; the memory of the card and that of the host");
            const auto* card = lm::hw::byVulkanIndex(found, 0);
            expect(card != nullptr && card->views.size() == 2 && card->id == "pci:0000:01:00.0" && card->mayBe.empty(), "the card has both views and the identity Vulkan gives");
        });
    });
    given("two linked cards under one LUID, of which Vulkan shows the second", [&] {
        then("each node is a card, and the view of Vulkan goes to its own", [&] {
            lm::d3d12::Runtime runtime;
            runtime.devices = {device(0, "0100000000000000", 1), device(1, "0100000000000000", 2)};
            auto views      = lm::d3d12::views(runtime);
            views.push_back(vulkanView("0100000000000000", 2));
            const auto  found  = lm::hw::catalogue(views, systemMemory());
            const auto* card   = lm::hw::byVulkanIndex(found, 0);
            const bool  paired = card != nullptr && card->views.size() == 2;
            expect(found.accelerators.size() == 2 && paired, "two cards, one of them seen twice");
            if (paired) expect(card->views[0].identity.nodeMask == 2 && card->views[1].identity.nodeMask == 2, "by the second node");
        });
    });
}};

const Scenario d3d12Machine{"The Direct3D 12 adapters of this machine are described and matched with Vulkan", [] {
    given("the adapters of this machine", [&] {
        then("each has an identity and a shader model, or a reason, and no card is counted twice", [&] {
            const auto& runtime = lm::d3d12::runtime();
            if (!runtime.unavailable.empty()) return skip(runtime.unavailable);
            for (const auto& d : runtime.devices) {
                std::printf("Direct3D 12: %s, driver %s, shader model %x, binding tier %u%s %s\n", d.name.c_str(), d.driverVersion.c_str(), d.shaderModel, d.bindingTier, d.software ? ", software" : "",
                            d.unsupported.c_str());
                expect(!d.unsupported.empty() || (d.luid.size() == 16 && d.nodeMask != 0 && d.shaderModel >= lm::d3d12::oldestShaderModel), "an identity and a shader model, or a reason");
            }
            // A driver of Vulkan that gives the LUID of an adapter shows the same card as Direct3D 12.
            const auto inventory = lm::hw::probe();
            auto       all       = inventory.views;
            const auto seen      = lm::d3d12::views(runtime);
            all.insert(all.end(), seen.begin(), seen.end());
            const auto found = lm::hw::catalogue(all, inventory.memory);
            for (const auto& mine : seen)
                for (const auto& theirs : inventory.views) {
                    if (theirs.api != "vulkan" || theirs.identity.luid != mine.identity.luid || (theirs.identity.nodeMask & mine.identity.nodeMask) == 0) continue;
                    const auto* card = lm::hw::byVulkanIndex(found, theirs.index);
                    bool        both = false;
                    if (card != nullptr)
                        for (const auto& v : card->views) both = both || (v.api == "d3d12" && v.index == mine.index);
                    expect(both, "one accelerator for both views");
                }
        });
    });
}};

}   // namespace
