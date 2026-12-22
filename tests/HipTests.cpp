// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — tests
// Role: Scenarios of the HIP runtime: the AMD targets, a runtime that is missing or is something else, and the devices of the machine.
// Thread: main thread | Alloc: heap
// LLM: Scenarios are capture-less lambdas; only the last one needs a runtime with a device, and is skipped without

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.hip;
import lm.hw;
import lm.json;

using namespace webfront::bdd;

namespace {

lm::hip::DeviceInfo device(int index, const char* pci, std::uint64_t bytes) {
    lm::hip::DeviceInfo d;
    d.index          = index;
    d.name           = "a card";
    d.instructionSet = "gfx1201";
    d.pciAddress     = pci;
    d.totalBytes     = bytes;
    return d;
}

const Scenario hipTargets{"An AMD instruction set gives the shape of its kernels, or the reason it has none", [] {
    given("the names the HIP runtime gives", [&] {
        then("the families LocalMind knows have their wavefront, whatever the features that follow the name", [&] {
            const auto rdna = lm::hip::targetOf("gfx1201");
            const auto cdna = lm::hip::targetOf("gfx90a:sramecc+:xnack-");
            expect(rdna && rdna->wavefront == 32 && rdna->family == "RDNA 4", "32 invocations on RDNA");
            expect(cdna && cdna->wavefront == 64 && cdna->family == "CDNA 2", "64 on CDNA");
            expect(std::ranges::all_of(lm::hip::representatives(), [](auto set) { return lm::hip::targetOf(set).has_value(); }), "each representative has a target");
        });
        then("another one is refused by its name", [&] {
            const auto older = lm::hip::targetOf("gfx803");
            expect(!older && older.error().find("gfx803") != std::string::npos, "an old family");
            expect(!lm::hip::targetOf("gfx1010") && !lm::hip::targetOf("gfx9") && !lm::hip::targetOf(""), "a family ROCm does not support, a short name, no name");
        });
    });
}};

const Scenario hipMissing{"Without a HIP runtime LocalMind says why and has no HIP device", [] {
    given("a runtime that is not installed, and a library that is not one", [&] {
        then("both give a reason and no device", [&] {
            const auto missing = lm::hip::openRuntime("liblocalmind-no-such-runtime.so");
            const auto other   = lm::hip::openRuntime("libm.so.6");
            expect(!missing.unavailable.empty() && missing.devices.empty(), "the missing one");
            expect(!other.unavailable.empty() && other.devices.empty(), "the other library");
            expect(!lm::hip::built() || (missing.unavailable != other.unavailable && missing.unavailable.find("no-such-runtime") != std::string::npos), "each for its own reason");
            const auto told = lm::hip::report(missing, {});
            expect(told["unavailable"].str() == missing.unavailable && told["devices"].items().empty(), "the report tells it");
        });
    });
}};

const Scenario hipViews{"A card that Vulkan and HIP show is one accelerator with one memory", [] {
    given("two cards that both show, and one that only HIP shows", [&] {
        then("the catalogue pairs them by their place in the machine", [&] {
            constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
            lm::hip::Runtime        runtime;
            runtime.devices = {device(0, "0000:65:00.0", 32 * GiB), device(1, "0000:03:00.0", 16 * GiB), device(2, "0000:83:00.0", 16 * GiB)};
            auto views      = lm::hip::views(runtime);
            for (int i = 0; i < 2; ++i) {   // Vulkan lists them the other way round
                lm::hw::View v;
                v.api = "vulkan", v.index = i, v.name = "a card", v.driver = "radv", v.kind = lm::hw::GpuKind::discrete, v.localBytes = (i == 0 ? 16 : 32) * GiB;
                v.identity.pciAddress = i == 0 ? "0000:03:00.0" : "0000:65:00.0";
                views.push_back(v);
            }
            lm::hw::Memory memory;
            memory.totalBytes = 64 * GiB;
            const auto found  = lm::hw::catalogue(views, memory);
            expect(found.accelerators.size() == 3 && found.domains.size() == 4, "three cards, their memories and that of the host");
            const auto* first = lm::hw::byVulkanIndex(found, 0);
            expect(first != nullptr && first->views.size() == 2 && first->id == "pci:0000:03:00.0", "the first of Vulkan has two views");
            expect(lm::hip::at(runtime, "0000:03:00.0") == &runtime.devices[1], "and is the second of HIP");
            expect(lm::hip::at(runtime, "0000:04:00.0") == nullptr && lm::hip::at(runtime, "") == nullptr, "a place HIP does not show has none");
        });
    });
}};

const Scenario hipMachine{"The HIP devices of this machine are those the system shows", [] {
    given("the runtime of this machine", [&] {
        then("each device has a place, a memory and a target or a reason", [&] {
            const auto& runtime = lm::hip::runtime();
            if (!runtime.unavailable.empty()) return skip(runtime.unavailable);
            const auto inventory = lm::hw::probe();
            for (const auto& d : runtime.devices) {
                std::printf("HIP %s: %s (%s) at %s\n", runtime.version.c_str(), d.name.c_str(), d.instructionSet.c_str(), d.pciAddress.c_str());
                expect(!d.pciAddress.empty() && d.totalBytes > 0, "a place and a memory");
                expect(d.unsupported.empty() == lm::hip::targetOf(d.instructionSet).has_value() || !d.unsupported.empty(), "a target or a reason");
                expect(std::ranges::any_of(inventory.gpus, [&](const lm::hw::Gpu& g) { return g.pciAddress == d.pciAddress; }), "the system shows a card there");
            }
        });
    });
}};

}   // namespace
