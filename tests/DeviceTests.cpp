// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of the catalogue of accelerators, on synthetic inventories: views, identities, memory domains.
// Thread: main thread | Alloc: heap
// LLM: Scenarios are capture-less lambdas; no scenario here needs a GPU

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.hw;

using webfront::bdd::Scenario;
using webfront::bdd::given;
using webfront::bdd::then;

namespace {

constexpr std::uint64_t GiB = std::uint64_t{1} << 30;

lm::hw::View card(const char* api, int index, const char* pci, const char* uuid, std::uint64_t localBytes = 16 * GiB, const char* driver = "radv") {
    lm::hw::View v;
    v.api        = api;
    v.index      = index;
    v.name       = "a card";
    v.driver     = driver;
    v.kind       = lm::hw::GpuKind::discrete;
    v.identity   = {uuid, {}, 0, pci, {}, 0x1002, 0x744c};
    v.localBytes = localBytes;
    return v;
}

lm::hw::Memory systemMemory(std::uint64_t total = 64 * GiB) {
    lm::hw::Memory m;
    m.totalBytes = total;
    return m;
}

const Scenario twoViews{"One card seen by two APIs is one accelerator with one memory", [] {
    given("a card the kernel lists and two Vulkan drivers show, each with its own UUID", [&] {
        then("it is one accelerator, with one memory domain of the size of the card", [&] {
            const std::vector<lm::hw::View> views{card("system", -1, "0000:03:00.0", "", 16 * GiB, "amdgpu"), card("vulkan", 0, "0000:03:00.0", "aa", 16 * GiB, "radv"),
                                                  card("vulkan", 1, "0000:03:00.0", "bb", 16 * GiB, "amdvlk")};
            const auto found = lm::hw::catalogue(views, systemMemory());
            expect(found.accelerators.size() == 1 && found.accelerators[0].views.size() == 3, "one accelerator, three views");
            expect(found.domains.size() == 2 && found.domains[1].totalBytes == 16 * GiB, "the memory is counted once");
            const auto& a = found.accelerators[0];
            expect(a.id == "pci:0000:03:00.0" && a.persistent && a.vulkanIndex() == 0, "named by its place in the machine");
            expect(lm::hw::byVulkanIndex(found, 1) == &a && lm::hw::byId(found, a.id) == &a, "either Vulkan index leads to it");
            expect(lm::hw::byVulkanIndex(found, 2) == nullptr && lm::hw::byVulkanIndex(found, -1) == nullptr, "an index nobody has leads nowhere");
        });
    });
}};

const Scenario twinCards{"Two identical cards stay two accelerators", [] {
    given("two cards of one model, at two places", [&] {
        then("each has its identity and its memory, and they may be used together", [&] {
            const std::vector<lm::hw::View> views{card("vulkan", 0, "0000:03:00.0", "aa"), card("vulkan", 1, "0000:65:00.0", "bb")};
            const auto found = lm::hw::catalogue(views, systemMemory());
            expect(found.accelerators.size() == 2 && found.domains.size() == 3, "two accelerators, two memories");
            expect(found.accelerators[0].mayBe.empty() && found.accelerators[1].mayBe.empty(), "nothing is uncertain");
        });
        then("without PCI addresses, one driver that shows two adapters means two adapters, even with one UUID", [&] {
            const std::vector<lm::hw::View> views{card("vulkan", 0, "", "aa"), card("vulkan", 1, "", "aa")};
            const auto found = lm::hw::catalogue(views, systemMemory());
            expect(found.accelerators.size() == 2 && found.accelerators[0].id != found.accelerators[1].id, "two identities");
            expect(!found.accelerators[0].persistent && !found.accelerators[1].persistent, "neither identity is kept between sessions");
            expect(found.accelerators[0].mayBe.empty() && found.accelerators[1].mayBe.empty(), "and they may be used together");
        });
    });
}};

const Scenario uncertainAliases{"Views that nothing shows to be one card are never merged nor added up", [] {
    given("two drivers without PCI addresses, showing a card of the same model with different UUIDs", [&] {
        then("both are kept, each marked as possibly the other", [&] {
            const std::vector<lm::hw::View> views{card("vulkan", 0, "", "aa", 16 * GiB, "radv"), card("vulkan", 1, "", "bb", 16 * GiB, "amdvlk")};
            const auto found = lm::hw::catalogue(views, systemMemory());
            expect(found.accelerators.size() == 2, "not merged");
            expect(found.accelerators[0].mayBe == std::vector<std::string>{found.accelerators[1].id} && found.accelerators[1].mayBe == std::vector<std::string>{found.accelerators[0].id},
                   "never to be used together");
        });
        then("a LUID they share settles it", [&] {
            std::vector<lm::hw::View> views{card("vulkan", 0, "", "aa", 16 * GiB, "radv"), card("vulkan", 1, "", "bb", 16 * GiB, "amdvlk")};
            for (auto& v : views) v.identity.luid = "0100000000000000", v.identity.nodeMask = 1;
            expect(lm::hw::catalogue(views, systemMemory()).accelerators.size() == 1, "one LUID and node mask: one adapter");
            views[1].identity.nodeMask = 2;
            expect(lm::hw::catalogue(views, systemMemory()).accelerators.size() == 2, "two node masks: two adapters");
        });
        then("one UUID at two PCI addresses is a contradiction that is not resolved", [&] {
            const std::vector<lm::hw::View> views{card("vulkan", 0, "0000:03:00.0", "aa", 16 * GiB, "radv"), card("vulkan", 1, "0000:65:00.0", "aa", 16 * GiB, "amdvlk")};
            const auto found = lm::hw::catalogue(views, systemMemory());
            expect(found.accelerators.size() == 2 && !found.accelerators[0].mayBe.empty(), "kept apart, and not used together");
        });
    });
}};

const Scenario partitionedCard{"The slices of a partitioned card are accelerators of their own", [] {
    given("two slices of one PCI function, and the whole function as the kernel lists it", [&] {
        then("each slice has its identity, and the whole is not used beside them", [&] {
            std::vector<lm::hw::View> views{card("vulkan", 0, "0000:03:00.0", "aa", 8 * GiB), card("vulkan", 1, "0000:03:00.0", "bb", 8 * GiB),
                                            card("system", -1, "0000:03:00.0", "", 16 * GiB, "kernel")};
            views[0].identity.partition = "gi1", views[1].identity.partition = "gi2";
            const auto found = lm::hw::catalogue(views, systemMemory());
            expect(found.accelerators.size() == 3, "two slices and the function");
            const auto* slice = lm::hw::byId(found, "pci:0000:03:00.0/gi1");
            const auto* whole = lm::hw::byId(found, "pci:0000:03:00.0");
            expect(slice != nullptr && whole != nullptr, "named after the function and the slice");
            expect(slice->mayBe == std::vector<std::string>{whole->id} && whole->mayBe.size() == 2, "the whole overlaps both slices, the slices do not overlap");
        });
    });
}};

const Scenario unifiedMemory{"An integrated adapter shares the memory of the processor", [] {
    given("an integrated adapter and a discrete card", [&] {
        then("the integrated one computes out of the system memory, which is there once", [&] {
            auto integrated        = card("vulkan", 0, "0000:00:02.0", "aa", 512ULL << 20);
            integrated.kind        = lm::hw::GpuKind::integrated;
            integrated.sharedBytes = 24 * GiB;
            const std::vector<lm::hw::View> views{integrated, card("vulkan", 1, "0000:03:00.0", "bb")};
            const auto found = lm::hw::catalogue(views, systemMemory());
            expect(found.domains.size() == 2 && found.domains[0].host && found.domains[0].totalBytes == 64 * GiB, "the system memory and that of the card");
            expect(lm::hw::byVulkanIndex(found, 0)->domain == "host", "the integrated adapter allocates from the system memory");
        });
        then("a carve-out larger than the memory the system counts is the adapter's own", [&] {
            auto integrated        = card("vulkan", 0, "0000:00:02.0", "aa", 96 * GiB);
            integrated.kind        = lm::hw::GpuKind::integrated;
            integrated.sharedBytes = 16 * GiB;
            const auto found = lm::hw::catalogue(std::vector<lm::hw::View>{integrated}, systemMemory(32 * GiB));
            expect(found.domains.size() == 2 && found.accelerators[0].domain == found.accelerators[0].id, "a memory of its own");
        });
    });
}};

const Scenario unavailableAdapters{"An adapter that cannot compute is listed with the reason", [] {
    given("a software rasteriser, a card without a Vulkan driver and the display of a management controller", [&] {
        then("the first two say why they are unavailable, the third is not an accelerator", [&] {
            auto software              = card("vulkan", 0, "", "cc", 0, "llvmpipe");
            software.kind              = lm::hw::GpuKind::software;
            software.identity.vendorId = 0x10005, software.identity.deviceId = 0;
            const auto noDriver        = card("system", -1, "0000:03:00.0", "", 16 * GiB, "amdgpu");
            auto       display         = card("system", -1, "0000:07:00.0", "", 0, "ast");
            display.identity.vendorId  = 0x1a03;
            auto       stranger        = card("system", -1, "0000:09:00.0", "", 0, "unknown");
            stranger.identity.vendorId = 0x1ed5;
            const auto found           = lm::hw::catalogue(std::vector<lm::hw::View>{software, noDriver, display, stranger}, systemMemory());
            expect(found.accelerators.size() == 3, "the management controller is left out, the adapter of a vendor nobody knows is not");
            const auto* idle = lm::hw::byId(found, "pci:0000:03:00.0");
            expect(idle != nullptr && idle->vulkanIndex() < 0 && idle->unavailable == "no Vulkan driver shows this adapter", "the card says why");
            const auto* slow = lm::hw::byVulkanIndex(found, 0);
            expect(slow != nullptr && slow->unavailable.starts_with("software rasteriser"), "so does the rasteriser");
            const auto without = lm::hw::catalogue(std::vector<lm::hw::View>{noDriver}, systemMemory(), "LocalMind was built without Vulkan");
            expect(without.accelerators[0].unavailable == "LocalMind was built without Vulkan", "the reason Vulkan itself gives comes first");
        });
    });
}};

const Scenario processorOnly{"A machine without an adapter still has its memory in the catalogue", [] {
    given("an inventory with no GPU", [&] {
        then("the catalogue holds the system memory and no accelerator", [&] {
            lm::hw::Inventory inventory;
            inventory.memory = systemMemory();
            const auto found = lm::hw::catalogue(inventory);
            expect(found.accelerators.empty() && found.domains.size() == 1 && found.domains[0].host, "the processor alone");
        });
    });
}};

const Scenario machineCatalogue{"The catalogue of this machine gives each adapter one identity", [] {
    given("the inventory of this machine", [&] {
        then("every Vulkan adapter of the inventory is in the catalogue, under an identity no other has", [&] {
            const auto inventory = lm::hw::probe();
            const auto found     = lm::hw::catalogue(inventory);
            for (const auto& gpu : inventory.gpus)
                if (gpu.vulkanIndex >= 0) expect(lm::hw::byVulkanIndex(found, gpu.vulkanIndex) != nullptr, "found by its index");
            for (const auto& a : found.accelerators)
                expect(std::count_if(found.accelerators.begin(), found.accelerators.end(), [&](const auto& b) { return b.id == a.id; }) == 1, "one identity each");
        });
    });
}};

}   // namespace
