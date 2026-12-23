// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — tests
// Role: Scenarios of the CUDA driver: the cards LocalMind has kernels for, a driver that is missing or is something else, the pairs of cards and the devices of the machine.
// Thread: main thread | Alloc: heap
// LLM: Scenarios are capture-less lambdas; those that need the driver or a card are skipped without

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.cuda;
import lm.hw;
import lm.json;

using namespace webfront::bdd;

namespace {

lm::cuda::DeviceInfo device(int index, const char* pci, std::uint64_t bytes) {
    lm::cuda::DeviceInfo d;
    d.index        = index;
    d.name         = "a card";
    d.architecture = 89;
    d.pciAddress   = pci;
    d.totalBytes   = bytes;
    return d;
}

const Scenario cudaCards{"An NVIDIA card older than the CUDA kernels is refused by its capability", [] {
    given("the capabilities the driver gives", [&] {
        then("Turing and later are taken, and an older card has its reason", [&] {
            expect(lm::cuda::refusalOf(75).empty() && lm::cuda::refusalOf(89).empty() && lm::cuda::refusalOf(120).empty(), "from 7.5 on");
            expect(lm::cuda::refusalOf(70).find("7.0") != std::string::npos && !lm::cuda::refusalOf(0).empty(), "an older one, and one that is not said");
        });
    });
}};

const Scenario cudaMissing{"Without a CUDA driver LocalMind says why and has no CUDA device", [] {
    given("a driver that is not installed, and a library that is not one", [&] {
        then("both give a reason and no device", [&] {
#if defined(_WIN32)
            constexpr const char *absent = "localmind-no-such-driver.dll", *another = "kernel32.dll";
#else
            constexpr const char *absent = "liblocalmind-no-such-driver.so", *another = "libm.so.6";
#endif
            const auto missing = lm::cuda::openRuntime(absent);
            const auto other   = lm::cuda::openRuntime(another);
            expect(!missing.unavailable.empty() && missing.devices.empty(), "the missing one");
            expect(!other.unavailable.empty() && other.devices.empty(), "the other library");
            expect(!lm::cuda::built() || (missing.unavailable != other.unavailable && missing.unavailable.find("no-such-driver") != std::string::npos), "each for its own reason");
            const auto told = lm::cuda::report(missing, {});
            expect(told["unavailable"].str() == missing.unavailable && told["devices"].items().empty(), "the report tells it");
        });
    });
}};

const Scenario cudaPeers{"Each direction between two CUDA cards has its own answer", [] {
    given("two cards of which only the first reaches the other, and one LocalMind has no kernels for", [&] {
        then("each ordered pair of the two is asked once, and the report gives both answers", [&] {
            lm::cuda::Runtime runtime;
            runtime.devices                = {device(0, "0000:65:00.0", 1), device(1, "0000:03:00.0", 1), device(2, "0000:83:00.0", 1)};
            runtime.devices[2].unsupported = "no kernels";
            runtime.peers                  = lm::cuda::peersOf(runtime.devices, [](int from, int) {
                lm::cuda::Peer peer;
                peer.direct = from == 0, peer.rank = 1;
                if (!peer.direct) peer.unavailable = "refused";
                return peer;
            });
            expect(runtime.peers.size() == 2, "the third card is in no pair");
            expect(runtime.peers[0].from == 0 && runtime.peers[0].to == 1 && runtime.peers[0].direct, "from the first to the second");
            expect(runtime.peers[1].from == 1 && runtime.peers[1].to == 0 && !runtime.peers[1].direct, "and not back");
            const auto told = lm::cuda::report(runtime, {});
            expect(told["peers"].items().size() == 2 && told["peers"].items()[1]["unavailable"].str() == "refused" && told["peers"].items()[0]["rank"].asNumber() == 1, "the report tells both");
            expect(lm::cuda::peersOf(std::span(runtime.devices).first(1), [](int, int) { return lm::cuda::Peer{}; }).empty(), "one card has no pair");
        });
    });
}};

const Scenario cudaViews{"A card that Vulkan and CUDA show is one accelerator with one memory", [] {
    given("two cards that both show, and one that only CUDA shows", [&] {
        then("the catalogue pairs them by their place in the machine", [&] {
            constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
            lm::cuda::Runtime       runtime;
            runtime.devices = {device(0, "0000:65:00.0", 24 * GiB), device(1, "0000:03:00.0", 16 * GiB), device(2, "0000:83:00.0", 16 * GiB)};
            auto views      = lm::cuda::views(runtime);
            for (int i = 0; i < 2; ++i) {   // Vulkan lists them the other way round
                lm::hw::View v;
                v.api = "vulkan", v.index = i, v.name = "a card", v.driver = "NVIDIA 617.42", v.kind = lm::hw::GpuKind::discrete, v.localBytes = (i == 0 ? 16 : 24) * GiB;
                v.identity.pciAddress = i == 0 ? "0000:03:00.0" : "0000:65:00.0";
                views.push_back(v);
            }
            lm::hw::Memory memory;
            memory.totalBytes = 64 * GiB;
            const auto found  = lm::hw::catalogue(views, memory);
            expect(found.accelerators.size() == 3 && found.domains.size() == 4, "three cards, their memories and that of the host");
            const auto* first = lm::hw::byVulkanIndex(found, 0);
            expect(first != nullptr && first->views.size() == 2 && first->id == "pci:0000:03:00.0", "the first of Vulkan has two views");
            expect(lm::cuda::at(runtime, "0000:03:00.0") == &runtime.devices[1], "and is the second of CUDA");
            expect(lm::cuda::at(runtime, "0000:04:00.0") == nullptr && lm::cuda::at(runtime, "") == nullptr, "a place CUDA does not show has none");
        });
    });
}};

const Scenario cudaMachine{"The CUDA devices of this machine are described by the driver", [] {
    given("the driver of this machine", [&] {
        then("each device has a place, a memory and an architecture, or a reason", [&] {
            const auto& runtime = lm::cuda::runtime();
            if (!runtime.unavailable.empty()) return skip(runtime.unavailable);
            const auto inventory = lm::hw::probe();
            for (const auto& d : runtime.devices) {
                std::printf("CUDA %s: %s (sm_%u) at %s %s\n", runtime.version.c_str(), d.name.c_str(), d.architecture, d.pciAddress.c_str(), d.driverModel.c_str());
                expect(!d.unsupported.empty() || (!d.pciAddress.empty() && d.totalBytes > 0 && d.architecture >= lm::cuda::oldestArchitecture), "a place, a memory and an architecture, or a reason");
                // WSL shows the card to CUDA and not to the system: nothing to compare with there.
                const bool placed = std::ranges::any_of(inventory.gpus, [](const lm::hw::Gpu& g) { return g.vendorId == 0x10de && !g.pciAddress.empty(); });
                if (placed) expect(std::ranges::any_of(inventory.gpus, [&](const lm::hw::Gpu& g) { return g.pciAddress == d.pciAddress; }), "the system shows a card there");
            }
        });
    });
}};

}   // namespace
