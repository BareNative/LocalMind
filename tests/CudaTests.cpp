// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — tests
// Role: Scenarios of the CUDA driver: the cards LocalMind has kernels for, a driver that is missing or is something else, the pairs of cards, the devices of the machine, and what its kernels compute.
// Thread: main thread | Alloc: heap
// LLM: Scenarios are capture-less lambdas; those that need the driver or a card are skipped without

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.compute;
import lm.cuda;
import lm.hw;
import lm.json;
import lm.kernels;
import lm.streams;

using namespace webfront::bdd;

#include "DeviceChecks.hpp"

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
        then("the cards of the generations the build compiled for are taken, and the others have their reason", [&] {
            const auto compiled = lm::cuda::architectures();
            expect(compiled.empty() != lm::cuda::built(), "a build with CUDA has compiled for some");
            expect(std::ranges::all_of(compiled, [](unsigned each) { return lm::cuda::refusalOf(each).empty(); }), "each of them is taken");
            if (std::ranges::find(compiled, 80U) != compiled.end()) expect(lm::cuda::refusalOf(89).empty(), "and a later card of its generation");
            if (lm::cuda::built()) expect(lm::cuda::refusalOf(990).find("99.0") != std::string::npos, "one of a generation to come is not");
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

/// Runs `check` on the index of every CUDA device LocalMind has kernels for; the scenario is skipped without one.
void onEveryCard(void (*check)(int index)) {
    const auto& runtime = lm::cuda::runtime();
    if (!runtime.unavailable.empty()) return skip(runtime.unavailable);
    int tested = 0;
    for (const auto& d : runtime.devices) {
        if (!d.unsupported.empty()) continue;
        std::printf("CUDA kernels on %s\n", d.name.c_str());
        check(d.index);
        ++tested;
    }
    if (tested == 0) skip("no CUDA device LocalMind takes");
}

const Scenario cudaProducts{"CUDA products against the CPU", [] {
    given("every CUDA device of the machine", [&] {
        then("BF16, FP8 and GGUF products give the results of the CPU, and a vector the same bits alone and among others", [&] {
            onEveryCard([](int index) {
                const auto device = lm::compute::openCuda(index);
                denseProducts(*device);
                blockProducts(*device);
                roundedProducts(*device);
            });
        });
    });
}};

const Scenario cudaExperts{"CUDA experts against the CPU", [] {
    given("every CUDA device of the machine", [&] {
        then("experts on floats and on int8 activations give the results of the CPU, and a cancelled submission gives nothing", [&] {
            onEveryCard([](int index) { routedExperts([index] { return lm::compute::openCuda(index); }); });
        });
    });
}};

const Scenario cudaEncoder{"CUDA products and attention of the vision encoder against the CPU", [] {
    given("every CUDA device of the machine", [&] {
        then("matrices with many vectors and full attention give the results of the CPU", [&] { onEveryCard([](int index) { encoderOperations(*lm::compute::openCuda(index)); }); });
    });
}};

/// Two cards are needed for a straight copy to cross a link; the relay is the same work with one, read and written by the same card.
const Scenario cudaCopies{"Copies between CUDA cards arrive whole, straight and through the host", [] {
    given("every pair of CUDA devices of the machine, or the only one with itself", [&] {
        then("each route gives the bytes that left, or the reason it is not taken", [&] {
            const auto& runtime = lm::cuda::runtime();
            const auto  made    = lm::cuda::copies(runtime, (std::uint64_t{9} << 20) + 12);   // the last part of a relay is not a whole one
            if (made.empty()) return skip(runtime.unavailable.empty() ? "no CUDA device LocalMind takes" : runtime.unavailable);
            for (const auto& copy : made) {
                std::printf("%d to %d, %s: %s\n", copy.from, copy.to, copy.direct ? "straight" : "through the host",
                            copy.unavailable.empty() ? (std::to_string(static_cast<double>(copy.bytes) / copy.seconds / 1e9) + " GB/s").c_str() : copy.unavailable.c_str());
                expect(copy.exact == copy.unavailable.empty(), "whole, or not made");
                expect(copy.direct || copy.exact, "the host relays between any two cards");
            }
            expect(!lm::cuda::copyBetween(-1, 0, false, 64).unavailable.empty(), "a card that is not there has its reason");
        });
    });
}};

/// Launches that come back are replayed as one graph: its nodes must take the arguments of each time, and nothing of memory given back.
const Scenario cudaReplay{"Launches replayed as a CUDA graph compute with the arguments of each time", [] {
    given("every CUDA device of the machine, and the same launches with other addresses", [&] {
        then("each time gives its own results, and so does the first after memory was given back", [&] {
            onEveryCard([](int index) {
                const auto              context = lm::cuda::openContext(index);
                constexpr std::uint32_t words = 256, steps = 24;
                const auto              stream = context->openStream();
                const auto              over   = context->makeEvent();
                const auto              kernel = context->kernel("copyWords");
                auto*                   from   = static_cast<std::uint32_t*>(context->allocateHost(words * steps * 4));
                auto*                   to     = static_cast<std::uint32_t*>(context->allocateHost(words * steps * 4));
                bool                    same = true;
                for (std::uint32_t round = 0; round < 12; ++round) {
                    if (round == 8) {   // the graph built so far names this memory
                        context->releaseHost(to);
                        to = static_cast<std::uint32_t*>(context->allocateHost(words * steps * 4));
                    }
                    const std::uint32_t count = words - round % 3;   // the shape stays, an argument changes
                    for (std::uint32_t i = 0; i < words * steps; ++i) from[i] = i * 7 + round, to[i] = 0;
                    for (std::uint32_t s = 0; s < steps; ++s) {
                        const void* const           source = from + (s + round) % steps * words;
                        void* const                 target = to + s * words;
                        const lm::streams::Argument arguments[] = {{&source, 8, 8, true}, {&target, 8, 8, true}, {&count, 4, 4, false}};
                        context->launch(stream, kernel, 4, 1, arguments);
                    }
                    context->record(stream, over);
                    context->wait(over);
                    for (std::uint32_t s = 0; s < steps; ++s)
                        for (std::uint32_t i = 0; i < words; ++i) same = same && to[s * words + i] == (i < count ? from[(s + round) % steps * words + i] : 0U);
                }
                expect(same, "every word of every round");
                context->dropEvent(over);
                context->closeStream(stream);
                context->releaseHost(from);
                context->releaseHost(to);
            });
        });
    });
}};

/// Giving memory back sends the launches held until then, where nothing may be thrown.
const Scenario cudaKept{"A CUDA launch refused while memory is given back is told by the next call", [] {
    given("every CUDA device of the machine, and a launch without any workgroup", [&] {
        then("the wait that follows fails once, and the next launch computes", [&] {
            onEveryCard([](int index) {
                const auto                  context = lm::cuda::openContext(index);
                constexpr std::uint32_t     words   = 64;
                auto* const                 from = static_cast<std::uint32_t*>(context->allocateHost(words * 4)), *const to = static_cast<std::uint32_t*>(context->allocateHost(words * 4));
                const void* const           source = from;
                void* const                 target = to;
                const auto                  stream = context->openStream();
                const auto                  over   = context->makeEvent();
                const lm::streams::Argument arguments[] = {{&source, 8, 8, true}, {&target, 8, 8, true}, {&words, 4, 4, false}};
                const auto                  ends = [&](std::uint32_t across, bool release) {
                    void* const other = context->allocate(64);
                    try {
                        context->launch(stream, context->kernel("copyWords"), across, 1, arguments);
                        if (release) context->release(other);
                        if (across == 0) {   // held after the refusal, then its own memory is given back: it must not be sent
                            void* const                 gone    = context->allocate(words * 4);
                            const lm::streams::Argument later[] = {{&source, 8, 8, true}, {&gone, 8, 8, true}, {&words, 4, 4, false}};
                            context->launch(stream, context->kernel("copyWords"), 1, 1, later);
                            context->release(gone);
                        }
                        context->record(stream, over);
                        context->wait(over);
                        return true;
                    }
                    catch (const lm::streams::Failure&) {
                        return false;
                    }
                };
                for (std::uint32_t i = 0; i < words; ++i) from[i] = i + 1, to[i] = 0;
                expect(!ends(0, true), "the refusal is not lost");
                expect(ends(1, true) && std::equal(from, from + words, to), "it is told once");
                context->dropEvent(over);
                context->closeStream(stream);
                context->releaseHost(from);
                context->releaseHost(to);
            });
        });
    });
}};

/// A kernel is launched without waiting: what it does wrong is only known later, by the event that follows it. The driver then refuses
/// CUDA to the whole process, hence a scenario that only runs when it is asked for, alone.
const Scenario cudaLost{"A CUDA kernel that fails is told by the wait that follows, and Vulkan takes over", [] {
    given("every CUDA device of the machine, and a kernel that writes to no memory", [&] {
        then("the failure says that the device is lost, and the next device opened is one of Vulkan, with the reason", [&] {
            if (std::getenv("LOCALMIND_TEST_LOST_GPU") == nullptr) return skip("LOCALMIND_TEST_LOST_GPU is not set");
            onEveryCard([](int index) {
                const auto                  context = lm::cuda::openContext(index);
                constexpr std::uint32_t     words   = 64;
                const void* const           source  = context->allocateHost(words * 4);
                void* const                 target  = nullptr;
                const auto                  stream  = context->openStream();
                const auto                  over    = context->makeEvent();
                const lm::streams::Argument arguments[] = {{&source, 8, 8, true}, {&target, 8, 8, true}, {&words, 4, 4, false}};
                bool lost = false;
                try {
                    context->launch(stream, context->kernel("copyWords"), 1, 1, arguments);
                    context->record(stream, over);
                    context->wait(over);
                }
                catch (const lm::streams::Failure& failure) {
                    std::printf("%s\n", failure.what());
                    lost = failure.lost;
                }
                expect(lost, "the device is lost");
                for (const auto& gpu : lm::hw::enumerateVulkan()) {
                    if (gpu.pciAddress != lm::cuda::runtime().devices[static_cast<std::size_t>(index)].pciAddress) continue;
                    const auto opened = lm::compute::openWith(lm::compute::Api::cuda, gpu.vulkanIndex);
                    std::printf("instead: %s\n", opened.instead.c_str());
                    expect(opened.api == lm::compute::Api::vulkan && !opened.instead.empty(), "Vulkan opens the card, and says why");
                }
            });
        });
    });
}};

}   // namespace
