// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — tests
// Role: Scenarios of the Direct3D 12 adapters: those LocalMind refuses, libraries that are missing or are something else, a card that Vulkan shows too, linked cards, and the adapters of the machine, one of them as streams, and what its products give.
// Thread: main thread | Alloc: heap
// LLM: Scenarios are capture-less lambdas; the one that needs an adapter is skipped without. None needs a GPU: Windows has a software adapter

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.compute;
import lm.d3d12;
import lm.hw;
import lm.json;
import lm.kernels;
import lm.streams;

using namespace webfront::bdd;

#include "DeviceChecks.hpp"
#include "SpeedChecks.hpp"
#include "StreamChecks.hpp"

namespace {

constexpr std::uint64_t GiB = std::uint64_t{1} << 30;

/// The adapters the kernels run on, the software one included; the scenario is skipped without one.
std::vector<int> usable() {
    std::vector<int> out;
    for (const auto& d : lm::d3d12::runtime().devices)
        if (d.unsupported.empty() && lm::d3d12::hasKernels()) out.push_back(d.index);
    if (out.empty()) skip("no Direct3D 12 adapter LocalMind has kernels for");
    return out;
}

/// Whether the call is refused with a reason.
template <class Call>
bool refused(Call&& call) {
    try {
        call();
        return false;
    }
    catch (const std::runtime_error&) {
        return true;
    }
}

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
            expect(lm::d3d12::at(runtime, "0100000000000000", 2) == &runtime.devices[1] && lm::d3d12::at(runtime, "0100000000000000", 1) == &runtime.devices[0], "each is found by its own node");
            expect(lm::d3d12::at(runtime, "0300000000000000", 1) == nullptr && lm::d3d12::at(runtime, "", 1) == nullptr, "none for a card that is not there, or that Vulkan does not identify");
            runtime.devices[0].software = true;
            expect(lm::d3d12::at(runtime, "0100000000000000", 1) == nullptr, "the software adapter is never a card of Vulkan");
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

const Scenario d3d12Streams{"Direct3D 12 streams run in order, wait for one another and give their time", [] {
    given("every Direct3D 12 adapter LocalMind has kernels for", [&] {
        then("bytes go through the memory of the adapter and come back, across two streams", [&] {
            for (const int index : usable()) streamsInOrder(*lm::d3d12::openContext(index));
        });
    });
}};

const Scenario d3d12Lifetimes{"Memory given back while a Direct3D 12 stream still names it outlives that work", [] {
    given("every Direct3D 12 adapter LocalMind has kernels for, and transfers nobody has waited for", [&] {
        then("uploads and readbacks end before their buffers go, whether their list was sent or not", [&] {
            constexpr std::uint32_t words = 5U << 20;   // more than one launch sets to zero
            constexpr std::size_t   bytes = words * sizeof(std::uint32_t);
            for (const int index : usable()) {
                const auto  context = lm::d3d12::openContext(index);
                const auto  stream  = context->openStream();
                const auto  event   = context->makeEvent();
                auto* const back    = static_cast<std::uint32_t*>(context->allocateHost(bytes));
                expect(back != nullptr, "memory of the host");
                bool kept = true;
                for (std::uint32_t round = 0; round < 6; ++round) {
                    auto* const from   = static_cast<std::uint32_t*>(context->allocateHost(bytes));
                    void* const inside = context->allocate(bytes);
                    expect(from != nullptr && inside != nullptr, "memory on both sides");
                    for (std::uint32_t i = 0; i < words; ++i) from[i] = i * 2654435761U + round;
                    context->copy(stream, inside, from, bytes);
                    context->copy(stream, back, inside, bytes);
                    if (round % 2 == 0) context->record(stream, event);
                    context->releaseHost(from);
                    context->release(inside);
                    for (std::uint32_t i = 0; i < words; i += 4099) kept = kept && back[i] == i * 2654435761U + round;
                }
                expect(kept, "every transfer was whole when its buffers went");

                context->zero(stream, back, bytes);
                context->record(stream, event);
                context->wait(event);
                expect(std::all_of(back, back + words, [](std::uint32_t word) { return word == 0; }), "a range longer than a launch is set to zero");
                context->dropEvent(event);
                context->closeStream(stream);
                context->releaseHost(back);
            }
        });
    });
}};

const Scenario d3d12Order{"Many Direct3D 12 submissions that nobody waits for keep their order", [] {
    given("every Direct3D 12 adapter LocalMind has kernels for, and two buffers written by turns", [&] {
        then("each submission sees what the one before wrote, copies to one place included", [&] {
            constexpr std::uint32_t words = 1000;   // the last workgroup is not full
            constexpr std::size_t   bytes = words * sizeof(std::uint32_t);
            for (const int index : usable()) {
                const auto                       context = lm::d3d12::openContext(index);
                const auto                       kernel  = context->kernel("copyWords");
                const auto                       other = context->openStream(), stream = context->openStream();
                std::array<lm::streams::Event, 2> events{context->makeEvent(), context->makeEvent()};
                auto* const                      host = static_cast<std::uint32_t*>(context->allocateHost(65 * bytes));
                auto* const                      one  = static_cast<std::uint32_t*>(context->allocate(bytes));
                auto* const                      two  = static_cast<std::uint32_t*>(context->allocate(bytes));
                for (std::uint32_t i = 0; i < 65 * words; ++i) host[i] = i < 64 * words ? i ^ 0x5A5A5A5AU : 0;
                for (std::uint32_t round = 0; round < 64; ++round) {   // the last copy to the same place wins, and only then does the kernel read it
                    const auto on = round % 2 == 0 ? stream : other;
                    if (round > 0) context->follow(on, events[(round + 1) % 2]);
                    context->copy(on, one, host + std::size_t{(round + 1) % 64} * words, bytes);
                    context->copy(on, one, host + std::size_t{round} * words, bytes);
                    launch(*context, on, kernel, (words + 63) / 64, static_cast<const void*>(one), static_cast<void*>(two), words);
                    context->record(on, events[round % 2]);
                }
                context->copy(other, host + std::size_t{64} * words, two, bytes);
                context->record(other, events[0]);
                context->wait(events[0]);
                expect(std::equal(host + std::size_t{63} * words, host + std::size_t{64} * words, host + std::size_t{64} * words), "the words of the last submission");
                // An event dropped before its list is sent leaves its time to be written: the next events have their own.
                for (int round = 0; round < 50; ++round) {
                    const auto dropped = context->makeEvent(), before = context->makeEvent(), after = context->makeEvent();
                    context->stamp(stream, dropped);
                    context->dropEvent(dropped);
                    context->stamp(other, before);
                    context->copy(other, two, host, bytes);
                    context->stamp(other, after);
                    context->record(stream, events[0]);
                    context->record(other, events[1]);
                    context->wait(events[1]);
                    const double seconds = context->secondsBetween(before, after);
                    expect(seconds >= 0 && seconds < 5, "the time between the two events that were kept");
                    for (const auto each : {before, after}) context->dropEvent(each);
                }
                for (const auto event : events) context->dropEvent(event);
                for (const auto each : {stream, other}) context->closeStream(each);
                for (auto* const memory : {one, two}) context->release(memory);
                context->releaseHost(host);
            }
        });
    });
}};

const Scenario d3d12Tables{"A Direct3D 12 kernel reads the buffer its table names, just written or in the place of another", [] {
    given("every Direct3D 12 adapter LocalMind has kernels for, and an expert of one row", [&] {
        then("each buffer is read as the copy before left it, though its descriptor served another one", [&] {
            struct Slots {
                std::uint64_t arenas;
                std::uint32_t count, perArena, slotWords;
            };
            struct Matrix {
                std::uint32_t codes, scales, rows, groups;
            };
            for (const int index : usable()) {
                const auto  context = lm::d3d12::openContext(index);
                const auto  stream  = context->openStream();
                const auto  event   = context->makeEvent();
                const auto  product = context->kernel("expertProduct");
                auto* const host    = static_cast<std::uint32_t*>(context->allocateHost(1024));
                auto* const table   = static_cast<std::uint32_t*>(context->allocate(64));
                auto* const inside  = static_cast<std::uint32_t*>(context->allocate(256));   // the slots, then the input at 32
                expect(refused([&] { (void)context->kernelAddress(inside + 1); }), "a place inside a buffer has no descriptor");
                expect(context->kernelAddress(table) == context->kernelAddress(table), "a buffer keeps its descriptor");
                std::uint64_t before = UINT64_MAX;
                bool          right = true, again = true;
                for (std::uint32_t round = 0; round < 4; ++round) {
                    auto* const   arena = static_cast<std::uint32_t*>(context->allocate(64));
                    const auto    named = context->kernelAddress(arena);
                    std::memset(host, 0, 1024);
                    for (std::uint32_t i = 0; i < 4; ++i) host[i] = 0x22222222U;   // 32 codes of 1.0
                    host[4] = 127 + round;                                         // times 2^round
                    std::memcpy(host + 64, &named, sizeof named);
                    for (std::uint32_t i = 0; i < 32; ++i) host[128 + 32 + i] = std::bit_cast<std::uint32_t>(1.0F);
                    context->copy(stream, table, host + 64, 64);
                    context->copy(stream, inside, host + 128, 256);
                    context->copy(stream, arena, host, 64);   // in the list of the launch, which no argument tells of it
                    launch(*context, stream, product, 1, static_cast<const void*>(nullptr), Slots{context->kernelAddress(table), 1, 1, 8}, Matrix{0, 4, 1, 1}, static_cast<const void*>(inside),
                           reinterpret_cast<const float*>(inside + 32), std::uint32_t{0}, reinterpret_cast<float*>(host + 200), static_cast<const float*>(nullptr));
                    context->copy(stream, host + 220, arena, 4);
                    context->record(stream, event);
                    context->wait(event);
                    right  = right && std::bit_cast<float>(host[200]) == 32.0F * static_cast<float>(1U << round);
                    again  = again && (before == UINT64_MAX || named == before);
                    before = named;
                    context->release(arena);
                }
                expect(right, "the product of the weights just copied");
                expect(again, "the descriptor of a buffer that is gone serves the next one");
                context->dropEvent(event);
                context->closeStream(stream);
            }
        });
    });
}};

const Scenario d3d12Asked{"What a Direct3D 12 context cannot do is refused with a reason", [] {
    given("an adapter that is not there, and every one LocalMind has kernels for", [&] {
        then("neither the device nor the context is lost", [&] {
            expect(refused([] { (void)lm::d3d12::openContext(-1); }) && refused([] { (void)lm::d3d12::openContext(1000); }), "no such adapter");
            for (const int index : usable()) {
                const auto            context = lm::d3d12::openContext(index);
                const auto            stream  = context->openStream();
                const auto            event   = context->makeEvent();
                auto* const           host    = static_cast<std::uint32_t*>(context->allocateHost(256));
                auto* const           inside  = static_cast<std::uint32_t*>(context->allocate(256));
                const auto            copy    = context->kernel("copyWords");
                constexpr std::uint32_t words = 64;
                expect(context->allocate(std::uint64_t{1} << 50) == nullptr && context->allocate(0) == nullptr && context->allocateHost(0) == nullptr, "memory there is not, and none");
                expect(refused([&] { (void)context->kernel("noSuchKernel"); }), "a kernel that does not exist");
                expect(refused([&] { launch(*context, stream, context->kernel("matmatBf16"), 65536, static_cast<const void*>(host), static_cast<const void*>(host), static_cast<void*>(inside), words, words, words); }),
                       "more workgroups than a launch over two dimensions takes");
                expect(refused([&] { launch(*context, stream, copy, 1, static_cast<const void*>(host), static_cast<void*>(inside + words), words); }), "a kernel that would write after a buffer");
                expect(refused([&] { context->copy(stream, inside + 1, inside, 4); }) && refused([&] { context->zero(stream, inside, 3); }), "a copy within a buffer, and part of a word");
                expect(refused([&] { (void)context->secondsBetween(event, event); }), "the time of events that took none");
                for (std::uint32_t i = 0; i < words; ++i) host[i] = i;
                context->copy(stream, inside, host, 256);
                context->zero(stream, host, 256);
                context->copy(stream, host, inside, 256);
                context->record(stream, event);
                context->wait(event);
                bool same = true;
                for (std::uint32_t i = 0; i < words; ++i) same = same && host[i] == i;
                expect(same, "the context still computes");
                context->dropEvent(event);
                context->closeStream(stream);
            }
        });
    });
}};

const Scenario d3d12Products{"Direct3D 12 products against the CPU", [] {
    given("every Direct3D 12 adapter LocalMind has kernels for", [&] {
        then("BF16, FP8 and GGUF products give the results of the CPU, and a vector the same bits alone and among others", [&] {
            for (const int index : usable()) {
                const auto device = lm::compute::openD3d12(index);
                denseProducts(*device);
                blockProducts(*device);
                roundedProducts(*device);
            }
        });
    });
}};

const Scenario d3d12Tall{"A Direct3D 12 product with more rows than an axis takes workgroups is that of the CPU", [] {
    given("every Direct3D 12 adapter LocalMind has kernels for, and matrices as tall as a vocabulary", [&] {
        then("every row is computed, and nothing is written after the last", [&] {
            constexpr std::size_t rows = 131'100, columns = 32;   // not a whole number of lines of 65535
            std::mt19937          random(11);
            std::vector<std::uint16_t> halves(rows * columns);
            std::vector<std::uint8_t>  codes(rows * columns), exponents(rows, 127);
            for (auto& v : halves) v = static_cast<std::uint16_t>((random() & 0x8000U) | (0x3E00U + random() % 0x100U));
            for (auto& v : codes) v = static_cast<std::uint8_t>((random() & 0x80U) | (random() % 0x78U));
            std::vector<float> x(columns), expected(rows), alone(rows), given(rows), after(64), fp8(rows);
            for (auto& v : x) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 700.0F;
            lm::kernels::matvecBf16(halves.data(), rows, columns, x.data(), expected.data());
            for (const int index : usable()) {
                const auto device = lm::compute::openD3d12(index);
                const auto matrix = device->addMatrix(halves.data(), rows, columns), small = device->addMatrixFp8(codes.data(), exponents.data(), rows, columns);
                const auto last   = device->addMatrixFp8(codes.data() + (rows - 64) * columns, exponents.data(), 64, columns);
                std::vector<float> ends(64);
                const lm::compute::Operation each[] = {{matrix, x.data(), alone.data()}, {small, x.data(), fp8.data()}, {last, x.data(), ends.data()}};
                device->run(each);
                device->reserveWorkingMemory(256 + rows + 64);
                const std::vector<float> guard(64, 7.0F);
                lm::compute::Program     program;
                program.upload(x.data(), 0, columns);
                program.upload(guard.data(), 256 + rows, 64);
                program.matvec(matrix, 0, 256);
                program.download(256, given.data(), rows);
                program.download(256 + rows, after.data(), 64);
                device->run(program);
                float worst = 0;
                for (std::size_t i = 0; i < rows; ++i) worst = std::max(worst, std::fabs(expected[i] - alone[i]));
                expect(worst < 1e-3F, "the product of the CPU");
                expect(given == alone && after == guard, "the same in a program, and nothing after it");
                expect(std::equal(ends.begin(), ends.end(), fp8.end() - 64), "the last rows of an FP8 matrix are those of these rows alone");
            }
        });
    });
}};

const Scenario d3d12Experts{"Direct3D 12 experts against the CPU", [] {
    given("every Direct3D 12 adapter LocalMind has kernels for", [&] {
        then("two routed experts give the results of the CPU, with float and int8 activations", [&] {
            for (const int index : usable()) routedExperts([index] { return lm::compute::openD3d12(index); });
        });
    });
}};

const Scenario d3d12Encoder{"Direct3D 12 products and attention of the vision encoder against the CPU", [] {
    given("every Direct3D 12 adapter LocalMind has kernels for", [&] {
        then("matrices with many vectors and full attention give the results of the CPU", [&] {
            for (const int index : usable()) encoderOperations(*lm::compute::openD3d12(index));
        });
    });
}};

const Scenario d3d12Speed{"Speed of the products and of the experts through Direct3D 12", [] {
    given("LOCALMIND_TEST_TIMING and every card LocalMind has Direct3D 12 kernels for", [&] {
        then("the time of each is printed, as the speed of a device through each API gives it", [&] {
            if (std::getenv("LOCALMIND_TEST_TIMING") == nullptr) return skip("LOCALMIND_TEST_TIMING is not set");
            for (const int index : usable()) {
                if (lm::d3d12::runtime().devices[static_cast<std::size_t>(index)].software) continue;
                std::mt19937 random(3);
                const auto   device = lm::compute::openD3d12(index);
                denseSpeed(*device, random);
                expertSpeed(*device, random);
            }
        });
    });
}};

}   // namespace
