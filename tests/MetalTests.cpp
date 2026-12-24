// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — tests
// Role: Scenarios of the Metal backend: the devices of the machine or why there is none, its streams, and what its kernels compute.
// Thread: main thread | Alloc: heap
// LLM: Scenarios are capture-less lambdas; those that compute are skipped without an Apple GPU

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
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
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
import lm.cuda;
import lm.hip;
import lm.metal;
import lm.hw;
import lm.json;
import lm.kernels;
import lm.streams;

using namespace webfront::bdd;

#include "Adapters.hpp"
#include "DeviceChecks.hpp"

namespace {

/// The devices LocalMind computes on; the scenario is skipped without one.
std::vector<int> usable() {
    std::vector<int> out;
    for (const auto& d : lm::metal::runtime().devices)
        if (d.unsupported.empty()) out.push_back(d.index);
    if (out.empty()) skip("no Metal device LocalMind has kernels for");
    return out;
}

const Scenario metalDevices{"The Metal devices of the machine are told, or why there is none", [] {
    given("this machine, and a list of two devices of which one is not supported", [&] {
        then("each device can compute or has a reason, and only one that can is found by its name", [&] {
            const auto& runtime = lm::metal::runtime();
            const auto  told    = lm::metal::report(runtime);
            expect(runtime.unavailable.empty() != runtime.devices.empty() && told["unavailable"].str() == runtime.unavailable, "devices, or a reason");
            expect(told["built"].asBool() == lm::metal::built() && lm::metal::kernelSource().empty() != lm::metal::built(), "the kernels come with the backend");
            expect(lm::metal::built() || !runtime.unavailable.empty(), "a build without it has no device");
            for (const auto& d : runtime.devices) std::printf("Metal: %s, Apple family %u, %s\n", d.name.c_str(), d.family, d.unsupported.empty() ? "supported" : d.unsupported.c_str());

            lm::metal::Runtime two;
            two.devices.resize(2);
            two.devices[0].name = "a card", two.devices[0].unsupported = "no kernels";
            two.devices[1].name = "Apple", two.devices[1].index = 1;
            expect(lm::metal::named(two, "a card") == nullptr && lm::metal::named(two, "Apple M9") == nullptr, "an unsupported device and an unknown name");
            expect(lm::metal::named(two, "Apple") == &two.devices[1], "the one that can compute");
        });
    });
}};

template <class... Arguments>
void launch(lm::streams::Context& context, lm::streams::Stream stream, lm::streams::Kernel kernel, std::uint32_t groups, Arguments... arguments) {
    const lm::streams::Argument each[] = {{&arguments, static_cast<std::uint32_t>(sizeof(Arguments)), static_cast<std::uint32_t>(alignof(Arguments)), std::is_pointer_v<Arguments>}...};
    context.launch(stream, kernel, groups, 1, each);
}

const Scenario metalStreams{"Metal streams run in order, wait for one another and give their time", [] {
    given("every Metal device LocalMind computes on", [&] {
        then("bytes go through device memory and come back, across two streams", [&] {
            for (const int index : usable()) {
                const auto              context = lm::metal::openContext(index);
                constexpr std::uint32_t words   = 1U << 16;
                constexpr std::size_t   bytes   = words * sizeof(std::uint32_t);
                auto* const from = static_cast<std::uint32_t*>(context->allocateHost(bytes));
                auto* const back = static_cast<std::uint32_t*>(context->allocateHost(bytes));
                auto* const one  = static_cast<std::uint32_t*>(context->allocate(bytes));
                auto* const two  = static_cast<std::uint32_t*>(context->allocate(bytes));
                expect(from != nullptr && back != nullptr && one != nullptr && two != nullptr, "memory on both sides");
                for (std::uint32_t i = 0; i < words; ++i) from[i] = i * 2654435761U;
                const auto first = context->openStream(), second = context->openStream();
                const auto copy  = context->kernel("copyWords");
                std::array<lm::streams::Event, 4> events{};
                for (auto& event : events) event = context->makeEvent();
                expect(context->over(events[3]), "an event that was never recorded holds nothing back");

                context->stamp(first, events[0]);
                context->copy(first, one, from, bytes);                                       // a transfer
                launch(*context, first, copy, words / 64, static_cast<const void*>(one), static_cast<void*>(two), words);   // a kernel, device to device
                context->zero(first, one, bytes);                                             // over what the kernel has read
                context->stamp(first, events[1]);
                context->record(first, events[2]);
                context->follow(second, events[2]);
                launch(*context, second, copy, words / 64 - 1, static_cast<const void*>(two + 64), static_cast<void*>(back + 64), words - 64);   // inside both, to the host
                context->copy(second, back, one, 64 * sizeof(std::uint32_t));
                context->record(second, events[3]);
                context->wait(events[3]);
                expect(context->over(events[2]) && context->over(events[3]), "both are over, the first since the second waited for it");
                expect(std::equal(from + 64, from + words, back + 64), "the words that went through the two streams");
                expect(std::all_of(back, back + 64, [](std::uint32_t word) { return word == 0; }), "the zeros written after the kernel");
                try {
                    const double seconds = context->secondsBetween(events[0], events[1]);
                    std::printf("between the stamps: %.1f us\n", seconds * 1e6);
                    expect(seconds > 0 && seconds < 5, "a time between the two stamps");
                }
                catch (const std::runtime_error&) {
                    std::printf("no clock on this device\n");
                }
                const auto refused = [](auto&& call) {
                    try {
                        call();
                        return false;
                    }
                    catch (const std::runtime_error&) {
                        return true;
                    }
                };
                expect(refused([&] { context->copy(first, back, back + words + 1, 4); }), "an address outside the memory of the context is refused");
                expect(refused([&] { context->copy(first, two, one + 1, bytes); }) && refused([&] { context->zero(first, two + words - 1, 8); }), "so is a range that leaves its buffer");

                const auto third = context->openStream();   // an event outlives the stream that recorded it
                context->copy(third, two, from, bytes);
                context->record(third, events[0]);
                context->zero(third, back, bytes);   // after the end it recorded: done all the same
                context->closeStream(third);
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                const auto wiped = [&] { return std::atomic_ref(back[words - 1]).load() == 0; };
                while (!wiped() && std::chrono::steady_clock::now() < until) std::this_thread::yield();
                expect(wiped(), "work whose end nobody recorded is not lost with its stream");
                context->follow(first, events[0]);
                context->copy(first, back, two, bytes);
                context->record(first, events[1]);
                context->wait(events[1]);
                expect(std::equal(from, from + words, back), "what a closed stream had been given is done, and followed");
                launch(*context, first, copy, words / 64, static_cast<const void*>(from), static_cast<void*>(two), words);
                auto* const late = static_cast<std::uint32_t*>(context->allocate(bytes));   // while the stream holds a pass
                launch(*context, first, copy, words / 64, static_cast<const void*>(two), static_cast<void*>(late), words);
                context->zero(first, two, bytes);
                launch(*context, first, copy, words / 64, static_cast<const void*>(late), static_cast<void*>(back), words);
                context->record(first, events[2]);
                context->wait(events[2]);
                expect(std::equal(from, from + words, back), "memory allocated between two launches is used by the second");
                context->release(late);
                for (const auto event : events) context->dropEvent(event);
                context->closeStream(nullptr);   // of a device that never opened it
                context->closeStream(second);
                context->closeStream(first);
                for (void* memory : {static_cast<void*>(one), static_cast<void*>(two)}) context->release(memory);
                context->releaseHost(from);
                context->releaseHost(back);
            }
        });
    });
}};

const Scenario metalProducts{"Metal products against the CPU", [] {
    given("every Metal device LocalMind computes on", [&] {
        then("BF16, FP8 and GGUF products give the results of the CPU", [&] {
            for (const int index : usable()) {
                const auto device = lm::compute::openMetal(index);
                denseProducts(*device);
                blockProducts(*device);
                roundedProducts(*device);
            }
        });
    });
}};

const Scenario metalExperts{"Metal experts against the CPU", [] {
    given("every Metal device LocalMind computes on", [&] {
        then("experts on floats and on int8 activations give the results of the CPU, and a cancelled submission gives nothing", [&] {
            for (const int index : usable())
                for (const bool shared : {false, true}) routedExperts([&] { return lm::compute::openMetal(index, shared); });
        });
    });
}};

constexpr std::size_t latentSize = 768, hiddenSize = 4096, expertCodes = latentSize * hiddenSize / 2, expertScales = expertCodes / 16;

/// The four tensors of an expert, one after the other, as a file holds them.
std::vector<std::uint8_t> expertBytes(unsigned seed) {
    std::vector<std::uint8_t> out(2 * (expertCodes + expertScales));
    std::mt19937              random(seed);
    for (auto& byte : out) byte = static_cast<std::uint8_t>(random());
    for (const std::size_t at : {expertCodes, 2 * expertCodes + expertScales}) std::fill_n(out.begin() + static_cast<std::ptrdiff_t>(at), expertScales, std::uint8_t{118});
    return out;
}
lm::compute::Device::ExpertUpload uploadOf(std::uint32_t slot, const std::vector<std::uint8_t>& bytes) {
    const auto* const at = bytes.data();
    return {slot, at, at + expertCodes, at + expertCodes + expertScales, at + 2 * expertCodes + expertScales};
}

const Scenario expertDestinations{"An expert read from a file straight into its slot computes what a stored one does", [] {
    given("every Metal device LocalMind computes on, and an expert in a file", [&] {
        then("a slot of shared memory takes the read; private memory has no destination", [&] {
            const auto            bytes = expertBytes(5);
            const auto            path  = std::filesystem::temp_directory_path() / "localmind_metal_expert.bin";
            std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            const std::vector<float> input(latentSize, 0.5F);
            const std::uint32_t      slots[] = {0, 1};
            for (const int index : usable()) {
                const auto alone = lm::compute::openMetal(index, false), device = lm::compute::openMetal(index, true);
                for (const auto& each : {alone.get(), device.get()}) each->configureExperts(latentSize, hiddenSize, 16.0F, true, 2);
                expect(alone->expertDestination(0).empty(), "memory of the device alone is reached by storeExperts()");
                const lm::compute::Device::ExpertUpload stored[] = {uploadOf(0, bytes)};
                device->storeExperts(stored);
                const auto to = device->expertDestination(1);
                expect(to.size() == bytes.size() && reinterpret_cast<std::uintptr_t>(to.data()) % 4096 == 0, "a slot, where a read past the cache of the system can land");
                std::ifstream(path, std::ios::binary).read(reinterpret_cast<char*>(to.data()), static_cast<std::streamsize>(to.size()));
                std::vector<float> out(2 * latentSize);
                device->submitExperts(slots, input.data());
                device->collectExperts(out.data());
                expect(std::equal(out.begin(), out.begin() + latentSize, out.begin() + latentSize) && std::ranges::any_of(out, [](float v) { return v != 0; }), "the bits of the stored expert");
            }
            std::filesystem::remove(path);
        });
    });
}};

const Scenario storedWhileComputed{"An expert stored while its slot is computed leaves the results of the one before", [] {
    given("every Metal device LocalMind computes on, with experts in shared memory", [&] {
        then("each batch has the experts its slots held when it was submitted", [&] {
            const std::vector<std::vector<std::uint8_t>> experts{expertBytes(1), expertBytes(2)};
            const std::vector<float>                     input(latentSize, 0.5F);
            std::array<std::uint32_t, 10>                slots{};
            std::iota(slots.begin(), slots.end(), 0U);
            const auto all = [&](std::size_t which) {
                std::vector<lm::compute::Device::ExpertUpload> out;
                for (const auto slot : slots) out.push_back(uploadOf(slot, experts[which]));
                return out;
            };
            for (const int index : usable()) {
                const auto device = lm::compute::openMetal(index, true);
                device->configureExperts(latentSize, hiddenSize, 16.0F, true, 10);
                std::array<std::vector<float>, 2> expected;
                for (std::size_t which : {0, 1}) {
                    expected[which].resize(slots.size() * latentSize);
                    device->storeExperts(all(which));
                    device->submitExperts(slots, input.data());
                    device->collectExperts(expected[which].data());
                }
                expect(expected[0] != expected[1], "two experts that differ");
                bool kept = true;
                for (std::size_t round = 0; round < 20; ++round) {   // the slots hold the second when the first is stored over it, and so on
                    std::vector<float> got(slots.size() * latentSize);
                    device->submitExperts(slots, input.data());
                    device->storeExperts(all(round % 2));
                    device->collectExperts(got.data());
                    kept = kept && got == expected[1 - round % 2];
                }
                expect(kept, "a batch never reads an expert stored after it");
            }
        });
    });
}};

const Scenario arenaCost{"Cost of private and shared expert arenas on Metal", [] {
    given("LOCALMIND_TEST_TIMING and every Metal device LocalMind computes on", [&] {
        then("experts stored, then computed, with the processor idle and with its threads reading memory", [&] {
            if (std::getenv("LOCALMIND_TEST_TIMING") == nullptr) return skip("give LOCALMIND_TEST_TIMING=1 to measure");
            using Clock = std::chrono::steady_clock;
            std::vector<std::vector<std::uint8_t>> experts;
            for (unsigned e = 0; e < 10; ++e) experts.push_back(expertBytes(e));
            const std::vector<float> input(latentSize, 0.5F);
            for (const int index : usable()) {
                std::array<std::unique_ptr<lm::compute::Device>, 2> devices{lm::compute::openMetal(index, false), lm::compute::openMetal(index, true)};
                std::array<std::uint32_t, 10> slots{};
                std::iota(slots.begin(), slots.end(), 0U);
                for (const auto& device : devices) device->configureExperts(latentSize, hiddenSize, 16.0F, true, 10);
                for (const unsigned readers : {0U, 4U}) {
                    std::atomic<bool>        over = false;
                    std::atomic<std::uint64_t> sum = 0, passes = 0;
                    std::vector<std::jthread> threads;
                    for (unsigned t = 0; t < readers; ++t)
                        threads.emplace_back([&] {   // as the experts the processor computes: 64 MiB, beyond its caches
                            const std::vector<std::uint64_t> memory(std::size_t{8} << 20, 1);
                            while (!over) sum += std::accumulate(memory.begin(), memory.end(), std::uint64_t{0}), ++passes;
                        });
                    std::array<std::array<std::vector<double>, 3>, 2> took;
                    const auto began = Clock::now();
                    for (int round = 0; round < 200; ++round)
                        for (std::size_t which : {round % 2, 1 - round % 2}) {   // interleaved: both see the same machine
                            auto&      device = *devices[which];
                            const auto timed  = [&](std::size_t what, auto&& call) {
                                const auto start = Clock::now();
                                call();
                                took[which][what].push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
                            };
                            std::vector<lm::compute::Device::ExpertUpload> uploads;
                            for (std::uint32_t s = 0; s < 10; ++s) uploads.push_back(uploadOf(s, experts[(s + static_cast<unsigned>(round)) % 10]));
                            std::vector<float> out(10 * latentSize);
                            timed(0, [&] { device.storeExperts(std::span(uploads).first(1)); });
                            timed(1, [&] { device.storeExperts(uploads); });
                            timed(2, [&] {
                                device.submitExperts(slots, input.data());
                                device.collectExperts(out.data());
                            });
                        }
                    const double seconds = std::chrono::duration<double>(Clock::now() - began).count();
                    over = true;
                    threads.clear();
                    for (std::size_t which = 0; which < 2; ++which)
                        for (std::size_t what = 0; what < 3; ++what) {
                            auto& all = took[which][what];
                            std::ranges::sort(all);
                            std::printf("| %s arenas | %u threads reading | %s | p50 %.0f us | p95 %.0f us |\n", which == 0 ? "private" : "shared", readers,
                                        std::array{"one expert stored", "ten experts stored", "ten experts computed"}[what], all[all.size() / 2], all[all.size() * 95 / 100]);
                        }
                    if (readers != 0) std::printf("the threads read %.1f GB/s meanwhile\n", static_cast<double>(passes) * 67.1e6 / seconds / 1e9);
                }
            }
        });
    });
}};

const Scenario metalEncoder{"Metal products and attention of the vision encoder against the CPU", [] {
    given("every Metal device LocalMind computes on", [&] {
        then("matrices with many vectors and full attention give the results of the CPU", [&] {
            for (const int index : usable()) encoderOperations(*lm::compute::openMetal(index));
        });
    });
}};

const Scenario encoderSpeed{"Speed of the vision operations through each API that drives a device", [] {
    given("LOCALMIND_TEST_TIMING and every adapter", [&] {
        then("the matrices and the attention of a block, over 1 024 patches", [&] {
            if (std::getenv("LOCALMIND_TEST_TIMING") == nullptr) return skip("give LOCALMIND_TEST_TIMING=1 to measure");
            constexpr std::size_t patches = 1024, width = 2048, hidden = 3 * width, head = 128;
            std::vector<std::uint16_t> weights(hidden * width);
            std::mt19937               random(3);
            for (auto& w : weights) w = static_cast<std::uint16_t>((random() & 0x8000U) | (0x3B00U + random() % 0x80U));
            std::vector<float> x(patches * width, 0.01F), wide(patches * hidden), out(patches * width);
            for (const auto& gpu : adapters()) {
                const auto device = gpu.open();
                const auto timed  = [&](const char* what, auto&& call) {
                    std::vector<double> took;
                    call();
                    for (const auto began = std::chrono::steady_clock::now(); took.size() < 5 || std::chrono::steady_clock::now() - began < std::chrono::milliseconds(1500);) {
                        const auto start = std::chrono::steady_clock::now();
                        call();
                        took.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
                    }
                    std::ranges::sort(took);
                    std::printf("| %s | %s | p50 %.1f ms | p95 %.1f ms |\n", device->name().c_str(), what, took[took.size() / 2], took[took.size() * 95 / 100]);
                };
                timed("6144 x 2048 by 1024 patches", [&] { device->matmul(weights.data(), hidden, width, x.data(), patches, wide.data()); });
                timed("2048 x 6144 by 1024 patches", [&] { device->matmul(weights.data(), width, hidden, wide.data(), patches, out.data()); });
                timed("attention over 1024 patches, 16 heads", [&] { device->attend(wide.data(), wide.data() + patches * width, wide.data() + 2 * patches * width, patches, width, head, out.data()); });
            }
        });
    });
}};

}   // namespace
