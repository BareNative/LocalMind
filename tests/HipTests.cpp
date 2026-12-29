// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — tests
// Role: Scenarios of the HIP runtime: the AMD targets, a runtime that is missing or is something else, the devices of the machine, and what its kernels compute.
// Thread: main thread | Alloc: heap
// LLM: Scenarios are capture-less lambdas; those that need the compiler of ROCm or a device are skipped without

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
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
#include "Timing.hpp"

import lm.compute;
import lm.cuda;
import lm.d3d12;
import lm.hip;
import lm.metal;
import lm.hw;
import lm.json;
import lm.kernels;

using namespace webfront::bdd;

#include "Adapters.hpp"
#include "DeviceChecks.hpp"
#include "SpeedChecks.hpp"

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

const Scenario hipPeers{"Each direction between two HIP cards has its own answer", [] {
    given("two cards of which only the first reaches the other, and one LocalMind has no kernels for", [&] {
        then("each ordered pair of the two is asked once, and the report gives both answers", [&] {
            lm::hip::Runtime runtime;
            runtime.devices                = {device(0, "0000:65:00.0", 1), device(1, "0000:03:00.0", 1), device(2, "0000:83:00.0", 1)};
            runtime.devices[2].unsupported = "no kernels";
            runtime.peers                  = lm::hip::peersOf(runtime.devices, [](int from, int) {
                lm::hip::Peer peer;
                peer.direct = from == 0, peer.link = "PCIe", peer.hops = 2;
                if (!peer.direct) peer.unavailable = "refused";
                return peer;
            });
            expect(runtime.peers.size() == 2, "the third card is in no pair");
            expect(runtime.peers[0].from == 0 && runtime.peers[0].to == 1 && runtime.peers[0].direct, "from the first to the second");
            expect(runtime.peers[1].from == 1 && runtime.peers[1].to == 0 && !runtime.peers[1].direct, "and not back");
            const auto told = lm::hip::report(runtime, {});
            expect(told["peers"].items().size() == 2 && told["peers"].items()[1]["unavailable"].str() == "refused" && told["peers"].items()[0]["link"].str() == "PCIe", "the report tells both");
            expect(lm::hip::peersOf(std::span(runtime.devices).first(1), [](int, int) { return lm::hip::Peer{}; }).empty(), "one card has no pair");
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

/// Runs `check` on every HIP device LocalMind has kernels for; the scenario is skipped without one.
void onEveryDevice(void (*check)(lm::compute::Device&)) {
    const auto& runtime = lm::hip::runtime();
    if (!runtime.unavailable.empty()) return skip(runtime.unavailable);
    int tested = 0;
    for (const auto& d : runtime.devices) {
        if (!d.unsupported.empty() || withoutCompiler(d)) continue;
        const auto device = lm::compute::openHip(d.index);
        std::printf("HIP kernels on %s\n", device->name().c_str());
        check(*device);
        ++tested;
    }
    if (tested == 0) skip("no HIP device LocalMind can open");
}

const Scenario hipKernels{"The HIP kernels compile for each family of cards, without such a card", [] {
    given("one instruction set of each family", [&] {
        then("hiprtc accepts the kernels for it", [&] {
            const auto known = lm::hip::representatives();
            const auto first = lm::hip::compile(known.front());
            if (!first && first.error().find("not installed") != std::string::npos) return skip(first.error());
            if (!lm::hip::built()) return skip("built without HIP");
            for (const auto set : known) {
                const auto code    = lm::hip::compile(set);
                const auto context = webfront::bdd::info(std::string(set).c_str());
                if (!code) std::printf("%s\n", code.error().c_str());
                expect(code && !code->empty(), "code for this instruction set");
            }
            expect(!lm::hip::compile("gfx803"), "an unknown family is refused before the compiler sees it");
        });
    });
}};

const Scenario hipProducts{"HIP products against the CPU", [] {
    given("every HIP device of the machine", [&] {
        then("BF16, FP8 and GGUF products give the results of the CPU", [&] {
            onEveryDevice([](lm::compute::Device& device) {
                denseProducts(device);
                blockProducts(device);
                roundedProducts(device);
            });
        });
    });
}};

/// The largest error, against the largest reference value.
double error(const std::vector<float>& reference, const std::vector<float>& other) {
    double largest = 0, worst = 0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        largest = std::max(largest, std::abs(static_cast<double>(reference[i])));
        worst   = std::max(worst, std::abs(static_cast<double>(reference[i]) - other[i]));
    }
    return largest > 0 ? worst / largest : worst;
}

/// Eight matrices with inputs that stay the same, by one to nine vectors at once: more than a workgroup takes, and every number below. The
/// inputs and the outputs start at addresses no power of two divides, and the last rows are fewer than a workgroup of any family takes.
/// With LOCALMIND_TEST_TIMING, prints what the vectors take together and one after the other, on matrices of the size of the trunk.
void sharedLoads(lm::compute::Device& device) {
    using lm::compute::Program;
    using namespace lm::kernels;
    constexpr std::size_t   matrices = 8;
    constexpr std::uint32_t most     = 9;
    const bool              timed    = std::getenv("LOCALMIND_TEST_TIMING") != nullptr;
    const std::uint32_t     rows = timed ? 9216 : 603, columns = timed ? 3072 : 416;
    std::mt19937            random(427);
    struct Synthetic {
        std::vector<std::uint16_t> half;
        std::vector<std::uint8_t>  codes, exponents;
        lm::compute::MatrixId      id;
    };
    std::vector<Synthetic> all(matrices);
    for (std::size_t m = 0; m < matrices; ++m) {   // half of them BF16, half of them FP8
        auto& one = all[m];
        if (m % 2 == 0) {
            one.half.resize(std::size_t{rows} * columns);
            for (auto& w : one.half) w = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(std::uniform_real_distribution<float>(-0.5F, 0.5F)(random)) >> 16);
            one.id   = device.addMatrix(one.half.data(), rows, columns);
            continue;
        }
        one.codes.resize(std::size_t{rows} * columns), one.exponents.resize(std::size_t{rows} * columns / 32);
        for (auto& c : one.codes) c = static_cast<std::uint8_t>(random() & 0xF7);   // no NaN of E4M3
        for (auto& e : one.exponents) e = static_cast<std::uint8_t>(random() % 7 == 0 ? 0 : 118 + random() % 10);
        one.id = device.addMatrixFp8(one.codes.data(), one.exponents.data(), rows, columns);
    }
    std::vector<float> x(std::size_t{most} * columns);
    for (auto& v : x) v = std::uniform_real_distribution<float>(-2.0F, 2.0F)(random);
    const std::uint32_t xAt = 7, yAt = xAt + most * columns + 6;
    device.reserveWorkingMemory(yAt + std::size_t{most} * rows);
    Program inputs;
    inputs.upload(x.data(), xAt, most * columns);
    device.run(inputs);

    for (std::uint32_t n = 1; n <= most; ++n)
        for (const auto& one : all) {
            std::vector<float> together(std::size_t{n} * rows), apart(together.size()), expected(together.size());
            Program            program, separate;
            program.matmat(one.id, xAt, yAt, n);
            program.download(yAt, together.data(), n * rows);
            device.run(program);
            for (std::uint32_t v = 0; v < n; ++v) {
                separate.matvec(one.id, xAt + v * columns, yAt + v * rows);
                if (one.codes.empty()) matvecBf16(one.half.data(), rows, columns, x.data() + v * columns, expected.data() + v * rows);
                else matvecFp8(one.codes.data(), one.exponents.data(), rows, columns, x.data() + v * columns, expected.data() + v * rows);
            }
            separate.download(yAt, apart.data(), n * rows);
            device.run(separate);
            expect(std::memcmp(together.data(), apart.data(), together.size() * sizeof(float)) == 0, "the bits of a product alone, whatever the vectors beside it");
            expect(error(expected, together) < 1e-5, "every row is that of the CPU");
        }
    if (!timed) return;

    // The eight in one program, so that the way to the card and back weighs little; the median of many after a warm-up.
    const auto median = [&](std::size_t kind, std::uint32_t n, bool shared) {
        std::vector<double> times;
        for (int run = 0; run < 30; ++run) {
            Program program;
            for (int again = 0; again < 4; ++again)
                for (std::size_t m = kind; m < matrices; m += 2) {
                    if (shared) program.matmat(all[m].id, xAt, yAt, n);
                    else
                        for (std::uint32_t v = 0; v < n; ++v) program.matvec(all[m].id, xAt + v * columns, yAt + v * rows);
                }
            const auto began = std::chrono::steady_clock::now();
            device.run(program);
            if (run >= 5) times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - began).count() / 16);
        }
        std::ranges::sort(times);
        return times[times.size() / 2];
    };
    for (const std::size_t kind : {0U, 1U})
        for (std::uint32_t n = 1; n <= 8; ++n)
            std::printf("  %s %u x %u by %u: %7.1f us together, %7.1f us one by one\n", kind == 0 ? "BF16" : "FP8 ", rows, columns, n, median(kind, n, true), median(kind, n, false));
}

const Scenario hipSharedLoads{"HIP products of several vectors read the weights once and keep the bits of a product alone", [] {
    given("every HIP device of the machine, eight synthetic matrices and one to nine vectors", [&] {
        then("every row has the bits of the product of its vector alone, and the value of the CPU", [&] { onEveryDevice(sharedLoads); });
    });
}};

const Scenario hipExperts{"HIP experts against the CPU", [] {
    given("every HIP device of the machine", [&] {
        then("experts on floats and on int8 activations give the results of the CPU, and a cancelled submission gives nothing", [&] {
            const auto& runtime = lm::hip::runtime();
            if (!runtime.unavailable.empty()) return skip(runtime.unavailable);
            int tested = 0;
            for (const auto& d : runtime.devices) {
                if (!d.unsupported.empty() || withoutCompiler(d)) continue;
                routedExperts([&] { return lm::compute::openHip(d.index); });
                ++tested;
            }
            if (tested == 0) skip("no HIP device LocalMind can open");
        });
    });
}};

const Scenario hipEncoder{"HIP products and attention of the vision encoder against the CPU", [] {
    given("every HIP device of the machine", [&] {
        then("matrices with many vectors and full attention give the results of the CPU", [&] { onEveryDevice(encoderOperations); });
    });
}};

#if defined(__linux__)
/// A cache of two slots and a step whose experts are all in the memory of the host, more than their room of the device takes at once: the
/// copies beside the products and the copies between them give the bits of the products token by token. With LOCALMIND_TEST_TIMING, prints
/// what each way takes on the experts of Mistral 5 Nano, the copies being the same.
const Scenario hipExpertCopies{"HIP computes the experts of the host while it copies others, with the bits of one after the other", [] {
    given("every HIP device of the machine, experts that a cache of two slots does not hold, some asked by many tokens", [&] {
        then("the bits do not depend on when the copies are made, nor on a program that is given up", [&] {
            const auto& runtime = lm::hip::runtime();
            if (!runtime.unavailable.empty()) return skip(runtime.unavailable);
            using lm::compute::Address;
            using lm::compute::Program;
            const bool          timed   = std::getenv("LOCALMIND_TEST_TIMING") != nullptr;
            const std::uint32_t latent = timed ? 768 : 64, hidden = timed ? 4096 : 96, experts = timed ? 200 : 70, chosen = 10, tokens = timed ? 128 : 24, uses = tokens * chosen;
            const std::size_t   half = std::size_t{hidden} * latent / 2, scales = std::size_t{hidden} * latent / 32, bytesOfOne = 2 * (half + scales);
            std::mt19937        random(430);
            std::vector<std::uint8_t> weights(experts * bytesOfOne);
            for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = static_cast<std::uint8_t>(i % (half + scales) < half ? random() : 120 + random() % 5);
            std::vector<float> latents(std::size_t{tokens} * latent);
            for (auto& v : latents) v = lm::kernels::roundBf16(std::uniform_real_distribution<float>(-4.0F, 4.0F)(random));
            lm::kernels::fakeQuantFp8(latents.data(), latents.size(), 32);
            std::vector<std::vector<std::uint32_t>> places(experts);   // expert 0 for every token: several jobs
            for (std::uint32_t t = 0; t < tokens; ++t)
                for (std::uint32_t k = 0; k < chosen; ++k) places[k == 0 ? 0 : (t * 7 + k * 13) % experts].push_back(t * chosen + k);

            const Address latentsAt = 4, hiddenAt = latentsAt + tokens * latent, jobsAt = hiddenAt + uses * hidden, usesAt = jobsAt + 3 * uses, outputsAt = usesAt + 2 * uses, chosenAt = outputsAt + uses * latent,
                          scratchAt = chosenAt + 3;
            int tested = 0;
            for (const auto& d : runtime.devices) {
                if (!d.unsupported.empty() || withoutCompiler(d)) continue;
                std::vector<float> alone(std::size_t{uses} * latent);
                for (const char* const way : {"timed", "serial,timed"}) {
                    ::setenv("LOCALMIND_EXPERT_COPIES", way, 1);
                    const auto device = lm::compute::openHip(d.index);
                    device->configureExperts(latent, hidden, 4.0F, true, 2, false);
                    expect(device->hostBlocks(std::size_t{1} << 46, 1).empty(), "more memory than any machine has is refused, and nothing is held");
                    const auto blocks = device->hostBlocks(bytesOfOne, experts);
                    ::unsetenv("LOCALMIND_EXPERT_COPIES");
                    expect(blocks.size() == experts && device->hostSlot(blocks[0]) != lm::compute::Device::noSlot, "the experts of the host have slots");
                    for (std::uint32_t e = 0; e < experts; ++e) std::copy_n(weights.data() + e * bytesOfOne, bytesOfOne, blocks[e]);
                    device->reserveWorkingMemory(scratchAt + Program::routedScratch(1));
                    if (way[0] == 't')
                        for (std::uint32_t e = 0; e < experts; ++e)
                            for (const auto place : places[e]) {   // read where it is, one token at a time
                                const float slot = std::bit_cast<float>(device->hostSlot(blocks[e])), list[3] = {0, slot, 1};
                                Program     program;
                                program.upload(latents.data() + std::size_t{place / chosen} * latent, latentsAt, latent);
                                program.upload(list, chosenAt, 3);
                                program.routedProducts(chosenAt, 1, latentsAt, hiddenAt, outputsAt, scratchAt);
                                program.download(outputsAt, alone.data() + std::size_t{place} * latent, latent);
                                device->run(program);
                            }
                    std::vector<float>         jobs, rows;
                    std::vector<std::uint32_t> into;
                    for (std::uint32_t e = 0; e < experts; ++e)
                        for (std::size_t from = 0; from < places[e].size(); from += Program::usesPerJob) {
                            const auto count = std::min<std::size_t>(Program::usesPerJob, places[e].size() - from);
                            for (const std::uint32_t word : {device->hostSlot(blocks[e]), static_cast<std::uint32_t>(into.size()), static_cast<std::uint32_t>(count)}) jobs.push_back(std::bit_cast<float>(word));
                            for (std::size_t i = from; i < from + count; ++i) rows.push_back(std::bit_cast<float>(places[e][i] / chosen)), into.push_back(places[e][i]);
                        }
                    for (const auto place : into) rows.push_back(std::bit_cast<float>(place));
                    const auto programInto = [&](std::vector<float>& out) {
                        Program program;
                        program.upload(latents.data(), latentsAt, tokens * latent);
                        program.upload(jobs.data(), jobsAt, static_cast<std::uint32_t>(jobs.size()));
                        program.upload(rows.data(), usesAt, static_cast<std::uint32_t>(rows.size()));
                        program.groupedProducts(jobs.data(), static_cast<std::uint32_t>(jobs.size() / 3), jobsAt, usesAt, uses, latentsAt, tokens, hiddenAt, outputsAt, uses);
                        program.download(outputsAt, out.data(), uses * latent);
                        return program;
                    };
                    std::vector<float> given(alone.size()), dropped(alone.size(), 5.0F);
                    device->run(programInto(given));
                    expect(given == alone, "every token has the bits it has alone");
                    // Given up: its copies and its products still use the room the next program fills.
                    device->cancel(device->submit(programInto(dropped)));
                    std::ranges::fill(given, 0.0F);
                    device->run(programInto(given));
                    expect(given == alone, "and the same after a program that was given up");
                    expect(std::ranges::all_of(dropped, [](float v) { return v == 5.0F; }), "which wrote nothing");
                    std::vector<double> times;
                    const auto          before = device->activity();
                    const int           runs   = timed ? 20 : 1;
                    for (int run = 0; run < runs; ++run) {
                        const auto began = std::chrono::steady_clock::now();
                        device->run(programInto(given));
                        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
                    }
                    auto spent = device->activity();
                    spent -= before;
                    const auto distinct = static_cast<std::uint64_t>(std::ranges::count_if(places, [](const auto& p) { return !p.empty(); }));
                    expect(spent.passed == distinct * static_cast<std::uint64_t>(runs), "each expert is copied once for all its tokens");
                    std::ranges::sort(times);
                    if (timed)
                        std::printf("  %s: %.2f ms for %llu experts and %u uses, %.1f MB copied (%.1f GB/s of the whole), the products waiting %.2f ms for copies\n", way[0] == 's' ? "copies between the products" : "copies beside the products ",
                                    times[times.size() / 2], static_cast<unsigned long long>(distinct), uses, static_cast<double>(distinct * bytesOfOne) / 1e6, static_cast<double>(distinct * bytesOfOne) / times[times.size() / 2] / 1e6,
                                    1e3 * spent.copyWait / runs);
                }
                ++tested;
            }
            if (tested == 0) skip("no HIP device LocalMind can open");
        });
    });
}};
#endif

/// What each API costs on the same card, from an empty round trip to the experts of a layer.
const Scenario apiSpeed{"Speed of a device through each API that drives it", [] {
    given("the shapes of Mistral 5 Nano, with random weights", [] {});
    then("the time of each is printed", [] {
        if (std::getenv("LOCALMIND_TEST_TIMING") == nullptr) return skip("LOCALMIND_TEST_TIMING is not set");
        if (!lm::compute::available()) return skip("built without the GPU engine");
        for (const auto& gpu : adapters()) {
            if (gpu.kind == lm::hw::GpuKind::software) continue;
            const auto   device = gpu.open();
            std::mt19937 random(3);
            denseSpeed(*device, random);
            expertSpeed(*device, random);
        }
    });
}};

}   // namespace
