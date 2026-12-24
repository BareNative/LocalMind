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
import lm.hip;
import lm.metal;
import lm.hw;
import lm.json;
import lm.kernels;

using namespace webfront::bdd;

#include "Adapters.hpp"
#include "DeviceChecks.hpp"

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
            // The median and the 95th centile of many passes, in microseconds, after a few that warm the caches: 300, or as many as a slow
            // device does in a second and a half.
            const auto timed = [&](const char* what, const auto& pass) {
                using Clock = std::chrono::steady_clock;
                std::vector<double> took;
                const auto          warm = Clock::now();
                for (int i = 0; i < 20 && Clock::now() - warm < std::chrono::milliseconds(200); ++i) pass();
                const auto began = Clock::now();
                while (took.size() < 300 && (took.size() < 9 || Clock::now() - began < std::chrono::milliseconds(1500))) {
                    const auto start = Clock::now();
                    pass();
                    took.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
                }
                std::ranges::sort(took);
                std::printf("| %s | %s | p50 %.1f us | p95 %.1f us |\n", device->name().c_str(), what, took[took.size() / 2], took[took.size() * 95 / 100]);
                std::fflush(stdout);
            };
            device->reserveWorkingMemory(1 << 20);
            lm::compute::Program program;
            std::vector<float>   x(8192, 1.0F), y(8192);
            const auto           whole = [&] { device->run(program); };
            program.upload(x.data(), 64, 64), program.download(64, y.data(), 64);
            timed("an upload and a download of 64 floats", whole);
            program.clear();
            program.upload(x.data(), 64, 3072);
            for (int i = 0; i < 100; ++i) program.roundBf16(64, 3072);
            program.download(64, y.data(), 3072);
            timed("100 roundings of 3072 floats, in order", whole);
            for (const auto& [rows, columns] : {std::pair<std::size_t, std::size_t>{3072, 3072}, {768, 3072}, {8192, 3072}}) {
                std::vector<std::uint8_t> codes(rows * columns), exponents(rows * columns / 32, 120);
                for (auto& c : codes) c = static_cast<std::uint8_t>(random() % 0x7F);
                const auto m = device->addMatrixFp8(codes.data(), exponents.data(), rows, columns);
                program.clear();
                program.upload(x.data(), 64, 64);
                for (int i = 0; i < 20; ++i) program.matvec(m, 64, 16384);
                program.download(16384, y.data(), 64);
                timed(("20 FP8 products of " + std::to_string(rows) + " x " + std::to_string(columns)).c_str(), whole);
                std::vector<lm::compute::Program> cold(groupsOutOfCache(20 * (codes.size() + exponents.size())));
                for (auto& each : cold) {
                    each.upload(x.data(), 64, 64);
                    for (int i = 0; i < 20; ++i) each.matvec(device->addMatrixFp8(codes.data(), exponents.data(), rows, columns), 64, 16384);
                    each.download(16384, y.data(), 64);
                }
                std::size_t turn = 0;
                timed("as many, their weights out of the cache", [&] { device->run(cold[turn++ % cold.size()]); });
                const lm::compute::Operation one[] = {{m, x.data(), y.data()}};
                timed("the same product alone, from the host and back", [&] { device->run(one); });
                std::vector<float>                  in(32 * columns, 1.0F), out(32 * rows);   // the chunk of a prompt
                std::vector<lm::compute::Operation> many;
                for (std::size_t i = 0; i < 32; ++i) many.push_back({m, in.data() + i * columns, out.data() + i * rows});
                timed("32 of them, for 32 vectors", [&] { device->run(many); });
            }
            // The matrices of an 8B dense model: a layer reads them once per token, and a prompt sends 32 vectors at a time.
            for (const auto& [rows, columns] : {std::pair<std::size_t, std::size_t>{4096, 4096}, {12288, 4096}, {4096, 12288}}) {
                std::vector<std::uint16_t> weights(rows * columns);
                for (auto& w : weights) w = static_cast<std::uint16_t>(0x3C00 + random() % 0x80);
                const auto                           m = device->addMatrix(weights.data(), rows, columns);
                std::vector<float>                   in(32 * columns, 1.0F), out(32 * rows);
                std::vector<lm::compute::Operation>  many;
                for (std::size_t i = 0; i < 32; ++i) many.push_back({m, in.data() + i * columns, out.data() + i * rows});
                const auto shape = std::to_string(rows) + " x " + std::to_string(columns);
                timed(("a BF16 product of " + shape).c_str(), [&] { device->run(std::span(many).first(1)); });
                std::vector<lm::compute::MatrixId> copies{m};
                while (copies.size() < groupsOutOfCache(rows * columns * sizeof(std::uint16_t))) copies.push_back(device->addMatrix(weights.data(), rows, columns));
                std::size_t turn = 0;
                timed("the same, its weights out of the cache", [&] {
                    const lm::compute::Operation one[] = {{copies[turn++ % copies.size()], in.data(), out.data()}};
                    device->run(one);
                });
                timed(("32 BF16 products of " + shape).c_str(), [&] { device->run(many); });
            }
            constexpr std::size_t latent = 768, hidden = 4096;
            constexpr std::size_t together = 10, expertBytes = hidden * latent + hidden * latent / 16;
            device->configureExperts(latent, hidden, 16.0F, true, static_cast<std::uint32_t>(together * groupsOutOfCache(together * expertBytes)));
            std::vector<std::uint8_t> w(hidden * latent / 2), scales(hidden * latent / 32, 120);
            for (auto& c : w) c = static_cast<std::uint8_t>(random());
            std::vector<lm::compute::Device::ExpertUpload> uploads;
            std::vector<std::uint32_t>                     slots;
            for (std::uint32_t k = 0; k < device->expertSlots(); ++k) uploads.push_back({k, w.data(), scales.data(), w.data(), scales.data()}), slots.push_back(k);
            timed("one expert stored", [&] { device->storeExperts(std::span(uploads).first(1)); });
            device->storeExperts(uploads);
            std::vector<float> outputs(together * latent);
            const auto         ten = [&](std::size_t group) {
                device->submitExperts(std::span(slots).subspan(group * together, together), x.data());
                device->collectExperts(outputs.data());
            };
            const std::size_t groups = slots.size() / together;
            if (groups == 0) continue;
            timed("ten experts, from the host and back", [&] { ten(0); });
            std::size_t turn = 0;
            // Fewer slots than asked for, on a small card: too few groups for the caches to forget one.
            if (groups == groupsOutOfCache(together * expertBytes)) timed("the same, their weights out of the cache", [&] { ten(turn++ % groups); });
        }
    });
}};

}   // namespace
