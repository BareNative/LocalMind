// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — tests
// Role: The time a compute device takes, whatever its API: an empty round trip, steps in order, and the products of the trunk.
// Thread: main thread | Alloc: heap
// LLM: Include it after the imports (lm.compute) and the standard headers it lists. The figures compare APIs on one card: run them on a card that does nothing else

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "Timing.hpp"

/// Prints the median and the 95th centile of many passes, in microseconds, after a few that warm the caches: 300, or as many as a slow
/// device does in a second and a half.
template <class Pass>
void timed(lm::compute::Device& device, const char* what, const Pass& pass) {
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
    std::printf("| %s | %s | p50 %.1f us | p95 %.1f us |\n", device.name().c_str(), what, took[took.size() / 2], took[took.size() * 95 / 100]);
    std::fflush(stdout);
}

/// The products of the trunk, with random weights: the shapes of Mistral 5 Nano, then those of an 8B dense model.
inline void denseSpeed(lm::compute::Device& device, std::mt19937& random) {
    device.reserveWorkingMemory(1 << 20);
    lm::compute::Program program;
    std::vector<float>   x(8192, 1.0F), y(8192);
    const auto           whole = [&] { device.run(program); };
    program.upload(x.data(), 64, 64), program.download(64, y.data(), 64);
    timed(device, "an upload and a download of 64 floats", whole);
    program.clear();
    program.upload(x.data(), 64, 3072);
    for (int i = 0; i < 100; ++i) program.roundBf16(64, 3072);
    program.download(64, y.data(), 3072);
    timed(device, "100 roundings of 3072 floats, in order", whole);
    for (const auto& [rows, columns] : {std::pair<std::size_t, std::size_t>{3072, 3072}, {768, 3072}, {8192, 3072}}) {
        std::vector<std::uint8_t> codes(rows * columns), exponents(rows * columns / 32, 120);
        for (auto& c : codes) c = static_cast<std::uint8_t>(random() % 0x7F);
        const auto m = device.addMatrixFp8(codes.data(), exponents.data(), rows, columns);
        program.clear();
        program.upload(x.data(), 64, 64);
        for (int i = 0; i < 20; ++i) program.matvec(m, 64, 16384);
        program.download(16384, y.data(), 64);
        timed(device, ("20 FP8 products of " + std::to_string(rows) + " x " + std::to_string(columns)).c_str(), whole);
        std::vector<lm::compute::Program> cold(groupsOutOfCache(20 * (codes.size() + exponents.size())));
        for (auto& each : cold) {
            each.upload(x.data(), 64, 64);
            for (int i = 0; i < 20; ++i) each.matvec(device.addMatrixFp8(codes.data(), exponents.data(), rows, columns), 64, 16384);
            each.download(16384, y.data(), 64);
        }
        std::size_t turn = 0;
        timed(device, "as many, their weights out of the cache", [&] { device.run(cold[turn++ % cold.size()]); });
        const lm::compute::Operation one[] = {{m, x.data(), y.data()}};
        timed(device, "the same product alone, from the host and back", [&] { device.run(one); });
        std::vector<float>                  in(32 * columns, 1.0F), out(32 * rows);   // the chunk of a prompt
        std::vector<lm::compute::Operation> many;
        for (std::size_t i = 0; i < 32; ++i) many.push_back({m, in.data() + i * columns, out.data() + i * rows});
        timed(device, "32 of them, for 32 vectors", [&] { device.run(many); });
    }
    // The matrices of an 8B dense model: a layer reads them once per token, and a prompt sends 32 vectors at a time.
    for (const auto& [rows, columns] : {std::pair<std::size_t, std::size_t>{4096, 4096}, {12288, 4096}, {4096, 12288}}) {
        std::vector<std::uint16_t> weights(rows * columns);
        for (auto& w : weights) w = static_cast<std::uint16_t>(0x3C00 + random() % 0x80);
        const auto                           m = device.addMatrix(weights.data(), rows, columns);
        std::vector<float>                   in(32 * columns, 1.0F), out(32 * rows);
        std::vector<lm::compute::Operation>  many;
        for (std::size_t i = 0; i < 32; ++i) many.push_back({m, in.data() + i * columns, out.data() + i * rows});
        const auto shape = std::to_string(rows) + " x " + std::to_string(columns);
        timed(device, ("a BF16 product of " + shape).c_str(), [&] { device.run(std::span(many).first(1)); });
        std::vector<lm::compute::MatrixId> copies{m};
        while (copies.size() < groupsOutOfCache(rows * columns * sizeof(std::uint16_t))) copies.push_back(device.addMatrix(weights.data(), rows, columns));
        std::size_t turn = 0;
        timed(device, "the same, its weights out of the cache", [&] {
            const lm::compute::Operation one[] = {{copies[turn++ % copies.size()], in.data(), out.data()}};
            device.run(one);
        });
        timed(device, ("32 BF16 products of " + shape).c_str(), [&] { device.run(many); });
    }
}
