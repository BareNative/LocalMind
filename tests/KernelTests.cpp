// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — tests
// Role: Scenarios of the kernels, the Vulkan products, the FP8 attention cache and the sparse attention indexer.
// Thread: main thread | Alloc: heap
// LLM: LOCALMIND_TEST_SOFTWARE_GPU=1 runs the Vulkan products on lavapipe and fails when none is found

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.compute;
import lm.engine;
import lm.hub;
import lm.hw;
import lm.json;
import lm.kernels;
import lm.model;
import lm.openai;
import lm.plan;
import lm.tokenizer;
import lm.util;

using namespace webfront::bdd;
using lm::Json;

namespace {
const Scenario numberFormats{"Number formats and products", [] {
    given("BF16, FP8 and MXFP4 values and matrices", [&] {
        then("the roundings follow the formats and the products agree with a plain evaluation", [&] {
            using namespace lm::kernels;
            expect(roundBf16(1.0F) == 1.0F && roundBf16(1.00390625F) == 1.0F && roundBf16(1.01171875F) == 1.015625F, "bf16 rounds to nearest even");
            expect(roundE4M3(448.0F) == 448.0F && roundE4M3(1000.0F) == 448.0F && roundE4M3(-3.3F) == -3.25F && roundE4M3(0.001F) == 0.001953125F, "e4m3 rounding");
            expect(pow2Scale(448.0F) == 1.0F && pow2Scale(449.0F) == 2.0F && pow2Scale(0.0F) == 0.0F && pow2Scale(100.0F) == 0.25F, "power-of-two scale rounds up");
            // MXFP4 product against a scalar decode of the same bytes
            std::mt19937 random(7);
            const std::size_t rows = 5, columns = 96;
            std::vector<std::uint8_t> codes(rows * columns / 2), scales(rows * columns / 32);
            std::vector<float> x(columns), y(rows);
            for (auto& c : codes) c = static_cast<std::uint8_t>(random());
            for (auto& sc : scales) sc = static_cast<std::uint8_t>(120 + random() % 12);
            for (auto& v : x) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 500.0F;
            matvecMxfp4(codes.data(), scales.data(), rows, columns, x.data(), y.data());
            {   // the product of several vectors at once gives each of them exactly its own product
                bool identical = true;
                for (const std::size_t count : {1U, 5U, 8U, 11U}) {
                    std::vector<float> many(count * columns), together(count * rows), alone(rows);
                    for (auto& v : many) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 500.0F;
                    lm::kernels::matmulMxfp4(codes.data(), scales.data(), rows, columns, many.data(), count, together.data());
                    for (std::size_t t = 0; t < count; ++t) {
                        matvecMxfp4(codes.data(), scales.data(), rows, columns, many.data() + t * columns, alone.data());
                        identical = identical && std::equal(alone.begin(), alone.end(), together.begin() + static_cast<std::ptrdiff_t>(t * rows));
                    }
                }
                expect(identical, "matmulMxfp4 gives every vector the result of matvecMxfp4, bit for bit");
            }
            static const float e2m1[8] = {0, 0.5F, 1, 1.5F, 2, 3, 4, 6};
            bool close = true;
            for (std::size_t r = 0; r < rows; ++r) {
                double expected = 0;
                for (std::size_t c = 0; c < columns; ++c) {
                    const std::uint8_t byte = codes[r * columns / 2 + c / 2];
                    const unsigned code = c % 2 == 0 ? byte & 0x0FU : byte >> 4;
                    const double weight = (code & 8U ? -1.0 : 1.0) * e2m1[code & 7U] * std::ldexp(1.0, static_cast<int>(scales[r * columns / 32 + c / 32]) - 127);
                    expected += weight * x[c];
                }
                close = close && std::fabs(expected - y[r]) <= 1e-5 * (1.0 + std::fabs(expected));
            }
            expect(close, "MXFP4 product matches the scalar decode");
            std::vector<std::uint16_t> w(3 * 40);
            std::vector<float> in(40), out(3);
            for (auto& v : w) v = static_cast<std::uint16_t>(0x3C00 + random() % 0x400);
            for (auto& v : in) v = static_cast<float>(random() % 100) / 50.0F - 1.0F;
            matvecBf16(w.data(), 3, 40, in.data(), out.data());
            double expected = 0;
            for (std::size_t c = 0; c < 40; ++c) expected += static_cast<double>(bf16ToFloat(w[40 + c])) * in[c];
            expect(std::fabs(expected - out[1]) < 1e-4, "BF16 product");
        });
    });
}};

// The GPU product against the CPU one, on every adapter that is not a software rasteriser. With LOCALMIND_TEST_SOFTWARE_GPU=1 (the
// lavapipe job of the CI) the software rasterisers are tested too, and a missing or unusable one is a failure, not a skip.
const Scenario vulkanProducts{"Vulkan products against the CPU", [] {
    const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
    int        gpusTested  = 0;       // the adapters that went through the tests
    int        softwareTested = 0;   // ... of which software rasterisers
    given("every Vulkan adapter of the machine", [&] {
        then("a BF16 product and two experts give the results of the CPU", [&] {
            if (lm::compute::available()) {
                for (const auto& gpu : lm::hw::enumerateVulkan()) {
                    if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                    try {
                        const auto device = lm::compute::open(gpu.vulkanIndex);
                        ++gpusTested;
                        std::mt19937 random(11);
                        const std::size_t rows = 1000, columns = 3072;
                        std::vector<std::uint16_t> w(rows * columns);
                        std::vector<float> x(columns), cpu(rows), fromDevice(rows), second(rows);
                        for (auto& v : w) v = static_cast<std::uint16_t>((random() & 0x8000U) | (0x3800U + random() % 0x800U));
                        for (auto& v : x) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 700.0F;
                        const auto padding = device->addMatrix(w.data(), 7, columns);   // so that the tested matrix does not start at offset 0
                        const auto id      = device->addMatrix(w.data(), rows, columns);
                        (void)padding;
                        const lm::compute::Operation operations[] = {{id, x.data(), fromDevice.data()}, {id, x.data(), second.data()}};
                        device->run(operations);
                        lm::kernels::matvecBf16(w.data(), rows, columns, x.data(), cpu.data());
                        double worst = 0;
                        for (std::size_t r = 0; r < rows; ++r) worst = std::max({worst, static_cast<double>(std::fabs(cpu[r] - fromDevice[r])), static_cast<double>(std::fabs(cpu[r] - second[r]))});
                        expect(worst < 2e-3, "GPU BF16 product matches the CPU");
                        std::printf("GPU product on %s: largest difference %.2e\n", device->name().c_str(), worst);

                        // Experts: two MXFP4 matrices with the activation and its FP8 rounding in between.
                        const std::size_t latent = 768, hidden = 4096;
                        device->configureExperts(latent, hidden, 16.0F, true, 5);
                        expect(device->expertSlots() == 5, "expert slots allocated");
                        std::vector<std::vector<std::uint8_t>> w1(2), s1(2), w2(2), s2(2);
                        for (int e = 0; e < 2; ++e) {
                            w1[e].resize(hidden * latent / 2), s1[e].resize(hidden * latent / 32), w2[e].resize(latent * hidden / 2), s2[e].resize(latent * hidden / 32);
                            for (auto* codes : {&w1[e], &w2[e]})
                                for (auto& c : *codes) c = static_cast<std::uint8_t>(random());
                            for (auto& sc : s1[e]) sc = static_cast<std::uint8_t>(118 + random() % 6);
                            for (auto& sc : s2[e]) sc = static_cast<std::uint8_t>(116 + random() % 6);
                        }
                        const lm::compute::Device::ExpertUpload uploads[] = {{4, w1[0].data(), s1[0].data(), w2[0].data(), s2[0].data()}, {1, w1[1].data(), s1[1].data(), w2[1].data(), s2[1].data()}};
                        device->storeExperts(uploads);
                        std::vector<float> input(latent), fromGpu(2 * latent), expected(latent), mid(hidden);
                        for (auto& v : input) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 300.0F;
                        lm::kernels::fakeQuantFp8(input.data(), latent, 32);
                        const std::uint32_t slots[] = {1, 4};
                        device->submitExperts(slots, input.data());
                        device->collectExperts(fromGpu.data());
                        double worstExpert = 0, scale = 0;
                        for (int k = 0; k < 2; ++k) {
                            const int e = k == 0 ? 1 : 0;
                            lm::kernels::matvecMxfp4(w1[e].data(), s1[e].data(), hidden, latent, input.data(), mid.data());
                            for (auto& v : mid) v = lm::kernels::roundBf16(v);
                            lm::kernels::clampedRelu2(mid.data(), hidden, 16.0F);
                            lm::kernels::fakeQuantFp8(mid.data(), hidden, 32);
                            lm::kernels::matvecMxfp4(w2[e].data(), s2[e].data(), latent, hidden, mid.data(), expected.data());
                            for (std::size_t i = 0; i < latent; ++i) {
                                worstExpert = std::max(worstExpert, static_cast<double>(std::fabs(expected[i] - fromGpu[k * latent + i])));
                                scale       = std::max(scale, static_cast<double>(std::fabs(expected[i])));
                            }
                        }
                        expect(scale > 0 && worstExpert / scale < 2e-2, "GPU experts match the CPU");
                        std::printf("GPU experts: largest difference %.2e for outputs up to %.2e\n", worstExpert, scale);
                        if (gpu.kind == lm::hw::GpuKind::software) ++softwareTested;
                    }
                    catch (const std::exception& e) {
                        if (softwareGpu) expect(false, "the GPU tests ran on the software rasteriser");
                        std::printf("GPU test skipped on %s: %s\n", gpu.name.c_str(), e.what());
                    }
                }
            }
            if (softwareGpu) expect(softwareTested > 0, "a software rasteriser was tested (LOCALMIND_TEST_SOFTWARE_GPU is set)");
            else if (gpusTested == 0) skip("no Vulkan adapter other than a software rasteriser");
        });
    });
}};

const Scenario fp8AttentionCache{"FP8 attention cache", [] {
    given("every FP8 code and rows of a cache", [&] {
        then("every code round trips and a stored row reads back as fakeQuantFp8 makes it", [&] {
            bool codesRoundTrip = true;
            for (int code = 0; code < 256; ++code) {
                if (code == 0x7F || code == 0xFF) continue;
                const float v = lm::kernels::decodeE4M3(static_cast<std::uint8_t>(code));
                codesRoundTrip = codesRoundTrip && lm::kernels::roundE4M3(v) == v && (v == 0.0F || lm::kernels::encodeE4M3(v) == code);
            }
            expect(codesRoundTrip, "E4M3 codes decode and encode back");
            expect(lm::kernels::encodeE4M3(1.0F) == 0x38 && lm::kernels::encodeE4M3(-448.0F) == 0xFE && lm::kernels::decodeE4M3(0x01) == 1.0F / 512.0F, "E4M3 known codes");
            std::mt19937                          random(7);
            std::normal_distribution<float>       normal(0.0F, 3.0F);
            for (const bool fp8 : {true, false}) {
                lm::kernels::QuantizedRows rows(256, 128, fp8);
                std::vector<std::vector<float>> original;
                for (int r = 0; r < 20; ++r) {
                    std::vector<float> row(256);
                    for (auto& v : row) v = lm::kernels::roundBf16(normal(random) * (r % 3 == 0 ? 100.0F : r % 3 == 1 ? 1.0F : 0.001F));
                    if (r == 5) std::fill(row.begin(), row.begin() + 128, 0.0F);   // a block of zeros has no scale
                    original.push_back(row);
                    rows.push(row.data());
                }
                bool exact = rows.rows() == 20;
                for (std::size_t r = 0; r < 20; ++r) {
                    std::vector<float> expected = original[r], actual(256);
                    if (fp8) lm::kernels::fakeQuantFp8(expected.data(), 256, 128);
                    rows.decode(r, actual.data());
                    exact = exact && expected == actual;
                }
                expect(exact, fp8 ? "FP8 cache rows read back as fakeQuantFp8 makes them" : "BF16 cache rows read back unchanged");
                expect(rows.bytes() == 20 * rows.bytesPerRow() && rows.bytesPerRow() == (fp8 ? 258U : 512U), "cache row sizes");
            }
        });
    });
}};

const Scenario sparseIndexer{"Sparse attention indexer beyond dsa.topk", [] {
    given("a context longer than the number of positions the indexer keeps", [&] {
        then("the selection has the right size, is causal and ranked, and agrees with a plain evaluation", [&] {
            constexpr std::size_t width = 128, heads = 4, topK = 64;
            std::mt19937                    random(11);
            std::normal_distribution<float> normal(0.0F, 1.0F);
            std::vector<float>              query(heads * width), weights(heads);
            for (auto& v : query) v = lm::kernels::roundE4M3(normal(random));
            for (auto& v : weights) v = normal(random) * 0.1F;
            lm::kernels::QuantizedRows keys(width, width, true);
            const auto selectAfter = [&](std::size_t positions) {
                while (keys.rows() < positions) {
                    std::vector<float> key(width);
                    for (auto& v : key) v = lm::kernels::roundBf16(normal(random));
                    keys.push(key.data());
                }
                return lm::kernels::indexerSelect(query.data(), weights.data(), heads, keys, topK);
            };
            const auto atMost = selectAfter(topK - 1);
            expect(atMost.size() == topK - 1 && atMost.front() == 0 && atMost.back() == topK - 2, "below topK every position is attended");
            expect(selectAfter(topK).size() == topK, "exactly topK positions are all attended");
            bool sizeRight = true, causal = true, increasing = true, matchesPlain = true;
            for (const std::size_t positions : {topK + 1, 3 * topK, 10 * topK + 7, std::size_t{5000}}) {
                const auto selected = selectAfter(positions);
                sizeRight           = sizeRight && selected.size() == topK;
                causal              = causal && selected.back() < positions;
                increasing          = increasing && std::adjacent_find(selected.begin(), selected.end(), std::greater_equal<>{}) == selected.end();
                // The same ranking from dequantised keys in plain float arithmetic.
                std::vector<std::pair<float, std::uint32_t>> ranked;
                std::vector<float>                           key(width);
                for (std::uint32_t j = 0; j < positions; ++j) {
                    keys.decode(j, key.data());
                    float score = 0;
                    for (std::size_t h = 0; h < heads; ++h) score += weights[h] * std::max(0.0F, lm::kernels::dot(query.data() + h * width, key.data(), width));
                    ranked.emplace_back(score, j);
                }
                std::sort(ranked.begin(), ranked.end(), [](const auto& l, const auto& r) { return l.first != r.first ? l.first > r.first : l.second < r.second; });
                std::vector<std::uint32_t> expected;
                for (std::size_t i = 0; i < topK; ++i) expected.push_back(ranked[i].second);
                std::sort(expected.begin(), expected.end());
                matchesPlain = matchesPlain && expected == selected;
            }
            expect(sizeRight, "the indexer keeps topK positions");
            expect(causal && increasing, "the indexer selection is causal, distinct and increasing");
            expect(matchesPlain, "the indexer keeps the topK best scores");
            // A key that matches the query best is always selected, wherever it sits.
            lm::kernels::QuantizedRows planted(width, width, true);
            std::vector<float>         flat(width, 0.0F), strong(width);
            for (std::size_t i = 0; i < width; ++i) strong[i] = lm::kernels::roundBf16(query[i]);
            std::vector<float> oneHead(weights.begin(), weights.begin() + 1);
            oneHead[0] = 1.0F;
            for (std::size_t j = 0; j < 1000; ++j) planted.push(j == 321 ? strong.data() : flat.data());
            const auto found = lm::kernels::indexerSelect(query.data(), oneHead.data(), 1, planted, topK);
            expect(std::binary_search(found.begin(), found.end(), 321U), "the best key is selected");
        });
    });
}};

}   // namespace
