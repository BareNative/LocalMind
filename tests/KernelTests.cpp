// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — tests
// Role: Scenarios of the kernels (FP8 packed products included), the Vulkan products, the FP8 attention cache and the sparse attention indexer.
// Thread: main thread | Alloc: heap
// LLM: LOCALMIND_TEST_SOFTWARE_GPU=1 runs the Vulkan products on lavapipe and fails when none is found

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.compute;
import lm.engine;
import lm.gguf;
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

// The float MXFP4 product against the order of additions its vector paths share, written out in plain C++.
const Scenario floatProducts{"The vector paths of the MXFP4 product add in one order", [] {
    given("an MXFP4 matrix and activations at addresses no vector register is aligned on", [&] {
        then("the product is that of the eight fused lanes, bit for bit, alone or with others", [&] {
            using namespace lm::kernels;
            std::printf("MXFP4 float kernel checked: %s\n", mxfp4KernelName());
            if (std::string_view(mxfp4KernelName()) == "plain") skip("this build has no vector path for the MXFP4 product");
            std::mt19937                    random(19);
            std::normal_distribution<float> normal(0.0F, 1.0F);
            const std::size_t               rows = 7, columns = 160, count = 11, groups = columns / 32;
            // One element past the start of each buffer: codes and scales on odd addresses, activations 4 bytes off 16.
            std::vector<std::uint8_t> codes(rows * columns / 2 + 1), scales(rows * groups + 1);
            std::vector<float>        x(count * columns + 1);
            for (auto& c : codes) c = static_cast<std::uint8_t>(random());
            for (auto& s : scales) s = static_cast<std::uint8_t>(100 + random() % 56);
            scales[3] = 0;   // the exponent of a group of zeros
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = normal(random) * ((i / 32) % 3 == 0 ? 100.0F : (i / 32) % 3 == 1 ? 1.0F : 0.001F);
            const std::uint8_t* matrix    = codes.data() + 1;
            const std::uint8_t* exponents = scales.data() + 1;
            const float*        inputs    = x.data() + 1;

            static constexpr float doubled[8] = {0, 1, 2, 3, 4, 6, 8, 12};
            std::vector<float>     together(count * rows), alone(rows);
            matmulMxfp4(matrix, exponents, rows, columns, inputs, count, together.data());
            bool defined = true, same = true;
            for (std::size_t t = 0; t < count; ++t) {
                matvecMxfp4(matrix, exponents, rows, columns, inputs + t * columns, alone.data());
                for (std::size_t r = 0; r < rows; ++r) {
                    float lane[8] = {};
                    for (std::size_t g = 0; g < groups; ++g) {
                        const std::uint8_t exponent = exponents[r * groups + g];
                        const float        scale    = exponent == 0 ? 0.0F : std::ldexp(1.0F, static_cast<int>(exponent) - 128);
                        for (std::size_t j = 0; j < 8; ++j) {
                            float sum = 0;
                            for (std::size_t c = g * 32 + j; c < g * 32 + 32; c += 8) {
                                const std::uint8_t byte   = matrix[r * columns / 2 + c / 2];
                                const unsigned     code   = c % 2 == 0 ? byte & 0x0FU : byte >> 4;
                                const float        weight = (code & 8U ? -1.0F : 1.0F) * doubled[code & 7U];
                                sum                       = c < g * 32 + 8 ? weight * inputs[t * columns + c] : std::fma(weight, inputs[t * columns + c], sum);
                            }
                            lane[j] = std::fma(sum, scale, lane[j]);
                        }
                    }
                    const float expected = ((lane[0] + lane[4]) + (lane[2] + lane[6])) + ((lane[1] + lane[5]) + (lane[3] + lane[7]));
                    defined              = defined && std::bit_cast<std::uint32_t>(alone[r]) == std::bit_cast<std::uint32_t>(expected);
                    same                 = same && std::bit_cast<std::uint32_t>(together[t * rows + r]) == std::bit_cast<std::uint32_t>(alone[r]);
                }
            }
            expect(defined, "matvecMxfp4 is the product of its definition, bit for bit");
            expect(same, "matmulMxfp4 gives every vector the result of matvecMxfp4, bit for bit");
        });
    });
}};

// The integer products against their definition written out in plain C++: every path the processor can run gives that
// result, bit for bit.
const Scenario integerProducts{"W4A8 integer products", [] {
    given("activations of very different magnitudes and MXFP4 matrices", [&] {
        then("the int8 activations and the products are those of their definition, together as one by one, and close to the float ones", [&] {
            using namespace lm::kernels;
            std::mt19937                    random(13);
            std::normal_distribution<float> normal(0.0F, 1.0F);
            // Five groups: the 512-bit path takes them two by two, then the last on its own. Nineteen: fours, then ones.
            const std::size_t rows = 37, columns = 160, count = 19, groups = columns / 32;
            std::vector<std::uint8_t> codes(rows * columns / 2), scales(rows * groups);
            for (auto& c : codes) c = static_cast<std::uint8_t>(random());
            for (auto& s : scales) s = static_cast<std::uint8_t>(120 + random() % 8);
            scales[3] = 0;   // the exponent of a group of zeros
            std::vector<float> x(count * columns);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = normal(random) * ((i / 32) % 3 == 0 ? 100.0F : (i / 32) % 3 == 1 ? 1.0F : 0.001F);
            std::fill(x.begin() + 32, x.begin() + 64, 0.0F);
            x[64] = 127.0F, x[65] = 0.5F, x[66] = 1.5F, x[67] = -2.5F;   // with a scale of 1: ties, to even
            for (std::size_t i = 68; i < 96; ++i) x[i] = 0.0F;

            x[96] = std::numeric_limits<float>::quiet_NaN();   // never produced by the model; every path must still agree on it

            const auto paths = integerPaths();
            expect(!paths.empty() && paths.front() == IntegerPath::scalar && integerPath() == paths.back(), "the fastest path of the processor is chosen");
            for (const auto path : paths) {
                setIntegerPath(path);
                const auto context = webfront::bdd::info(integerPathName(path));
                std::printf("W4A8 kernels checked: %s\n", integerPathName(path));
                std::vector<std::int8_t> values(x.size());
                std::vector<float>       xScales(count * groups);
                for (std::size_t t = 0; t < count; ++t) quantizeInt8(x.data() + t * columns, columns, values.data() + t * columns, xScales.data() + t * groups);
                bool quantised = true;
                for (std::size_t g = 0; g < count * groups; ++g) {
                    float amax = 0;
                    for (std::size_t i = g * 32; i < g * 32 + 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
                    const float divisor = std::max(amax, 127e-12F);
                    quantised           = quantised && xScales[g] == divisor / 127.0F;
                    for (std::size_t i = g * 32; i < g * 32 + 32; ++i)
                        quantised = quantised && values[i] == static_cast<int>(std::nearbyint(std::fmax(-127.0F, std::fmin(127.0F, x[i] * 127.0F / divisor))));
                }
                expect(quantised, "one scale per 32 values, rounded to the nearest int8");
                expect(values[64] == 127 && values[65] == 0 && values[66] == 2 && values[67] == -2, "ties go to the even value, the largest to 127");

                std::vector<float> together(count * rows), alone(rows), inFloats(rows);
                matmulW4A8(codes.data(), scales.data(), rows, columns, values.data(), xScales.data(), count, together.data());
                static const int doubled[8] = {0, 1, 2, 3, 4, 6, 8, 12};
                bool defined = true, identical = true;
                double worst = 0, largest = 0;
                for (std::size_t t = 0; t < count; ++t) {
                    matvecW4A8(codes.data(), scales.data(), rows, columns, values.data() + t * columns, xScales.data() + t * groups, alone.data());
                    identical = identical && std::equal(alone.begin(), alone.end(), together.begin() + static_cast<std::ptrdiff_t>(t * rows));
                    matvecMxfp4(codes.data(), scales.data(), rows, columns, x.data() + t * columns, inFloats.data());
                    const bool finite = t != 0;   // the NaN is in the first activation
                    for (std::size_t r = 0; r < rows; ++r) {
                        float lane[8] = {};
                        for (std::size_t g = 0; g < groups; ++g) {
                            const std::uint8_t exponent = scales[r * groups + g];
                            const float        scale    = (exponent == 0 ? 0.0F : std::ldexp(1.0F, static_cast<int>(exponent) - 128)) * xScales[t * groups + g];
                            for (std::size_t j = 0; j < 8; ++j) {
                                int sum = 0;
                                for (std::size_t c = g * 32 + 4 * j; c < g * 32 + 4 * j + 4; ++c) {
                                    const std::uint8_t byte = codes[r * columns / 2 + c / 2];
                                    const unsigned     code = c % 2 == 0 ? byte & 0x0FU : byte >> 4;
                                    sum += (code & 8U ? -1 : 1) * doubled[code & 7U] * values[t * columns + c];
                                }
                                lane[j] = std::fma(static_cast<float>(sum), scale, lane[j]);
                            }
                        }
                        const float expected = ((lane[0] + lane[4]) + (lane[2] + lane[6])) + ((lane[1] + lane[5]) + (lane[3] + lane[7]));
                        defined              = defined && alone[r] == expected;
                        if (!finite) continue;
                        worst   = std::max(worst, static_cast<double>(std::fabs(alone[r] - inFloats[r])));
                        largest = std::max(largest, static_cast<double>(std::fabs(inFloats[r])));
                    }
                }
                expect(defined, "the integer product is the one of its definition, bit for bit");
                expect(identical, "matmulW4A8 gives every activation the result of matvecW4A8, bit for bit");
                {   // weights, scales, activations and their scales one element past the start of their buffers
                    const auto shifted = [](const auto& from) {
                        auto to = from;
                        to.insert(to.begin(), typename std::remove_cvref_t<decltype(from)>::value_type{});
                        return to;
                    };
                    const auto         c = shifted(codes), s = shifted(scales);
                    const auto         v  = shifted(values);
                    const auto         vs = shifted(xScales);
                    std::vector<float> off(count * rows);
                    matmulW4A8(c.data() + 1, s.data() + 1, rows, columns, v.data() + 1, vs.data() + 1, count, off.data());
                    expect(std::memcmp(off.data(), together.data(), off.size() * sizeof(float)) == 0, "unaligned buffers give the same bits");
                }
                expect(largest > 0 && worst / largest < 2e-2, "and stays close to the float product of the same activation");
            }
            setIntegerPath(paths.back());
        });
    });
}};

// Times one expert with each arithmetic on one thread. It checks nothing a build could fail: only run when asked.
const Scenario integerSpeed{"Speed of the expert products", [] {
    const bool asked = std::getenv("LOCALMIND_TEST_TIMING") != nullptr;
    given("one expert of Mistral 5 Nano with random weights", [&] {
        then("the time of each path is printed", [&] {
            if (!asked) skip("LOCALMIND_TEST_TIMING is not set");
            using namespace lm::kernels;
            constexpr std::size_t latent = 768, hidden = 4096;
            std::mt19937                    random(17);
            std::normal_distribution<float> normal(0.0F, 1.0F);
            std::vector<std::uint8_t> w1(hidden * latent / 2), s1(hidden * latent / 32), w2(latent * hidden / 2), s2(latent * hidden / 32);
            for (auto* codes : {&w1, &w2})
                for (auto& c : *codes) c = static_cast<std::uint8_t>(random());
            for (auto* scales : {&s1, &s2})
                for (auto& e : *scales) e = static_cast<std::uint8_t>(120 + random() % 4);
            std::vector<float> in(latent), mid(hidden), out(latent), scalesIn(latent / 32), scalesMid(hidden / 32);
            std::vector<std::int8_t> in8(latent), mid8(hidden);
            for (auto& v : in) v = normal(random);

            // The best of several passes: a disturbance can only slow one down.
            const auto best = [](const auto& pass) {
                double fastest = 1e9;
                for (int i = 0; i < 40; ++i) {
                    const auto start = std::chrono::steady_clock::now();
                    pass();
                    fastest = std::min(fastest, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
                }
                return fastest * 1e6;
            };
            const auto activation = [&] {
                for (auto& v : mid) v = roundBf16(v);
                clampedRelu2(mid.data(), hidden, 16.0F);
            };
            const double inFloats = best([&] {
                std::vector<float> rounded = in;
                fakeQuantFp8(rounded.data(), latent, 32);
                matvecMxfp4(w1.data(), s1.data(), hidden, latent, rounded.data(), mid.data());
                activation();
                fakeQuantFp8(mid.data(), hidden, 32);
                matvecMxfp4(w2.data(), s2.data(), latent, hidden, mid.data(), out.data());
            });
            const double first = out[0];
            const auto integers = [&] {
                quantizeInt8(in.data(), latent, in8.data(), scalesIn.data());
                matvecW4A8(w1.data(), s1.data(), hidden, latent, in8.data(), scalesIn.data(), mid.data());
                activation();
                quantizeInt8(mid.data(), hidden, mid8.data(), scalesMid.data());
                matvecW4A8(w2.data(), s2.data(), latent, hidden, mid8.data(), scalesMid.data(), out.data());
            };
            std::printf("expert on one thread: float %s %.0f us\n", mxfp4KernelName(), inFloats);
            for (const auto path : integerPaths()) {
                setIntegerPath(path);
                const double took = best(integers);
                std::printf("expert on one thread: W4A8 %s %.0f us (%.2f times as fast as float)\n", integerPathName(path), took, inFloats / took);
                expect(std::isfinite(out[0]), "the path ran");
            }
            setIntegerPath(integerPaths().back());
            expect(std::isfinite(first), "the float path ran");

            // Ten experts in one submission, as the engine sends those of a layer it holds.
            if (!lm::compute::available()) return;
            const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            for (const auto& gpu : lm::hw::enumerateVulkan()) {
                if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                for (const bool integer : {false, true}) {
                    const auto device = lm::compute::open(gpu.vulkanIndex);
                    if (integer && !device->integerDotProduct()) continue;
                    device->configureExperts(latent, hidden, 16.0F, true, 10, integer);
                    std::vector<lm::compute::Device::ExpertUpload> uploads;
                    std::vector<std::uint32_t>                     slots;
                    for (std::uint32_t k = 0; k < device->expertSlots(); ++k) {
                        uploads.push_back({k, w1.data(), s1.data(), w2.data(), s2.data()});
                        slots.push_back(k);
                    }
                    device->storeExperts(uploads);
                    std::vector<float> outputs(slots.size() * latent);
                    const double       took = best([&] {
                        device->submitExperts(slots, in.data());
                        device->collectExperts(outputs.data());
                    });
                    std::printf("%zu experts on %s: %s %.0f us\n", slots.size(), device->name().c_str(), integer ? "W4A8" : "float", took);
                }
            }
        });
    });
}};

// The buffers an expert batch allocates, against buffers kept by each thread and against one arena block read through
// views. It prints; it fails only if the variants disagree on the bits.
const Scenario expertBuffers{"Cost of the buffers and of the dispatch of an expert batch", [] {
    const bool asked = std::getenv("LOCALMIND_TEST_TIMING") != nullptr;
    given("the ten experts of a token of Mistral 5 Nano with random weights", [&] {
        then("each way of holding their buffers is timed and gives the same bits", [&] {
            if (!asked) skip("LOCALMIND_TEST_TIMING is not set");
            using namespace lm::kernels;
            constexpr std::size_t latent = 768, hidden = 4096, experts = 10;
            std::mt19937                    random(23);
            std::normal_distribution<float> normal(0.0F, 1.0F);
            struct Weights {
                std::vector<std::uint8_t> w1, s1, w2, s2;
            };
            std::vector<Weights> weights(experts);   // each expert its own, as routed experts have
            for (auto& w : weights) {
                w = {std::vector<std::uint8_t>(hidden * latent / 2), std::vector<std::uint8_t>(hidden * latent / 32),
                     std::vector<std::uint8_t>(latent * hidden / 2), std::vector<std::uint8_t>(latent * hidden / 32)};
                for (auto* codes : {&w.w1, &w.w2})
                    for (auto& c : *codes) c = static_cast<std::uint8_t>(random());
                for (auto* scales : {&w.s1, &w.s2})
                    for (auto& e : *scales) e = static_cast<std::uint8_t>(120 + random() % 4);
            }
            std::vector<float> in(latent);
            for (auto& v : in) v = normal(random);

            // One expert on the integer path, as the engine computes it, in buffers it is given.
            const auto expert = [&](const Weights& w, std::span<float> mid, std::span<std::int8_t> values, std::span<float> scales, float* out) {
                quantizeInt8(in.data(), latent, values.data(), scales.data());
                matvecW4A8(w.w1.data(), w.s1.data(), hidden, latent, values.data(), scales.data(), mid.data());
                for (auto& v : mid) v = roundBf16(v);
                clampedRelu2(mid.data(), hidden, 16.0F);
                quantizeInt8(mid.data(), hidden, values.data(), scales.data());
                matvecW4A8(w.w2.data(), w.s2.data(), latent, hidden, values.data(), scales.data(), out);
            };
            const auto best = [](const auto& pass) {
                double fastest = 1e9;
                for (int i = 0; i < 40; ++i) {
                    const auto start = std::chrono::steady_clock::now();
                    pass();
                    fastest = std::min(fastest, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
                }
                return fastest * 1e6;
            };

            std::vector<float> allocated(experts * latent), kept(experts * latent), viewed(experts * latent);
            // As the engine: a `hidden` per task, the int8 form and its scales per expert.
            const double perCall = best([&] {
                parallelFor(experts, 1, [&](std::size_t begin, std::size_t end) {
                    std::vector<float> mid(hidden);
                    for (std::size_t k = begin; k < end; ++k) {
                        std::vector<std::int8_t> values(hidden);
                        std::vector<float>       scales(hidden / 32);
                        expert(weights[k], mid, values, scales, allocated.data() + k * latent);
                    }
                });
            });
            const double perThread = best([&] {
                parallelFor(experts, 1, [&](std::size_t begin, std::size_t end) {
                    thread_local std::vector<float>       mid(hidden), scales(hidden / 32);
                    thread_local std::vector<std::int8_t> values(hidden);
                    for (std::size_t k = begin; k < end; ++k) expert(weights[k], mid, values, scales, kept.data() + k * latent);
                });
            });
            // One block per batch, allocated once, each expert reading its part of it through spans.
            constexpr std::size_t    stride = hidden + hidden / 32;
            std::vector<float>       floats(experts * stride);
            std::vector<std::int8_t> bytes(experts * hidden);
            const double perBatch = best([&] {
                parallelFor(experts, 1, [&](std::size_t begin, std::size_t end) {
                    for (std::size_t k = begin; k < end; ++k) {
                        const auto mine = std::span(floats).subspan(k * stride, stride);
                        expert(weights[k], mine.first(hidden), std::span(bytes).subspan(k * hidden, hidden), mine.subspan(hidden), viewed.data() + k * latent);
                    }
                });
            });
            expect(allocated == kept && allocated == viewed, "the three hold the same bits");

            // What the allocations cost on their own (the pointers escape, or the compiler removes them), and what sending ten
            // empty tasks to the pool costs, the workers asleep as they are between two layers.
            std::atomic<std::size_t> touched{0};
            static const void* volatile escaped = nullptr;
            const double allocations = best([&] {
                for (std::size_t k = 0; k < experts; ++k) {
                    std::vector<float>       mid(hidden), scales(hidden / 32);
                    std::vector<std::int8_t> values(hidden);
                    escaped = mid.data();
                    escaped = scales.data();
                    escaped = values.data();
                }
            });
            std::vector<double> sent;
            for (int i = 0; i < 41; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                const auto start = std::chrono::steady_clock::now();
                parallelFor(experts, 1, [&](std::size_t begin, std::size_t end) { touched += end - begin; });
                sent.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() * 1e6);
            }
            std::nth_element(sent.begin(), sent.begin() + 20, sent.end());
            std::printf("expert batch on %u threads (%s): allocated per call %.0f us, kept per thread %.0f us, one block and views %.0f us\n",
                        threads(), integerPathName(integerPath()), perCall, perThread, perBatch);
            std::printf("expert batch: its allocations alone %.1f us, sending ten empty tasks %.1f us (median)\n", allocations, sent[20]);
            expect(touched > 0, "the measures ran");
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

                        // The same weights in FP8: the device gives the bits it gives on the BF16 they round to. 257 rows
                        // leave a partial workgroup and 96 columns fewer pairs than it has invocations.
                        for (const auto& [fp8Rows, fp8Columns] : {std::pair<std::size_t, std::size_t>{1000, 3072}, {257, 96}, {3, 64}}) {
                            const std::size_t          blocks = fp8Columns / 32;
                            std::vector<std::uint8_t>  codes(fp8Rows * fp8Columns), exponents(fp8Rows * blocks);
                            std::vector<std::uint16_t> rounded(fp8Rows * fp8Columns);
                            for (auto& e : exponents) e = static_cast<std::uint8_t>(115 + random() % 10);
                            for (std::size_t i = 0; i < codes.size(); ++i) {
                                codes[i] = static_cast<std::uint8_t>(random());
                                if ((codes[i] & 0x7F) == 0x7F) codes[i] = 0;
                                const float scale = std::bit_cast<float>(static_cast<std::uint32_t>(exponents[i / fp8Columns * blocks + i % fp8Columns / 32]) << 23);
                                rounded[i]        = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(lm::kernels::decodeE4M3(codes[i]) * scale) >> 16);
                            }
                            const auto         half = device->addMatrix(rounded.data(), fp8Rows, fp8Columns);
                            const auto         byte = device->addMatrixFp8(codes.data(), exponents.data(), fp8Rows, fp8Columns);
                            std::vector<float> fromHalf(fp8Rows), fromByte(fp8Rows), again(fp8Rows);
                            // In one submission, the two formats in turn.
                            const lm::compute::Operation both[] = {{byte, x.data(), fromByte.data()}, {half, x.data(), fromHalf.data()}, {byte, x.data(), again.data()}};
                            device->run(both);
                            expect(std::memcmp(fromByte.data(), fromHalf.data(), fp8Rows * sizeof(float)) == 0 && std::memcmp(again.data(), fromHalf.data(), fp8Rows * sizeof(float)) == 0,
                                   "the FP8 product of the device gives the bits of its BF16 product");
                            std::vector<float> onCpu(fp8Rows);
                            lm::kernels::matvecFp8(codes.data(), exponents.data(), fp8Rows, fp8Columns, x.data(), onCpu.data());
                            float worstFp8 = 0, largest = 0;
                            for (std::size_t r = 0; r < fp8Rows; ++r) {
                                worstFp8 = std::max(worstFp8, std::fabs(onCpu[r] - fromByte[r]));
                                largest  = std::max(largest, std::fabs(onCpu[r]));
                            }
                            expect(largest > 0 && worstFp8 / largest < 1e-3F, "GPU FP8 product matches the CPU");
                        }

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
                        const auto unwanted = device->submitExperts(slots, input.data());
                        device->cancel(unwanted);
                        std::vector<float> untouched(2 * latent, -1.0F);
                        device->collectExperts(untouched.data());
                        expect(untouched == std::vector<float>(2 * latent, -1.0F), "a cancelled submission of experts gives nothing");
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

                        // The same experts with int8 activations, on a device of their own: the cache is configured once.
                        if (softwareGpu) expect(device->integerDotProduct(), "the adapter has packed integer dot products");
                        if (device->integerDotProduct()) {
                            const auto integer = lm::compute::open(gpu.vulkanIndex);
                            integer->configureExperts(latent, hidden, 16.0F, true, 5, true);
                            integer->storeExperts(uploads);
                            integer->submitExperts(slots, input.data());
                            integer->collectExperts(fromGpu.data());
                            std::vector<std::int8_t> values(latent), mid8(hidden);
                            std::vector<float>       scales(latent / 32), midScales(hidden / 32);
                            double worstInteger = 0, largest = 0;
                            for (int k = 0; k < 2; ++k) {
                                const int e = k == 0 ? 1 : 0;
                                lm::kernels::quantizeInt8(input.data(), latent, values.data(), scales.data());
                                lm::kernels::matvecW4A8(w1[e].data(), s1[e].data(), hidden, latent, values.data(), scales.data(), mid.data());
                                for (auto& v : mid) v = lm::kernels::roundBf16(v);
                                lm::kernels::clampedRelu2(mid.data(), hidden, 16.0F);
                                lm::kernels::quantizeInt8(mid.data(), hidden, mid8.data(), midScales.data());
                                lm::kernels::matvecW4A8(w2[e].data(), s2[e].data(), latent, hidden, mid8.data(), midScales.data(), expected.data());
                                for (std::size_t i = 0; i < latent; ++i) {
                                    worstInteger = std::max(worstInteger, static_cast<double>(std::fabs(expected[i] - fromGpu[k * latent + i])));
                                    largest      = std::max(largest, static_cast<double>(std::fabs(expected[i])));
                                }
                            }
                            // As close as the float experts: the device quantises to the very integers of the CPU.
                            expect(largest > 0 && worstInteger / largest < 1e-4, "GPU integer experts match the CPU");
                            std::printf("GPU integer experts: largest difference %.2e for outputs up to %.2e\n", worstInteger, largest);
                        }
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

const Scenario packedFp8Products{"Packed FP8 products give the bits of the BF16 products", [] {
    given("latent weights with their block scales, and the BF16 weights they round to", [&] {
        then("the products on one byte per weight are those on the BF16 weights, bit for bit", [&] {
            using namespace lm::kernels;
            constexpr std::size_t rows = 67, columns = 160, blocks = columns / 32, count = 3;
            std::mt19937                          random(23);
            std::uniform_real_distribution<float> latentValue(-600.0F, 600.0F), activation(-3.0F, 3.0F);
            std::vector<std::uint16_t> latent(rows * columns), effective(rows * columns);
            std::vector<float>         scales(rows * blocks), x(count * columns);
            for (std::size_t r = 0; r < rows; ++r)
                for (std::size_t b = 0; b < blocks; ++b) {
                    // Magnitudes from the subnormals of E4M3 to beyond its largest value; one block without a scale.
                    const float scale = r == 5 && b == 1 ? 0.0F : std::ldexp(1.0F, static_cast<int>(random() % 24) - 16);
                    scales[r * blocks + b] = scale;
                    for (std::size_t i = b * 32; i < b * 32 + 32; ++i) {
                        const float drawn    = latentValue(random) * (i % 3 == 0 ? 1.0F / 4096.0F : 1.0F);
                        latent[r * columns + i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(drawn * scale) >> 16);
                        const float inverse     = scale > 0 ? 1.0F / scale : 0.0F;
                        const float rounded     = roundE4M3(bf16ToFloat(latent[r * columns + i]) * inverse) * scale;
                        effective[r * columns + i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(rounded) >> 16);
                    }
                }
            for (auto& v : x) v = activation(random);

            std::vector<std::uint8_t> codes(rows * columns), exponents(rows * blocks);
            expect(packFp8(latent.data(), scales.data(), rows, columns, codes.data(), exponents.data()), "power-of-two scales are packed");
            bool sameWeights = true;
            for (std::size_t r = 0; r < rows; ++r)
                for (std::size_t i = 0; i < columns; ++i) {
                    const float scale = std::bit_cast<float>(static_cast<std::uint32_t>(exponents[r * blocks + i / 32]) << 23);
                    sameWeights       = sameWeights && decodeE4M3(codes[r * columns + i]) * scale == bf16ToFloat(effective[r * columns + i]);
                }
            expect(sameWeights, "a code and the scale of its block are the rounded weight");

            std::vector<float> reference(rows), packed(rows), together(count * rows), alone(rows);
            matvecBf16(effective.data(), rows, columns, x.data(), reference.data());
            matvecFp8(codes.data(), exponents.data(), rows, columns, x.data(), packed.data());
            expect(std::memcmp(reference.data(), packed.data(), rows * sizeof(float)) == 0, "matvecFp8 gives the bits of matvecBf16");
            matmulFp8(codes.data(), exponents.data(), rows, columns, x.data(), count, together.data());
            bool batched = true;
            for (std::size_t t = 0; t < count; ++t) {
                matvecBf16(effective.data(), rows, columns, x.data() + t * columns, alone.data());
                batched = batched && std::memcmp(alone.data(), together.data() + t * rows, rows * sizeof(float)) == 0;
            }
            expect(batched, "matmulFp8 gives every vector the bits of matvecBf16");

            // Every code but the two NaNs, one per column, against a one-hot vector: each is read back exactly.
            std::vector<std::uint8_t> all(256), one(8, 127);
            for (std::size_t c = 0; c < 256; ++c) all[c] = (c & 0x7F) == 0x7F ? 0 : static_cast<std::uint8_t>(c);
            bool decoded = true;
            for (std::size_t c = 0; c < 256; ++c) {
                std::vector<float> hot(256, 0.0F);
                hot[c] = 1.0F;
                float out = 0;
                matvecFp8(all.data(), one.data(), 1, 256, hot.data(), &out);
                decoded = decoded && out == decodeE4M3(all[c]);
            }
            expect(decoded, "every code is read back as decodeE4M3 gives it");

            scales[0] = 0.75F;
            expect(!packFp8(latent.data(), scales.data(), rows, columns, codes.data(), exponents.data()), "a scale that is not a power of two is refused");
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

// The two operations the vision encoder runs on the device, against the CPU. Sums are taken in another order there: the values
// agree within a few units of the last place of FP32, not bit for bit.
const Scenario vulkanEncoder{"Vulkan products and attention of the vision encoder against the CPU", [] {
    given("every Vulkan adapter of the machine", [] {});
    then("matrices with many vectors and full attention give the results of the CPU", [] {
        if (!lm::compute::available()) return skip("built without the GPU engine");
        const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
        int        tested      = 0;
        for (const auto& gpu : lm::hw::enumerateVulkan()) {
            if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
            const auto device = lm::compute::open(gpu.vulkanIndex);
            ++tested;
            std::mt19937 random(5);
            const auto   noise = [&](std::size_t size) {
                std::vector<float> out(size);
                for (auto& v : out) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 700.0F;
                return out;
            };
            const auto gap = [](const std::vector<float>& a, const std::vector<float>& b) {
                float worst = 0, largest = 0;
                for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i])), largest = std::max(largest, std::fabs(a[i]));
                return largest > 0 ? worst / largest : 1.0F;
            };
            // Rows and vectors that leave tiles partial, then more vectors than one submission takes.
            for (const auto& [rows, columns, count] : {std::array<std::size_t, 3>{70, 588, 37}, {1, 4, 1}, {1, 4, 2'200'000}, {64, 2048, 4100}}) {
                std::vector<std::uint16_t> w(rows * columns);
                for (auto& v : w) v = static_cast<std::uint16_t>((random() & 0x8000U) | (0x3800U + random() % 0x800U));
                const auto         x = noise(columns * count);
                std::vector<float> cpu(rows * count), fromDevice(rows * count);
                lm::kernels::matmulBf16(w.data(), rows, columns, x.data(), count, cpu.data());
                device->matmul(w.data(), rows, columns, x.data(), count, fromDevice.data());
                const float worst = gap(cpu, fromDevice);
                std::printf("encoder product %zux%zux%zu on %s: largest relative difference %.2e\n", rows, columns, count, gpu.name.c_str(), worst);
                expect(worst < 1e-4F, "the product of many vectors matches the CPU");
            }
            const std::size_t  count = 300, width = 96, headDim = 48;
            const auto         q = noise(count * width), k = noise(count * width), v = noise(count * width);
            std::vector<float> cpu(count * width), fromDevice(count * width);
            for (std::size_t i = 0; i < count; ++i)
                for (std::size_t at = 0; at < width; at += headDim) {
                    std::vector<double> weight(count);
                    double              highest = -1e300, total = 0;
                    for (std::size_t j = 0; j < count; ++j) {
                        double s = 0;
                        for (std::size_t d = 0; d < headDim; ++d) s += double(q[i * width + at + d]) * k[j * width + at + d];
                        highest = std::max(highest, weight[j] = s / std::sqrt(double(headDim)));
                    }
                    for (auto& w : weight) total += w = std::exp(w - highest);
                    for (std::size_t d = 0; d < headDim; ++d) {
                        double s = 0;
                        for (std::size_t j = 0; j < count; ++j) s += weight[j] * v[j * width + at + d];
                        cpu[i * width + at + d] = static_cast<float>(s / total);
                    }
                }
            device->attend(q.data(), k.data(), v.data(), count, width, headDim, fromDevice.data());
            const float worst = gap(cpu, fromDevice);
            std::printf("encoder attention on %s: largest relative difference %.2e\n", gpu.name.c_str(), worst);
            expect(worst < 1e-4F, "the attention matches the CPU");
            device->releaseEncoder();
            device->attend(q.data(), k.data(), v.data(), count, width, headDim, cpu.data());
            expect(cpu == fromDevice, "the buffers given back are taken again");
        }
        if (softwareGpu) expect(tested > 0, "a Vulkan adapter is found for the software job");
        else if (tested == 0) skip("no hardware GPU");
    });
}};

namespace {

/// The tensors of tests/data/gguf/reference.gguf: blocks that llama.cpp's own library wrote and decoded.
struct QuantReference {
    std::string                 file;
    lm::gguf::Header            header;
    const lm::gguf::Tensor&     tensor(const std::string& name) const {
        for (const auto& t : header.tensors)
            if (t.name == name) return t;
        throw std::runtime_error("missing " + name);
    }
    const std::uint8_t* bytes(const std::string& name) const { return reinterpret_cast<const std::uint8_t*>(file.data()) + tensor(name).offset; }
    std::vector<float>  floats(const std::string& name) const {
        const auto&        t = tensor(name);
        std::vector<float> values(t.size / 4);
        std::memcpy(values.data(), file.data() + t.offset, t.size);
        return values;
    }
};

QuantReference quantReference() {
    QuantReference r;
    const auto     file = lm::util::readFile(std::string(LOCALMIND_TEST_DATA) + "/gguf/reference.gguf");
    expect(file.has_value(), "the reference file is read");
    r.file   = *file;
    r.header = *lm::gguf::parseHeader(r.file);
    return r;
}

const std::pair<const char*, lm::kernels::QuantFormat> quantFormats[] = {{"q8_0", lm::kernels::QuantFormat::q8_0}, {"q6_k", lm::kernels::QuantFormat::q6_k}, {"q4_k", lm::kernels::QuantFormat::q4_k}};

}   // namespace

const Scenario quantDecoding{"Quantised weights decode to what the library of llama.cpp makes of them", [] {
    given("blocks of random codes, and the floats gguf.quants.dequantize gives them", [] {});
    then("every path decodes every row to the same bits", [] {
        using namespace lm::kernels;
        const auto reference = quantReference();
        for (const auto path : quantPaths()) {
            setQuantPath(path);
            for (const auto& [name, format] : quantFormats) {
                const auto context  = webfront::bdd::info((std::string(quantPathName(path)) + " " + name).c_str());
                const auto expected = reference.floats(std::string(name) + ".dequantised");
                const auto bytes    = reference.bytes(name);
                const std::size_t columns = 512, rowBytes = columns / quantBlockWeights(format) * quantBlockBytes(format);
                bool same = true;
                for (std::size_t r = 0; r < 3; ++r) {
                    std::vector<float> row(columns);
                    dequantizeRow(format, bytes + r * rowBytes, columns, row.data());
                    same = same && std::memcmp(row.data(), expected.data() + r * columns, columns * sizeof(float)) == 0;
                }
                expect(same, "the weights are those of the reference, bit for bit");
            }
            std::printf("quantised weights decoded: %s\n", quantPathName(path));
        }
        setQuantPath(quantPaths().back());
    });
}};

const Scenario quantProducts{"Products with quantised weights are the products of the floats they decode to", [] {
    given("matrices of random blocks, and activations of very different sizes", [] {});
    then("every path gives the bits of the plain C++ one, and the product is that of the decoded weights", [] {
        using namespace lm::kernels;
        const auto  reference = quantReference();
        std::mt19937 random(5);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        // Rows of three blocks of every format at once: a matrix is the blocks of the reference side by side, as a real one repeats them.
        const std::size_t columns = 512, rows = 41, count = 37;   // more vectors than the tile of the kernel
        std::vector<float> x(count * columns);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = normal(random) * ((i / 16) % 3 == 0 ? 50.0F : (i / 16) % 3 == 1 ? 1.0F : 0.01F);
        for (const auto& [name, format] : quantFormats) {
            const std::size_t rowBytes = columns / quantBlockWeights(format) * quantBlockBytes(format);
            std::vector<std::uint8_t> matrix(rows * rowBytes);
            const auto bytes = reference.bytes(name);
            for (std::size_t r = 0; r < rows; ++r) std::memcpy(matrix.data() + r * rowBytes, bytes + (r % 3) * rowBytes, rowBytes);

            // What the products must give: the decoded weights times the activation, in double.
            std::vector<float> decoded(rows * columns);
            setQuantPath(QuantPath::scalar);
            for (std::size_t r = 0; r < rows; ++r) dequantizeRow(format, matrix.data() + r * rowBytes, columns, decoded.data() + r * columns);
            std::vector<float> plain(count * rows);
            matmulQuant(format, matrix.data(), rows, columns, x.data(), count, plain.data());
            double worst = 0;
            for (std::size_t t = 0; t < count; ++t)
                for (std::size_t r = 0; r < rows; ++r) {
                    double exact = 0, size = 0;
                    for (std::size_t i = 0; i < columns; ++i) exact += static_cast<double>(decoded[r * columns + i]) * x[t * columns + i], size += std::fabs(static_cast<double>(decoded[r * columns + i]) * x[t * columns + i]);
                    worst = std::max(worst, std::fabs(plain[t * rows + r] - exact) / std::max(size, 1e-30));
                }
            std::printf("%s product differs from the double evaluation by %.2e of the sum of its terms\n", name, worst);
            expect(worst < 1e-5, "the product is that of the decoded weights");

            for (const auto path : quantPaths()) {
                setQuantPath(path);
                const auto         context = webfront::bdd::info((std::string(quantPathName(path)) + " " + name).c_str());
                std::vector<float> fast(count * rows), single(count * rows);
                matmulQuant(format, matrix.data(), rows, columns, x.data(), count, fast.data());
                expect(std::memcmp(fast.data(), plain.data(), fast.size() * sizeof(float)) == 0, "the bits of the plain C++ path");
                for (std::size_t t = 0; t < count; ++t) matvecQuant(format, matrix.data(), rows, columns, x.data() + t * columns, single.data() + t * rows);
                expect(std::memcmp(single.data(), fast.data(), fast.size() * sizeof(float)) == 0, "one vector at a time gives the bits of a batch");
                // The blocks of a GGUF file start wherever its header ends: no path may count on their alignment.
                std::vector<std::uint8_t> shiftedMatrix(matrix.size() + 1);
                std::vector<float>        shiftedX(x.size() + 1);
                std::copy(matrix.begin(), matrix.end(), shiftedMatrix.begin() + 1);
                std::copy(x.begin(), x.end(), shiftedX.begin() + 1);
                matmulQuant(format, shiftedMatrix.data() + 1, rows, columns, shiftedX.data() + 1, count, single.data());
                expect(std::memcmp(single.data(), fast.data(), fast.size() * sizeof(float)) == 0, "unaligned weights and activations give the same bits");
            }
        }
        setQuantPath(quantPaths().back());
    });
}};
