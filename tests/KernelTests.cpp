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
#include "Timing.hpp"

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

#include "DeviceChecks.hpp"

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

            // The largest weights of either sign against the largest activations: where a sum of int16 products would saturate first.
            std::fill(codes.begin(), codes.begin() + columns / 2, std::uint8_t{0x77});
            std::fill(codes.begin() + columns / 2, codes.begin() + columns, std::uint8_t{0xFF});
            std::fill(x.begin() + columns, x.begin() + columns + 64, 3.0F);
            std::fill(x.begin() + columns + 64, x.begin() + columns + 128, -3.0F);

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

// The activation read from its table against the function that makes the table, over every value the model can give it.
const Scenario activationByTable{"The activation read from a table", [] {
    given("every BF16 value, and values between them", [&] {
        then("the table gives the bits of the activation it was made from", [&] {
            using namespace lm::kernels;
            for (const float scale : {16.0F, 10.0F}) {
                const ActivationTable table(scale);
                std::vector<float>    computed(65536), read(65536);
                for (std::uint32_t i = 0; i < 65536; ++i) computed[i] = read[i] = bf16ToFloat(static_cast<std::uint16_t>(i));
                clampedRelu2(computed.data(), computed.size(), scale);
                table.apply(read.data(), read.size());
                expect(std::memcmp(computed.data(), read.data(), read.size() * sizeof(float)) == 0, "for every BF16 value, infinities and NaN included");

                // What a product gives before its rounding: any float, ties and the overflow to infinity among them.
                std::mt19937 random(29);
                for (std::size_t i = 0; i < read.size(); ++i) {
                    const std::uint32_t low = i % 4 == 0 ? 0x8000U : i % 4 == 1 ? 0x7FFFU : i % 4 == 2 ? 0xFFFFU : static_cast<std::uint32_t>(random() & 0xFFFFU);
                    read[i]                 = std::bit_cast<float>((static_cast<std::uint32_t>(i) << 16) | low);
                    computed[i]             = roundBf16(read[i]);
                }
                clampedRelu2(computed.data(), computed.size(), scale);
                table.apply(read.data(), read.size());
                expect(std::memcmp(computed.data(), read.data(), read.size() * sizeof(float)) == 0, "for any other float, as if it had been rounded first");
            }
        });
    });
}};

// The trunk products over several vectors against the same products one vector at a time, for every way the vectors are grouped.
const Scenario trunkTogether{"The trunk products over several vectors", [] {
    given("BF16 and FP8 matrices, and from one to forty vectors", [&] {
        then("each vector gets the bits it gets alone", [&] {
            using namespace lm::kernels;
            std::mt19937                    random(31);
            std::normal_distribution<float> normal(0.0F, 1.0F);
            constexpr std::size_t           rows = 9, most = 40;
            for (const std::size_t columns : {std::size_t{160}, std::size_t{173}, std::size_t{5}}) {   // 173 and 5: the ends no vector register fills
                const auto                 context = webfront::bdd::info(std::to_string(columns) + " columns");
                std::vector<std::uint16_t> halves(rows * columns);
                std::vector<float>         x(most * columns);
                for (auto& w : halves) w = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(normal(random)) >> 16);
                for (auto& v : x) v = normal(random);
                const bool                whole = columns % 32 == 0;   // FP8 rows are blocks of 32
                std::vector<std::uint8_t> codes(rows * columns), exponents(rows * columns / 32);
                for (auto& c : codes) {
                    c = static_cast<std::uint8_t>(random());
                    if ((c & 0x7F) == 0x7F) c = 0;
                }
                for (auto& e : exponents) e = static_cast<std::uint8_t>(110 + random() % 20);
                std::vector<float> together(most * rows), alone(rows);
                bool               sameBf16 = true, sameFp8 = true;
                for (std::size_t count = 1; count <= most; ++count) {
                    matmulBf16(halves.data(), rows, columns, x.data(), count, together.data());
                    for (std::size_t t = 0; t < count; ++t) {
                        matvecBf16(halves.data(), rows, columns, x.data() + t * columns, alone.data());
                        sameBf16 = sameBf16 && std::memcmp(alone.data(), together.data() + t * rows, rows * sizeof(float)) == 0;
                    }
                    if (!whole) continue;
                    matmulFp8(codes.data(), exponents.data(), rows, columns, x.data(), count, together.data());
                    for (std::size_t t = 0; t < count; ++t) {
                        matvecFp8(codes.data(), exponents.data(), rows, columns, x.data() + t * columns, alone.data());
                        sameFp8 = sameFp8 && std::memcmp(alone.data(), together.data() + t * rows, rows * sizeof(float)) == 0;
                    }
                }
                expect(sameBf16, "matmulBf16 gives every vector the result of matvecBf16, bit for bit");
                expect(sameFp8, "matmulFp8 gives every vector the result of matvecFp8, bit for bit");
            }
        });
    });
}};

// Times the trunk products over the vectors of a chunk, one at a time and together. It checks the bits; the times are only printed.
const Scenario trunkSpeed{"Speed of the trunk products over several vectors", [] {
    const bool asked = std::getenv("LOCALMIND_TEST_TIMING") != nullptr;
    given("matrices of the width of the trunk of Mistral 5 Nano", [&] {
        then("the time each vector takes is printed", [&] {
            if (!asked) skip("LOCALMIND_TEST_TIMING is not set");
            using namespace lm::kernels;
            constexpr std::size_t           rows = 512, columns = 3072, most = 32;
            std::mt19937                    random(37);
            std::normal_distribution<float> normal(0.0F, 1.0F);
            std::vector<std::uint16_t>      halves(rows * columns);
            std::vector<std::uint8_t>       codes(rows * columns), exponents(rows * columns / 32, 120);
            std::vector<float>              x(most * columns), alone(most * rows), together(most * rows);
            for (auto& w : halves) w = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(normal(random)) >> 16);
            for (auto& c : codes) c = static_cast<std::uint8_t>(random() % 0x7F);
            for (auto& v : x) v = normal(random);
            // Fifteen passes over the same weights, then over as many copies of them as the caches cannot hold.
            const std::size_t          copies = groupsOutOfCache(rows * columns);
            std::vector<std::uint16_t> manyHalves;
            std::vector<std::uint8_t>  manyCodes;
            for (std::size_t c = 0; c < copies; ++c) manyHalves.insert(manyHalves.end(), halves.begin(), halves.end()), manyCodes.insert(manyCodes.end(), codes.begin(), codes.end());
            const auto halvesOf = [&](std::size_t copy) { return manyHalves.data() + copy % copies * halves.size(); };
            const auto codesOf  = [&](std::size_t copy) { return manyCodes.data() + copy % copies * codes.size(); };
            setThreads(1);
            for (const std::size_t count : {std::size_t{2}, std::size_t{3}, std::size_t{4}, std::size_t{8}, std::size_t{16}, std::size_t{32}}) {
                const double n = static_cast<double>(count);
                for (const bool cold : {false, true}) {
                    std::size_t  next = 0;   // the copy a pass reads
                    const auto   copy = [&] { return cold ? next++ : 0; };
                    const double bf16Each = fastestOf(15, [&](std::size_t) {
                        for (std::size_t t = 0; t < count; ++t) matvecBf16(halvesOf(copy()), rows, columns, x.data() + t * columns, alone.data() + t * rows);
                    });
                    const double bf16All = fastestOf(15, [&](std::size_t) { matmulBf16(halvesOf(copy()), rows, columns, x.data(), count, together.data()); });
                    expect(std::memcmp(alone.data(), together.data(), count * rows * sizeof(float)) == 0, "the BF16 products agree");
                    const double fp8Each = fastestOf(15, [&](std::size_t) {
                        for (std::size_t t = 0; t < count; ++t) matvecFp8(codesOf(copy()), exponents.data(), rows, columns, x.data() + t * columns, alone.data() + t * rows);
                    });
                    const double fp8All = fastestOf(15, [&](std::size_t) { matmulFp8(codesOf(copy()), exponents.data(), rows, columns, x.data(), count, together.data()); });
                    expect(std::memcmp(alone.data(), together.data(), count * rows * sizeof(float)) == 0, "the FP8 products agree");
                    std::printf("trunk products, %2zu vectors, weights %s, us per vector: BF16 %.0f alone, %.0f together (x%.2f); FP8 %.0f alone, %.0f together (x%.2f)\n", count,
                                cold ? "out of the cache" : "in the cache", bf16Each / n, bf16All / n, bf16Each / bf16All, fp8Each / n, fp8All / n, fp8Each / fp8All);
                }
            }
            setThreads(0);
        });
    });
}};

// Times one expert with each arithmetic on one thread. It checks nothing a build could fail: only run when asked.
/// What the rows a workgroup computes cost, shape by shape, over weights the caches have forgotten: whether one count suits every matrix.
const Scenario rowsSpeed{"Speed of the Vulkan products by shape and by rows of a workgroup", [] {
    given("the shapes of the trunk and of the experts of Mistral 5 Nano, and of an 8B dense model, with random weights", [] {});
    then("the time of each is printed", [] {
        if (std::getenv("LOCALMIND_TEST_TIMING") == nullptr) return skip("LOCALMIND_TEST_TIMING is not set");
        if (!lm::compute::available()) return skip("built without the GPU engine");
        for (const auto& gpu : lm::hw::enumerateVulkan()) {
            if (gpu.kind == lm::hw::GpuKind::software) continue;
            for (const std::uint32_t perGroup : {1U, 2U, 3U, 4U, 8U, 16U, 32U, 64U}) {
                std::mt19937 random(3);
                const auto   open  = [&] { return lm::compute::open(gpu.vulkanIndex, 0, lm::compute::HostMemory::asFound, perGroup); };
                const auto   print = [&](const std::string& what, double took) { std::printf("| %s | %u rows | %s | %.1f us |\n", gpu.name.c_str(), perGroup, what.c_str(), took); };
                std::vector<float> x(12288, 1.0F), y(64);
                for (const auto& [rows, columns, fp8] : {std::tuple<std::size_t, std::size_t, bool>{768, 3072, true}, {3072, 3072, true}, {8192, 3072, true}, {3072, 8192, true}, {512, 3072, false}, {4096, 4096, false},
                                                         {12288, 4096, false}, {4096, 12288, false}}) {
                    const auto                 device = open();
                    std::vector<std::uint8_t>  codes(fp8 ? rows * columns : 0), exponents(codes.size() / 32, 120);
                    std::vector<std::uint16_t> weights(fp8 ? 0 : rows * columns);
                    for (auto& c : codes) c = static_cast<std::uint8_t>(random() % 0x7F);
                    for (auto& w : weights) w = static_cast<std::uint16_t>(0x3C00 + random() % 0x80);
                    // Ten products one after the other, each of weights of its own: what a program does.
                    constexpr std::size_t             together = 10;
                    const std::size_t                 bytes    = fp8 ? codes.size() + exponents.size() : weights.size() * 2;
                    std::vector<lm::compute::Program> cold(groupsOutOfCache(together * bytes));
                    device->reserveWorkingMemory(1 << 16);
                    for (auto& each : cold) {
                        each.upload(x.data(), 64, static_cast<std::uint32_t>(columns));
                        for (std::size_t i = 0; i < together; ++i)
                            each.matvec(fp8 ? device->addMatrixFp8(codes.data(), exponents.data(), rows, columns) : device->addMatrix(weights.data(), rows, columns), 64, 16384);
                        each.download(16384, y.data(), 64);
                    }
                    print(std::string(fp8 ? "FP8 " : "BF16 ") + std::to_string(rows) + " x " + std::to_string(columns),
                          fastestOf(60, [&](std::size_t pass) { device->run(cold[pass % cold.size()]); }) / together);
                }
                constexpr std::size_t latent = 768, hidden = 4096, together = 10, expertBytes = hidden * latent + hidden * latent / 16;
                const auto            device = open();
                device->configureExperts(latent, hidden, 16.0F, true, static_cast<std::uint32_t>(together * groupsOutOfCache(together * expertBytes)));
                std::vector<std::uint8_t> w(hidden * latent / 2), scales(hidden * latent / 32, 120);
                for (auto& c : w) c = static_cast<std::uint8_t>(random());
                std::vector<lm::compute::Device::ExpertUpload> uploads;
                std::vector<std::uint32_t>                     slots;
                for (std::uint32_t k = 0; k < device->expertSlots(); ++k) uploads.push_back({k, w.data(), scales.data(), w.data(), scales.data()}), slots.push_back(k);
                device->storeExperts(uploads);
                std::vector<float> outputs(together * latent);
                print("an expert among ten", fastestOf(60, [&](std::size_t pass) {
                    device->submitExperts(std::span(slots).subspan(pass % (slots.size() / together) * together, together), x.data());
                    device->collectExperts(outputs.data());
                }) / together);
            }
        }
    });
}};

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

            // The best of forty passes, over the same weights and over copies of them that the caches cannot hold, as those of a model.
            const std::size_t         copies = groupsOutOfCache(2 * (w1.size() + s1.size()));
            std::vector<std::uint8_t> many;
            for (std::size_t c = 0; c < copies; ++c)
                for (const auto* part : {&w1, &s1, &w2, &s2}) many.insert(many.end(), part->begin(), part->end());
            struct Weights {
                const std::uint8_t *w1, *s1, *w2, *s2;
            };
            const auto weightsOf = [&](std::size_t copy) {
                const std::uint8_t* at = many.data() + copy % copies * 2 * (w1.size() + s1.size());
                return Weights{at, at + w1.size(), at + w1.size() + s1.size(), at + 2 * w1.size() + s1.size()};
            };
            const auto best = [](const auto& pass) { return fastestOf(40, [&](std::size_t) { pass(); }); };
            const ActivationTable table(16.0F);
            const auto            activation = [&] { table.apply(mid.data(), hidden); };
            std::vector<float>    products(hidden);   // what the first product gives
            matvecMxfp4(w1.data(), s1.data(), hidden, latent, in.data(), products.data());
            const double computed = best([&] {
                mid = products;
                for (auto& v : mid) v = roundBf16(v);
                clampedRelu2(mid.data(), hidden, 16.0F);
            });
            const double read = best([&] {
                mid = products;
                activation();
            });
            std::printf("activation of an expert: computed %.1f us, read from its table %.1f us\n", computed, read);
            const auto floats = [&](const Weights& w) {
                std::vector<float> rounded = in;
                fakeQuantFp8(rounded.data(), latent, 32);
                matvecMxfp4(w.w1, w.s1, hidden, latent, rounded.data(), mid.data());
                activation();
                fakeQuantFp8(mid.data(), hidden, 32);
                matvecMxfp4(w.w2, w.s2, latent, hidden, mid.data(), out.data());
            };
            const double inFloats = fastestOf(40, [&](std::size_t) { floats(weightsOf(0)); });
            const double farFloats = fastestOf(40, [&](std::size_t pass) { floats(weightsOf(pass)); });
            const double first = out[0];
            const auto   integers = [&](const Weights& w) {
                quantizeInt8(in.data(), latent, in8.data(), scalesIn.data());
                matvecW4A8(w.w1, w.s1, hidden, latent, in8.data(), scalesIn.data(), mid.data());
                activation();
                quantizeInt8(mid.data(), hidden, mid8.data(), scalesMid.data());
                matvecW4A8(w.w2, w.s2, latent, hidden, mid8.data(), scalesMid.data(), out.data());
            };
            std::printf("expert on one thread: float %s %.0f us, %.0f us with its weights out of the cache\n", mxfp4KernelName(), inFloats, farFloats);
            for (const auto path : integerPaths()) {
                setIntegerPath(path);
                const double took = fastestOf(40, [&](std::size_t) { integers(weightsOf(0)); });
                const double far  = fastestOf(40, [&](std::size_t pass) { integers(weightsOf(pass)); });
                std::printf("expert on one thread: W4A8 %s %.0f us (%.2f times as fast as float), %.0f us with its weights out of the cache (%.2f times)\n", integerPathName(path), took, inFloats / took,
                            far, farFloats / far);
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
                    constexpr std::size_t together = 10;
                    const std::size_t     groups   = groupsOutOfCache(together * 2 * (w1.size() + s1.size()));
                    device->configureExperts(latent, hidden, 16.0F, true, static_cast<std::uint32_t>(together * groups), integer);
                    std::vector<lm::compute::Device::ExpertUpload> uploads;
                    std::vector<std::uint32_t>                     slots;
                    for (std::uint32_t k = 0; k < device->expertSlots(); ++k) {
                        uploads.push_back({k, w1.data(), s1.data(), w2.data(), s2.data()});
                        slots.push_back(k);
                    }
                    if (slots.size() < together) continue;
                    device->storeExperts(uploads);
                    std::vector<float> outputs(together * latent);
                    const auto         ten = [&](std::size_t group) {
                        device->submitExperts(std::span(slots).subspan(group * together, together), in.data());
                        device->collectExperts(outputs.data());
                    };
                    const double took = fastestOf(40, [&](std::size_t) { ten(0); });
                    std::printf("%zu experts on %s: %s %.0f us", together, device->name().c_str(), integer ? "W4A8" : "float", took);
                    // Fewer slots than asked for, on a small card: too few groups for the caches to forget one.
                    if (slots.size() == together * groups) std::printf(", %.0f us with their weights out of the cache", fastestOf(40, [&](std::size_t pass) { ten(pass % groups); }));
                    std::printf("\n");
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
                        denseProducts(*device);
                        blockProducts(*device);
                        roundedProducts(*device);

                        if (softwareGpu) expect(device->integerDotProduct(), "the adapter has packed integer dot products");
                        routedExperts([&] { return lm::compute::open(gpu.vulkanIndex); });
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

const Scenario wholeNumbersOnSixBits{"BF16 weights rounded to whole numbers on six bits", [] {
    given("weights of every size, zeros, and blocks that such numbers hold exactly", [] {
        then("each block loses no more than with the scale of its largest weight, and the exact ones lose nothing", [] {
            using namespace lm::kernels;
            constexpr std::size_t      rows = 65, columns = 96;
            std::mt19937               random(173);
            std::vector<std::uint16_t> weights(rows * columns);
            const auto                 half = [](float v) { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16); };
            for (std::size_t i = 0; i < weights.size(); ++i) {
                const std::size_t block = i / 32;
                const float       size  = std::ldexp(1.0F, static_cast<int>(block % 24) - 24);
                if (block % 7 == 3) weights[i] = 0;
                else if (block % 7 == 5) weights[i] = half((i % 32 == 9 ? -31.0F : static_cast<float>(static_cast<int>(random() % 63) - 31)) * static_cast<float>(4 + block % 4) * size / 32);
                else weights[i] = half(std::normal_distribution<float>(0.0F, size)(random));
            }
            std::vector<std::uint8_t> low(weights.size() / 2), high(weights.size() / 4), scales(weights.size() / 32);
            for (const std::uint16_t bad : {std::uint16_t{0x7F80}, std::uint16_t{0x7FC0}, half(16.0F)}) {
                const auto kept = std::exchange(weights[5], bad);
                expect(!packWhole6(weights.data(), rows, columns, low.data(), high.data(), scales.data()), "an infinity, a NaN and a weight too large for the scales are refused");
                weights[5] = kept;
            }
            expect(packWhole6(weights.data(), rows, columns, low.data(), high.data(), scales.data()), "ordinary weights are packed");
            bool within = true, exact = true, held = true, best = true;
            for (std::size_t b = 0; b < scales.size(); ++b) {
                float most = 0, lost = 0;
                for (std::size_t i = b * 32; i < b * 32 + 32; ++i) {
                    const int   code  = (low[i / 2] >> (i % 2 * 4) & 0xF) | (high[i / 4] >> (i % 4 * 2) & 3) << 4, number = code - (code & 32) * 2;
                    const float value = static_cast<float>(number) * scaleOfWhole6(scales[b]), weight = bf16ToFloat(weights[i]);
                    held = held && number >= -31 && bf16ToFloat(half(value)) == value;
                    most = std::max(most, std::fabs(weight));
                    lost += (value - weight) * (value - weight);
                }
                // Half a step of the first scale tried, which is at most 1.27 times the smallest one that holds the block.
                const float step = most / 31 * 1.27F;
                within = within && lost <= 32 * step * step / 4 * 1.01F;
                if (b % 7 == 3 || b % 7 == 5) exact = exact && lost == 0;
                for (int k = 0; k < 14 && most > 0; ++k) {   // the scales it chooses from, one after the other
                    const auto  bits  = (std::bit_cast<std::uint32_t>(most / 31.0F * (1.125F - 0.05F * static_cast<float>(k))) + (1U << 20)) >> 21 << 21;
                    const float scale = std::bit_cast<float>(bits);
                    float       other = 0;
                    for (std::size_t i = b * 32; i < b * 32 + 32; ++i) {
                        const float weight = bf16ToFloat(weights[i]), value = std::clamp(std::nearbyint(weight / scale), -31.0F, 31.0F) * scale;
                        other += (value - weight) * (value - weight);
                    }
                    best = best && lost <= other * 1.0001F;
                }
            }
            expect(held, "the numbers go from -31 to 31, and BF16 holds each weight");
            expect(within, "a block loses at most half a step per weight");
            expect(best, "no other scale near that of its largest weight loses less");
            expect(exact, "zeros and weights that such numbers hold are kept as they are");
        });
    });
}};

const Scenario wholeNumbers{"BF16 weights rounded to whole numbers on one byte", [] {
    given("weights of every size, zeros, and blocks whose largest weight would round to 128", [] {
        then("each is the nearest number under the smallest power of two that holds its block", [] {
            using namespace lm::kernels;
            constexpr std::size_t      rows = 65, columns = 96;
            std::mt19937               random(119);
            std::vector<std::uint16_t> weights(rows * columns);
            for (std::size_t i = 0; i < weights.size(); ++i) {
                const float size = std::ldexp(1.0F, static_cast<int>(i / 32 % 60) - 50);
                weights[i]       = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(std::normal_distribution<float>(0.0F, size)(random)) >> 16);
                if (i / 32 % 7 == 3) weights[i] = 0;
            }
            weights[5] = 0x7F7F, weights[37] = 0x3FFF, weights[70] = 0xBFFF;   // the largest number of BF16; then 1.9921875, and its opposite
            std::vector<std::int8_t>  codes(weights.size());
            std::vector<std::uint8_t> exponents(weights.size() / 32);
            expect(!packWhole8(weights.data(), rows, columns, codes.data(), exponents.data()), "a weight too large for the scales is refused");
            weights[5] = 0x7F80;
            expect(!packWhole8(weights.data(), rows, columns, codes.data(), exponents.data()), "so is an infinity");
            weights[5] = 0;
            expect(packWhole8(weights.data(), rows, columns, codes.data(), exponents.data()), "ordinary weights are packed");
            bool near = true, tight = true;
            for (std::size_t b = 0; b < exponents.size(); ++b) {
                const float scale = exponents[b] == 0 ? 0.0F : std::ldexp(1.0F, exponents[b] - 127);
                int         most  = 0;
                for (std::size_t i = b * 32; i < b * 32 + 32; ++i) {
                    const float value = bf16ToFloat(weights[i]);
                    near = near && codes[i] >= -127 && std::fabs(static_cast<float>(codes[i]) * scale - value) <= scale / 2;
                    if (scale == 0) near = near && value == 0;
                    most = std::max(most, std::abs(static_cast<int>(codes[i])));
                }
                tight = tight && (scale == 0 || most >= 64);
            }
            expect(near, "every weight is within half a step of its number");
            expect(tight, "and no smaller power of two would hold the block");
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
            bool nearest = true;
            for (std::uint64_t bits = 0; bits < (std::uint64_t{1} << 32); bits += 1009) {   // numbers of every size and sign, ties, infinities and NaNs among them
                for (const std::uint64_t one : {bits, bits & 0xFFFF0000U, bits & 0xFFF80000U}) {
                    const float v = std::bit_cast<float>(static_cast<std::uint32_t>(one)), rounded = lm::kernels::roundE4M3(v), given = lm::kernels::decodeE4M3(lm::kernels::encodeE4M3(v));
                    nearest = nearest && given == rounded && std::signbit(given) == std::signbit(rounded);
                }
            }
            expect(nearest, "a code is the one of the nearest value, ties to even");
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

// The attention over tiles of cached rows against its plain kernels, one key and one head at a time.
const Scenario attentionTiles{"The sparse attention reads each cached row once for every head", [] {
    given("caches of several widths in FP8 and in BF16, and one to sixteen heads", [&] {
        then("the scores and the attended values are those of the plain kernels, bit for bit", [&] {
            using namespace lm::kernels;
            std::mt19937                    random(41);
            std::normal_distribution<float> normal(0.0F, 1.0F);
            bool                            sameScores = true, sameHeads = true;
            for (const bool fp8 : {true, false})
                for (const std::size_t width : {std::size_t{16}, std::size_t{40}, std::size_t{128}, std::size_t{256}}) {
                    constexpr std::size_t positions = 61;   // tiles of sixteen, of four, and what is left
                    QuantizedRows         keys(width, width / 2, fp8), values(width, width, fp8);
                    std::vector<float>    row(width);
                    for (std::size_t j = 0; j < positions; ++j) {
                        const float size = j % 7 == 0 ? 1e-30F : j % 7 == 1 ? 1e3F : j % 7 == 2 ? 0.0F : 1.0F;   // down to scales that make subnormal products
                        for (auto* rows : {&keys, &values}) {
                            for (auto& v : row) v = roundBf16(normal(random) * size);
                            rows->push(row.data());
                        }
                    }
                    for (const std::size_t heads : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{7}, std::size_t{16}}) {
                        std::vector<float> queries(heads * width), weights(heads), plain(positions), tiled(positions);
                        for (auto& v : queries) v = roundBf16(normal(random) * (heads == 2 ? 1e-9F : 1.0F));
                        for (auto& v : weights) v = normal(random) * 0.1F;
                        indexerScoresPlain(queries.data(), weights.data(), heads, keys, plain.data());
                        indexerScores(queries.data(), weights.data(), heads, keys, tiled.data());
                        sameScores = sameScores && std::memcmp(plain.data(), tiled.data(), positions * sizeof(float)) == 0;
                        for (const std::size_t count : {std::size_t{1}, std::size_t{18}, positions}) {
                            std::vector<std::uint32_t> selected;
                            for (std::uint32_t j = 0; selected.size() < count; j += count == 18 ? 3 : 1) selected.push_back(j);
                            std::vector<float> keyRows(count * width), valueRows(count * width), alone(heads * width), together(heads * width), room(count * (width + heads));
                            keys.gather(selected.data(), count, keyRows.data());
                            values.gather(selected.data(), count, valueRows.data());
                            for (std::size_t h = 0; h < heads; ++h) attendHead(queries.data() + h * width, keyRows.data(), valueRows.data(), count, width, alone.data() + h * width);
                            attendHeads(queries.data(), heads, keys, values, selected.data(), count, room.data(), together.data());
                            sameHeads = sameHeads && std::memcmp(alone.data(), together.data(), alone.size() * sizeof(float)) == 0;
                        }
                    }
                }
            expect(sameScores, "indexerScores gives every key the score of indexerScoresPlain");
            expect(sameHeads, "attendHeads gives every head the values of attendHead");
        });
    });
}};

// The selection by a histogram against the ranking of every score.
const Scenario histogramSelection{"The best scores are found through a histogram", [] {
    given("scores drawn from few and from many values, of either sign, equal, and spread over the whole range", [&] {
        then("the positions kept are those a full ranking keeps, ties to the earlier one", [&] {
            using namespace lm::kernels;
            std::mt19937                    random(53);
            std::normal_distribution<float> normal(0.0F, 1.0F);
            bool                            same = true;
            for (const std::size_t positions : {std::size_t{1}, std::size_t{2}, std::size_t{100}, std::size_t{5000}, std::size_t{20000}})
                for (int kind = 0; kind < 8; ++kind) {
                    std::vector<float> scores(positions);
                    for (std::size_t j = 0; j < positions; ++j) {
                        switch (kind) {
                            case 0: scores[j] = normal(random); break;
                            case 1: scores[j] = static_cast<float>(random() % 5); break;                    // many ties
                            case 2: scores[j] = 0.0F; break;                                                // nothing but ties
                            case 3: scores[j] = random() % 2 == 0 ? 0.0F : -0.0F; break;                    // zeros of both signs are equal
                            case 4: scores[j] = j == positions / 2 ? 1e30F : normal(random); break;         // one bucket holds the others
                            case 5: scores[j] = std::ldexp(normal(random), static_cast<int>(random() % 200) - 100); break;
                            case 6: scores[j] = (j % 2 == 0 ? 3e38F : -3e38F) * static_cast<float>(random() % 2); break;   // a range no float holds
                            default: scores[j] = 1e-44F * static_cast<float>(random() % 7); break;          // subnormal scores
                        }
                    }
                    for (const std::size_t topK : {std::size_t{0}, std::size_t{1}, std::size_t{64}, positions / 2, positions - 1, positions, positions + 5})
                        same = same && selectTop(scores.data(), positions, topK) == selectTopPlain(scores.data(), positions, topK);
                }
            expect(same, "selectTop keeps what selectTopPlain keeps");
        });
    });
}};

// Times the host side of one sparse attention of Mistral 5 Nano at the context lengths of #311. It checks the bits; the times are only printed.
const Scenario attentionSpeed{"Speed of the sparse attention at long contexts", [] {
    const bool asked = std::getenv("LOCALMIND_TEST_TIMING") != nullptr;
    given("a cache of 2 048, 8 192 and 32 768 positions", [&] {
        then("the time of each step is printed, by the plain kernels and by tiles", [&] {
            if (!asked) skip("LOCALMIND_TEST_TIMING is not set");
            using namespace lm::kernels;
            constexpr std::size_t           width = 256, heads = 16, indexWidth = 128, indexHeads = 4, topK = 2048;
            std::mt19937                    random(43);
            std::normal_distribution<float> normal(0.0F, 1.0F);
            QuantizedRows                   keys(width, width / 2, true), values(width, width / 2, true), index(indexWidth, indexWidth, true);
            std::vector<float>              row(width), queries(heads * width), indexQueries(indexHeads * indexWidth), weights(indexHeads);
            for (auto& v : queries) v = roundBf16(normal(random));
            for (auto& v : indexQueries) v = normal(random);
            fakeQuantFp8(indexQueries.data(), indexQueries.size(), indexWidth);
            for (auto& v : weights) v = normal(random) * 0.04F;
            const auto best = [](const auto& pass) {
                double fastest = 1e9;
                for (int i = 0; i < 12; ++i) {
                    const auto start = std::chrono::steady_clock::now();
                    pass();
                    fastest = std::min(fastest, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
                }
                return fastest * 1e6;
            };
            for (const std::size_t positions : {std::size_t{2048}, std::size_t{8192}, std::size_t{32768}}) {
                while (keys.rows() < positions)
                    for (auto* rows : {&keys, &values, &index}) {
                        for (auto& v : row) v = normal(random);
                        rows->push(row.data());
                    }
                std::vector<float> plain(positions), tiled(positions), keyRows(topK * width), valueRows(topK * width), alone(heads * width), together(heads * width), room(topK * (width + heads));
                const double       scoredPlain = best([&] { indexerScoresPlain(indexQueries.data(), weights.data(), indexHeads, index, plain.data()); });
                const double       scored      = best([&] { indexerScores(indexQueries.data(), weights.data(), indexHeads, index, tiled.data()); });
                expect(plain == tiled, "the same scores");
                const auto   selected = indexerSelect(indexQueries.data(), weights.data(), indexHeads, index, topK);
                const double ranked = best([&] { (void)selectTopPlain(plain.data(), positions, topK); });
                const double counted = best([&] { (void)selectTop(plain.data(), positions, topK); });
                const double headsPlain = best([&] {
                    keys.gather(selected.data(), topK, keyRows.data());
                    values.gather(selected.data(), topK, valueRows.data());
                    parallelFor(heads, 1, [&](std::size_t begin, std::size_t end) {
                        for (std::size_t h = begin; h < end; ++h) attendHead(queries.data() + h * width, keyRows.data(), valueRows.data(), topK, width, alone.data() + h * width);
                    });
                });
                const double headsTiled = best([&] { attendHeads(queries.data(), heads, keys, values, selected.data(), topK, room.data(), together.data()); });
                expect(alone == together, "the same attended values");
                std::printf("sparse attention at %5zu positions, us, %u threads: scores %.0f plain on one thread, %.0f by tiles; selection %.0f by ranking, %.0f by histogram; heads %.0f one by one, %.0f by tiles\n",
                            positions, threads(), scoredPlain, scored, ranked, counted, headsPlain, headsTiled);
            }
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
            encoderOperations(*device);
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
