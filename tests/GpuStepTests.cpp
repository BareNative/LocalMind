// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: Scenarios of the programs of the GPU devices, whatever drives them: each step, and their chaining in one submission, against the CPU kernels.
// Thread: main thread | Alloc: heap
// LLM: LOCALMIND_TEST_SOFTWARE_GPU=1 runs them on lavapipe and fails when none is found (the CI does); name a new scenario in .github/scripts/test-lavapipe.sh

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.compute;
import lm.cuda;
import lm.d3d12;
import lm.execution;
import lm.hip;
import lm.metal;
import lm.hw;
import lm.kernels;
import lm.util;

using namespace webfront::bdd;

#include "DeviceChecks.hpp"

#include "Adapters.hpp"

namespace {

/// Runs `check` on every Vulkan adapter, software ones only on request, and on every Metal, HIP, CUDA and Direct3D 12 device, and says how it went: the scenario
/// is skipped without either, and fails on request without a software adapter. `bindingRange` is a limit of Vulkan alone.
void onEveryAdapter(const std::function<void(lm::compute::Device&)>& check, std::uint64_t bindingRange = 0) {
    const bool softwareGpu    = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
    int        tested         = 0;
    int        softwareTested = 0;
    if (lm::compute::available())
        for (const auto& gpu : lm::hw::enumerateVulkan()) {
            if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
            const auto device = lm::compute::open(gpu.vulkanIndex, bindingRange);
            std::printf("GPU steps on %s\n", gpu.name.c_str());
            check(*device);
            ++tested;
            if (gpu.kind == lm::hw::GpuKind::software) ++softwareTested;
        }
    if (bindingRange == 0)
        for (const auto& metal : lm::metal::runtime().devices) {
            if (!metal.unsupported.empty()) continue;
            const auto device = lm::compute::openMetal(metal.index);
            std::printf("GPU steps on %s\n", device->name().c_str());
            check(*device);
            ++tested;
        }
    if (bindingRange == 0)
        for (const auto& hip : lm::hip::runtime().devices) {
            if (!hip.unsupported.empty() || withoutCompiler(hip)) continue;
            const auto device = lm::compute::openHip(hip.index);
            std::printf("GPU steps on %s\n", device->name().c_str());
            check(*device);
            ++tested;
        }
    if (bindingRange == 0)
        for (const auto& cuda : lm::cuda::runtime().devices) {
            if (!cuda.unsupported.empty()) continue;
            const auto device = lm::compute::openCuda(cuda.index);
            std::printf("GPU steps on %s\n", device->name().c_str());
            check(*device);
            ++tested;
        }
    if (bindingRange == 0 && lm::d3d12::hasKernels())
        for (const auto& adapter : lm::d3d12::runtime().devices) {
            if (!adapter.unsupported.empty() || (adapter.software && !softwareGpu)) continue;
            const auto device = lm::compute::openD3d12(adapter.index);
            std::printf("GPU steps on %s\n", device->name().c_str());
            check(*device);
            ++tested;
            if (adapter.software) ++softwareTested;
        }
    if (softwareGpu) expect(softwareTested > 0, "a software rasteriser was tested (LOCALMIND_TEST_SOFTWARE_GPU is set)");
    else if (tested == 0) skip("no HIP, CUDA, Metal or Direct3D 12 device, and no Vulkan adapter other than a software rasteriser");
}

/// The largest difference, relative to the largest value of the reference; infinite when a value is not finite.
double difference(const float* reference, const float* other, std::size_t count) {
    double worst = 0, scale = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(reference[i]) || !std::isfinite(other[i])) return INFINITY;
        worst = std::max(worst, static_cast<double>(std::fabs(reference[i] - other[i])));
        scale = std::max(scale, static_cast<double>(std::fabs(reference[i])));
    }
    return scale > 0 ? worst / scale : worst;
}

std::vector<float> drawn(std::mt19937& random, std::size_t count, float spread) {
    std::uniform_real_distribution<float> value(-spread, spread);
    std::vector<float>                    out(count);
    for (auto& v : out) v = lm::kernels::roundBf16(value(random));
    return out;
}
std::vector<std::uint16_t> halves(std::mt19937& random, std::size_t count, float spread, float centre = 0) {
    std::uniform_real_distribution<float> value(centre - spread, centre + spread);
    std::vector<std::uint16_t>            out(count);
    for (auto& v : out) v = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value(random)) >> 16);
    return out;
}

/// Three tokens of a GDP mixer between its projections and its output projection, in one program, then on the CPU; then the three in one step.
void gdpMixer(lm::compute::Device& device, std::uint32_t keyDim, std::uint32_t valueDim, std::uint32_t updates = 3) {
    using namespace lm::kernels;
    constexpr std::uint32_t heads = 5, tokens = 3;
    const std::uint32_t q = heads * keyDim, k = q * updates, v = heads * valueDim * updates, channels = q + k + v;
    const std::uint32_t out = heads * valueDim, decays = heads * (1 + updates);
    std::mt19937 random(31);

    const auto filter = halves(random, std::size_t{channels} * 4, 0.5F);
    const auto gain   = halves(random, out, 0.2F, 1.0F);
    std::vector<float> parameters(2 * heads);   // aLog, then dtBias
    for (std::uint32_t h = 0; h < heads; ++h) {
        parameters[h]         = -1.5F + 0.2F * static_cast<float>(h);
        parameters[heads + h] = h % 2 == 0 ? 0.3F : -9.0F;   // one softplus far down, where 1 + exp(x) loses x
    }
    // Raw projections, gate and decay logits of each token; one decay logit beyond the linear threshold of softplus.
    std::vector<float> raw = drawn(random, std::size_t{tokens} * channels, 2.0F), gate = drawn(random, std::size_t{tokens} * out, 3.0F), logits = drawn(random, std::size_t{tokens} * decays, 3.0F);
    logits[1] = 40.0F;

    // The CPU.
    std::vector<float> state(std::size_t{channels} * 3, 0.0F), memory(std::size_t{heads} * valueDim * keyDim, 0.0F), conv(channels), read(out), expected(std::size_t{tokens} * out);
    const GdpShape     shape{keyDim, valueDim, updates};
    for (std::uint32_t t = 0; t < tokens; ++t) {
        gdpConvolve(filter.data(), raw.data() + std::size_t{t} * channels, state.data(), conv.data(), channels);
        const float* tokenLogits = logits.data() + std::size_t{t} * decays;
        for (std::uint32_t h = 0; h < heads; ++h) {
            gdpRecur(shape, memory.data() + std::size_t{h} * valueDim * keyDim, conv.data() + q + std::size_t{h} * updates * keyDim, conv.data() + q + k + std::size_t{h} * updates * valueDim,
                     conv.data() + std::size_t{h} * keyDim, parameters[h], parameters[heads + h], tokenLogits[h], tokenLogits + heads + std::size_t{h} * updates, read.data() + std::size_t{h} * valueDim);
            gdpGate(read.data() + std::size_t{h} * valueDim, gate.data() + std::size_t{t} * out + std::size_t{h} * valueDim, gain.data() + std::size_t{h} * valueDim, valueDim, 1e-5F,
                    expected.data() + std::size_t{t} * out + std::size_t{h} * valueDim);
        }
    }

    // The device: state and memory stay in its working memory from token to token.
    const auto filterId = device.addData(filter.data(), filter.size() * 2);
    const auto gainId   = device.addData(gain.data(), gain.size() * 2);
    const auto paramId  = device.addData(parameters.data(), parameters.size() * 4);
    // Room for the rows of every token: the first program uses that of one.
    const std::uint32_t stateAt = 0, memoryAt = stateAt + channels * 3, rawAt = memoryAt + heads * valueDim * keyDim, convAt = rawAt + tokens * channels, logitAt = convAt + tokens * channels,
                        gateAt = logitAt + tokens * decays, readAt = gateAt + tokens * out, outAt = readAt + tokens * out, end = outAt + tokens * out;
    device.reserveWorkingMemory(end);
    lm::compute::Program program;
    const std::vector<float> zeros(std::size_t{rawAt}, 0.0F);
    program.upload(zeros.data(), stateAt, rawAt);
    const lm::compute::GdpSizes sizes{heads, keyDim, valueDim, updates};
    std::vector<float>          got(std::size_t{tokens} * out), finalState(std::size_t{channels} * 3), finalMemory(memory.size());
    for (std::uint32_t t = 0; t < tokens; ++t) {
        program.upload(raw.data() + std::size_t{t} * channels, rawAt, channels);
        program.upload(logits.data() + std::size_t{t} * decays, logitAt, decays);
        program.upload(gate.data() + std::size_t{t} * out, gateAt, out);
        program.gdpConvolve(filterId, rawAt, stateAt, convAt, channels);
        program.gdpRecur(paramId, sizes, memoryAt, convAt, convAt + q, convAt + q + k, logitAt, readAt);
        program.gdpGate(gainId, sizes, 1e-5F, readAt, gateAt, outAt);
        program.download(outAt, got.data() + std::size_t{t} * out, out);
    }
    program.download(stateAt, finalState.data(), channels * 3);
    program.download(memoryAt, finalMemory.data(), static_cast<std::uint32_t>(memory.size()));
    device.run(program);

    const double output = difference(expected.data(), got.data(), expected.size()), kept = difference(memory.data(), finalMemory.data(), memory.size());
    std::printf("GPU GDP mixer: outputs differ from the CPU's by %.2e, the memory by %.2e\n", output, kept);
    expect(finalState == state, "the convolution keeps the raw values of the last three tokens");
    expect(kept < 1e-5, "the recurrent memory is that of the CPU");
    // A BF16 step is 2^-8 of a value: two roundings that fall on either side of a midpoint differ by that.
    expect(output < 1e-2, "the outputs of the mixer are those of the CPU");

    lm::compute::Program together;
    std::vector<float>   all(got.size()), stateOfAll(finalState.size()), memoryOfAll(finalMemory.size());
    together.upload(zeros.data(), stateAt, rawAt);
    together.upload(raw.data(), rawAt, tokens * channels);
    together.upload(logits.data(), logitAt, tokens * decays);
    together.upload(gate.data(), gateAt, tokens * out);
    together.gdpConvolve(filterId, rawAt, stateAt, convAt, channels, tokens);
    together.gdpRecur(paramId, sizes, memoryAt, convAt, convAt + q, convAt + q + k, logitAt, readAt, tokens, channels, decays);
    together.gdpGate(gainId, sizes, 1e-5F, readAt, gateAt, outAt, tokens);
    together.download(outAt, all.data(), tokens * out);
    together.download(stateAt, stateOfAll.data(), channels * 3);
    together.download(memoryAt, memoryOfAll.data(), static_cast<std::uint32_t>(memoryOfAll.size()));
    device.run(together);
    expect(all == got && stateOfAll == finalState && memoryOfAll == finalMemory, "tokens taken together have the bits they have in turn");
}

/// Products, rounding, FP8 quantisation and copies chained in a program, then in a second one that finds what the first left.
/// A feed-forward sublayer as one program, from the read of the residual streams to their write, against the CPU kernels.
void feedForwardSublayer(lm::compute::Device& device) {
    constexpr std::uint32_t dim = 192, hidden = 320;
    std::mt19937                          random(7);
    std::uniform_real_distribution<float> value(-1.0F, 1.0F);
    const auto                            values = [&](std::size_t count, float scale) {
        std::vector<float> out(count);
        for (auto& v : out) v = lm::kernels::roundBf16(value(random) * scale);
        return out;
    };
    const auto halves = [&](std::size_t count, float scale) {
        std::vector<std::uint16_t> out(count);
        for (auto& h : out) h = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(lm::kernels::roundBf16(value(random) * scale)) >> 16);
        return out;
    };
    const auto        w1 = halves(hidden * dim, 0.2F), w2 = halves(dim * hidden, 0.2F), gain = halves(dim, 2.0F);
    const float       read[3] = {0.7F, 0.2F, 0.4F}, write[3] = {0.3F, 0.9F, 0.5F}, retention[3] = {0.8F, 0.6F, 1.0F}, scale = 4.0F, epsilon = 1e-5F;
    auto              streams = values(3 * dim, 2.0F);
    const auto        extra   = values(dim, 0.5F);

    // The CPU engine's way: read, two products with the activation between them, the experts' output added, write.
    std::vector<float> mixed(dim), normed(dim), inner(hidden), update(dim), expected = streams;
    lm::kernels::mixStreams(read, expected.data(), dim, mixed.data());
    lm::kernels::rmsNorm(mixed.data(), gain.data(), dim, epsilon, normed.data());
    lm::kernels::matvecBf16(w1.data(), hidden, dim, normed.data(), inner.data());
    for (auto& v : inner) v = lm::kernels::roundBf16(v);
    lm::kernels::clampedRelu2(inner.data(), inner.size(), scale);
    lm::kernels::matvecBf16(w2.data(), dim, hidden, inner.data(), update.data());
    for (std::size_t i = 0; i < dim; ++i) update[i] = lm::kernels::roundBf16(update[i]) + extra[i];
    lm::kernels::writeStreams(update.data(), write, retention, dim, expected.data());

    const auto first  = device.addMatrix(w1.data(), hidden, dim);
    const auto second = device.addMatrix(w2.data(), dim, hidden);
    const auto gains  = device.addData(gain.data(), gain.size() * 2);
    constexpr lm::compute::Address streamsAt = 0, mixedAt = 3 * dim, normedAt = 4 * dim, partialsAt = 5 * dim, innerAt = 6 * dim, updateAt = innerAt + hidden, extraAt = updateAt + dim;
    device.reserveWorkingMemory(extraAt + dim);
    std::vector<float>   got(streams.size()), gotNormed(dim);
    lm::compute::Program program;
    program.upload(streams.data(), streamsAt, 3 * dim);
    program.upload(extra.data(), extraAt, dim);
    program.mixStreams(streamsAt, read, mixedAt, dim);
    program.rmsNorm(gains, mixedAt, normedAt, partialsAt, dim, epsilon);
    program.matvec(first, normedAt, innerAt);
    program.roundBf16(innerAt, hidden);
    program.clampedRelu2(innerAt, hidden, scale);
    program.matvec(second, innerAt, updateAt);
    program.roundBf16(updateAt, dim);
    program.add(extraAt, updateAt, dim);
    program.writeStreams(updateAt, write, retention, streamsAt, dim);
    program.download(streamsAt, got.data(), 3 * dim);
    program.download(normedAt, gotNormed.data(), dim);
    device.run(program);
    const double norm = difference(normed.data(), gotNormed.data(), dim);
    const double out  = difference(expected.data(), got.data(), expected.size());
    std::printf("feed-forward sublayer: the normalised read differs from the CPU's by %.2e, the streams by %.2e\n", norm, out);
    expect(norm < 1e-2, "the read and its RMSNorm are those of the CPU, to the last bits of BF16");
    expect(out < 1e-2, "the streams written back are those of the CPU");
}

/// The exact norm of a device, bit for bit that of the CPU kernel: what a prompt whose streams stay on the device relies on (docs/adr/0123).
void exactNorms(lm::compute::Device& device) {
    if (!device.exactNorms()) return;
    std::mt19937                          random(19);
    std::uniform_real_distribution<float> value(-1.0F, 1.0F);
    constexpr std::uint32_t rows = 1024;
    device.reserveWorkingMemory(rows * (2 * 3072 + 2 * 48));
    for (const std::uint32_t dim : {64U, 200U, 3072U}) {
        std::vector<std::uint16_t> gain(dim);
        for (auto& h : gain) h = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(lm::kernels::roundBf16(value(random) * 3.0F)) >> 16);
        std::vector<float> in(std::size_t{rows} * dim), expected(in.size()), got(in.size());
        for (std::uint32_t r = 0; r < rows; ++r)
            for (std::uint32_t i = 0; i < dim; ++i) {
                const float x = value(random);   // a few values far above the others, as in the streams of a model
                in[std::size_t{r} * dim + i] = lm::kernels::roundBf16(x * x * x * std::ldexp(1.0F, static_cast<int>(r % 24) - 12) * (i % 97 == 0 ? 300.0F : 1.0F));
            }
        for (std::uint32_t r = 0; r < rows; ++r) lm::kernels::rmsNorm(in.data() + std::size_t{r} * dim, gain.data(), dim, 1e-5F, expected.data() + std::size_t{r} * dim);
        const auto          gains = device.addData(gain.data(), gain.size() * 2);
        const std::uint32_t all = rows * dim, sums = 2 * ((dim + 63) / 64);
        lm::compute::Program program;
        program.upload(in.data(), 0, all);
        for (std::uint32_t r = 0; r < rows; ++r) program.rmsNorm(gains, r * dim, all + r * dim, 2 * all + r * sums, dim, 1e-5F, true);
        program.abreast(rows);
        program.download(all, got.data(), all);
        device.run(program);
        std::size_t apart = 0;
        for (std::size_t i = 0; i < got.size(); ++i) apart += std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(expected[i]);
        std::printf("exact norm of %u values: %zu of %zu differ\n", dim, apart, got.size());
        expect(apart == 0, "the exact norm has the bits of the CPU");
    }
}

/// The sparse attention of one token as one program: the cache rows written in FP8, the indexer's LayerNorm, scores and
/// selection, then the attention, against the CPU kernels. `topK` below the positions runs the selection.
void sparseAttention(lm::compute::Device& device) {
    constexpr std::uint32_t positions = 700, width = 64, indexWidth = 32, heads = 5, indexHeads = 2, few = 1000, many = 96, beside = 40;
    constexpr float         headScale = 0.125F, epsilon = 1e-6F;
    std::mt19937                          random(11);
    std::uniform_real_distribution<float> value(-1.0F, 1.0F);
    const auto                            values = [&](std::size_t count, float scale) {
        std::vector<float> out(count);
        for (auto& v : out) v = lm::kernels::roundBf16(value(random) * scale);
        return out;
    };
    const auto halves = [&](std::size_t count, float scale) {
        std::vector<std::uint16_t> out(count);
        for (auto& h : out) h = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(lm::kernels::roundBf16(value(random) * scale)) >> 16);
        return out;
    };
    auto       keys = values(positions * width, 3.0F), rowValues = values(positions * width, 600.0F);
    auto       raw     = values(positions * indexWidth, 2.0F);
    const auto queries = values(heads * width, 1.0F), indexQueries = values(indexHeads * indexWidth, 1.0F);
    const std::vector<float> weights = {0.7F, 0.4F};
    std::fill_n(keys.begin(), width / 2, 0.0F);   // a block of zeros has no scale
    for (std::size_t j = 5; j < positions; j += 5) std::copy_n(raw.begin(), indexWidth, raw.begin() + static_cast<std::ptrdiff_t>(j * indexWidth));   // ties
    const auto gain = halves(indexWidth, 1.0F), bias = halves(indexWidth, 0.2F);
    std::vector<std::uint16_t> constants(gain);
    constants.insert(constants.end(), bias.begin(), bias.end());

    lm::kernels::QuantizedRows keyCache(width, width / 2, true), valueCache(width, width / 2, true), indexCache(indexWidth, indexWidth, true);
    std::vector<float>         normed(positions * indexWidth);
    for (std::size_t j = 0; j < positions; ++j) {
        keyCache.push(keys.data() + j * width);
        valueCache.push(rowValues.data() + j * width);
        lm::kernels::layerNorm(raw.data() + j * indexWidth, gain.data(), bias.data(), indexWidth, epsilon, normed.data() + j * indexWidth);
    }
    std::vector<float> scaled(weights);
    for (auto& w : scaled) w *= headScale;

    const auto matrix = device.addData(constants.data(), constants.size() * 2);
    lm::compute::Address at = 0;
    const auto           take = [&](std::uint32_t floats) {
        const auto here = at;
        at += floats;
        return here;
    };
    const auto keysAt = take(positions * width), valuesAt = take(positions * width), rawAt = take(positions * indexWidth), normedAt = take(positions * indexWidth), partialsAt = take(2),
               queriesAt = take(heads * width), indexQueriesAt = take(indexHeads * indexWidth), weightsAt = take(indexHeads);
    const lm::compute::CacheAt keyRows{take(positions * width / 4), take(positions * 2)}, valueRows{take(positions * width / 4), take(positions * 2)},
        indexRows{take(positions * indexWidth / 4), take(positions)};
    const auto scoresAt = take(positions), scratchAt = take(lm::compute::Program::topKScratch(positions)), selectedAt = take(positions), attendAt = take(heads * (positions + 1)),
               outAt = take(heads * width), besideAt = take(beside * heads * (positions + 1)), outsAt = take(beside * heads * width);
    device.reserveWorkingMemory(at);

    lm::compute::Program program;
    program.upload(keys.data(), keysAt, positions * width);
    program.upload(rowValues.data(), valuesAt, positions * width);
    program.upload(raw.data(), rawAt, positions * indexWidth);
    program.upload(queries.data(), queriesAt, heads * width);
    program.upload(indexQueries.data(), indexQueriesAt, indexHeads * indexWidth);
    program.upload(weights.data(), weightsAt, indexHeads);
    program.fp8Rows(keysAt, keyRows, positions * 2, width / 2);
    program.fp8Rows(valuesAt, valueRows, positions * 2, width / 2);
    for (std::uint32_t j = 0; j < positions; ++j) program.layerNorm(matrix, rawAt + j * indexWidth, normedAt + j * indexWidth, partialsAt, indexWidth, epsilon);
    program.fp8Rows(normedAt, indexRows, positions, indexWidth);
    std::vector<float> gotNormed(positions * indexWidth);
    program.download(normedAt, gotNormed.data(), positions * indexWidth);
    device.run(program);
    expect(difference(normed.data(), gotNormed.data(), normed.size()) < 1e-2, "the LayerNorm of the indexer keys is that of the CPU");
    // The sums in floats leave a value in ten thousand one BF16 step away, which may fall on the other side of an FP8 tie: the
    // selection is compared on the same cached keys.
    for (std::size_t j = 0; j < positions; ++j) indexCache.push(gotNormed.data() + j * indexWidth);

    // The indexer's query is rounded by blocks of its own size, not of 32.
    std::vector<float> rounded(indexQueries), gotRounded(indexQueries.size());
    lm::kernels::fakeQuantFp8(rounded.data(), rounded.size(), indexWidth / 2);
    program.clear();
    program.fakeQuantFp8(indexQueriesAt, normedAt, indexHeads * indexWidth, indexWidth / 2);
    program.download(normedAt, gotRounded.data(), indexHeads * indexWidth);
    device.run(program);
    expect(gotRounded == rounded, "FP8 rounding by blocks of any size is that of the CPU");

    // The scores, and the selection of scores given by the host, each on its own: a driver that gets one wrong is named.
    std::vector<float> reference(positions), gotScores(positions), gotPicked(many);
    for (std::size_t j = 0; j < positions; ++j) {
        std::vector<float> key(indexWidth);
        indexCache.decode(j, key.data());
        for (std::size_t h = 0; h < indexHeads; ++h) reference[j] += scaled[h] * std::max(0.0F, lm::kernels::dot(indexQueries.data() + h * indexWidth, key.data(), indexWidth));
    }
    std::vector<std::uint32_t> highest(positions);
    std::iota(highest.begin(), highest.end(), 0U);
    std::stable_sort(highest.begin(), highest.end(), [&](std::uint32_t l, std::uint32_t r) { return reference[l] > reference[r]; });
    highest.resize(many);
    std::sort(highest.begin(), highest.end());
    program.clear();
    program.upload(reference.data(), scoresAt, positions);
    program.topK(scoresAt, positions, many, scratchAt, selectedAt);
    program.download(selectedAt, gotPicked.data(), many);
    program.indexerScores(indexRows, positions, indexQueriesAt, weightsAt, indexHeads, indexWidth, headScale, scoresAt);
    program.download(scoresAt, gotScores.data(), positions);
    device.run(program);
    std::size_t agreeing = 0;
    for (std::size_t i = 0; i < many; ++i) agreeing += std::bit_cast<std::uint32_t>(gotPicked[i]) == highest[i];
    std::printf("selection of given scores: %zu of %u as expected; scores differ from the CPU's by %.2e\n", agreeing, many, difference(reference.data(), gotScores.data(), positions));
    expect(agreeing == many, "the selection keeps the highest scores, ties to the lowest position");
    expect(difference(reference.data(), gotScores.data(), positions) < 1e-4, "the scores of the indexer are those of the CPU");

    for (const std::uint32_t topK : {few, many}) {
        const auto count    = std::min(topK, positions);
        const auto selected = lm::kernels::indexerSelect(indexQueries.data(), scaled.data(), indexHeads, indexCache, topK);
        std::vector<float> keyFloats(count * width), valueFloats(count * width), expected(heads * width), got(heads * width), picked(count);
        keyCache.gather(selected.data(), selected.size(), keyFloats.data());
        valueCache.gather(selected.data(), selected.size(), valueFloats.data());
        for (std::size_t h = 0; h < heads; ++h) lm::kernels::attendHead(queries.data() + h * width, keyFloats.data(), valueFloats.data(), count, width, expected.data() + h * width);

        program.clear();
        const bool all = topK >= positions;
        if (!all) {
            program.indexerScores(indexRows, positions, indexQueriesAt, weightsAt, indexHeads, indexWidth, headScale, scoresAt);
            program.topK(scoresAt, positions, count, scratchAt, selectedAt);
            program.download(selectedAt, picked.data(), count);
        }
        program.sparseAttend(queriesAt, keyRows, valueRows, all ? lm::compute::Program::everyPosition : selectedAt, count, all ? count : positions, heads, width, attendAt, outAt);
        program.download(outAt, got.data(), heads * width);
        device.run(program);
        if (!all) {
            std::size_t same = 0;
            for (std::size_t i = 0; i < count; ++i) same += std::bit_cast<std::uint32_t>(picked[i]) == selected[i];
            expect(same == count, "the selection is that of the CPU, ties to the lowest position");
        }
        const double out = difference(expected.data(), got.data(), expected.size());
        std::printf("sparse attention over %u of %u positions: differs from the CPU's by %.2e\n", count, positions, out);
        expect(out < 1e-2, "the attention over the cached rows is that of the CPU");

        // As many as a prompt takes side by side: a device may then share its work otherwise.
        std::vector<float> gotBeside(beside * got.size());
        program.clear();
        if (!all) program.upload(picked.data(), selectedAt, count);
        for (std::uint32_t t = 0; t < beside; ++t)
            program.sparseAttend(queriesAt, keyRows, valueRows, all ? lm::compute::Program::everyPosition : selectedAt, count, all ? count : positions, heads, width, besideAt + t * heads * (positions + 1), outsAt + t * heads * width);
        program.abreast(beside);
        program.download(outsAt, gotBeside.data(), beside * heads * width);
        // Whether it weighs their values for one head at a time or for four, wherever the device was told to begin (docs/adr/0171).
        const std::uint32_t usual = device.fourHeadsFrom();
        for (const std::uint32_t from : {usual, 1U, UINT32_MAX}) {
            device.weighFourHeadsFrom(from);
            std::ranges::fill(gotBeside, 0.0F);
            device.run(program);
            bool same = true;
            for (std::uint32_t t = 0; t < beside; ++t) same = same && std::equal(got.begin(), got.end(), gotBeside.begin() + static_cast<std::ptrdiff_t>(t * got.size()));
            expect(same, "and has the same bits among others side by side");
            expect(usual == 0 || device.fourHeadsFrom() == from, "the device says from how many it weighs four heads together");
        }
        // Whether it holds few registers or many, for one head at a time and for four (docs/adr/0193).
        const bool held = device.holdsFewer();
        for (const bool few : {false, true})
            for (const std::uint32_t from : {1U, UINT32_MAX}) {
                device.holdFewer(few);
                device.weighFourHeadsFrom(from);
                std::ranges::fill(gotBeside, 0.0F);
                device.run(program);
                bool same = true;
                for (std::uint32_t t = 0; t < beside; ++t) same = same && std::equal(got.begin(), got.end(), gotBeside.begin() + static_cast<std::ptrdiff_t>(t * got.size()));
                expect(same, "and the same bits with few registers or many");
                expect(!device.canHoldFewer() || device.holdsFewer() == few, "the device says which it holds");
            }
        device.holdFewer(held);
        device.weighFourHeadsFrom(usual);
    }
}

/// A routed sublayer as one program: the router, the chosen experts read from the cache of the device and their weighted sum,
/// against the CPU kernels; and the flag that stops the program when a chosen expert is not in the cache.
void routedSublayer(lm::compute::Device& device) {
    constexpr std::uint32_t experts = 24, chosen = 5, latent = 64, hidden = 96, slots = 24;
    constexpr float         clamp = 4.0F, scale = 1.5F;
    std::mt19937                          random(13);
    std::uniform_real_distribution<float> value(-1.0F, 1.0F);
    const auto                            bytes = [&](std::size_t count, int low, int high) {
        std::vector<std::uint8_t> out(count);
        for (auto& b : out) b = static_cast<std::uint8_t>(low + static_cast<int>(random() % static_cast<unsigned>(high - low + 1)));
        return out;
    };
    // Packed MXFP4 experts: two codes per byte, one scale exponent per 32 weights.
    struct Weights {
        std::vector<std::uint8_t> w1, s1, w2, s2;
    };
    std::vector<Weights> weights;
    for (std::uint32_t e = 0; e < experts; ++e)
        weights.push_back({bytes(hidden * latent / 2, 0, 255), bytes(hidden * latent / 32, 120, 124), bytes(latent * hidden / 2, 0, 255), bytes(latent * hidden / 32, 120, 124)});
    std::vector<float> logits(experts), bias(experts), input(latent);
    for (auto& v : logits) v = value(random) * 3;
    for (auto& v : bias) v = value(random) * 0.1F;
    logits[3] = logits[7] = 2.5F;   // a tie goes to the lowest index
    bias[3] = bias[7] = 0.5F;
    for (auto& v : input) v = lm::kernels::roundBf16(value(random) * 4);
    lm::kernels::fakeQuantFp8(input.data(), latent, 32);

    std::vector<std::uint32_t> order(chosen);
    std::vector<float>         weight(chosen), outputs(chosen * latent), expected(latent), activation(hidden);
    lm::kernels::routeExperts(logits.data(), bias.data(), experts, chosen, true, scale, order.data(), weight.data());
    for (std::uint32_t k = 0; k < chosen; ++k) {
        const Weights& e = weights[order[k]];
        lm::kernels::matvecMxfp4(e.w1.data(), e.s1.data(), hidden, latent, input.data(), activation.data());
        for (auto& v : activation) v = lm::kernels::roundBf16(v);
        lm::kernels::clampedRelu2(activation.data(), hidden, clamp);
        lm::kernels::fakeQuantFp8(activation.data(), hidden, 32);
        lm::kernels::matvecMxfp4(e.w2.data(), e.s2.data(), latent, hidden, activation.data(), outputs.data() + k * latent);
    }
    lm::kernels::mixOutputs(weight.data(), outputs.data(), chosen, latent, expected.data());

    const auto biases = device.addData(bias.data(), bias.size() * 4);
    constexpr lm::compute::Address logitsAt = 1, tableAt = logitsAt + experts, chosenAt = tableAt + experts, inputAt = chosenAt + 3 * chosen, hiddenAt = inputAt + latent,
                                   outputsAt = hiddenAt + chosen * hidden, mixedAt = outputsAt + chosen * latent, sentinelAt = mixedAt + latent,
                                   scratchAt = sentinelAt + 32, keptAt = scratchAt + lm::compute::Program::routedScratch(chosen), keptCountAt = keptAt + chosen;
    device.reserveWorkingMemory(keptCountAt + 1);
    device.configureExperts(latent, hidden, clamp, true, slots, false);
    expect(device.expertSlots() == slots, "the cache holds the experts of the test");
    std::vector<lm::compute::Device::ExpertUpload> uploads;
    for (std::uint32_t e = 0; e < experts; ++e) uploads.push_back({e, weights[e].w1.data(), weights[e].s1.data(), weights[e].w2.data(), weights[e].s2.data()});
    device.storeExperts(uploads);

    std::vector<std::uint32_t> table(experts);
    std::iota(table.begin(), table.end(), 0U);
    std::vector<float> tableBits(experts), got(latent), gotChosen(3 * chosen), flag(1), sentinel(32, 3.0F), gotSentinel(32), kept(chosen);
    const float        zero = 0;
    const auto         runWith = [&](std::uint32_t halt, bool keeps = false, const std::function<void()>& beside = [] {}) {
        std::memcpy(tableBits.data(), table.data(), experts * 4);
        lm::compute::Program program;
        program.upload(&zero, 0, 1);
        program.upload(logits.data(), logitsAt, experts);
        program.upload(tableBits.data(), tableAt, experts);
        program.upload(input.data(), inputAt, latent);
        program.upload(sentinel.data(), sentinelAt, 32);
        program.stopAtFlag();
        program.mark(0);
        program.route(biases, logitsAt, experts, chosen, true, scale, tableAt, chosenAt, halt);
        program.mark(1);
        if (keeps) program.zero(keptCountAt, 1);
        program.routedProducts(chosenAt, chosen, inputAt, hiddenAt, outputsAt, scratchAt, keeps ? keptAt : 0, keptCountAt);
        if (keeps) program.download(keptAt, kept.data(), chosen);
        program.mixExperts(chosenAt, outputsAt, chosen, latent, mixedAt);
        program.roundBf16(sentinelAt, 32);
        program.fakeQuantFp8(sentinelAt, sentinelAt, 32);
        program.zero(mixedAt + latent, 0);
        program.mark(1);
        program.download(0, flag.data(), 1);
        program.download(chosenAt, gotChosen.data(), 3 * chosen);
        program.download(mixedAt, got.data(), latent);
        program.download(sentinelAt, gotSentinel.data(), 32);
        const auto sent = device.submit(program);
        beside();
        device.wait(sent);
    };
    runWith(9);
    std::size_t same = 0;
    for (std::uint32_t k = 0; k < chosen; ++k) same += std::bit_cast<std::uint32_t>(gotChosen[k]) == order[k] && std::fabs(gotChosen[2 * chosen + k] - weight[k]) < 1e-6F;
    expect(same == chosen, "the router chooses the experts of the CPU, with their weights");
    const double out = difference(expected.data(), got.data(), latent);
    std::printf("routed sublayer: the mixed experts differ from the CPU's by %.2e; %.1f us in the router, %.1f us after\n", out, device.partSeconds()[0] * 1e6, device.partSeconds()[1] * 1e6);
    expect(out < 1e-2, "the chosen experts and their mix are those of the CPU");
    expect(std::bit_cast<std::uint32_t>(flag[0]) == 0, "every chosen expert is in the cache: the flag stays down");

    // One chosen expert absent: the flag goes up and nothing after the router computes.
    table[order[2]] = 0xFFFFFFFFU;
    std::fill(sentinel.begin(), sentinel.end(), 0.3F);
    std::fill(got.begin(), got.end(), -1.0F);
    runWith(9);
    expect(std::bit_cast<std::uint32_t>(flag[0]) == 9, "a chosen expert that is absent raises the flag with the given value");
    expect(gotSentinel == sentinel, "and the steps after the router leave the working memory as it was");
    table[order[2]] = order[2];
    runWith(0);
    expect(std::bit_cast<std::uint32_t>(flag[0]) == 0 && difference(expected.data(), got.data(), latent) < 1e-2, "a program after a stopped one runs");

    // Three tokens in one step choose what each chooses alone, and the flag names the first that lacks an expert.
    {
        constexpr std::uint32_t tokens = 3;
        const auto              severalAt = hiddenAt, choicesAt = outputsAt;   // free here
        std::vector<float>      several(tokens * experts), choices(tokens * 3 * chosen), alone(tokens * 3 * chosen);
        for (std::uint32_t t = 0; t < tokens; ++t)
            for (std::uint32_t e = 0; e < experts; ++e) several[t * experts + e] = logits[(e + 5 * t) % experts];
        const auto choose = [&](bool together, std::vector<float>& into) {
            std::memcpy(tableBits.data(), table.data(), experts * 4);
            lm::compute::Program program;
            program.upload(&zero, 0, 1);
            program.upload(several.data(), severalAt, tokens * experts);
            program.upload(tableBits.data(), tableAt, experts);
            program.stopAtFlag();
            if (together) program.route(biases, severalAt, experts, chosen, true, scale, tableAt, choicesAt, 7, false, tokens);
            else
                for (std::uint32_t t = 0; t < tokens; ++t) program.route(biases, severalAt + t * experts, experts, chosen, true, scale, tableAt, choicesAt + t * 3 * chosen, 0);
            program.download(0, flag.data(), 1);
            program.download(choicesAt, into.data(), tokens * 3 * chosen);
            device.run(program);
        };
        choose(false, alone);
        choose(true, choices);
        const auto bitsOf = [](std::span<const float> of) { return std::as_bytes(of); };
        expect(std::ranges::equal(bitsOf(alone), bitsOf(choices)) && std::bit_cast<std::uint32_t>(flag[0]) == 0, "tokens routed in one step choose what each chooses alone");
        const auto choiceOf = [&](std::uint32_t t) {
            std::set<std::uint32_t> out;
            for (std::uint32_t j = 0; j < chosen; ++j) out.insert(std::bit_cast<std::uint32_t>(alone[(t * 3) * chosen + j]));
            return out;
        };
        const auto of0 = choiceOf(0), of1 = choiceOf(1), of2 = choiceOf(2);
        for (const auto e : of2) table[e] = 0xFFFFFFFFU;
        for (const auto e : of1) table[e] = 0xFFFFFFFFU;
        for (const auto e : of0) table[e] = e;
        const bool lacks = std::ranges::any_of(of1, [&](auto e) { return !of0.contains(e); });
        choose(true, choices);
        expect(lacks && std::bit_cast<std::uint32_t>(flag[0]) == 8, "the flag names the first token that lacks an expert");
        expect(std::ranges::equal(bitsOf(choices).first(chosen * 4), bitsOf(alone).first(chosen * 4)) && std::ranges::equal(bitsOf(choices).subspan(3 * chosen * 4, chosen * 4), bitsOf(alone).subspan(3 * chosen * 4, chosen * 4)),
               "which has chosen, like those before it");
        std::iota(table.begin(), table.end(), 0U);
    }

    // Experts given in place of those the router chooses, with the weights its logits give them.
    if (device.imposesRoutes()) {
        const std::vector<std::uint32_t> other{order[1], (order[0] + 1) % experts, order[4], order[0], order[2]};
        std::vector<float>               otherBits(chosen), otherWeight(chosen), otherChosen(3 * chosen);
        std::memcpy(otherBits.data(), other.data(), chosen * 4);
        lm::kernels::expertWeights(logits.data(), other.data(), chosen, scale, otherWeight.data());
        lm::compute::Program program;
        program.upload(logits.data(), logitsAt, experts);
        program.upload(tableBits.data(), tableAt, experts);
        program.upload(otherBits.data(), chosenAt, chosen);
        program.route(biases, logitsAt, experts, chosen, true, scale, tableAt, chosenAt, 0, true);
        program.download(chosenAt, otherChosen.data(), 3 * chosen);
        device.run(program);
        std::size_t followed = 0;
        for (std::uint32_t k = 0; k < chosen; ++k)
            followed += std::bit_cast<std::uint32_t>(otherChosen[k]) == other[k] && std::bit_cast<std::uint32_t>(otherChosen[chosen + k]) == table[other[k]] && std::fabs(otherChosen[2 * chosen + k] - otherWeight[k]) < 1e-6F;
        expect(followed == chosen, "the experts imposed on the router get their slots and their weights");
    }

    // The same experts read from host memory, where the device can: the bits of its own memory, whichever memory holds each.
    const auto fromCache = got;
    const auto whole     = [](const Weights& e) {
        std::vector<std::uint8_t> all;
        for (const auto* part : {&e.w1, &e.s1, &e.w2, &e.s2}) all.insert(all.end(), part->begin(), part->end());
        return all;
    };
    const std::size_t bytesOfOne = whole(weights[0]).size();
    const auto        blocks     = device.hostBlocks(bytesOfOne, experts);
    if (blocks.empty() || device.hostSlot(blocks[0]) == lm::compute::Device::noSlot) {
        std::printf("routed sublayer: no expert is read from host memory\n");
        return;
    }
    for (std::uint32_t e = 0; e < experts; ++e) std::ranges::copy(whole(weights[e]), blocks[e]);
    expect(device.hostSlot(blocks[0] + 4) == lm::compute::Device::noSlot && device.hostSlot(whole(weights[0]).data()) == lm::compute::Device::noSlot, "only the start of a block is a slot");
    std::vector<lm::compute::Device::ExpertUpload> wrong;   // the cache holds another expert in the slot of each
    for (std::uint32_t e = 0; e < experts; ++e) {
        const Weights& other = weights[(e + 1) % experts];
        wrong.push_back({e, other.w1.data(), other.s1.data(), other.w2.data(), other.s2.data()});
    }
    device.storeExperts(wrong);
    for (std::uint32_t e = 0; e < experts; ++e) table[e] = device.hostSlot(blocks[e]);
    runWith(9);
    expect(std::bit_cast<std::uint32_t>(flag[0]) == 0 && got == fromCache, "experts read from host memory give the bits of those of the cache");

    // Copied beside a program that reads them in the host: it is not disturbed, and the next one finds them in the cache.
    if (device.bringsExperts()) {
        if (const char* const asked = std::getenv("LOCALMIND_SHARE_COPIES"); asked != nullptr && *asked == '1') {
            expect(device.shareCopies(0, experts) == device.mayShareCopies() && device.sharesCopies() == device.mayShareCopies(), "threads take part in the copies wherever the processor reaches the slots");
            std::printf("routed sublayer: %s\n", device.sharesCopies() ? "threads bring half of the experts" : "the queues bring the experts alone");
        }
        std::vector<lm::compute::Device::ExpertBrought> coming;
        for (std::uint32_t e = 0; e < experts; ++e) coming.push_back({e, blocks[e]});
        const auto inHost = table;
        runWith(9, false, [&] { device.bringExperts(coming); });
        expect(got == fromCache, "a program that runs beside the copies gives the same bits");
        device.bringExperts(coming);   // again, with nothing submitted since the first ones
        device.awaitExperts();
        for (std::uint32_t e = 0; e < experts; ++e) table[e] = e;
        runWith(9);
        expect(got == fromCache, "and so do the experts copied, from the cache");
        // In several calls, the later ones on their way beside the first: one more than are kept apart.
        device.storeExperts(wrong);
        for (std::uint32_t part = 0; part < 3; ++part) device.bringExperts(std::span(coming).subspan(part * experts / 3, experts / 3), part > 0);
        device.awaitExperts();
        runWith(9);
        expect(got == fromCache, "and those copied in several calls");
        bool refused = false;
        try {
            device.bringExperts(std::vector<lm::compute::Device::ExpertBrought>{{device.hostSlot(blocks[0]), blocks[0]}});
        }
        catch (const std::exception&) {
            refused = true;
        }
        expect(refused, "a slot of the host is not one to bring an expert to");
        device.bringExperts(coming);
        device.storeExperts(wrong);   // waits for the copies: what is stored last stays
        table = inHost;
    }

    // Each chosen expert changes places with what its slot held, one of them twice.
    std::vector<lm::compute::Device::ExpertExchange> exchanges;
    for (const auto e : order) exchanges.push_back({e, blocks[e]});
    exchanges.push_back({order[0], blocks[order[1]]});
    device.exchangeExperts(exchanges);
    bool left = true;
    for (std::uint32_t k = 2; k < chosen; ++k) {
        table[order[k]] = order[k];
        left            = left && std::ranges::equal(whole(weights[(order[k] + 1) % experts]), std::span(blocks[order[k]], bytesOfOne));
    }
    table[order[0]] = device.hostSlot(blocks[order[1]]);
    table[order[1]] = order[1];
    expect(left, "what a slot held is in the block");
    expect(std::ranges::equal(whole(weights[order[0]]), std::span(blocks[order[1]], bytesOfOne)), "an exchange sees those before it");
    runWith(9);
    expect(got == fromCache, "and the experts exchanged give the same bits from the cache");
    // Kept as they are read: one is in the cache already, the others come to it, the last one in the place of the one before it.
    if (device.keptExperts() >= chosen) {
        for (std::uint32_t e = 0; e < experts; ++e) std::ranges::copy(whole(weights[e]), blocks[e]), table[e] = device.hostSlot(blocks[e]);
        device.storeExperts(wrong);
        device.storeExperts(std::span(&uploads[order[0]], 1));
        table[order[0]] = order[0];
        runWith(9, true);
        expect(got == fromCache, "an expert kept as it is read gives the same bits");
        expect(std::ranges::all_of(kept, [&](float at) { return std::bit_cast<std::uint32_t>(at) == lm::compute::Device::noSlot || std::bit_cast<std::uint32_t>(at) < chosen - 1; }), "in the first places");
        std::set<std::uint32_t> places;
        for (std::uint32_t k = 1; k < chosen; ++k) places.insert(std::bit_cast<std::uint32_t>(kept[k]));
        expect(std::bit_cast<std::uint32_t>(kept[0]) == lm::compute::Device::noSlot && places.size() == chosen - 1 && *places.rbegin() < device.keptExperts(), "each expert of the host has a place of its own, one of the cache none");
        {   // a share of the places: they start where the program says, and stop there
            const auto  first = std::bit_cast<float>(1U);
            const auto  whichWere = kept;
            lm::compute::Program program;
            program.upload(&zero, 0, 1);
            program.upload(&first, keptCountAt, 1);
            program.routedProducts(chosenAt, chosen, inputAt, hiddenAt, outputsAt, scratchAt, keptAt, keptCountAt, 3);
            program.download(keptAt, kept.data(), chosen);
            device.run(program);
            std::vector<std::uint32_t> taken;
            for (const float at : kept)
                if (std::bit_cast<std::uint32_t>(at) != lm::compute::Device::noSlot) taken.push_back(std::bit_cast<std::uint32_t>(at));
            expect(taken == std::vector<std::uint32_t>{1, 2}, "a share of the places holds no more than its own");
            const auto  none = std::bit_cast<float>(lm::compute::Device::noSlot);
            lm::compute::Program empty;
            empty.upload(&zero, 0, 1);
            empty.upload(&none, keptCountAt, 1);
            empty.routedProducts(chosenAt, chosen, inputAt, hiddenAt, outputsAt, scratchAt, keptAt, keptCountAt);
            empty.download(keptAt, kept.data(), chosen);
            device.run(empty);
            expect(std::ranges::all_of(kept, [](float at) { return std::bit_cast<std::uint32_t>(at) == lm::compute::Device::noSlot; }), "an empty share keeps none");
            runWith(9, true);   // as before
            expect(std::ranges::equal(std::as_bytes(std::span(kept)), std::as_bytes(std::span(whichWere))), "and all of them are there again");
        }
        std::vector<lm::compute::Device::KeptExpert> stay;
        for (std::uint32_t k = 1; k < chosen; ++k) stay.push_back({std::bit_cast<std::uint32_t>(kept[k]), order[k], k == 1 ? blocks[order[1]] : nullptr});
        stay.push_back({std::bit_cast<std::uint32_t>(kept[2]), order[1], blocks[order[2]]});
        stay.push_back({std::bit_cast<std::uint32_t>(kept[1]), order[2], nullptr});
        device.keepExperts(stay);
        device.awaitKept();
        expect(std::ranges::equal(whole(weights[(order[1] + 1) % experts]), std::span(blocks[order[1]], bytesOfOne)), "what the slot held is in the block given for it");
        expect(std::ranges::equal(whole(weights[order[1]]), std::span(blocks[order[2]], bytesOfOne)), "and what came just before, when the slot is taken again");
        for (std::uint32_t k = 3; k < chosen; ++k) table[order[k]] = order[k];
        table[order[1]] = order[2];
        table[order[2]] = order[1];
        runWith(9);
        expect(got == fromCache, "and they give the same bits from the cache");
    }
    bool refused = false;
    try {
        device.exchangeExperts(std::vector<lm::compute::Device::ExpertExchange>{{device.hostSlot(blocks[order[0]]), blocks[0]}});
    }
    catch (const std::exception&) {
        refused = true;
    }
    expect(refused, "a slot of the host is not one of the cache");
    refused      = false;
    auto astray  = uploads[0];
    astray.slot  = device.hostSlot(blocks[0]);
    try {
        device.storeExperts(std::span(&astray, 1));
    }
    catch (const std::exception&) {
        refused = true;
    }
    expect(refused, "and takes no upload");
}

/// Rounding needs no matrix on the device.
void roundingAlone(lm::compute::Device& device) {
    std::vector<float> values(64), expected, got(64);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = 0.1F * static_cast<float>(i + 1);
    expected = values;
    for (auto& v : expected) v = lm::kernels::roundBf16(v);
    device.reserveWorkingMemory(values.size());
    lm::compute::Program program;
    program.upload(values.data(), 0, 64);
    program.roundBf16(0, 64);
    program.download(0, got.data(), 64);
    device.run(program);
    expect(got == expected, "a program runs on a device that holds no matrix");
}

void chainedSteps(lm::compute::Device& device) {
    using namespace lm::kernels;
    constexpr std::uint32_t rows = 96, columns = 64;
    std::mt19937 random(5);
    const auto   weights = halves(random, std::size_t{rows} * columns, 1.0F);
    auto         x       = drawn(random, columns, 4.0F);
    x[3]                 = 0.0F;

    std::vector<float> product(rows), rounded(rows);
    matvecBf16(weights.data(), rows, columns, x.data(), product.data());
    const auto matrix = device.addMatrix(weights.data(), rows, columns);
    constexpr std::uint32_t xAt = 0, yAt = 64, quantAt = 160, copyAt = 256, end = 352;
    device.reserveWorkingMemory(end);
    const auto store = device.addStore(rows);

    // Values around the ties of BF16 and of E4M3.
    std::vector<float> ties(rows);
    for (std::uint32_t i = 0; i < rows; ++i) ties[i] = std::bit_cast<float>(0x3F800000U + i * 0x4000U) * (i % 2 == 0 ? 1.0F : -3.0F);
    std::vector<float> tiesRounded = ties, tiesQuantised = ties;
    for (auto& v : tiesRounded) v = roundBf16(v);
    fakeQuantFp8(tiesQuantised.data(), rows, 32);

    std::vector<float> gotProduct(rows), gotRounded(rows), gotQuantised(rows), restored(rows);
    lm::compute::Program program;
    program.upload(x.data(), xAt, columns);
    program.matvec(matrix, xAt, yAt);
    program.download(yAt, gotProduct.data(), rows);
    program.upload(ties.data(), yAt, rows);
    program.fakeQuantFp8(yAt, quantAt, rows);
    program.roundBf16(yAt, rows);
    program.download(yAt, gotRounded.data(), rows);
    program.download(quantAt, gotQuantised.data(), rows);
    program.copy(yAt, copyAt, rows);
    program.save(copyAt, store, 0, rows);
    device.run(program);
    expect(difference(product.data(), gotProduct.data(), rows) < 1e-6, "a product in a program is the product of the CPU");
    expect(gotRounded == tiesRounded, "roundBf16 gives the bits of the CPU, ties included");
    expect(gotQuantised == tiesQuantised, "fakeQuantFp8 gives the values of the CPU");

    constexpr std::uint32_t few = 17;   // more than a workgroup takes, and not a whole number of them
    std::vector<float>      gotFew(few + 1);
    program.clear();
    program.upload(x.data(), xAt, columns);
    program.upload(ties.data(), yAt, rows);
    program.matvec(matrix, xAt, yAt, false, few);
    program.download(yAt, gotFew.data(), few + 1);
    device.run(program);
    expect(std::equal(gotFew.begin(), gotFew.end() - 1, gotProduct.begin()) && gotFew.back() == ties[few], "the first rows of a matrix give their part of the product, and the others are left out");

    program.clear();
    const std::vector<float> zeros(rows, 0.0F);
    program.upload(zeros.data(), copyAt, rows);
    program.restore(store, 0, copyAt, rows);
    program.download(copyAt, restored.data(), rows);
    device.run(program);
    expect(restored == tiesRounded, "a store keeps a part of the working memory from one program to the next");

    program.clear();
    program.download(end, restored.data(), 1);
    bool refused = false;
    try {
        device.run(program);
    }
    catch (const std::exception&) {
        refused = true;
    }
    expect(refused, "a step that leaves the working memory is refused");

    const auto refuses = [&](const auto& step) {
        program.clear();
        step();
        try {
            device.run(program);
        }
        catch (const std::exception&) {
            return true;
        }
        return false;
    };
    expect(refuses([&] { program.matvec(matrix, 0, 32); }), "a product that writes over its input is refused");
    expect(refuses([&] { program.matvec(matrix, xAt, yAt, false, rows + 1); }), "more rows than the matrix has are refused");
    expect(refuses([&] { program.copy(0, 32, 64); }), "a copy onto a part of its source is refused");
    expect(refuses([&] { program.copyRows(0, 64, 8, 2, 8, 4); }), "rows copied one over the other are refused");
    expect(refuses([&] { program.fakeQuantFp8(0, 16, 64); }), "an FP8 rounding shifted over its input is refused");
    expect(refuses([&] { program.gdpConvolve(matrix, 0, 32, 160, 64); }), "a convolution whose state covers its input is refused");
    const float factors[3] = {1.0F, 1.0F, 1.0F};
    expect(refuses([&] { program.mixStreams(0, factors, 64, 32); }), "a mix that writes into its streams is refused");
    expect(refuses([&] { program.writeStreams(32, factors, factors, 0, 64); }), "a write whose update lies in the streams is refused");
    expect(refuses([&] { program.rmsNorm(matrix, 0, 32, 160, 64, 1e-5F); }), "an RMSNorm shifted over its input is refused");
    expect(refuses([&] { program.add(0, 16, 64); }), "a sum shifted over what it adds is refused");
    expect(refuses([&] { program.fp8Rows(0, {32, 160}, 2, 32); }), "cache rows written over their source are refused");
    expect(refuses([&] { program.topK(0, 64, 65, 96, 512); }), "a selection of more scores than there are is refused");
    expect(refuses([&] { program.layerNorm(matrix, 0, 32, 160, 64, 1e-5F); }), "a LayerNorm shifted over its input is refused");
    expect(refuses([&] { program.sparseAttend(0, {64, 96}, {128, 160}, 224, 4, 8, 1, 8, 192, 64); }), "an attention that writes over its cached keys is refused");
    expect(refuses([&] { program.sparseAttend(0, {64, 96}, {128, 160}, 224, 9, 8, 1, 8, 192, 232); }), "an attention over more positions than cached is refused");

    program.clear();
    program.upload(x.data(), xAt, columns);
    program.matvec(matrix, xAt, yAt);
    program.download(yAt, gotProduct.data(), rows);
    std::fill(gotProduct.begin(), gotProduct.end(), 0.0F);
    device.run(program);
    expect(difference(product.data(), gotProduct.data(), rows) < 1e-6, "a refused program leaves the device able to run the next one");
}

/// Every BF16 value but NaN goes through the activation: the device gives the bits of the CPU for each of them, whatever its tanh.
void activationOfEveryValue(lm::compute::Device& device) {
    std::vector<float> input;
    for (std::uint32_t bits = 0; bits < 0x10000U; ++bits)
        if ((bits & 0x7FFFU) <= 0x7F80U) input.push_back(std::bit_cast<float>(bits << 16));
    const auto count = static_cast<std::uint32_t>(input.size());
    device.reserveWorkingMemory(count);
    for (const float scale : {16.0F, 4.0F}) {   // that of Mistral 5, and another to change it on the same device
        std::vector<float> expected = input, got(count);
        lm::kernels::clampedRelu2(expected.data(), count, scale);
        lm::compute::Program program;
        program.upload(input.data(), 0, count);
        program.clampedRelu2(0, count, scale);
        program.download(0, got.data(), count);
        device.run(program);
        std::size_t wrong = 0;
        for (std::size_t i = 0; i < count; ++i) wrong += std::bit_cast<std::uint32_t>(got[i]) != std::bit_cast<std::uint32_t>(expected[i]);
        if (wrong != 0) std::printf("activation with scale %g: %zu of %u values differ\n", static_cast<double>(scale), wrong, count);
        expect(wrong == 0, "every BF16 value gives the bits of the CPU");
    }
}

/// The FP8 rounding of values and of cache rows for blocks smaller and larger than what a workgroup loads at once, against the CPU kernels.
void roundingByBlocks(lm::compute::Device& device) {
    constexpr std::uint32_t               room = 64 + 65600 * 260;
    std::mt19937                          random(23);
    std::uniform_real_distribution<float> value(-1.0F, 1.0F);
    device.reserveWorkingMemory(room);
    for (const std::uint32_t block : {4U, 16U, 96U, 128U, 256U, 260U, 512U, 1024U, 2560U}) {
        const std::uint32_t blocks = 2U * std::max(1U, 256U / block) + 1U, count = blocks * block;   // the last workgroup has fewer
        std::vector<float>  values(count);
        for (std::uint32_t i = 0; i < count; ++i) values[i] = std::ldexp(value(random), static_cast<int>(random() % 24) - 16);   // subnormals once scaled too
        std::fill_n(values.begin() + block, block, 0.0F);   // a block of zeros has no scale
        values[count - 1] = -900.0F;                        // the largest is the last of its block
        const std::uint32_t        roundedAt = 64 + count, codesAt = roundedAt + count, scalesAt = codesAt + count / 4, end = scalesAt + blocks;
        std::vector<float>         rounded(values), gotRounded(count), gotCodes(count / 4), gotScales(blocks);
        lm::kernels::QuantizedRows rows(count, block, true);
        lm::kernels::fakeQuantFp8(rounded.data(), rounded.size(), block);
        rows.push(values.data());
        expect(end <= room, "the test has room for this block");
        lm::compute::Program program;
        program.upload(values.data(), 64, count);
        program.fakeQuantFp8(64, roundedAt, count, block);
        program.fp8Rows(64, {codesAt, scalesAt}, blocks, block);
        program.fakeQuantFp8(64, 64, count, block);   // in place
        program.fakeQuantFp8(64, 64, count, block);   // which changes nothing the second time
        program.download(roundedAt, gotRounded.data(), count);
        program.download(codesAt, gotCodes.data(), count / 4);
        program.download(scalesAt, gotScales.data(), blocks);
        std::vector<float> again(count);
        program.download(64, again.data(), count);
        device.run(program);
        expect(gotRounded == rounded && again == rounded, "the rounded values are those of the CPU");
        bool same = std::memcmp(gotCodes.data(), rows.codesOf(0), count) == 0;
        for (std::uint32_t b = 0; b < blocks; ++b) same = same && gotScales[b] == std::bit_cast<float>(std::uint32_t{rows.scalesOf(0)[b]} << 23);
        expect(same, "and so are the codes and the scales of the rows");
    }
    // More workgroups than some devices take across.
    constexpr std::uint32_t many = 65600;
    std::vector<float>      wide(std::size_t{many} * 260);
    for (std::size_t i = 0; i < wide.size(); ++i) wide[i] = static_cast<float>(i % 1021) * 0.01F - 5.0F;
    std::vector<float>   rounded(wide), got(wide.size());
    lm::compute::Program program;
    program.upload(wide.data(), 64, many * 260);
    program.fakeQuantFp8(64, 64, many * 260, 260);
    program.download(64, got.data(), many * 260);
    device.run(program);
    lm::kernels::fakeQuantFp8(rounded.data(), rounded.size(), 260);
    expect(got == rounded, "more blocks than a line of workgroups holds are all rounded");
}

/// The list of the values near the largest one, whatever their number, their signs and their places.
void shortlists(lm::compute::Device& device) {
    if (!device.shortlists()) return;
    constexpr std::uint32_t         most = 32, largest = 70001, listAt = 64 + largest, room = listAt + 2 + 2 * most;
    std::mt19937                    random(29);
    std::normal_distribution<float> value(0.0F, 2.0F);
    device.reserveWorkingMemory(room);
    const auto listed = [&](const std::vector<float>& values, float reach) {
        std::vector<float>   got(lm::compute::Program::shortlistFloats(most));
        lm::compute::Program program;
        program.upload(values.data(), 64, static_cast<std::uint32_t>(values.size()));
        program.shortlist(64, static_cast<std::uint32_t>(values.size()), reach, most, listAt);
        program.download(listAt, got.data(), static_cast<std::uint32_t>(got.size()));
        device.run(program);
        return got;
    };
    const auto numberIn = [](const std::vector<float>& list) { return std::bit_cast<std::uint32_t>(list[1]); };
    for (const std::uint32_t count : {1U, 15U, 1024U, 1025U, largest})
        for (const float shift : {0.0F, -400.0F}) {   // all negative too
            std::vector<float> values(count);
            for (auto& v : values) v = value(random) + shift;
            const float peak = *std::ranges::max_element(values) + 0.25F;
            values[count / 2] = values[count - 1] = peak;   // the largest twice
            for (const float reach : {0.0F, 1.0F}) {
                const auto                                    got   = listed(values, reach);
                const auto                                    found = numberIn(got);
                std::vector<std::pair<std::uint32_t, float>>  pairs;
                for (std::uint32_t j = 0; j < std::min(found, most); ++j) pairs.emplace_back(std::bit_cast<std::uint32_t>(got[2 + 2 * j]), got[3 + 2 * j]);
                std::ranges::sort(pairs);
                bool        sound = true;
                std::size_t near  = 0;
                for (const auto& [place, v] : pairs) sound = sound && place < count && values[place] == v && v >= peak - reach - 0.02F;
                for (const float v : values) near += v >= peak - reach ? 1 : 0;
                const auto kept = static_cast<std::size_t>(std::ranges::count_if(pairs, [&](const auto& p) { return p.second >= peak - reach; }));
                expect(sound && std::ranges::adjacent_find(pairs, {}, &std::pair<std::uint32_t, float>::first) == pairs.end(), "each value listed is one of the largest, once");
                expect(found > most ? near + 16 > most : kept == near, "and none of them is missing, unless there are too many");
            }
        }
    expect(numberIn(listed(std::vector<float>(2000, 1.5F), 0)) == 2000, "more than the room is told");
    expect(numberIn(listed({-0.0F, 0.0F, -1.0F}, 0)) == 2, "the two zeros are equal");
    for (const float odd : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
        std::vector<float> values(3000, 1.0F);
        values[1700] = odd;
        expect(numberIn(listed(values, 0)) > most, "a value that is not finite leaves the choice to who reads them all");
    }
}

/// Programs that are submitted and waited for apart: each ticket gives its own downloads, when waited for and not before.
void tickets(lm::compute::Device& device) {
    device.reserveWorkingMemory(64);
    std::vector<float> first{1, 2, 3, 4}, second{5, 6, 7, 8}, gotFirst(4, -1), gotSecond(4, -1), gotCancelled(4, -1);
    const auto program = [](const std::vector<float>& from, std::vector<float>& to, std::uint32_t at) {
        lm::compute::Program p;
        p.upload(from.data(), at, 4);
        p.copy(at, at + 8, 4);
        p.download(at + 8, to.data(), 4);
        return p;
    };
    const auto           before = device.activity();
    lm::compute::Program one    = program(first, gotFirst, 0);
    const auto           a   = device.submit(one);
    one.clear();   // read before submit() returned
    first.assign(4, 0);
    const auto b = device.submit(program(second, gotSecond, 16));
    expect(gotFirst == std::vector<float>(4, -1) && gotSecond == std::vector<float>(4, -1), "nothing is written before its ticket is waited for");
    device.wait(b);
    expect(gotSecond == std::vector<float>({5, 6, 7, 8}) && gotFirst == std::vector<float>(4, -1), "the second alone");
    expect(device.complete(a), "the first is over");
    device.wait(a);
    expect(gotFirst == std::vector<float>({1, 2, 3, 4}), "its results were kept while the second ran");
    auto spent = device.activity();
    spent -= before;
    expect(spent.programs == 2 && spent.expertBatches == 0 && spent.recording > 0 && spent.readback > 0 && spent.programWait >= 0 && spent.idle >= 0, "both submissions are counted");

    const auto c = device.submit(program(second, gotCancelled, 0));
    device.cancel(c);
    bool cancelled = false;
    try {
        device.wait(c);
    }
    catch (const std::runtime_error&) {
        cancelled = true;
    }
    device.run(program(second, gotSecond, 32));
    expect(gotCancelled == std::vector<float>(4, -1), "a cancelled ticket writes nothing");
    expect(cancelled || device.complete(c), "waiting for it fails unless it was over before it was cancelled");

    // An empty download gives nothing to wait for.
    float none = -1;
    for (int i = 0; i < 6; ++i) {
        lm::compute::Program empty;
        empty.copy(0, 8, 4);
        empty.download(8, &none, 0);
        (void)device.submit(empty);
    }

    // Results are held for their wait(), four programs of them at most.
    std::vector<std::vector<float>>    into(5, std::vector<float>(4, -1));
    std::vector<lm::execution::Ticket> held;
    for (std::size_t i = 0; i < 4; ++i) held.push_back(device.submit(program(second, into[i], 16)));
    bool full = false;
    try {
        (void)device.submit(program(second, into[4], 16));
    }
    catch (const std::runtime_error&) {
        full = true;
    }
    device.cancel(held[0]);
    device.wait(device.submit(program(second, into[4], 16)));
    expect(full && into[4] == std::vector<float>({5, 6, 7, 8}), "a fifth is refused until one of them is given up");
    for (std::size_t i = 1; i < 4; ++i) {
        device.wait(held[i]);
        expect(into[i] == std::vector<float>({5, 6, 7, 8}), "each held result is still there");
    }
    expect(into[0] == std::vector<float>(4, -1), "the cancelled one was never written");

    lm::compute::Program faulty;
    faulty.copy(0, 2, 4);
    bool refused = false;
    try {
        (void)device.submit(faulty);
    }
    catch (const std::runtime_error&) {
        refused = true;
    }
    gotSecond.assign(4, -1);
    device.run(program(second, gotSecond, 0));
    expect(refused && gotSecond == std::vector<float>({5, 6, 7, 8}), "a refused program leaves the device usable");
}

/// A program made ready while another one runs, as the engine does beside the experts of the host: the same results as one submitted at once.
void preparedPrograms(lm::compute::Device& device) {
    device.reserveWorkingMemory(1U << 18);
    std::vector<float> first{1, 2, 3, 4}, later(4, -1), gotFirst(4, -1), gotLater(4, -1), gotBetween(4, -1);
    const auto throws = [](const auto& call) {
        try {
            call();
        }
        catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    expect(throws([&] { (void)device.submitPrepared(); }), "there is nothing to submit before a program is prepared");

    lm::compute::Program one;
    one.upload(first.data(), 0, 4);
    one.copy(0, 8, 4);
    one.download(8, gotFirst.data(), 4);
    // Adds what the first program leaves at 8 to what the host only knows later.
    const auto following = [&] {
        lm::compute::Program p;
        p.mark(1);
        p.upload(later.data(), 16, 4);
        p.add(8, 16, 4);
        p.download(16, gotLater.data(), 4);
        return p;
    };
    bool same = true, kept = true;
    for (int round = 0; round < 4; ++round) {   // each of the two sets of buffers takes both parts
        first.assign(4, static_cast<float>(round));
        later.assign(4, -1);
        const auto ticket = device.submit(one);
        device.prepare(following());
        device.wait(ticket);
        kept = kept && gotFirst == first;
        later.assign(4, 10);
        device.wait(device.submitPrepared());
        same = same && gotLater == std::vector<float>(4, 10 + static_cast<float>(round));
    }
    expect(kept, "the program in flight gives its results");
    expect(same, "the prepared one follows it, with the values its uploads have when it is submitted");
    expect(throws([&] { (void)device.submitPrepared(); }), "it is submitted once");

    // Another program goes first, larger than any before: the buffers it grows are not those of the prepared one.
    first.assign(4, 5);
    device.wait(device.submit(one));
    device.prepare(following());
    std::vector<float>   large(1U << 17, 3), gotLarge(large.size());
    lm::compute::Program between;
    between.upload(large.data(), 1U << 17, static_cast<std::uint32_t>(large.size()));
    between.download(1U << 17, gotLarge.data(), static_cast<std::uint32_t>(large.size()));
    device.run(between);
    const auto prepared = device.submitPrepared();
    device.run(one);
    device.wait(prepared);
    expect(gotLarge == large && gotLater == std::vector<float>(4, 15), "a program submitted in between changes nothing to it");

    device.prepare(one);
    device.prepare(following());
    gotFirst.assign(4, -1);
    device.wait(device.submitPrepared());
    expect(gotLater == std::vector<float>(4, 15) && gotFirst == std::vector<float>(4, -1), "a program prepared after another takes its place");

    // One in each place, recorded in one order and sent in another; one is never sent.
    std::vector<std::vector<float>> values, results;
    for (std::uint32_t place = 0; place < lm::compute::Device::preparedPlaces; ++place) {
        values.emplace_back(4, -1.0F);
        results.emplace_back(4, -1.0F);
    }
    const auto running = device.submit(one);
    for (std::uint32_t place = 0; place < lm::compute::Device::preparedPlaces; ++place) {
        lm::compute::Program p;
        p.upload(values[place].data(), 64, 4);
        p.add(8, 64, 4);
        p.download(64, results[place].data(), 4);
        device.prepare(std::move(p), place);
    }
    device.wait(running);
    bool apart = true;
    for (const std::uint32_t place : {3U, 0U, 4U, 1U}) {
        values[place].assign(4, static_cast<float>(10 * place));
        device.wait(device.submitPrepared(place));
        apart = apart && results[place] == std::vector<float>(4, static_cast<float>(10 * place) + first[0]);
    }
    expect(apart && results[2] == std::vector<float>(4, -1), "each place keeps its own program, sent in any order or never");
    expect(throws([&] { (void)device.submitPrepared(3); }), "a place is empty once its program is sent");

    lm::compute::Program faulty;
    faulty.copy(0, 2, 4);
    expect(throws([&] {
               device.prepare(faulty);
               (void)device.submitPrepared();
           }),
           "a refused step is refused");
    device.prepare(following());
    gotLater.assign(4, -1);
    device.wait(device.submitPrepared());
    expect(gotLater == std::vector<float>(4, 15), "and leaves the device usable");
}

/// The downloads before a milestone are in the host once it is passed, the others once the program is over: in a program that stops at its flag too,
/// recorded each time or replayed, prepared or not.
void milestones(lm::compute::Device& device) {
    device.reserveWorkingMemory(4096);
    std::vector<float> from(4), early(4), late(4);
    const float        lowered = 0;
    const auto         program = [&](bool stops) {
        lm::compute::Program p;
        if (stops) {
            p.upload(&lowered, 0, 1);
            p.stopAtFlag();
        }
        p.upload(from.data(), 16, 4);
        p.copy(16, 24, 4);
        p.add(16, 24, 4);
        p.download(24, early.data(), 4);
        p.milestone();
        p.add(16, 24, 4);
        p.download(24, late.data(), 4);
        return p;
    };
    bool passed = true, over = true;
    for (int round = 0; round < 12; ++round) {
        const auto value = static_cast<float>(round + 1);
        from.assign(4, value);
        early.assign(4, -1);
        late.assign(4, -1);
        if (round % 4 >= 2) device.prepare(program(round % 2 == 0));
        const auto ticket = round % 4 >= 2 ? device.submitPrepared() : device.submit(program(round % 2 == 0));
        device.waitMilestone(ticket);
        passed = passed && early == std::vector<float>(4, 2 * value);
        early.assign(4, -1);   // written once
        device.wait(ticket);
        over = over && late == std::vector<float>(4, 3 * value);
    }
    expect(passed, "the host has the first results at the milestone");
    expect(over, "and the others at the end");

    std::vector<float>   rows(12), spread(24, -1);
    std::iota(rows.begin(), rows.end(), 1.0F);
    lm::compute::Program spreads;
    spreads.zero(64, 24);
    spreads.upload(rows.data(), 32, 12);
    for (std::uint32_t s = 0; s < 2; ++s) spreads.copyRows(32, 64 + 3 * s, 3, 4, 3, 6);
    spreads.download(64, spread.data(), 24);
    device.run(spreads);
    bool everywhere = true;
    for (std::size_t i = 0; i < spread.size(); ++i) everywhere = everywhere && spread[i] == rows[i / 6 * 3 + i % 3];
    std::string found = device.name() + ":";
    for (const float value : spread) found += " " + std::to_string(static_cast<int>(value));
    const auto context = info(found.c_str());
    expect(everywhere, "rows copied with a stride go where they are asked");

    // Another program is sent before the end of the first is waited for. A device without milestones gives everything at the first wait.
    from.assign(4, 1);
    late.assign(4, -1);
    const auto first = device.submit(program(false));
    device.waitMilestone(first);
    lm::compute::Program other;
    other.zero(24, 4);
    device.run(other);
    device.wait(first);
    expect(late == std::vector<float>(4, 3), "what follows the milestone outlives the next program");

    lm::compute::Program none;
    none.download(24, late.data(), 4);
    device.waitMilestone(device.submit(none));
    expect(late == std::vector<float>(4, 0), "a program without a milestone is waited for whole");

    const auto throws = [](const auto& call) {
        try {
            call();
        }
        catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    early.assign(4, -1);
    const auto unwanted = device.submit(program(false));
    device.cancel(unwanted);
    expect(throws([&] { device.waitMilestone(unwanted); }) && early == std::vector<float>(4, -1), "a cancelled program gives nothing at its milestone");
}

/// Programs that stop at their flag, as those of a token: what a device keeps of the commands of the last ones changes no result, whatever changes
/// between two of them.
void repeatedPrograms(lm::compute::Device& device) {
    device.reserveWorkingMemory(1U << 18);
    std::vector<float> flag(1, 0), given(4), other(4), sum(4, -1);
    // Twice `given`, plus `other`, in runs of steps cut at a step that may raise the flag.
    const auto program = [&](std::uint32_t at) {
        lm::compute::Program p;
        p.upload(flag.data(), 0, 1);
        p.upload(given.data(), 16, 4);
        p.upload(other.data(), 32, 4);
        p.stopAtFlag();
        p.mark(1);
        p.copy(16, at, 4);
        p.add(16, at, 4);
        p.add(32, at, 4);
        p.download(at, sum.data(), 4);
        return p;
    };
    float      value = 0;
    const auto right = [&](std::uint32_t at, bool ahead) {
        given.assign(4, ++value);
        other.assign(4, 100 * value);
        sum.assign(4, -1);
        if (ahead) {
            device.prepare(program(at), 1);
            given.assign(4, ++value);
            device.wait(device.submitPrepared(1));
        }
        else device.run(program(at));
        return sum == std::vector<float>(4, 2 * given[0] + other[0]);
    };
    bool same = true;
    for (int round = 0; round < 8; ++round) same = right(48, false) && same;
    expect(same, "the same steps again take the values of their own uploads");
    for (int round = 0; round < 8; ++round) same = right(round % 3 == 0 ? 64 : 48, round % 2 == 0) && same;
    expect(same, "nor do they mind another address in between, nor being prepared");
    for (int round = 0; round < 4; ++round) same = right(48, false) && same;   // whose commands are kept where the next program is recorded
    std::vector<float>   large(1U << 17, 3), back(large.size());
    lm::compute::Program between;
    between.upload(large.data(), 1U << 17, static_cast<std::uint32_t>(large.size()));
    between.download(1U << 17, back.data(), static_cast<std::uint32_t>(large.size()));
    device.run(between);
    for (int round = 0; round < 8; ++round) same = right(48, round >= 4 && round % 2 == 0) && same;
    expect(same && back == large, "nor transfer buffers that grew");
    std::printf("repeated programs: %llu of %llu steps recorded before\n", static_cast<unsigned long long>(device.activity().reused), static_cast<unsigned long long>(device.activity().steps));
}

/// What each step of a token costs at the sizes of Mistral 5 Nano, a hundred times in order, and a digest of the bits it gave: two versions of a
/// shader that make the same sums print the same digest.
void stepSpeed(lm::compute::Device& device) {
    constexpr std::uint32_t dim = 3072, heads = 24, keyDim = 128, valueDim = 64, updates = 3, times = 100;
    constexpr std::uint32_t q = heads * keyDim, k = q * updates, v = heads * valueDim * updates, channels = q + k + v, out = heads * valueDim, decays = heads * (1 + updates);
    constexpr std::uint32_t positions = 2048, width = 256, indexWidth = 128, indexHeads = 4, queryHeads = 16, experts = 512, chosen = 10, latent = 768, hidden = 4096, layers = 12;
    std::mt19937            random(17);
    const auto              filter = halves(random, std::size_t{channels} * 4, 0.5F), gain = halves(random, dim, 0.2F, 1.0F);
    std::vector<std::uint16_t> normed = halves(random, 2 * std::size_t{indexWidth}, 0.2F, 1.0F);
    std::vector<float>         parameters(2 * heads, -1.0F);
    const auto                 biases = drawn(random, experts, 0.1F);
    const auto filterId = device.addData(filter.data(), filter.size() * 2), gainId = device.addData(gain.data(), gain.size() * 2), parametersId = device.addData(parameters.data(), parameters.size() * 4),
               layerId = device.addData(normed.data(), normed.size() * 2), biasId = device.addData(biases.data(), biases.size() * 4);
    lm::compute::Address at   = 0;
    const auto           take = [&](std::uint32_t floats) {
        const auto here = at;
        at += (floats + 63) / 64 * 64;
        return here;
    };
    const auto rowsAt = take(positions * width), streamsAt = take(3 * dim), valuesAt = take(dim), otherAt = take(dim), partialsAt = take(dim), rawAt = take(channels), stateAt = take(channels * 3),
               convAt = take(channels), logitsAt = take(decays), memoryAt = take(heads * valueDim * keyDim), readAt = take(out), gateAt = take(out), queriesAt = take(queryHeads * width), weightsAt = take(indexHeads);
    const auto inputs = at;
    const lm::compute::CacheAt keyRows{take(positions * width / 4), take(positions * 2)}, indexRows{take(positions * indexWidth / 4), take(positions)};
    const auto scoresAt = take(positions), attendAt = take(queryHeads * (positions + 1)), attendedAt = take(queryHeads * width),
               topAt = take(lm::compute::Program::topKScratch(positions)), selectedAt = take(positions), routedAt = take(3 * chosen), hiddenAt = take(chosen * hidden), outputsAt = take(chosen * latent), listAt = take(lm::compute::Program::routedScratch(chosen)), expertsAt = take(layers * 3 * chosen);
    constexpr std::uint32_t tallRows = 9216;
    const auto              productAt = take(8 * tallRows);
    constexpr std::uint32_t mostBeside = 64, attendRoom = queryHeads * (positions / 2 + 1), attended = queryHeads * width;
    const auto              besideAt = take(mostBeside * attendRoom), outsAt = take(mostBeside * attended);
    std::vector<lm::compute::MatrixId> wholeIds, halfIds;
    {
        const auto                weights = halves(random, std::size_t{tallRows} * dim, 0.5F);
        std::vector<std::int8_t>  numbers(weights.size());
        std::vector<std::uint8_t> exponents(weights.size() / 32);
        for (auto& n : numbers) n = static_cast<std::int8_t>(static_cast<int>(random() % 255) - 127);
        for (auto& e : exponents) e = static_cast<std::uint8_t>(115 + random() % 4);
        for (int i = 0; i < 3; ++i) {
            halfIds.push_back(device.addMatrix(weights.data(), tallRows, dim));
            if (device.takesWhole8()) wholeIds.push_back(device.addMatrixWhole8(numbers.data(), exponents.data(), tallRows, dim));
        }
    }
    device.reserveWorkingMemory(at);
    const auto               values = drawn(random, inputs, 1.0F);
    const float              factors[3] = {0.7F, 0.2F, 0.4F}, retention[3] = {0.8F, 0.6F, 0.9F};
    const lm::compute::GdpSizes sizes{heads, keyDim, valueDim, updates};
    lm::compute::Program     fill;
    fill.upload(values.data(), 0, inputs);
    // The experts of several layers, of random codes, and those each layer chose: ten alone would stay in the last cache of a card.
    device.configureExperts(latent, hidden, 16.0F, true, layers * chosen, false);
    std::vector<std::uint8_t> codes(std::size_t{hidden} * latent / 2 + layers * chosen), scales(std::size_t{hidden} * latent / 32 + layers * chosen);
    for (auto& c : codes) c = static_cast<std::uint8_t>(random());
    for (auto& e : scales) e = static_cast<std::uint8_t>(118 + random() % 4);
    std::vector<lm::compute::Device::ExpertUpload> uploads;
    std::vector<float>                             slots(layers * 3 * chosen);
    for (std::uint32_t e = 0; e < layers * chosen; ++e) {
        uploads.push_back({e, codes.data() + e, scales.data() + e, codes.data() + e, scales.data() + e});
        slots[e / chosen * 3 * chosen + chosen + e % chosen] = std::bit_cast<float>(e);
        slots[e / chosen * 3 * chosen + 2 * chosen + e % chosen] = 0.3F + 0.01F * static_cast<float>(e % chosen);   // the weights of the mix
    }
    device.storeExperts(uploads);
    fill.upload(slots.data(), expertsAt, layers * 3 * chosen);
    fill.fp8Rows(rowsAt, keyRows, positions * 2, width / 2);
    fill.fp8Rows(rowsAt, indexRows, positions, indexWidth);

    const auto measure = [&](const char* name, lm::compute::Address gives, std::uint32_t count, auto step) {
        std::vector<float>   got(count);
        lm::compute::Program once, many;
        step(once);
        once.download(gives, got.data(), count);
        for (std::uint32_t i = 0; i < times; ++i) step(many);
        device.run(fill);
        device.run(once);
        std::uint64_t digest = 14695981039346656037ULL;
        for (const float f : got) digest = (digest ^ std::bit_cast<std::uint32_t>(f)) * 1099511628211ULL;
        double best = INFINITY;
        for (int round = 0; round < 20; ++round) {
            const double start = lm::util::seconds();
            device.run(many);
            best = std::min(best, lm::util::seconds() - start);
        }
        std::printf("  %-24s %7.2f us, digest %016llx\n", name, 1e6 * best / times, static_cast<unsigned long long>(digest));
        expect(std::ranges::all_of(got, [](float f) { return std::isfinite(f); }), "the values are finite");
    };
    // A few tokens of a pass, which read the weights once: three matrices in turn, more than the last cache of a card holds.
    for (const std::uint32_t tokens : {1U, 2U, 4U, 8U})
        for (const bool whole : {false, true}) {
            if (whole && !device.takesWhole8()) continue;
            measure((std::string(whole ? "whole numbers, tokens " : "BF16, tokens ") + std::to_string(tokens)).c_str(), productAt, tokens * tallRows,
                    [&, turn = 0U](auto& p) mutable { p.matmat((whole ? wholeIds : halfIds)[turn++ % 3], streamsAt, productAt, tokens); });
        }
    if (device.takesWhole6()) {
        std::vector<std::uint8_t> low(std::size_t{tallRows} * dim / 2, 0x3D), high(low.size() / 2, 0x72), scales(low.size() / 16, 218);
        std::vector<lm::compute::MatrixId> ids;
        for (int i = 0; i < 4; ++i) ids.push_back(device.addMatrixWhole6(low.data(), high.data(), scales.data(), tallRows, dim));   // together more than the last cache of a card
        for (const std::uint32_t tokens : {1U, 2U, 4U, 8U})
            measure(("six bits, tokens " + std::to_string(tokens)).c_str(), productAt, tokens * tallRows, [&, turn = 0U](auto& p) mutable { p.matmat(ids[turn++ % 4], streamsAt, productAt, tokens); });
    }
    measure("mixStreams", otherAt, dim, [&](auto& p) { p.mixStreams(streamsAt, factors, otherAt, dim); });
    measure("writeStreams", streamsAt, 3 * dim, [&](auto& p) { p.writeStreams(valuesAt, factors, retention, streamsAt, dim); });
    measure("rmsNorm", otherAt, dim, [&](auto& p) { p.rmsNorm(gainId, valuesAt, otherAt, partialsAt, dim, 1e-5F); });
    measure("layerNorm", otherAt, indexWidth, [&](auto& p) { p.layerNorm(layerId, valuesAt, otherAt, partialsAt, indexWidth, 1e-5F); });
    measure("fakeQuantFp8", otherAt, dim, [&](auto& p) { p.fakeQuantFp8(valuesAt, otherAt, dim); });
    measure("gdpConvolve", convAt, channels, [&](auto& p) { p.gdpConvolve(filterId, rawAt, stateAt, convAt, channels); });
    measure("gdpRecur", readAt, out, [&](auto& p) { p.gdpRecur(parametersId, sizes, memoryAt, rawAt, rawAt + q, rawAt + q + k, logitsAt, readAt); });
    measure("gdpRecur, its memory", memoryAt, heads * valueDim * keyDim, [&](auto& p) { p.gdpRecur(parametersId, sizes, memoryAt, rawAt, rawAt + q, rawAt + q + k, logitsAt, readAt); });
    measure("gdpGate", otherAt, out, [&](auto& p) { p.gdpGate(gainId, sizes, 1e-5F, readAt, gateAt, otherAt); });
    measure("fp8Rows", keyRows.scales, positions * 2, [&](auto& p) { p.fp8Rows(rowsAt, keyRows, positions * 2, width / 2); });
    measure("fp8Rows, 2 blocks", keyRows.scales, 2, [&](auto& p) { p.fp8Rows(rowsAt, keyRows, 2, width / 2); });
    measure("fp8Rows, a block of 256", indexRows.scales, 1, [&](auto& p) { p.fp8Rows(rowsAt, indexRows, 1, 256); });
    measure("fakeQuantFp8, 2 of 256", otherAt, 512, [&](auto& p) { p.fakeQuantFp8(valuesAt, otherAt, 512, 256); });
    measure("fakeQuantFp8, 512 of 256", scoresAt, 1, [&](auto& p) { p.fakeQuantFp8(rowsAt, rowsAt, 512 * 256, 256); });
    measure("indexerScores", scoresAt, positions, [&](auto& p) { p.indexerScores(indexRows, positions, queriesAt, weightsAt, indexHeads, indexWidth, 0.125F, scoresAt); });
    measure("sparseAttend", attendedAt, queryHeads * width, [&](auto& p) { p.sparseAttend(queriesAt, keyRows, keyRows, lm::compute::Program::everyPosition, positions, positions, queryHeads, width, attendAt, attendedAt); });
    measure("topK", selectedAt, positions / 2, [&](auto& p) { p.topK(streamsAt, positions, positions / 2, topAt, selectedAt); });
    measure("sparseAttend, selected", attendedAt, queryHeads * width, [&](auto& p) { p.sparseAttend(queriesAt, keyRows, keyRows, selectedAt, positions / 2, positions, queryHeads, width, attendAt, attendedAt); });
    for (const std::uint32_t beside : {4U, 16U, 64U})
        measure(("sparseAttend, " + std::to_string(beside) + " abreast").c_str(), outsAt, beside * attended, [&](auto& p) {
            for (std::uint32_t t = 0; t < beside; ++t) p.sparseAttend(queriesAt, keyRows, keyRows, selectedAt, positions / 2, positions, queryHeads, width, besideAt + t * attendRoom, outsAt + t * attended);
            p.abreast(beside);
        });
    measure("routedProducts", outputsAt, chosen * latent, [&, layer = 0U](auto& p) mutable { p.routedProducts(expertsAt + layer++ % layers * 3 * chosen, chosen, valuesAt, hiddenAt, outputsAt, listAt); });
    measure("mixExperts", readAt, latent, [&](auto& p) { p.mixExperts(expertsAt, outputsAt, chosen, latent, readAt); });
    measure("route", routedAt + 2 * chosen, chosen, [&](auto& p) { p.route(biasId, streamsAt, experts, chosen, true, 3.16F, valuesAt, routedAt, 0); });
}

const Scenario gpuStepSpeed{"Speed of the steps of a GPU program", [] {
    given("every GPU device, at the sizes of Mistral 5 Nano", [] {
        then("each step runs a hundred times in order", [] {
            if (std::getenv("LOCALMIND_TEST_TIMING") == nullptr) return skip("LOCALMIND_TEST_TIMING is not set");
            onEveryAdapter(stepSpeed);
        });
    });
}};

const Scenario gpuTickets{"Programs submitted without waiting give their downloads when their ticket is waited for", [] {
    given("an adapter", [] {
        then("results are kept apart, a cancelled one is never written and a refused program changes nothing", [&] { onEveryAdapter(tickets); });
    });
}};

const Scenario gpuPrepared{"A GPU program prepared while another one runs gives what it gives when submitted at once", [] {
    given("an adapter", [] {
        then("it takes the values its uploads have when it is submitted, whatever ran in between", [&] { onEveryAdapter(preparedPrograms); });
        then("programs that repeat give the results of their own values, whatever changed since the last one", [&] { onEveryAdapter(repeatedPrograms); });
        then("one with a milestone gives its first results there and the others at its end", [&] { onEveryAdapter(milestones); });
    });
}};

const Scenario gpuGdpMixer{"A GDP mixer in one GPU program computes what the CPU computes", [] {
    given("every Vulkan adapter and three tokens of random projections", [&] {
        then("the convolution, the recurrence and the gate give the values of the CPU kernels, the state staying on the adapter", [&] {
            onEveryAdapter([](lm::compute::Device& device) { gdpMixer(device, 24, 40); });
            onEveryAdapter([](lm::compute::Device& device) {   // the recurrence of a row at a time, where the others may take the one of the subgroups
                device.spreadRecurrence(false);
                expect(!device.spreadsRecurrence(), "a device told not to spread its recurrence does not");
                gdpMixer(device, 128, 64);
                device.spreadRecurrence(true);
                expect(device.spreadsRecurrence() == device.canSpreadRecurrence(), "and does again when told to, where it can");
            });
            onEveryAdapter([](lm::compute::Device& device) { gdpMixer(device, 128, 64); });   // those of Nano, which the subgroups of a device may share
            onEveryAdapter([](lm::compute::Device& device) { gdpMixer(device, 256, 64, 2); });   // another shape for the same shader
        });
    });
}};

const Scenario gpuChainedSteps{"The steps of a GPU program see what the steps before them wrote", [] {
    given("every Vulkan adapter", [&] {
        then("products, BF16 and FP8 rounding, copies and stores give the bits of the CPU", [&] {
            onEveryAdapter(roundingAlone);
            onEveryAdapter(chainedSteps);
        });
    });
}};

const Scenario gpuRoundingByBlocks{"A GPU program rounds to FP8 as the CPU does whatever the size of the blocks", [] {
    given("values of many magnitudes in blocks of 4 to 2,560", [] {
        then("the values, the codes and the scales are the same", [] { onEveryAdapter(roundingByBlocks); });
    });
}};

const Scenario gpuShortlists{"A GPU lists the values near the largest one, or tells that they are too many", [] {
    given("values of every sign, some of them equal", [] {
        then("the list holds all those that are near enough", [] { onEveryAdapter(shortlists); });
    });
}};

const Scenario gpuActivation{"The activation in a GPU program gives the bits of the CPU for every BF16 value", [] {
    given("every Vulkan adapter", [&] {
        then("the clamped squared ReLU of each BF16 value is that of the CPU kernel", [&] { onEveryAdapter(activationOfEveryValue); });
    });
}};

const Scenario gpuFeedForward{"A feed-forward sublayer in one GPU program computes what the CPU computes", [] {
    given("every Vulkan adapter, random residual streams and weights", [] {
        then("read, RMSNorm, products, activation and write give the streams of the CPU kernels", [&] { onEveryAdapter(feedForwardSublayer); });
    });
}};

const Scenario gpuExactNorm{"The exact norm of a GPU program gives the bits of the CPU", [] {
    given("every Vulkan adapter, random rows of very different sizes", [] {
        then("no value of the RMSNorm differs from that of the CPU kernel", [&] { onEveryAdapter(exactNorms); });
    });
}};

const Scenario gpuSparseAttention{"A sparse attention in GPU programs computes what the CPU computes", [] {
    given("every Vulkan adapter and random keys, values and indexer keys", [] {
        then("the FP8 cache, the selection below the positions and the attention are those of the CPU kernels", [&] { onEveryAdapter(sparseAttention); });
    });
}};

const Scenario gpuManyPositions{"A GPU selects among the positions of a long conversation as the CPU does", [] {
    given("the scores of more positions than 16 bits count, many of them equal", [] {
        then("the highest are kept, ties to the lowest position", [] {
            onEveryAdapter([](lm::compute::Device& device) {
                constexpr std::uint32_t positions = 100003, many = 2048;
                std::vector<float>      scores(positions), got(many);
                std::mt19937            random(7);
                for (auto& score : scores) score = static_cast<float>(random() % 4000) / 16.0F;
                std::vector<std::uint32_t> highest(positions);
                std::iota(highest.begin(), highest.end(), 0U);
                std::ranges::stable_sort(highest, std::greater{}, [&](std::uint32_t j) { return scores[j]; });
                highest.resize(many);
                std::ranges::sort(highest);
                const lm::compute::Address scratchAt = positions, selectedAt = scratchAt + lm::compute::Program::topKScratch(positions);
                device.reserveWorkingMemory(selectedAt + many);
                lm::compute::Program program;
                program.upload(scores.data(), 0, positions);
                program.topK(0, positions, many, scratchAt, selectedAt);
                program.download(selectedAt, got.data(), many);
                device.run(program);
                expect(highest.back() > 65536, "some of them lie beyond 65,536");
                expect(std::ranges::equal(got, highest, {}, [](float kept) { return std::bit_cast<std::uint32_t>(kept); }), "the selection is that of the CPU");
            });
        });
    });
}};

const Scenario gpuRoutedSublayer{"Routed experts in one GPU program compute what the CPU computes", [] {
    given("every Vulkan adapter, random experts in its cache and a router", [] {
        then("the choice, the experts and their mix are those of the CPU, wherever the device reads them, and an absent expert stops the program", [&] { onEveryAdapter(routedSublayer); });
    });
}};

/// Experts computed each once for all the tokens that chose it, against the same experts computed token by token (routedProducts).
template <std::uint32_t experts, std::uint32_t latent, std::uint32_t hidden, std::uint32_t tokens, bool rounded = true>
void groupedExperts(lm::compute::Device& device, bool pairs = true, std::vector<float>* reorderedBits = nullptr) {
    constexpr std::uint32_t chosen = 5, uses = tokens * chosen;
    std::mt19937 random(29);
    device.configureExperts(latent, hidden, 4.0F, rounded, experts, false);
    device.pairExperts(pairs);
    expect(device.pairsExperts() == (pairs && device.canPairExperts()) && (!device.canPairExperts() || (rounded && device.reorderedProducts())), "the experts are decoded by pairs only when asked, by the products that can");
    if (!device.groupedExperts(latent, hidden)) {
        std::printf("grouped experts: not on this device\n");
        return;
    }
    const std::size_t                      half = hidden * latent / 2, scales = hidden * latent / 32, bytesOfOne = 2 * (half + scales);
    std::vector<std::vector<std::uint8_t>> weights(experts, std::vector<std::uint8_t>(bytesOfOne));
    std::vector<lm::compute::Device::ExpertUpload> uploads;
    for (std::uint32_t e = 0; e < experts; ++e) {
        for (std::size_t i = 0; i < bytesOfOne; ++i) weights[e][i] = static_cast<std::uint8_t>(i % (half + scales) < half ? random() % 256 : 120 + random() % 5);
        const std::uint8_t* at = weights[e].data();
        uploads.push_back({e, at, at + half, at + half + scales, at + 2 * half + scales});
    }
    device.storeExperts(uploads);
    // Every other expert is read from the memory of the host, where the device can.
    std::vector<std::uint32_t> slotOf(experts);
    std::iota(slotOf.begin(), slotOf.end(), 0U);
    if (const auto blocks = device.hostBlocks(bytesOfOne, experts); !blocks.empty() && device.hostSlot(blocks[0]) != lm::compute::Device::noSlot)
        for (std::uint32_t e = 1; e < experts; e += 2) {
            std::ranges::copy(weights[e], blocks[e]);
            slotOf[e] = device.hostSlot(blocks[e]);
        }
    std::printf("grouped experts: those of the host %s\n", slotOf[1] != 1 ? "in its memory" : "stored as the others");
    auto latents = drawn(random, std::size_t{tokens} * latent, 4.0F);
    if (rounded) lm::kernels::fakeQuantFp8(latents.data(), latents.size(), 32);
    std::vector<std::uint32_t> choice;   // expert 0 for every token: more uses than a job takes
    for (std::uint32_t t = 0; t < tokens; ++t)
        for (std::uint32_t k = 0; k < chosen; ++k) choice.push_back(k == 0 ? 0 : (1 + t * 7 + k * 5) % experts);

    using lm::compute::Address;
    constexpr Address latentsAt = 4, hiddenAt = latentsAt + tokens * latent, chosenAt = hiddenAt + uses * hidden, jobsAt = chosenAt + 3 * uses, usesAt = jobsAt + 3 * uses, outputsAt = usesAt + 2 * uses,
                      scratchAt = outputsAt + uses * latent;
    device.reserveWorkingMemory(scratchAt + lm::compute::Program::routedScratch(chosen));
    std::vector<float> expected(uses * latent), lists(3 * uses);
    for (std::uint32_t t = 0; t < tokens; ++t)
        for (std::uint32_t k = 0; k < chosen; ++k) lists[(3 * t + 1) * chosen + k] = std::bit_cast<float>(slotOf[choice[t * chosen + k]]);
    for (std::uint32_t t = 0; t < tokens; ++t) {
        lm::compute::Program program;
        program.upload(latents.data() + t * latent, latentsAt, latent);
        program.upload(lists.data() + 3 * t * chosen, chosenAt, 3 * chosen);
        program.routedProducts(chosenAt, chosen, latentsAt, hiddenAt, outputsAt, scratchAt);
        program.download(outputsAt, expected.data() + t * chosen * latent, chosen * latent);
        device.run(program);
    }
    std::vector<float> activations;   // of the last products
    /// The first `some` tokens together.
    const auto together = [&](std::uint32_t some, bool backwards = false, Address elsewhere = 0, bool reordered = false) {
        const Address toAt = elsewhere != 0 ? elsewhere : outputsAt;
        std::vector<std::vector<std::uint32_t>> places(experts);
        for (std::uint32_t i = 0; i < some * chosen; ++i) places[choice[i]].push_back(i);
        std::vector<std::uint32_t> order(experts), rows, into, jobs;
        std::iota(order.begin(), order.end(), 0U);
        std::ranges::sort(order, [&](std::uint32_t l, std::uint32_t r) { return backwards ? slotOf[l] > slotOf[r] : slotOf[l] < slotOf[r]; });
        for (const auto e : order)
            for (std::size_t from = 0; from < places[e].size(); from += lm::compute::Program::usesPerJob) {
                const auto count = std::min<std::size_t>(lm::compute::Program::usesPerJob, places[e].size() - from);
                for (const auto word : {slotOf[e], static_cast<std::uint32_t>(into.size()), static_cast<std::uint32_t>(count)}) jobs.push_back(word);
                for (std::size_t i = from; i < from + count; ++i) rows.push_back(places[e][i] / chosen), into.push_back(places[e][i]);
            }
        rows.insert(rows.end(), into.begin(), into.end());
        std::vector<float> jobBits(jobs.size()), useBits(rows.size()), got(std::size_t{some} * chosen * latent);
        std::memcpy(jobBits.data(), jobs.data(), jobs.size() * 4);
        std::memcpy(useBits.data(), rows.data(), rows.size() * 4);
        lm::compute::Program program;
        program.upload(latents.data(), latentsAt, some * latent);
        program.upload(jobBits.data(), jobsAt, static_cast<std::uint32_t>(jobBits.size()));
        program.upload(useBits.data(), usesAt, static_cast<std::uint32_t>(useBits.size()));
        program.groupedProducts(jobBits.data(), static_cast<std::uint32_t>(jobs.size() / 3), jobsAt, usesAt, some * chosen, latentsAt, some, hiddenAt, toAt, some * chosen, reordered);
        program.download(toAt, got.data(), some * chosen * latent);
        activations.resize(std::size_t{some} * chosen * hidden);
        program.download(hiddenAt, activations.data(), some * chosen * hidden);
        device.run(program);
        return got;
    };
    const auto all = together(tokens);
    std::printf("grouped experts: %u uses differ from the products token by token by %.2e\n", uses, difference(expected.data(), all.data(), all.size()));
    expect(all == expected, "each token gets the bits it has alone, from either memory");
    const auto few = together(3);
    expect(std::ranges::equal(few, std::span(expected).first(few.size())), "whichever tokens share its group");
    const auto reordered = together(tokens, false, 0, true);
    expect(difference(expected.data(), reordered.data(), reordered.size()) < 1e-4, "with sums in the order of the device, the same values within a tolerance");
    if (reorderedBits != nullptr) *reorderedBits = reordered;
    if (rounded) {   // a product may round them itself, before it writes them (docs/adr/0189)
        auto again = activations;
        lm::kernels::fakeQuantFp8(again.data(), again.size(), 32);
        expect(again == activations && std::ranges::any_of(activations, [](float x) { return x > 0; }), "their activations are rounded to FP8 by blocks of 32, which rounding them again leaves as they are");
    }
    if (!device.reorderedProducts() || !rounded) expect(reordered == expected, "and the same bits on a device without such products, or for activations that BF16 does not hold");
    for (const std::uint32_t some : {1U, 3U, tokens - 1}) {
        const auto part = together(some, false, 0, true);
        expect(std::ranges::equal(part, std::span(reordered).first(part.size())), "each token then has the same bits whichever tokens share its group");
    }
    bool refused = false;
    try {
        (void)together(tokens, false, latentsAt);
    }
    catch (const std::exception&) {
        refused = true;
    }
    expect(refused, "the outputs do not write over the inputs");
    refused = false;
    try {
        if (slotOf[1] != 1) (void)together(tokens, true);
        else refused = true;   // one memory, one arena: any order is that of the arenas
    }
    catch (const std::exception&) {
        refused = true;
    }
    expect(refused, "the jobs come in the order of their slots");
}

const Scenario gpuGroupedExperts{"Experts grouped by token in a GPU program give each token the bits it has alone", [] {
    given("every Vulkan adapter, experts in its cache and in the memory of the host, and tokens that share them", [] {
        then("a token gets the same bits whatever it is grouped with", [&] { onEveryAdapter([](lm::compute::Device& device) { groupedExperts<24, 64, 96, 70>(device); }); });
        then("nor whether their weights are decoded several at a time, where the device can", [&] {
            std::vector<std::vector<float>> byPairs, oneByOne;
            onEveryAdapter([&](lm::compute::Device& device) {
                groupedExperts<24, 64, 96, 70>(device, true, &byPairs.emplace_back());
                std::printf("grouped experts: decoded %s\n", device.pairsExperts() ? "together" : "one by one");
            });
            onEveryAdapter([&](lm::compute::Device& device) { groupedExperts<24, 64, 96, 70>(device, false, &oneByOne.emplace_back()); });
            // Sizes that let the device read four groups of columns ahead.
            onEveryAdapter([&](lm::compute::Device& device) { groupedExperts<24, 128, 256, 70>(device, true, &byPairs.emplace_back()); });
            onEveryAdapter([&](lm::compute::Device& device) { groupedExperts<24, 128, 256, 70>(device, false, &oneByOne.emplace_back()); });
            expect(byPairs == oneByOne, "the same bits either way, on every adapter");
        });
        then("nor how many times the room of the experts of the host is filled", [&] { onEveryAdapter([](lm::compute::Device& device) { groupedExperts<150, 64, 96, 70>(device); }); });
        then("nor when their activations are not rounded to FP8", [&] { onEveryAdapter([](lm::compute::Device& device) { groupedExperts<24, 64, 96, 70, false>(device); }); });
        then("nor does it matter that a binding holds a single expert", [&] { onEveryAdapter([](lm::compute::Device& device) { groupedExperts<6, 1024, 768, 20>(device); }, std::uint64_t{1} << 20); });
    });
}};

/// Matrices that no binding of `device` holds whole, in the three kinds of storage: run() and a program give the products of the CPU.
void splitMatrices(lm::compute::Device& device) {
    using namespace lm::kernels;
    constexpr std::size_t rows = 2500, columns = 1024;   // 5 MiB of BF16, five runs of rows
    std::mt19937          random(59);
    const auto            x       = drawn(random, columns, 1.0F);
    const auto            weights = halves(random, rows * columns, 0.5F);

    std::vector<std::uint8_t> codes(rows * columns), exponents(rows * columns / 32);
    for (auto& c : codes) c = static_cast<std::uint8_t>(random());
    for (auto& c : codes) if ((c & 0x78) == 0x78) c &= 0xF0;   // no NaN of E4M3
    for (auto& e : exponents) e = static_cast<std::uint8_t>(120 + random() % 8);
    std::vector<std::uint8_t> blocks(rows * (columns / 32) * 34);
    for (std::size_t b = 0; b < blocks.size(); b += 34) {
        blocks[b] = 0x00, blocks[b + 1] = 0x20;   // an FP16 scale of 2^-7
        for (std::size_t i = 2; i < 34; ++i) blocks[b + i] = static_cast<std::uint8_t>(random());
    }

    const lm::compute::MatrixId ids[3] = {device.addMatrix(weights.data(), rows, columns), device.addMatrixFp8(codes.data(), exponents.data(), rows, columns),
                                          device.addMatrixBlocks(lm::compute::BlockFormat::q8_0, blocks.data(), rows, columns)};
    std::vector<float>          expected[3], given[3];
    for (auto& v : expected) v.resize(rows);
    for (auto& v : given) v.resize(rows);
    matvecBf16(weights.data(), rows, columns, x.data(), expected[0].data());
    matvecFp8(codes.data(), exponents.data(), rows, columns, x.data(), expected[1].data());
    matvecQuant(QuantFormat::q8_0, blocks.data(), rows, columns, x.data(), expected[2].data());

    const lm::compute::Operation operations[3] = {{ids[0], x.data(), given[0].data()}, {ids[1], x.data(), given[1].data()}, {ids[2], x.data(), given[2].data()}};
    device.run(operations);
    for (int k = 0; k < 3; ++k) expect(difference(expected[k].data(), given[k].data(), rows) < 1e-3, "a split matrix in one submission of products");

    device.reserveWorkingMemory(columns + rows);
    for (int k = 0; k < 3; ++k) {
        std::vector<float>   out(rows);
        lm::compute::Program program;
        program.upload(x.data(), 0, columns);
        program.matvec(ids[k], 0, columns);
        program.download(columns, out.data(), rows);
        device.run(program);
        expect(out == given[k], "and in a program, to the bit");
    }
}

/// The products of several tokens in one step (matmat): the bits of as many matvec steps on the same device, and the products of
/// the CPU, for rows and tokens that end inside a tile, with strides between the tokens, below and above the tokens a tile takes,
/// with and without room to weave the inputs, in a program that stops at its flag, and for matrices tall enough to be cut in runs
/// of rows by an adapter with small bindings.
void productsOfSeveralTokens(lm::compute::Device& device) {
    using namespace lm::kernels;
    using lm::compute::Program;
    constexpr std::uint32_t rows = 201, columns = 192, inputStride = columns + 8, outputStride = rows + 5, most = 40;
    constexpr std::uint32_t tallRows[2] = {3000, 6000}, tallTokens = 33;   // 1.1 MiB of BF16 rows, and of FP8 ones
    // What the CI looks for; the thresholds are those the adapter measured for itself, or the one CTest gives (docs/adr/0129).
    if (device.productTiles()) std::printf("GPU tiles on %s, from %u tokens (BF16) and %u (FP8), 0: never\n", device.name().c_str(), device.tilesFrom(false), device.tilesFrom(true));
    std::mt19937 random(61);
    const auto   weights = halves(random, std::size_t{rows} * columns, 0.5F);
    const auto   draw    = [&](std::size_t rowsOf) {
        std::pair<std::vector<std::uint8_t>, std::vector<std::uint8_t>> out{std::vector<std::uint8_t>(rowsOf * columns), std::vector<std::uint8_t>(rowsOf * columns / 32)};
        for (auto& c : out.first) c = static_cast<std::uint8_t>(random());
        for (auto& c : out.first)
            if ((c & 0x7F) == 0x7F) c &= 0xF0;   // no NaN of E4M3
        for (auto& e : out.second) e = static_cast<std::uint8_t>(random() % 7 == 0 ? 0 : 118 + random() % 10);   // and blocks of zeros
        return out;
    };
    const auto [codes, exponents]         = draw(rows);
    const auto tallWeights                = halves(random, std::size_t{tallRows[0]} * columns, 0.5F);
    const auto [tallCodes, tallExponents] = draw(tallRows[1]);
    const lm::compute::MatrixId ids[2]  = {device.addMatrix(weights.data(), rows, columns), device.addMatrixFp8(codes.data(), exponents.data(), rows, columns)};
    const lm::compute::MatrixId tall[2] = {device.addMatrix(tallWeights.data(), tallRows[0], columns), device.addMatrixFp8(tallCodes.data(), tallExponents.data(), tallRows[1], columns)};
    std::vector<float> x(std::size_t{inputStride} * most);   // every bit of a float, not the eight of drawn()
    for (auto& v : x) v = std::uniform_real_distribution<float>(-2.0F, 2.0F)(random);
    // Float 0 is the flag of a program that stops; then the inputs, the room to weave them, and the outputs.
    const std::uint32_t xAt = 8, wovenAt = xAt + inputStride * most, yAt = wovenAt + Program::wovenFloats(most, columns);
    device.reserveWorkingMemory(yAt + std::max(outputStride * most, tallRows[1] * tallTokens));

    // What a product per token gives on this device, token after token `out` floats apart, and what the CPU gives.
    const auto perToken = [&](lm::compute::MatrixId id, std::uint32_t n, std::uint32_t in, std::uint32_t out, bool rounded = false) {
        std::vector<float> given(std::size_t{out} * n, 0.0F);
        Program            program;
        program.upload(x.data(), xAt, in * n);
        program.zero(yAt, out * n);
        for (std::uint32_t t = 0; t < n; ++t) program.matvec(id, xAt + t * in, yAt + t * out, rounded);
        program.download(yAt, given.data(), out * n);
        device.run(program);
        return given;
    };
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; };

    for (const std::uint32_t n : {1U, 2U, 3U, 4U, 5U, Program::tilesFrom - 1, Program::tilesFrom, 9U, 31U, 32U, 33U, most})
        for (int k = 0; k < 2; ++k)
            for (const bool strided : {false, true})
                for (const bool room : {true, false}) {
                    const std::uint32_t in = strided ? inputStride : columns, out = strided ? outputStride : rows;
                    std::vector<float>  expected(std::size_t{out} * n, 0.0F), given(std::size_t{out} * n, 1.0F);
                    for (std::uint32_t t = 0; t < n; ++t) {
                        if (k == 0) matvecBf16(weights.data(), rows, columns, x.data() + t * in, expected.data() + t * out);
                        else matvecFp8(codes.data(), exponents.data(), rows, columns, x.data() + t * in, expected.data() + t * out);
                    }
                    const auto one = perToken(ids[k], n, in, out);
                    Program    program;
                    program.upload(x.data(), xAt, in * n);
                    program.zero(yAt, out * n);
                    program.matmat(ids[k], xAt, yAt, n, strided ? out : 0, strided ? in : 0, room ? wovenAt : 0);
                    program.download(yAt, given.data(), out * n);
                    device.run(program);
                    // What lies between the outputs of two tokens was zeroed in both programs: the comparison covers it.
                    expect(same(one, given), k == 0 ? "the bits of a BF16 product per token, and nothing between two outputs" : "the bits of an FP8 product per token, and nothing between two outputs");
                    expect(difference(expected.data(), given.data(), expected.size()) < 1e-5, k == 0 ? "the products of BF16 rows for every token" : "the products of FP8 rows for every token");
                    // Rounded in the product, as the engine asks for them.
                    Program rounding;
                    rounding.upload(x.data(), xAt, in * n);
                    rounding.zero(yAt, out * n);
                    rounding.matmat(ids[k], xAt, yAt, n, strided ? out : 0, strided ? in : 0, room ? wovenAt : 0, true);
                    rounding.download(yAt, given.data(), out * n);
                    device.run(rounding);
                    expect(same(perToken(ids[k], n, in, out, true), given), "the bits of a rounded product per token");
                    expect(!same(one, given), "a rounded product is not the product itself");
                }

    // In a program that stops at its flag: computed while the flag is zero, left alone once it is set.
    for (const float flag : {0.0F, 1.0F})
        for (int k = 0; k < 2; ++k) {
            const auto         one = perToken(ids[k], most, columns, rows);
            std::vector<float> given(one.size(), 1.0F);
            Program            clear, program, read;
            clear.zero(yAt, rows * most);
            device.run(clear);
            program.upload(&flag, 0, 1);
            program.upload(x.data(), xAt, columns * most);
            program.stopAtFlag();
            program.matmat(ids[k], xAt, yAt, most, 0, 0, wovenAt);
            device.run(program);
            read.download(yAt, given.data(), rows * most);
            device.run(read);
            if (flag == 0.0F) expect(same(one, given), "a program that stops computes the products while its flag is zero");
            else expect(std::ranges::all_of(given, [](float v) { return v == 0.0F; }), "and none once its flag is set");
        }

    {   // columns that are no whole number of sixteen
        constexpr std::uint32_t narrow = 184, tokens = 7;
        const auto              id = device.addMatrix(weights.data(), rows, narrow);
        const auto              one = perToken(id, tokens, narrow, rows);
        std::vector<float>      given(one.size(), 1.0F);
        Program                 program;
        program.upload(x.data(), xAt, narrow * tokens);
        program.matmat(id, xAt, yAt, tokens);
        program.download(yAt, given.data(), rows * tokens);
        device.run(program);
        expect(same(one, given), "the bits of a product per token whatever the width");
    }

    // Matrices of more than a mebibyte: an adapter limited to bindings of that size holds them in several runs of rows.
    for (int k = 0; k < 2; ++k) {
        const auto         one = perToken(tall[k], tallTokens, columns, tallRows[k]);
        std::vector<float> given(one.size(), 1.0F);
        Program            program;
        program.upload(x.data(), xAt, columns * tallTokens);
        program.matmat(tall[k], xAt, yAt, tallTokens, 0, 0, wovenAt);
        program.download(yAt, given.data(), tallRows[k] * tallTokens);
        device.run(program);
        expect(same(one, given), k == 0 ? "the bits of a product per token for a tall BF16 matrix" : "the bits of a product per token for a tall FP8 matrix");
    }
}

/// The products of a matmat step that may order its sums the device's way: those of the CPU within a tolerance, and for a token the
/// same bits wherever it is, whatever the size of the chunk and the values beside it. Without such products on the device, the bits
/// of matvec.
void reorderedProducts(lm::compute::Device& device) {
    using namespace lm::kernels;
    using lm::compute::Program;
    // Rows that end inside a workgroup of 32, a matrix that an adapter with small bindings cuts in runs of rows, one whose bytes are no whole number
    // of the runs of 128 that such a workgroup loads, and one too short for it.
    constexpr std::uint32_t widest = 256, most = 230, inputStride = widest + 8, rowsOf[4] = {201, 6000, 40, 20};
    if (device.reorderedProducts()) std::printf("GPU cooperative matrices on %s\n", device.name().c_str());
    std::mt19937 random(73);
    std::vector<float> x(std::size_t{inputStride} * most);
    for (auto& v : x) v = roundBf16(std::uniform_real_distribution<float>(-2.0F, 2.0F)(random));   // BF16, as every input of the trunk
    const std::uint32_t xAt = 8, wovenAt = xAt + inputStride * most + 1, yAt = wovenAt + Program::wovenFloats(most, widest);   // an address no shader could load from
    device.reserveWorkingMemory(yAt + (rowsOf[1] + 5) * most);
    for (const std::uint32_t rows : rowsOf)
        for (int k = 0; k < 4; ++k) {
            if ((k == 2 && !device.takesWhole8()) || (k == 3 && !device.takesWhole6())) continue;
            const std::uint32_t       columns = rows == 40 ? 192 : widest;
            auto                      weights = halves(random, std::size_t{rows} * columns, 0.5F);
            std::vector<std::uint8_t> codes(std::size_t{rows} * columns), exponents(codes.size() / 32);
            for (auto& c : codes) c = static_cast<std::uint8_t>(random());
            for (auto& c : codes)
                if ((c & 0x7F) == 0x7F) c &= 0xF0;
            for (auto& e : exponents) e = static_cast<std::uint8_t>(random() % 7 == 0 ? 0 : 118 + random() % 10);
            std::vector<std::int8_t> numbers(k == 2 ? codes.size() : 0);
            if (k == 2) {   // the weights become what the whole numbers stand for, which BF16 holds: the products of the CPU are those of BF16
                expect(lm::kernels::packWhole8(weights.data(), rows, columns, numbers.data(), exponents.data()), "ordinary weights fit");
                for (std::size_t i = 0; i < numbers.size(); ++i) weights[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(std::ldexp(static_cast<float>(numbers[i]), exponents[i / 32] - 127)) >> 16);
            }
            std::vector<std::uint8_t> fours(k == 3 ? codes.size() / 2 : 0), twos(fours.size() / 2);
            if (k == 3) {
                expect(lm::kernels::packWhole6(weights.data(), rows, columns, fours.data(), twos.data(), exponents.data()), "ordinary weights fit on six bits");
                for (std::size_t i = 0; i < weights.size(); ++i) {
                    const int code = (fours[i / 2] >> (i % 2 * 4) & 0xF) | (twos[i / 4] >> (i % 4 * 2) & 3) << 4;
                    weights[i]     = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(static_cast<float>(code - (code & 32) * 2) * lm::kernels::scaleOfWhole6(exponents[i / 32])) >> 16);
                }
            }
            const auto id = k == 3 ? device.addMatrixWhole6(fours.data(), twos.data(), exponents.data(), rows, columns) : k == 0 ? device.addMatrix(weights.data(), rows, columns) : k == 1 ? device.addMatrixFp8(codes.data(), exponents.data(), rows, columns) : device.addMatrixWhole8(numbers.data(), exponents.data(), rows, columns);
            // Tokens `first` to `first` + n of x, in one step.
            const auto products = [&](std::uint32_t first, std::uint32_t n, std::uint32_t gap, bool rounded, bool reordered) {
                const std::uint32_t out = rows + gap;
                std::vector<float>  given(std::size_t{out} * n, 1.0F);
                Program             program;
                program.upload(x.data() + std::size_t{first} * inputStride, xAt, inputStride * n);
                program.zero(yAt, out * n);
                program.matmat(id, xAt, yAt, n, out, inputStride, wovenAt, rounded, reordered);
                program.download(yAt, given.data(), out * n);
                device.run(program);
                return given;
            };
            const auto row = [](const std::vector<float>& of, std::uint32_t token, std::uint32_t stride) { return std::span(of).subspan(std::size_t{token} * stride, stride); };
            const auto same = [](std::span<const float> a, std::span<const float> b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0; };

            const auto measured = device.productRows(k);
            expect(measured == 16 || measured == 32 || (measured == 0 && (k >= 2 || !device.reorderedProducts())), "the device says how many rows a workgroup computes");   // some have none for whole numbers alone
            device.tallProducts(false);
            const auto low = products(0, most, 5, false, true);
            device.tallProducts(true);
            const auto all = products(0, most, 5, false, true);
            expect(same(low, all), "sixteen rows or 32 together give the same bits");
            expect(device.productTokens(k) == 32 || device.productTokens(k) == 64 || (device.productTokens(k) == 0 && measured == 0), "the device says how many tokens a workgroup takes");
            const bool wide = device.productTokens(k) != 32;
            for (const bool tall : {false, true}) {
                device.tallProducts(tall);
                for (const bool more : {false, true}) {
                    device.wideProducts(more);
                    expect(same(products(0, most, 5, false, true), all), "and so do 32 tokens or 64, with either");
                }
            }
            device.wideProducts(wide);
            std::vector<float> expected(std::size_t{rows + 5} * most, 0.0F);
            for (std::uint32_t t = 0; t < most; ++t) {
                if (k != 1) matvecBf16(weights.data(), rows, columns, x.data() + std::size_t{t} * inputStride, expected.data() + std::size_t{t} * (rows + 5));
                else matvecFp8(codes.data(), exponents.data(), rows, columns, x.data() + std::size_t{t} * inputStride, expected.data() + std::size_t{t} * (rows + 5));
            }
            expect(difference(expected.data(), all.data(), all.size()) < 1e-4, "the products of the CPU for every token, and nothing between two outputs");
            if (!device.reorderedProducts()) expect(same(products(0, most, 5, false, false), all), "a device without them gives the bits of matvec");
            bool alike = true;
            for (const auto& [first, n] : {std::pair{0U, 1U}, {69U, 1U}, {3U, 2U}, {31U, 33U}, {5U, 64U}, {38U, 32U}, {7U, 96U}, {9U, 128U}, {1U, 200U}}) {
                const auto part = products(first, n, 5, false, true);
                for (std::uint32_t t = 0; t < n; ++t) alike = alike && same(row(all, first + t, rows + 5), row(part, t, rows + 5));
            }
            expect(alike, "a token has the same bits in any chunk, alone included");
            {   // a few tokens, in the order of matvec: they read the weights once
                constexpr std::uint32_t few  = 7;
                const auto              seven = products(0, few, 5, false, false);
                bool                    each  = true;
                for (std::uint32_t t = 0; t < few; ++t) each = each && same(row(seven, t, rows + 5), row(products(t, 1, 5, false, false), 0, rows + 5));
                expect(each, "a few tokens together have the bits of each alone");
            }
            for (const std::uint32_t n : {2U, 3U, 4U, 5U, 33U}) {   // tokens without a gap between them, which the tiles of some devices ask for
                std::vector<float> woven, given(std::size_t{rows} * n, 1.0F), alone(given.size());
                for (std::uint32_t t = 0; t < n; ++t) woven.insert(woven.end(), x.begin() + std::ptrdiff_t{t} * inputStride, x.begin() + std::ptrdiff_t{t} * inputStride + columns);
                Program together, one;
                for (Program* program : {&together, &one}) program->upload(woven.data(), xAt, columns * n);
                together.matmat(id, xAt, yAt, n);
                for (std::uint32_t t = 0; t < n; ++t) one.matvec(id, xAt + t * columns, yAt + t * rows);
                together.download(yAt, given.data(), rows * n);
                one.download(yAt, alone.data(), rows * n);
                device.run(together);
                device.run(one);
                expect(same(given, alone), "tokens that follow one another have the bits of each alone");
            }
            {   // products of the same inputs one after the other, then of inputs written in between, at the same place
                constexpr std::uint32_t few = 40;
                const std::uint32_t     out = rows + 5, size = out * few;
                std::vector<float>      given(std::size_t{size} * 3);
                Program                 program;
                program.upload(x.data(), xAt, inputStride * few);
                program.zero(yAt, 3 * size);
                program.matmat(id, xAt, yAt, few, out, inputStride, wovenAt, false, true);
                program.matmat(id, xAt, yAt + size, few, out, inputStride, wovenAt, false, true);
                program.upload(x.data() + std::size_t{few} * inputStride, xAt, inputStride * few);
                program.matmat(id, xAt, yAt + 2 * size, few, out, inputStride, wovenAt, false, true);
                program.download(yAt, given.data(), 3 * size);
                device.run(program);
                const auto part = [&](std::uint32_t k) { return std::span<const float>(given).subspan(std::size_t{k} * size, size); };
                expect(same(part(0), std::span(all).first(size)) && same(part(1), part(0)), "two products of the same inputs give the same");
                expect(same(part(2), std::span(all).subspan(size, size)), "a product takes the inputs written since the one before");
            }
            auto rounded = all;
            for (auto& v : rounded) v = roundBf16(v);
            expect(same(products(0, most, 5, true, true), rounded), "rounded in the step as roundBf16 rounds");
            for (const std::uint32_t some : {128U, 77U, rows - 3}) {   // the drafter chooses among the first tokens of the vocabulary
                if (k == 1) break;   // which no FP8 matrix holds
                if (some > rows) continue;
                std::vector<float>      few(some + 1), whole(rows);
                Program                 program;
                program.upload(x.data(), xAt, columns);
                program.zero(yAt, some + 1);
                program.matvec(id, xAt, yAt, false, some);
                program.download(yAt, few.data(), some + 1);
                program.matvec(id, xAt, yAt + some + 1);
                program.download(yAt + some + 1, whole.data(), rows);
                device.run(program);
                expect(few.back() == 0.0F && same(std::span(few).first(some), std::span(whole).first(some)), "the first rows alone, and nothing after them");
            }

            for (const float flag : {0.0F, 1.0F}) {   // in a program that stops at its flag
                std::vector<float> given(all.size(), 1.0F);
                Program            clear, program, read;
                clear.zero(yAt, (rows + 5) * most);
                device.run(clear);
                program.upload(&flag, 0, 1);
                program.upload(x.data(), xAt, inputStride * most);
                program.stopAtFlag();
                program.matmat(id, xAt, yAt, most, rows + 5, inputStride, wovenAt, false, true);
                device.run(program);
                read.download(yAt, given.data(), (rows + 5) * most);
                device.run(read);
                expect(flag == 0.0F ? same(all, given) : std::ranges::all_of(given, [](float v) { return v == 0.0F; }), "a program that stops computes nothing once its flag is set");
            }
        }
}

const Scenario gpuReorderedProducts{"The products of a prompt on a GPU give a token the same bits in any chunk", [] {
    given("every Vulkan adapter, matrices of BF16, of FP8 and of whole numbers, and chunks of one to 230 tokens", [] {
        then("they are the products of the CPU, and depend neither on the place of a token nor on those beside it", [&] { onEveryAdapter(reorderedProducts); });
    });
}};

/// The steps of the tokens of a prompt, side by side: a device may take them in one dispatch, with the bits of a dispatch per token (docs/adr/0167).
void stepsSideBySide(lm::compute::Device& device) {
    using lm::compute::Address;
    using lm::compute::Program;
    constexpr std::uint32_t tokens = 37, dim = 200, partials = 8, heads = 5, width = 32, cached = 300, first = cached - tokens, chosen = 50, k = 6;
    std::mt19937            random(23);
    const auto              constants = halves(random, 2 * dim, 1.5F);
    const auto              gains     = device.addData(constants.data(), constants.size() * 2);
    Address                 next      = 16;
    const auto              room      = [&next](std::uint32_t floats) { return std::exchange(next, next + floats); };
    const Address given = room(tokens * dim * 3), updates = room(tokens * dim), raw = room(cached * width), weights = room(tokens * heads), few = room(tokens * 3 * k), outputs = room(tokens * k * dim);
    const std::uint32_t inputs = next - given;
    const Address streams = room(tokens * dim * 3), mixed = room(tokens * dim), normed = room(tokens * dim), layered = room(tokens * dim), summed = room(tokens * dim);
    // The scores of a token leave a gap before those of the next, where its selection goes: runs that are interleaved, and share nothing.
    const std::uint32_t stride = cached + chosen;
    const Address scores = room(tokens * stride), selected = scores + cached, attended = room(tokens * heads * width), piled = room(3 * dim + tokens * 4);
    const std::uint32_t results = next - streams;
    const Address sums = room(tokens * partials), scratch = room(tokens * Program::topKScratch(cached)), weighed = room(tokens * heads * (chosen + 1));
    const lm::compute::CacheAt rows{room(cached * width / 4), room(cached)}, attendedRows{room(cached * width / 4), room(2 * cached)};
    device.reserveWorkingMemory(next);
    const auto  values  = drawn(random, inputs, 2.0F);
    const float read[3] = {0.7F, 0.2F, 0.4F}, write[3] = {0.3F, 0.9F, 0.5F}, retention[3] = {0.8F, 0.6F, 1.0F};

    std::uint64_t dispatches[2] = {};
    const auto    run = [&](bool together) {
        std::vector<float> out(results);
        Program            program;
        const auto         each = [&](auto&& step) {
            for (std::uint32_t t = 0; t < tokens; ++t) step(t);
            if (together) program.abreast(tokens);
        };
        program.upload(values.data(), given, inputs);
        program.zero(streams, results);
        program.copy(given, streams, tokens * dim * 3);
        program.fp8Rows(raw, rows, cached, width);
        program.fp8Rows(raw, attendedRows, 2 * cached, width / 2);
        each([&](std::uint32_t t) { program.mixStreams(streams + t * 3 * dim, read, mixed + t * dim, dim); });
        each([&](std::uint32_t t) { program.rmsNorm(gains, mixed + t * dim, normed + t * dim, sums + t * partials, dim, 1e-5F); });
        if (device.exactNorms()) each([&](std::uint32_t t) { program.rmsNorm(gains, mixed + t * dim, mixed + t * dim, sums + t * partials, dim, 1e-5F, true); });   // in place
        each([&](std::uint32_t t) { program.layerNorm(gains, normed + t * dim, layered + t * dim, sums + t * partials, dim, 1e-6F); });
        each([&](std::uint32_t t) { program.mixExperts(few + t * 3 * k, outputs + t * k * dim, k, dim, summed + t * dim); });
        each([&](std::uint32_t t) { program.writeStreams(updates + t * dim, write, retention, streams + t * 3 * dim, dim); });
        // A token sees one position more than the one before it.
        each([&](std::uint32_t t) { program.indexerScores(rows, first + t, normed + t * dim, weights + t * heads, heads, width, 0.5F, scores + t * stride); });
        each([&](std::uint32_t t) { program.topK(scores + t * stride, first + t, chosen, scratch + t * Program::topKScratch(cached), selected + t * stride); });
        each([&](std::uint32_t t) {
            program.sparseAttend(layered + t * dim, attendedRows, attendedRows, selected + t * stride, chosen, first + t, heads, width, weighed + t * heads * (chosen + 1), attended + t * heads * width);
        });
        // Steps said to share nothing that do: each one writes over a part of what the one before wrote, and they stay in their order.
        each([&](std::uint32_t t) { program.writeStreams(updates + t * dim, write, retention, piled + t * 4, dim); });
        program.download(streams, out.data(), results);
        const auto before = device.activity().steps;
        device.run(program);
        dispatches[together ? 1 : 0] = device.activity().steps - before;
        return out;
    };
    const auto alone = run(false), beside = run(true);
    expect(std::ranges::all_of(alone, [](float v) { return !std::isnan(v); }) && std::ranges::count(alone, 0.0F) < results / 2, "the steps compute something");
    expect(std::memcmp(alone.data(), beside.data(), results * sizeof(float)) == 0, "the steps side by side leave the bits they leave one after the other");
    std::printf("steps of %u tokens: %llu dispatches one by one, %llu side by side\n", tokens, static_cast<unsigned long long>(dispatches[0]), static_cast<unsigned long long>(dispatches[1]));
    expect(dispatches[1] <= dispatches[0], "with no more dispatches");
}

/// The scores of many tokens over the same positions, their keys decoded for each token or once for all of them (docs/adr/0177).
void sharedKeys(lm::compute::Device& device) {
    using lm::compute::Program;
    constexpr std::uint32_t tokens = 100, cached = 1003, first = cached - tokens, width = 32, stride = cached + 3;
    std::mt19937            random(31);
    const std::uint32_t     usual = device.sharedKeysFrom();
    const auto              keys  = drawn(random, cached * width, 2.0F);
    device.reserveWorkingMemory(16 + cached * width * 2 + tokens * (4 * width + 4 + stride));
    for (const std::uint32_t heads : {1U, 2U, 4U, 5U}) {   // five: more than the shared way takes
        const lm::compute::Address raw = 16, queriesAt = raw + cached * width, weightsAt = queriesAt + tokens * 4 * width, scoresAt = weightsAt + tokens * 4;
        const lm::compute::CacheAt rows{scoresAt + tokens * stride, scoresAt + tokens * stride + cached * width / 4};
        const std::uint32_t        some = heads > 4 ? 70 : tokens;   // as many as have room
        const auto                 queries = drawn(random, some * heads * width, 1.0F), weights = drawn(random, some * heads, 1.0F);
        const std::vector<float>   untouched(tokens * stride, 7.0F);
        const auto                 scored = [&](std::uint32_t from) {
            device.shareKeysFrom(from);
            std::vector<float> out(some * stride);
            Program            program;
            program.upload(keys.data(), raw, cached * width);
            program.fp8Rows(raw, rows, cached, width);
            program.upload(queries.data(), queriesAt, some * heads * width);
            program.upload(weights.data(), weightsAt, some * heads);
            program.upload(untouched.data(), scoresAt, some * stride);
            for (std::uint32_t t = 0; t < some; ++t) program.indexerScores(rows, first + t, queriesAt + t * heads * width, weightsAt + t * heads, heads, width, 0.5F, scoresAt + t * stride);
            program.abreast(some);
            program.download(scoresAt, out.data(), some * stride);
            device.run(program);
            return out;
        };
        const auto alone = scored(UINT32_MAX), shared = scored(1);
        expect(std::ranges::count(alone, 0.0F) < some * stride / 2, "the positions have scores");
        expect(std::memcmp(alone.data(), shared.data(), alone.size() * sizeof(float)) == 0, "tokens that share the keys give the bits of each alone, and write nothing past their own positions");
        expect(usual == 0 || device.sharedKeysFrom() == 1, "the device says from how many tokens it shares them");
    }
    device.shareKeysFrom(usual);
}

const Scenario gpuSharedKeys{"The tokens of a prompt that share the keys of a position score it as each does alone", [] {
    given("every adapter, and tokens that each see one position more than the one before", [] {
        then("no bit of a score depends on the tokens beside", [&] { onEveryAdapter(sharedKeys); });
    });
}};

const Scenario gpuStepsSideBySide{"The steps of several tokens go together on a GPU", [] {
    given("every adapter, and the steps a prompt repeats for each of its tokens", [] {
        then("they leave the bits of the same steps one after the other", [&] { onEveryAdapter(stepsSideBySide); });
    });
}};

/// Every product a workgroup computes by rows, on an adapter opened with several counts of them, against the CPU.
void rowsOfWorkgroups(int vulkanIndex) {
    const auto opened = [&](std::uint32_t rows) { return lm::compute::open(vulkanIndex, 0, lm::compute::HostMemory::asFound, rows); };
    for (const std::uint32_t rowsPerGroup : {1U, 4U, 7U, 63U, 64U}) {
        const auto context = info(std::to_string(rowsPerGroup).c_str());
        const auto device  = opened(rowsPerGroup);
        expect(device->rowsPerGroup() == rowsPerGroup, "the device says how many rows");
        denseProducts(*device);
        routedExperts([&] { return opened(rowsPerGroup); });
        routedSublayer(*opened(rowsPerGroup));   // whose dispatches are written by the device
        groupedExperts<24, 64, 96, 70>(*opened(rowsPerGroup));
        if (rowsPerGroup == 1 || rowsPerGroup == 64) productsOfSeveralTokens(*opened(rowsPerGroup));   // the tiles follow either order of the sums

        // A last workgroup that is partial, and what follows the output, which a workgroup too many would write.
        std::mt19937          random(67);
        constexpr std::size_t rows = 302, columns = 1024;
        const auto            x       = drawn(random, columns, 1.0F);
        const auto            weights = halves(random, rows * columns, 0.5F);
        const auto            matrix  = device->addMatrix(weights.data(), rows, columns);
        std::vector<float>    expected(rows), given(rows + 32);
        const std::vector<float> guard(32, 3.0F);
        lm::kernels::matvecBf16(weights.data(), rows, columns, x.data(), expected.data());
        device->reserveWorkingMemory(columns + rows + 32);
        lm::compute::Program program;
        program.upload(x.data(), 0, columns);
        program.upload(guard.data(), columns + rows, 32);
        program.matvec(matrix, 0, columns);
        program.download(columns, given.data(), rows + 32);
        device->run(program);
        expect(difference(expected.data(), given.data(), rows) < 1e-4, "the product of the CPU");
        expect(std::equal(guard.begin(), guard.end(), given.begin() + rows), "nothing is written after the output");

        // More rows than some adapters dispatch at once when a workgroup takes one: Vulkan guarantees 65535 workgroups.
        constexpr std::size_t many = 70000;
        const auto            tall = halves(random, many * 8, 0.5F);
        std::vector<float>    expectedTall(many), givenTall(many);
        lm::kernels::matvecBf16(tall.data(), many, 8, x.data(), expectedTall.data());
        const lm::compute::Operation one{device->addMatrix(tall.data(), many, 8), x.data(), givenTall.data()};
        device->run(std::span(&one, 1));
        expect(difference(expectedTall.data(), givenTall.data(), many) < 1e-4, "and that of a very tall matrix");
    }
    // The rows of a workgroup are free: below the 64 that take the columns by ranges, no count changes a bit.
    const auto bits = [&](std::uint32_t rowsPerGroup) {
        const auto                 device = opened(rowsPerGroup);
        std::mt19937               random(71);
        constexpr std::size_t      rows = 131, columns = 1824, latent = 96, hidden = 224;   // no whole number of turns, nor of workgroups
        const auto                 x       = drawn(random, columns, 1.0F);
        const auto                 weights = halves(random, rows * columns, 0.5F);
        const auto                 bytes   = [&](std::size_t count, unsigned low, unsigned range) {
            std::vector<std::uint8_t> out(count);
            for (auto& b : out) b = static_cast<std::uint8_t>(low + random() % range);
            return out;
        };
        const auto codes = bytes(rows * columns, 0, 0x7F), exponents = bytes(rows * columns / 32, 115, 10);
        const auto w1 = bytes(hidden * latent / 2, 0, 256), s1 = bytes(hidden * latent / 32, 118, 6), w2 = bytes(latent * hidden / 2, 0, 256), s2 = bytes(latent * hidden / 32, 116, 6);
        std::vector<float> out(2 * rows + latent);
        const lm::compute::Operation products[] = {{device->addMatrix(weights.data(), rows, columns), x.data(), out.data()},
                                                   {device->addMatrixFp8(codes.data(), exponents.data(), rows, columns), x.data(), out.data() + rows}};
        device->run(products);
        device->configureExperts(latent, hidden, 16.0F, true, 1);
        const lm::compute::Device::ExpertUpload upload[] = {{0, w1.data(), s1.data(), w2.data(), s2.data()}};
        device->storeExperts(upload);
        const std::uint32_t slot[] = {0};
        device->submitExperts(slot, x.data());
        device->collectExperts(out.data() + 2 * rows);
        return out;
    };
    const auto one = bits(1);
    for (const std::uint32_t rowsPerGroup : {2U, 7U, 32U, 63U}) {
        const auto context = info(std::to_string(rowsPerGroup).c_str());
        const auto other   = bits(rowsPerGroup);
        expect(std::memcmp(one.data(), other.data(), one.size() * sizeof(float)) == 0, "the bits of one row per workgroup, for the trunk and for the experts");
    }
    const std::uint32_t chosen = opened(0)->rowsPerGroup();
    expect(chosen == 1 || chosen == 64, "without a choice, one of the counts that were measured");
    bool refused = false;
    try {
        opened(lm::compute::maxRowsPerGroup + 1);
    }
    catch (const std::runtime_error&) {
        refused = true;
    }
    expect(refused, "more rows than the shared memory holds are refused");
}

/// What an adapter that binds one mebibyte must refuse, and what it must still compute.
void littleBinding(lm::compute::Device& device) {
    using namespace lm::kernels;
    const auto refused = [](auto&& attempt) {
        try {
            attempt();
            return false;
        }
        catch (const std::runtime_error&) {
            return true;
        }
    };
    constexpr std::size_t rows = 256, columns = 1024;   // half a mebibyte of BF16
    std::mt19937          random(53);
    const auto            weights = halves(random, rows * columns, 0.5F);
    const auto            x       = drawn(random, columns, 1.0F);
    const auto            tooLarge = halves(random, 600 * columns, 0.5F);
    expect(refused([&] { device.addData(tooLarge.data(), 600 * columns * 2); }), "constants larger than a binding");
    expect(refused([&] { device.addMatrix(tooLarge.data(), 1, 600 * columns); }), "a row larger than a binding");
    expect(refused([&] { device.addMatrix(weights.data(), std::size_t{1} << 62, columns); }), "a shape whose size wraps, before anything is read");

    std::vector<float> reference(rows), given(rows);
    matvecBf16(weights.data(), rows, columns, x.data(), reference.data());
    for (int i = 0; i < 5; ++i) {   // together beyond one binding: they go to arenas of their own
        const auto                  matrix = device.addMatrix(weights.data(), rows, columns);
        const lm::compute::Operation one{matrix, x.data(), given.data()};
        device.run(std::span(&one, 1));
        expect(difference(reference.data(), given.data(), rows) < 1e-4, "the product of the CPU, up to the order of its sums");
    }

    expect(refused([&] { device.reserveWorkingMemory((std::size_t{1} << 18) + 1); }), "working memory larger than a binding");
    device.reserveWorkingMemory(4096);
    const float                  factors[3] = {1.0F, 1.0F, 1.0F};
    const auto                   program    = [&](auto&& step) {
        lm::compute::Program one;
        step(one);
        return refused([&] { device.run(one); });
    };
    std::vector<float> values(64, 1.0F);
    expect(program([&](auto& p) { p.upload(values.data(), 0xFFFFFFF0U, 64); }), "an upload whose end wraps around");
    expect(program([&](auto& p) { p.roundBf16(4090, 16); }), "a step that leaves the working memory");
    expect(program([&](auto& p) { p.mixStreams(0, factors, 8, 0x55555556U); }), "a count whose triple wraps to two");
    expect(program([&](auto& p) { p.fp8Rows(0, {1024, 2048}, 0x08000000U, 32); }), "a number of blocks whose values wrap to zero");
    expect(!program([&](auto& p) { p.upload(values.data(), 0, 64); p.roundBf16(0, 64); }), "and the device still works");
}

}   // namespace

namespace {

const Scenario gpuSeveralTokens{"The products of several tokens in one GPU step are those of the CPU for each token", [] {
    given("every adapter, BF16 and FP8 matrices whose rows end inside a tile, and up to 40 tokens", [] {
        then("each token gets the product of the CPU kernel, with or without strides between the tokens", [] { onEveryAdapter(productsOfSeveralTokens); });
    });
}};

/// Gives a variable of the environment another value while it lives. An empty one is as good as none: it takes back what CTest gives
/// (docs/adr/0129, docs/adr/0185).
class Variable {
public:
    Variable(const char* name, const char* value) : name(name) {
        if (const char* const before = std::getenv(name)) given = before;
        set(value);
    }
    ~Variable() { set(given.c_str()); }
    Variable(const Variable&)            = delete;
    Variable& operator=(const Variable&) = delete;

private:
    const char* name;
    std::string given;

    void set(const char* value) const {
#if defined(_WIN32)
        ::_putenv_s(name, value);
#else
        ::setenv(name, value, 1);
#endif
    }
};

const Scenario sharedCopies{"Experts that threads of the processor bring beside the queues give the bits of the others", [] {
    given("every adapter, told to share the copies of the experts", [] {
        then("the programs compute the same from the slots, whoever wrote them", [] {
            const Variable shared{"LOCALMIND_SHARE_COPIES", "1"};
            onEveryAdapter(routedSublayer);
        });
    });
}};

// Not one of .github/scripts/test-lavapipe.sh: a software adapter keeps the default threshold and times nothing (measureTiles).
// CTest runs it alone, by its title (CMakeLists.txt).
const Scenario timedTiles{"An adapter that times its tiles starts them within a tile, with the products of the CPU", [] {
    given("every adapter, opened without a threshold for the tiles", [] {
        then("the tiles start between 2 and 32 tokens or never, and each token gets the product of the CPU kernel", [] {
            const Variable timed{"LOCALMIND_TILES_FROM", ""};
            onEveryAdapter([](lm::compute::Device& device) {
                for (const bool fp8 : {false, true}) {
                    const std::uint32_t from = device.tilesFrom(fp8);
                    expect(from == 0 || (from >= 2 && from <= 32), "the tiles start at 2 to 32 tokens, or never");
                }
                productsOfSeveralTokens(device);
            });
        });
    });
}};

const Scenario preparedPipelines{"An adapter has all its pipelines once open, unless asked to make each at its first use", [] {
    given("every adapter, opened both ways", [] {
        then("what runs on the first makes none, the second makes only what runs, and both give the products of the CPU", [] {
            std::vector<std::size_t> prepared;
            {
                const Variable atOnce{"LOCALMIND_LATE_PIPELINES", ""};
                onEveryAdapter([&](lm::compute::Device& device) {
                    prepared.push_back(device.pipelinesMade());   // 0 for the APIs that do not say
                    denseProducts(device);
                    productsOfSeveralTokens(device);
                    expect(device.pipelinesMade() == prepared.back(), "no product waits for a pipeline");
                });
            }
            const Variable late{"LOCALMIND_LATE_PIPELINES", "1"};
            std::size_t    adapter = 0;
            onEveryAdapter([&](lm::compute::Device& device) {
                const std::size_t opened = device.pipelinesMade();
                denseProducts(device);
                productsOfSeveralTokens(device);
                const std::size_t ran = device.pipelinesMade(), all = prepared.at(adapter++);
                expect(all == 0 || (opened < ran && ran < all), "the pipelines that ran are made, and not the others");
            });
        });
    });
}};

const Scenario gpuSplitTokens{"The products of several tokens are the same when a matrix larger than a binding is held in runs of rows", [] {
    given("adapters limited to bindings of one mebibyte", [] {
        then("matrices held in several runs of rows give the same products", [] { onEveryAdapter(productsOfSeveralTokens, std::uint64_t{1} << 20); });
    });
}};

const Scenario workingMemoryLimit{"A GPU device says how much working memory it takes", [] {
    given("a device whose bindings hold a mebibyte", [] {
        then("it refuses one float more than it says, and takes as many", [] {
            onEveryAdapter([](lm::compute::Device& device) {
                bool refused = false;
                try {
                    device.reserveWorkingMemory(device.mostWorkingFloats() + 1);
                }
                catch (const std::runtime_error&) {
                    refused = true;
                }
                expect(refused, "one float more is refused");
                device.reserveWorkingMemory(device.mostWorkingFloats());
                expect(device.mostWorkingFloats() < (1U << 18), "the limit is that of a binding");
            }, std::uint64_t{1} << 20);
        });
    });
}};

const Scenario bindingLimits{"A GPU device refuses what a binding or a 32-bit address cannot hold", [] {
    given("adapters limited to bindings of one mebibyte", [] {
        then("larger matrices, working memory and wrapping addresses are refused, and what fits gives the products of the CPU", [] { onEveryAdapter(littleBinding, std::uint64_t{1} << 20); });
    });
}};

const Scenario splitBindings{"A matrix larger than a binding gives the products of the CPU in runs of rows", [] {
    given("adapters limited to bindings of one mebibyte and matrices of up to five, in BF16, FP8 and Q8_0", [] {
        then("products in one submission and in a program are those of the CPU", [] { onEveryAdapter(splitMatrices, std::uint64_t{1} << 20); });
    });
}};

const Scenario rowsPerGroup{"The products are those of the CPU whatever the rows a workgroup computes", [] {
    given("every Vulkan adapter, opened with workgroups of 1 to 64 rows", [] {
        then("matrices of the trunk and experts give the products of the CPU, and nothing is written beside them", [] {
            if (!lm::compute::available()) return skip("built without the GPU engine");
            const bool softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            int        tested      = 0;
            for (const auto& gpu : lm::hw::enumerateVulkan()) {
                if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                std::printf("GPU steps on %s\n", gpu.name.c_str());
                rowsOfWorkgroups(gpu.vulkanIndex);
                ++tested;
            }
            if (tested == 0) skip("no Vulkan adapter other than a software rasteriser");
        });
    });
}};

}   // namespace
