// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — tests
// Role: What any compute device must give, whatever its API: products of the trunk and of a GGUF file, routed experts, and the operations of the vision encoder, against the CPU kernels.
// Thread: main thread | Alloc: heap
// LLM: Include it after the imports (lm.compute, lm.kernels) and the standard headers it lists. The tolerances are those of the Vulkan backend: a new backend meets them, it does not widen them

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

/// BF16 and FP8 products; the two formats give the same bits on the same weights. The shapes leave workgroups and shares partial.
inline void denseProducts(lm::compute::Device& device) {
    std::mt19937 random(11);
    const std::size_t rows = 1000, columns = 3072;
    std::vector<std::uint16_t> w(rows * columns);
    std::vector<float> x(columns), cpu(rows), fromDevice(rows), second(rows);
    for (auto& v : w) v = static_cast<std::uint16_t>((random() & 0x8000U) | (0x3800U + random() % 0x800U));
    for (auto& v : x) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 700.0F;
    const auto padding = device.addMatrix(w.data(), 7, columns);   // so that the tested matrix does not start at offset 0
    const auto id      = device.addMatrix(w.data(), rows, columns);
    (void)padding;
    const lm::compute::Operation operations[] = {{id, x.data(), fromDevice.data()}, {id, x.data(), second.data()}};
    device.run(operations);
    lm::kernels::matvecBf16(w.data(), rows, columns, x.data(), cpu.data());
    double worst = 0;
    for (std::size_t r = 0; r < rows; ++r) worst = std::max({worst, static_cast<double>(std::fabs(cpu[r] - fromDevice[r])), static_cast<double>(std::fabs(cpu[r] - second[r]))});
    expect(worst < 2e-3, "GPU BF16 product matches the CPU");
    std::printf("GPU product on %s: largest difference %.2e\n", device.name().c_str(), worst);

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
        const auto         half = device.addMatrix(rounded.data(), fp8Rows, fp8Columns);
        const auto         byte = device.addMatrixFp8(codes.data(), exponents.data(), fp8Rows, fp8Columns);
        std::vector<float> fromHalf(fp8Rows), fromByte(fp8Rows), again(fp8Rows);
        // In one submission, the two formats in turn.
        const lm::compute::Operation both[] = {{byte, x.data(), fromByte.data()}, {half, x.data(), fromHalf.data()}, {byte, x.data(), again.data()}};
        device.run(both);
        expect(std::memcmp(fromByte.data(), fromHalf.data(), fp8Rows * sizeof(float)) == 0 && std::memcmp(again.data(), fromHalf.data(), fp8Rows * sizeof(float)) == 0,
               "the FP8 product of the device gives the bits of its BF16 product");
        // Nine vectors together, the fifth being the first again: whatever a device computes at once, each has the bits it has alone.
        constexpr std::size_t several = 9;
        std::vector<float>    inputs(several * fp8Columns), together(2 * several * fp8Rows), alone(fp8Rows);
        for (auto& v : inputs) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 700.0F;
        std::vector<lm::compute::Operation> many;
        for (std::size_t i = 0; i < 2 * several; ++i) many.push_back({i < several ? byte : half, inputs.data() + (i % several == 4 ? 0 : i % several) * fp8Columns, together.data() + i * fp8Rows});
        device.run(many);
        bool same = true;
        for (const auto& each : many) {
            const lm::compute::Operation one[] = {{each.matrix, each.x, alone.data()}};
            device.run(one);
            same = same && std::memcmp(alone.data(), each.y, fp8Rows * sizeof(float)) == 0;
        }
        expect(same, "a vector has the same product alone and among others");
        std::vector<float> onCpu(fp8Rows);
        lm::kernels::matvecFp8(codes.data(), exponents.data(), fp8Rows, fp8Columns, x.data(), onCpu.data());
        float worstFp8 = 0, largest = 0;
        for (std::size_t r = 0; r < fp8Rows; ++r) {
            worstFp8 = std::max(worstFp8, std::fabs(onCpu[r] - fromByte[r]));
            largest  = std::max(largest, std::fabs(onCpu[r]));
        }
        expect(largest > 0 && worstFp8 / largest < 1e-3F, "GPU FP8 product matches the CPU");
    }
}

/// Products with the blocks of a GGUF file, whose scales are drawn in a range real files have.
inline void blockProducts(lm::compute::Device& device) {
    using lm::compute::BlockFormat;
    using lm::kernels::QuantFormat;
    struct Case {
        const char*              name;
        BlockFormat              format;
        QuantFormat              onCpu;
        std::vector<std::size_t> halves;   // where a block holds a half float
    };
    std::mt19937 random(23);
    for (const auto& [name, format, onCpu, halves] : {Case{"q8_0", BlockFormat::q8_0, QuantFormat::q8_0, {0}}, Case{"q6_k", BlockFormat::q6_k, QuantFormat::q6_k, {208}}, Case{"q4_k", BlockFormat::q4_k, QuantFormat::q4_k, {0, 2}}})
        for (const auto& [rows, columns] : {std::pair<std::size_t, std::size_t>{131, 1024}, {3, 256}}) {   // rows of Q8_0 and Q6_K do not all start on a word
            const std::size_t         size = lm::kernels::quantBlockBytes(onCpu), count = rows * columns / lm::kernels::quantBlockWeights(onCpu);
            std::vector<std::uint8_t> blocks(count * size);
            for (auto& b : blocks) b = static_cast<std::uint8_t>(random());
            for (std::size_t b = 0; b < count; ++b)
                for (const auto at : halves) blocks[b * size + at + 1] = static_cast<std::uint8_t>(0x10 + random() % 8);   // 2^-11 to 2^-9
            std::vector<float> x(columns), cpu(rows), fromDevice(rows);
            for (auto& v : x) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 700.0F;
            const auto                   id    = device.addMatrixBlocks(format, blocks.data(), rows, columns);
            const lm::compute::Operation one[] = {{id, x.data(), fromDevice.data()}};
            device.run(one);
            lm::kernels::matvecQuant(onCpu, blocks.data(), rows, columns, x.data(), cpu.data());
            float worst = 0, largest = 0;
            for (std::size_t r = 0; r < rows; ++r) worst = std::max(worst, std::fabs(cpu[r] - fromDevice[r])), largest = std::max(largest, std::fabs(cpu[r]));
            std::printf("%s product on %s: largest relative difference %.2e\n", name, device.name().c_str(), worst / largest);
            expect(largest > 0 && worst / largest < 1e-4F, "the product with the blocks of a GGUF file matches the CPU");
        }
}

/// A product that rounds its results gives the bits of the same product followed by a rounding step, in each format.
inline void roundedProducts(lm::compute::Device& device) {
    using lm::compute::BlockFormat;
    constexpr std::size_t rows = 131, columns = 768;   // the last workgroup is not full
    std::mt19937              random(31);
    std::vector<std::uint8_t> codes(rows * columns), exponents(rows * columns / 32);
    std::vector<std::uint16_t> halves(rows * columns);
    for (auto& c : codes) c = static_cast<std::uint8_t>(random() % 0x7F);
    for (auto& e : exponents) e = static_cast<std::uint8_t>(115 + random() % 10);
    for (auto& w : halves) w = static_cast<std::uint16_t>((random() & 0x8000U) | (0x3800U + random() % 0x800U));
    // Blocks of a GGUF file, the half floats of each (at those bytes) from 2^-11 to 2^-9.
    const auto blocksOf = [&](BlockFormat format, std::size_t weights, std::size_t size, std::initializer_list<std::size_t> scales) {
        std::vector<std::uint8_t> blocks(rows * columns / weights * size);
        for (auto& b : blocks) b = static_cast<std::uint8_t>(random());
        for (std::size_t b = 0; b < blocks.size(); b += size)
            for (const auto at : scales) blocks[b + at + 1] = static_cast<std::uint8_t>(0x10 + random() % 8);
        return device.addMatrixBlocks(format, blocks.data(), rows, columns);
    };
    std::vector<float> x(columns);
    for (auto& v : x) v = static_cast<float>(static_cast<int>(random() % 2001) - 1000) / 700.0F;
    x[5] = 0;

    const lm::compute::MatrixId matrices[] = {device.addMatrix(halves.data(), rows, columns), device.addMatrixFp8(codes.data(), exponents.data(), rows, columns),
                                              blocksOf(BlockFormat::q8_0, 32, 34, {0}),
                                              blocksOf(BlockFormat::q6_k, 256, 210, {208}), blocksOf(BlockFormat::q4_k, 256, 144, {0, 2})};
    constexpr auto at = static_cast<lm::compute::Address>(columns), after = at + static_cast<lm::compute::Address>(rows), end = after + static_cast<lm::compute::Address>(rows);
    device.reserveWorkingMemory(end);
    for (const auto matrix : matrices) {
        std::vector<float> plain(rows), folded(rows), stepped(rows);
        const auto         stepsOf = [&](const lm::compute::Program& program) {
            const auto before = device.activity().steps;
            device.run(program);
            return device.activity().steps - before;
        };
        lm::compute::Program apart, together, bare;
        apart.upload(x.data(), 0, static_cast<std::uint32_t>(columns));
        apart.matvec(matrix, 0, at);
        apart.roundBf16(at, static_cast<std::uint32_t>(rows));
        apart.download(at, stepped.data(), static_cast<std::uint32_t>(rows));
        together.upload(x.data(), 0, static_cast<std::uint32_t>(columns));
        together.matvec(matrix, 0, after, true);
        together.download(after, folded.data(), static_cast<std::uint32_t>(rows));
        bare.upload(x.data(), 0, static_cast<std::uint32_t>(columns));
        bare.matvec(matrix, 0, at);
        bare.download(at, plain.data(), static_cast<std::uint32_t>(rows));
        expect(stepsOf(apart) == stepsOf(together) + 1, "a product that rounds saves a step");
        device.run(bare);
        expect(plain != stepped, "the products need rounding");
        expect(std::memcmp(folded.data(), stepped.data(), rows * sizeof(float)) == 0, "a product that rounds gives the bits of a rounding step after it");
    }
}

/// Routed experts, on floats then on int8 activations where the device has the products; `open` gives a device of its own each time.
template <class Open>
void routedExperts(const Open& open) {
    // Experts: two MXFP4 matrices with the activation and its FP8 rounding in between.
    const auto   device = open();
    std::mt19937 random(12);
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
    if (device->integerDotProduct()) {
        const auto integer = open();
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
}

/// A matrix by many vectors, and full attention.
inline void encoderOperations(lm::compute::Device& device) {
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
        device.matmul(w.data(), rows, columns, x.data(), count, fromDevice.data());
        const float worst = gap(cpu, fromDevice);
        std::printf("encoder product %zux%zux%zu on %s: largest relative difference %.2e\n", rows, columns, count, device.name().c_str(), worst);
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
    device.attend(q.data(), k.data(), v.data(), count, width, headDim, fromDevice.data());
    const float worst = gap(cpu, fromDevice);
    std::printf("encoder attention on %s: largest relative difference %.2e\n", device.name().c_str(), worst);
    expect(worst < 1e-4F, "the attention matches the CPU");
    device.releaseEncoder();
    device.attend(q.data(), k.data(), v.data(), count, width, headDim, cpu.data());
    expect(cpu == fromDevice, "the buffers given back are taken again");
}
