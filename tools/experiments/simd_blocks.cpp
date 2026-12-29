// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — experiments
// Role: The rows of Q8_0 and MXFP4 matrices in portable SIMD (std::experimental::simd), against the kernels of lm.kernels: same bits or a failure, and their times on one thread.
// Thread: single | Alloc: heap
// LLM: The order of the sums is that of lm.kernels (docs/adr/0057). Only libstdc++ has enough of the header: elsewhere the program says so and succeeds

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <version>
#if defined(__GLIBCXX__) && __has_include(<experimental/simd>)
#include <experimental/simd>
#define HAS_SIMD 1
#endif

import lm.kernels;

#if defined(HAS_SIMD)
namespace {
    namespace stdx = std::experimental;
    using Lanes16  = stdx::fixed_size_simd<float, 16>;
    using Lanes8   = stdx::fixed_size_simd<float, 8>;

    float halfToFloat(std::uint16_t h) {   // normal halves only: the matrices below hold no other
        return std::bit_cast<float>((static_cast<std::uint32_t>(h & 0x8000U) << 16) | ((((h >> 10) & 0x1FU) + 112) << 23) | (static_cast<std::uint32_t>(h & 0x3FFU) << 13));
    }

    /// acc[l] += w[i] x[i] for i = l mod 16, fused; a last incomplete vector is masked, so that nothing past `count` is read.
    void accumulate(Lanes16& acc, const Lanes16& w, const float* x, std::size_t count) {
        if (count >= 16) {
            acc = stdx::fma(w, Lanes16(x, stdx::element_aligned), acc);
            return;
        }
        const auto kept = Lanes16([](auto i) { return static_cast<float>(i); }) < Lanes16(static_cast<float>(count));
        Lanes16                  part(0.0F);
        stdx::where(kept, part).copy_from(x, stdx::element_aligned);
        stdx::where(kept, acc) = stdx::fma(w, part, acc);
    }

    float reduce16(const Lanes16& acc) {
        float lane[16], eight[8], four[4];
        acc.copy_to(lane, stdx::element_aligned);
        for (int j = 0; j < 8; ++j) eight[j] = lane[j] + lane[j + 8];
        for (int j = 0; j < 4; ++j) four[j] = eight[j] + eight[j + 4];
        return (four[0] + four[2]) + (four[1] + four[3]);
    }

    /// One row of Q8_0 blocks (a half scale and 32 int8). `columns` may end inside a block.
    float rowQ8(const std::uint8_t* blocks, const float* x, std::size_t columns) {
        Lanes16 acc(0.0F);
        for (std::size_t i = 0; i < columns; i += 16) {
            const std::uint8_t* block = blocks + i / 32 * 34;
            std::uint16_t       half;
            std::memcpy(&half, block, 2);
            const float    d = halfToFloat(half);
            const std::int8_t* q = reinterpret_cast<const std::int8_t*>(block + 2) + i % 32;
            const Lanes16      w = Lanes16([&](auto l) { return static_cast<float>(q[l]); }) * d;
            accumulate(acc, w, x + i, columns - i);
        }
        return reduce16(acc);
    }

    /// The same sums in plain C++, to check the masked tail against.
    float rowQ8Plain(const std::uint8_t* blocks, const float* x, std::size_t columns) {
        float lane[16] = {}, eight[8], four[4];
        for (std::size_t i = 0; i < columns; ++i) {
            const std::uint8_t* block = blocks + i / 32 * 34;
            std::uint16_t       half;
            std::memcpy(&half, block, 2);
            lane[i % 16] = __builtin_fmaf(halfToFloat(half) * static_cast<float>(static_cast<std::int8_t>(block[2 + i % 32])), x[i], lane[i % 16]);
        }
        for (int j = 0; j < 8; ++j) eight[j] = lane[j] + lane[j + 8];
        for (int j = 0; j < 4; ++j) four[j] = eight[j] + eight[j + 4];
        return (four[0] + four[2]) + (four[1] + four[3]);
    }

    /// One row of an MXFP4 matrix. The header has no byte shuffle: the codes are decoded one by one through a table.
    float rowMxfp4(const std::uint8_t* codes, const std::uint8_t* scales, const float* x, std::size_t columns) {
        static constexpr float doubled[16] = {0, 1, 2, 3, 4, 6, 8, 12, -0.0F, -1, -2, -3, -4, -6, -8, -12};
        Lanes8                 acc(0.0F);
        for (std::size_t g = 0; g < columns / 32; ++g) {
            const std::uint8_t* c = codes + g * 16;
            Lanes8              sum;
            for (std::size_t part = 0; part < 4; ++part) {
                const Lanes8 w([&](auto l) {
                    const std::size_t i = part * 8 + l;
                    return doubled[i % 2 == 0 ? c[i / 2] & 0x0F : c[i / 2] >> 4];
                });
                const Lanes8 xs(x + g * 32 + part * 8, stdx::element_aligned);
                sum = part == 0 ? w * xs : stdx::fma(w, xs, sum);
            }
            const float scale = scales[g] == 0 ? 0.0F : std::bit_cast<float>(static_cast<std::uint32_t>(scales[g] - 1) << 23);
            acc               = stdx::fma(sum, Lanes8(scale), acc);
        }
        float lane[8];
        acc.copy_to(lane, stdx::element_aligned);
        return ((lane[0] + lane[4]) + (lane[2] + lane[6])) + ((lane[1] + lane[5]) + (lane[3] + lane[7]));
    }

    double best(const auto& pass) {
        double fastest = 1e9;
        for (int i = 0; i < 40; ++i) {
            const auto start = std::chrono::steady_clock::now();
            pass();
            fastest = std::min(fastest, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
        return fastest * 1e6;
    }
}
#endif

int main() {
#if !defined(HAS_SIMD)
    std::puts("portable SIMD: this library has no usable std::experimental::simd, nothing to compare");
    return 0;
#else
    using namespace lm::kernels;
    constexpr std::size_t           rows = 4096, columns = 768, rowQ = columns / 32 * 34;
    std::mt19937                    random(29);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    // One byte past the start of each buffer: nothing here may count on the alignment of the weights or of the activation.
    std::vector<std::uint8_t> q8(rows * rowQ + 1), codes(rows * columns / 2 + 1), scales(rows * columns / 32 + 1);
    std::vector<float>        x(columns + 1), reference(rows), portable(rows);
    for (std::size_t b = 0; b < rows * columns / 32; ++b) {
        std::uint8_t*       block = q8.data() + 1 + b * 34;
        const std::uint16_t half  = 0x2C00 + random() % 0x400;   // scales in [1/16, 1/8)
        std::memcpy(block, &half, 2);
        for (int i = 0; i < 32; ++i) block[2 + i] = static_cast<std::uint8_t>(random());
    }
    for (auto& c : codes) c = static_cast<std::uint8_t>(random());
    for (auto& s : scales) s = static_cast<std::uint8_t>(120 + random() % 8);
    for (auto& v : x) v = normal(random);
    const std::uint8_t *matrix = q8.data() + 1, *packed = codes.data() + 1, *exponents = scales.data() + 1;
    const float*        input  = x.data() + 1;
    const auto          same   = [&] { return std::memcmp(reference.data(), portable.data(), rows * sizeof(float)) == 0; };
    setThreads(1);
    int failures = 0;

    const auto portableQ8 = [&] {
        for (std::size_t r = 0; r < rows; ++r) portable[r] = rowQ8(matrix + r * rowQ, input, columns);
    };
    for (const auto path : quantPaths()) {
        setQuantPath(path);
        const double took = best([&] { matvecQuant(QuantFormat::q8_0, matrix, rows, columns, input, reference.data()); });
        portableQ8();
        failures += !same();
        std::printf("Q8_0  4096x768, lm.kernels %-10s %7.0f us, same bits as portable: %s\n", quantPathName(path), took, same() ? "yes" : "NO");
    }
    std::printf("Q8_0  4096x768, std::experimental::simd  %7.0f us\n", best(portableQ8));

    bool tails = true;
    for (std::size_t n = 1; n <= 80; ++n) {
        const std::vector<float> exact(input, input + n);   // its end is the end of the allocation
        const float              a = rowQ8(matrix, exact.data(), n), b = rowQ8Plain(matrix, exact.data(), n);
        tails                      = tails && std::memcmp(&a, &b, sizeof a) == 0;
    }
    failures += !tails;
    std::printf("Q8_0  rows of 1 to 80 columns, masked tail against plain C++: %s\n", tails ? "same bits" : "DIFFERENT");

    const auto portableMxfp4 = [&] {
        for (std::size_t r = 0; r < rows; ++r) portable[r] = rowMxfp4(packed + r * columns / 2, exponents + r * columns / 32, input, columns);
    };
    const double kernel = best([&] { matvecMxfp4(packed, exponents, rows, columns, input, reference.data()); });
    portableMxfp4();
    const bool plain = std::strcmp(mxfp4KernelName(), "plain") == 0;   // another order of the sums: nothing to compare
    failures += !plain && !same();
    std::printf("MXFP4 4096x768, lm.kernels %-10s %7.0f us, same bits as portable: %s\n", mxfp4KernelName(), kernel, plain ? "other order" : same() ? "yes" : "NO");
    std::printf("MXFP4 4096x768, std::experimental::simd  %7.0f us\n", best(portableMxfp4));
    return failures;
#endif
}
