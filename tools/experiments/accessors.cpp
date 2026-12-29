// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — experiments
// Role: A matrix-vector product through std::mdspan with a padded layout and std::aligned_accessor, against raw pointers: same bits or a failure, and their times.
// Thread: single | Alloc: heap
// LLM: aligned_accessor has the alignment as a precondition: only a buffer checked at run time goes through it, a GGUF block never does

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mdspan>
#include <memory>
#include <new>
#include <random>
#include <span>
#include <vector>
#include <version>

int main() {
#if !defined(__cpp_lib_aligned_accessor) || !defined(__cpp_lib_submdspan)
    std::puts("accessors: this library lacks aligned_accessor or the padded layouts, nothing to compare");
    return 0;
#else
    constexpr std::size_t rows = 4096, columns = 760, stride = 768, alignment = 64;   // 8 floats of padding per row
    struct Free {
        void operator()(float* p) const { ::operator delete[](p, std::align_val_t{alignment}); }
    };
    const auto aligned = [](std::size_t count) { return std::unique_ptr<float[], Free>(new (std::align_val_t{alignment}) float[count]); };
    const auto storage = aligned(rows * stride), activation = aligned(stride);   // one array each: every index stays inside it
    float *const w = storage.get(), *const x = activation.get();
    std::mt19937       random(31);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (std::size_t i = 0; i < rows * stride; ++i) w[i] = normal(random);
    for (std::size_t i = 0; i < columns; ++i) x[i] = normal(random);
    if (reinterpret_cast<std::uintptr_t>(w) % alignment != 0 || reinterpret_cast<std::uintptr_t>(x) % alignment != 0) return 1;

    using Extents = std::dextents<std::size_t, 2>;
    using Layout  = std::layout_right_padded<std::dynamic_extent>;
    const std::mdspan<const float, Extents, Layout, std::aligned_accessor<const float, alignment>> matrix(w, Layout::mapping<Extents>(Extents(rows, columns), stride));
    const std::mdspan<const float, std::dextents<std::size_t, 1>, std::layout_right, std::aligned_accessor<const float, alignment>> vector(x, columns);
    std::vector<float> raw(rows), viewed(rows);
    const auto         best = [](const auto& pass) {
        double fastest = 1e9;
        for (int i = 0; i < 40; ++i) {
            const auto start = std::chrono::steady_clock::now();
            pass();
            fastest = std::min(fastest, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
        return fastest * 1e6;
    };
    const double pointers = best([&] {
        for (std::size_t r = 0; r < rows; ++r) {
            float sum = 0;
            for (std::size_t c = 0; c < columns; ++c) sum += w[r * stride + c] * x[c];
            raw[r] = sum;
        }
    });
    const double views = best([&] {
        for (std::size_t r = 0; r < matrix.extent(0); ++r) {
            float sum = 0;
            for (std::size_t c = 0; c < matrix.extent(1); ++c) sum += matrix[r, c] * vector[c];
            viewed[r] = sum;
        }
    });
    const bool same = std::memcmp(raw.data(), viewed.data(), rows * sizeof(float)) == 0;
    std::printf("4096x760 in rows of 768: raw pointers %.0f us, mdspan padded and aligned %.0f us, same bits: %s\n", pointers, views, same ? "yes" : "NO");
    return same ? 0 : 1;
#endif
}
