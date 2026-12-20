// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — core
// Role: From a decoded picture to what the vision encoder reads: the token grid, the bicubic resize and the normalisation.
// Thread: any (pure) | Alloc: heap
// LLM: Follows ImageEncoder of mistral-common: the resize is cv2.INTER_CUBIC on FP32 values (tests/data/image/prepared.json)

module;
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
module lm.image;

namespace lm::image {

namespace {

    /// For each of `to` positions: the four source positions it reads, clamped to the image, and their weights.
    struct Taps {
        std::array<std::uint32_t, 4> at;
        std::array<float, 4>         weight;
    };

    std::vector<Taps> tapsOf(std::uint32_t from, std::uint32_t to) {
        std::vector<Taps> taps(to);
        const double      scale = 1.0 / (static_cast<double>(to) / from);
        for (std::uint32_t i = 0; i < to; ++i) {
            float      x     = static_cast<float>((i + 0.5) * scale - 0.5);
            const auto first = static_cast<std::int64_t>(std::floor(x));
            x -= static_cast<float>(first);
            constexpr float a = -0.75F;   // the cubic of OpenCV
            const float     y = 1.0F - x;
            Taps&           t = taps[i];
            t.weight[0]       = ((a * (x + 1) - 5 * a) * (x + 1) + 8 * a) * (x + 1) - 4 * a;
            t.weight[1]       = ((a + 2) * x - (a + 3)) * x * x + 1;
            t.weight[2]       = ((a + 2) * y - (a + 3)) * y * y + 1;
            t.weight[3]       = 1.0F - t.weight[0] - t.weight[1] - t.weight[2];
            for (int k = 0; k < 4; ++k) t.at[static_cast<std::size_t>(k)] = static_cast<std::uint32_t>(std::clamp<std::int64_t>(first - 1 + k, 0, std::int64_t{from} - 1));
        }
        return taps;
    }

}   // namespace

Grid gridOf(std::uint32_t width, std::uint32_t height, const Tiling& tiling) {
    const std::uint32_t token = tiling.patch * tiling.merge;
    if (width == 0 || height == 0 || token == 0 || tiling.maxSize == 0) throw std::runtime_error("image or patches of no pixel");
    double       w = width, h = height;
    const double ratio = std::max(h / tiling.maxSize, w / tiling.maxSize);
    if (ratio > 1) {   // rounded to even at a half, as Python rounds; a very thin side keeps a pixel
        w = std::max(std::nearbyint(w / ratio), 1.0);
        h = std::max(std::nearbyint(h / ratio), 1.0);
    }
    return {(static_cast<std::uint32_t>(w) - 1) / token + 1, (static_cast<std::uint32_t>(h) - 1) / token + 1};
}

Pixels prepare(const Picture& picture, const Tiling& tiling) {
    if (picture.rgb.size() != std::size_t{picture.width} * picture.height * 3) throw std::runtime_error("a picture without its pixels");
    const Grid          grid = gridOf(picture.width, picture.height, tiling);
    const std::uint32_t width = grid.columns * tiling.patch * tiling.merge, height = grid.rows * tiling.patch * tiling.merge;
    const auto          across = tapsOf(picture.width, width), down = tapsOf(picture.height, height);

    static constexpr float mean[3]      = {0.48145466F, 0.4578275F, 0.40821073F};
    static constexpr float deviation[3] = {0.26862954F, 0.26130258F, 0.27577711F};
    Pixels                 pixels{width, height, std::vector<float>(std::size_t{3} * width * height)};
    const std::size_t      plane = std::size_t{width} * height, row = std::size_t{width} * 3;

    // Across first: a row of the source at the new width, three samples a position. Only the four rows a row of the result reads
    // are held: a picture a pixel wide and millions high would otherwise take gigabytes.
    std::array<std::vector<float>, 4> lines;
    std::array<std::int64_t, 4>       held{-1, -1, -1, -1};
    const auto                        narrowed = [&](std::uint32_t y) -> const float* {
        const std::size_t slot = y % 4;   // the four rows of a result row follow one another
        if (held[slot] != y) {
            held[slot] = y;
            lines[slot].resize(row);
            const std::uint8_t* source = picture.rgb.data() + std::size_t{y} * picture.width * 3;
            float*              out    = lines[slot].data();
            for (const Taps& t : across)
                for (std::size_t c = 0; c < 3; ++c) {
                    float sum = 0;
                    for (std::size_t k = 0; k < 4; ++k) sum += static_cast<float>(source[std::size_t{t.at[k]} * 3 + c]) * t.weight[k];
                    *out++ = sum;
                }
        }
        return lines[slot].data();
    };
    for (std::uint32_t y = 0; y < height; ++y) {
        const Taps&        t = down[y];
        const float* const from[4] = {narrowed(t.at[0]), narrowed(t.at[1]), narrowed(t.at[2]), narrowed(t.at[3])};
        for (std::uint32_t x = 0; x < width; ++x)
            for (std::size_t c = 0; c < 3; ++c) {
                float sum = 0;
                for (std::size_t k = 0; k < 4; ++k) sum += from[k][std::size_t{x} * 3 + c] * t.weight[k];
                pixels.values[c * plane + std::size_t{y} * width + x] = (sum / 255.0F - mean[c]) / deviation[c];
            }
    }
    return pixels;
}

}   // namespace lm::image
