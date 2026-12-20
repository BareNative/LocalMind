// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: Scenarios of the images: the pixels of PNG and JPEG files against those of PIL, what is made of them for the encoder against
//       mistral-common, and the files that are refused.
// Thread: main thread | Alloc: heap
// LLM: tests/data/image is the output of tools/gen_image_reference.py

#include <cmath>
#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.image;
import lm.json;

using namespace webfront::bdd;
using lm::Json;

namespace {

std::string fileOf(const std::string& name) {
    std::ifstream in(std::filesystem::path(LOCALMIND_TEST_DATA) / "image" / name, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + name);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/// Empty when the file decodes, else why it does not.
std::string refusal(const std::string& file) {
    try {
        (void)lm::image::decode(file);
        return {};
    }
    catch (const std::runtime_error& e) {
        return e.what();
    }
}

const Scenario imagePixels{"PNG and JPEG files give the pixels of PIL", [] {
    given("files of every colour type, depth, sampling and coding, with the digest of their RGB pixels", [&] {
        const auto reference = Json::parse(fileOf("reference.json"));
        then("each is decoded to the same pixels", [&] {
            expect(reference.items().size() > 50, "the reference lists the files");
            for (const auto& entry : reference.items()) {
                const auto name    = entry["file"].asString();
                const auto picture = lm::image::decode(fileOf(name));
                const auto context = info(name);
                expect(picture.width == static_cast<std::uint32_t>(entry["width"].asInt()) && picture.height == static_cast<std::uint32_t>(entry["height"].asInt()), "the dimensions");
                expect(sha256(std::string(picture.rgb.begin(), picture.rgb.end())) == entry["sha256"].asString(), "the pixels");
            }
        });
    });
}};

const Scenario imageRefusals{"A file that is no whole image is refused", [] {
    given("files of other formats, cut short, damaged or too large", [&] {
        then("each is refused with a reason", [&] {
            expect(!refusal("GIF89a, and then nothing").empty(), "another format");
            expect(!refusal("").empty(), "an empty file");
            for (const std::string name : {"c2d8.png", "420.jpg", "420p.jpg"}) {
                const auto whole   = fileOf(name);
                const auto context = info(name);
                for (std::size_t length = 0; length + 1 < whole.size(); length += 7) expect(!refusal(whole.substr(0, length)).empty(), "a cut file");
            }
            auto damaged = fileOf("c2d8.png");
            damaged[damaged.size() / 2] ^= 1;
            expect(!refusal(damaged).empty(), "a damaged chunk");
            // 100 000 x 100 000 pixels, declared by a file of a few bytes.
            const std::string huge("\xFF\xD8\xFF\xC0\x00\x11\x08\xFF\xFF\xFF\xFF\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01\xFF\xD9", 23);
            expect(refusal(huge).find("pixels") != std::string::npos, "too many pixels");
        });
    });
}};

const Scenario imageFuzz{"A damaged file never makes the decoders read past it", [] {
    given("files with bytes changed at random", [&] {
        then("each is decoded or refused", [&] {
            std::mt19937 random{1};
            for (const std::string name : {"c2d8.png", "c3d4i.png", "420.jpg", "420p.jpg", "restart.jpg", "grey.jpg"}) {
                const auto whole = fileOf(name);
                for (int round = 0; round < 400; ++round) {
                    auto changed = whole;
                    for (int change = 0; change <= round % 4; ++change) changed[random() % changed.size()] = static_cast<char>(random());
                    try {
                        const auto picture = lm::image::decode(changed);
                        expect(picture.rgb.size() == std::size_t{picture.width} * picture.height * 3, "a whole image");
                    }
                    catch (const std::runtime_error&) {
                    }
                }
            }
        });
    });
}};

const Scenario imageGrid{"An image is cut into the tokens mistral-common cuts it into", [] {
    given("the tiling of Mistral 5: patches of 14 pixels merged two by two, 1540 pixels at most", [&] {
        const lm::image::Tiling tiling;
        const auto              grid = [&](std::uint32_t w, std::uint32_t h) { return lm::image::gridOf(w, h, tiling); };
        then("small images take a whole token, large ones are brought down with their proportions", [&] {
            expect(grid(1, 1) == lm::image::Grid{1, 1}, "one pixel");
            expect(grid(28, 29) == lm::image::Grid{1, 2}, "one pixel over a token");
            expect(grid(1540, 1540) == lm::image::Grid{55, 55}, "the largest side");
            expect(grid(4000, 3000) == lm::image::Grid{55, 42}, "a photograph");
            expect(grid(100000, 10) == lm::image::Grid{55, 1}, "a side that would round to nothing");
        });
        then("a picture a pixel wide and very tall is prepared in the memory of its result", [] {
            lm::image::Picture thin{1, 4'000'000, std::vector<std::uint8_t>(12'000'000, 128)};
            const auto         pixels = lm::image::prepare(thin, {});
            expect(pixels.width == 28 && pixels.height == 1540, "one column of tokens");
            expect(std::abs(pixels.values.front() - (128.0F / 255.0F - 0.48145466F) / 0.26862954F) < 1e-4, "a flat picture stays flat");
        });
    });
}};

const Scenario imagePrepared{"What the encoder reads of a picture is what mistral-common gives it", [] {
    given("samples of the resized and normalised planes of enlarged and reduced images", [&] {
        const auto reference = Json::parse(fileOf("prepared.json"));
        then("they agree within the rounding of the resize", [&] {
            expect(reference.items().size() > 5, "the reference lists the files");
            for (const auto& entry : reference.items()) {
                const auto name    = entry["file"].asString();
                const auto pixels  = lm::image::prepare(lm::image::decode(fileOf(name)), {});
                const auto context = info(name);
                expect(pixels.width == static_cast<std::uint32_t>(entry["width"].asInt()) && pixels.height == static_cast<std::uint32_t>(entry["height"].asInt()), "the dimensions");
                const auto  stride = static_cast<std::size_t>(entry["stride"].asInt());
                const auto& values = entry["values"].items();
                expect((pixels.values.size() + stride - 1) / stride == values.size(), "the samples");
                double worst = 0;
                for (std::size_t i = 0; i < values.size() && i * stride < pixels.values.size(); ++i) worst = std::max(worst, std::abs(pixels.values[i * stride] - values[i].asNumber()));
                // The vectorised resize of OpenCV rounds otherwise: at most a few hundredths of one level of grey.
                expect(worst < 1e-3, "the values");
            }
        });
    });
}};

}   // namespace
