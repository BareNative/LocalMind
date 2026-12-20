// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: Scenarios of the images: the pixels of PNG and JPEG files against those of PIL, and the files that are refused.
// Thread: main thread | Alloc: heap
// LLM: tests/data/image is the output of tools/gen_image_reference.py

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

}   // namespace
