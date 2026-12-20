// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: Scenarios of the vision tower: a tiny one with random weights against what the classes of the reference make of the same inputs.
// Thread: single | Alloc: heap
// LLM: tests/data/vision/tiny.safetensors comes from tools/gen_vision_reference.py, with the sizes of tinyTower()

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.image;
import lm.json;
import lm.kernels;
import lm.model;
import lm.util;
import lm.vision;

using namespace webfront::bdd;
using lm::Json;

namespace {

/// The tensors of a safetensors file held in memory.
struct Checkpoint {
    std::string                              data;
    std::map<std::string, lm::model::Tensor> tensors;

    explicit Checkpoint(const std::string& path) {
        auto text = lm::util::readFile(path);
        if (!text) throw std::runtime_error("cannot read " + path);
        data = std::move(*text);
        std::vector<lm::model::Tensor> list;
        lm::model::parseSafetensorsHeader(data, 0, list);
        for (auto& t : list) tensors.emplace(t.name, std::move(t));
    }

    std::vector<float> floats(const std::string& name) const {
        const auto&        t = tensors.at(name);
        std::vector<float> values(t.size / 4);
        std::memcpy(values.data(), data.data() + t.offset, t.size);
        return values;
    }
};

lm::vision::Config tinyTower() {
    lm::vision::Config c;
    c.dim = 64, c.hidden = 96, c.layers = 2, c.heads = 4, c.textDim = 80;
    return c;
}

const Scenario visionReference{"The vision tower makes of an image what the classes of the reference make of it", [] {
    given("a tiny tower with random weights, and two inputs", [] {});
    then("the embeddings of the image tokens are those of the reference", [] {
        const Checkpoint file(std::string(LOCALMIND_TEST_DATA) + "/vision/tiny.safetensors");
        // The weights are copied where 16-bit values may be read.
        std::map<std::string, std::vector<std::uint16_t>> held;
        const lm::vision::Tower tower(tinyTower(), [&](const std::string& name, const std::vector<std::uint64_t>& shape) {
            const auto& t = file.tensors.at(name);
            if (t.shape != shape || t.dtype != lm::model::DType::bf16) throw std::runtime_error("unexpected tensor " + name);
            auto& values = held[name];
            values.resize(t.size / 2);
            std::memcpy(values.data(), file.data.data() + t.offset, t.size);
            return values.data();
        });
        for (const auto& [number, height, width] : {std::tuple{0, 56U, 84U}, std::tuple{1, 28U, 28U}}) {
            const std::string which = std::to_string(number);
            const lm::image::Pixels pixels{width, height, file.floats("input." + which)};
            const auto output   = tower.encode(pixels);
            const auto expected = file.floats("output." + which);
            const auto context  = info("image " + which);
            expect(output.size() == expected.size() && output.size() == std::size_t{width / 28} * (height / 28) * 80, "one vector a token");
            double error = 0, largest = 0;
            for (std::size_t i = 0; i < std::min(output.size(), expected.size()); ++i) {
                error   = std::max(error, std::abs(static_cast<double>(output[i]) - expected[i]));
                largest = std::max(largest, std::abs(static_cast<double>(expected[i])));
            }
            // The output is rounded to BF16, a step of at most 1/128 of the value.
            expect(largest > 0.1 && error < 0.01 * largest, "the values");
            bool halves = true;
            for (const float value : output) halves &= value == lm::kernels::roundBf16(value);
            expect(halves, "they are BF16 values, as the trunk reads embeddings");
        }
        const lm::image::Pixels pixels{28, 28, file.floats("input.1")};
        expect(tower.encode(pixels, [] { return false; }).empty(), "an abandoned encoding gives nothing");
    });
}};

const Scenario visionConfiguration{"Only a vision encoder built as that of Mistral 5 is read", [] {
    given("the vision section of a params.json", [] {});
    then("its sizes are taken, and another arrangement is refused", [] {
        const std::string section = R"("vision_encoder":{"patch_size":14,"spatial_merge_size":2,"hidden_size":2048,"intermediate_size":6144,
            "num_hidden_layers":30,"num_attention_heads":16,"num_channels":3,"rope_theta":10000.0,"mm_projector_id":"patch_merge",
            "adapter_bias":false,"add_pre_mm_projector_layer_norm":true,"projector_gelu_tanh_approximate":)";
        const auto parameters = [&](const std::string& gelu) { return Json::parse(R"({"dim":3072,"norm_eps":1e-5,)" + section + gelu + "}}"); };
        const auto config     = lm::vision::configOf(parameters("true"));
        expect(config.dim == 2048 && config.layers == 30 && config.heads == 16 && config.textDim == 3072 && config.hidden == 6144, "the sizes");
        const auto refused = [](const Json& p) {
            try {
                lm::vision::configOf(p);
                return false;
            } catch (const std::runtime_error&) {
                return true;
            }
        };
        expect(refused(parameters("false")), "another activation");
        expect(refused(Json::parse(R"({"dim":3072})")), "no vision encoder");
    });
}};

}   // namespace
