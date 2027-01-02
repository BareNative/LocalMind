// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — tests
// Role: Scenarios of the core: JSON, safetensors, planner, hub space, conversation state.
// Thread: main thread | Alloc: heap
// LLM: Scenarios are capture-less lambdas; they share state through locals

#include <utility>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.compute;
import lm.engine;
import lm.expertcache;
import lm.hub;
import lm.hw;
import lm.io;
import lm.json;
import lm.kernels;
import lm.model;
import lm.openai;
import lm.plan;
import lm.settings;
import lm.tokenizer;
import lm.trials;
import lm.util;

using namespace webfront::bdd;
using lm::Json;

namespace {
const Scenario piecesBeside{"A piece of a prompt is only cut when that shortens the wait of the other answers", [] {
    given("machines whose pieces take a fixed time, and more for each token", [] {
        // The length of the pieces once `count` of them were read, and how many were shorter than those to start with.
        const auto read = [](lm::engine::PieceBeside& piece, int count, double fixed, double perToken) {
            int shorter = 0;
            for (int i = 0; i < count; ++i) {
                if (piece.tokens() < 2048) ++shorter;
                piece.took(piece.tokens(), fixed + perToken * static_cast<double>(piece.tokens()));
            }
            return shorter;
        };
        then("the cut stays where it pays, is taken back where it does not, and is tried again later", [&] {
            lm::engine::PieceBeside slow, fetching, quick, asked;
            read(slow, 20, 0.1, 1e-3);
            expect(slow.tokens() == 1024, "half the tokens take about half the time: the others wait less");
            expect(read(fetching, 20, 0.69, 3e-4) == 1 && fetching.tokens() == 2048, "most of the time is the same whatever the tokens: one cut is tried, and taken back");
            expect(read(fetching, 40, 0.69, 3e-4) == 1 && fetching.tokens() == 2048, "another one much later");
            read(quick, 20, 0.05, 1e-4);
            expect(quick.tokens() == lm::engine::PieceBeside::most, "a fast machine reads the longest pieces");
            asked.impose(700);
            read(asked, 20, 0.1, 1e-3);
            expect(asked.tokens() == 700, "what was asked for stays");
        });
        then("the short end of a prompt tells nothing", [] {
            lm::engine::PieceBeside piece;
            piece.took(600, 5);
            expect(piece.tokens() == 2048, "nothing was learnt");
        });
        then("pieces of other lengths than asked for are compared by their tokens", [] {
            lm::engine::PieceBeside fetching, slow;
            fetching.took(2500, 1.44);   // 0.69 s, and 0.3 ms for each token
            fetching.took(600, 0.87);
            expect(fetching.tokens() == 2048, "a much shorter end of a prompt does not make the cut look good");
            slow.took(2048, 2.1);        // 0.05 s, and 1 ms for each token
            slow.took(1280, 1.33);
            expect(slow.tokens() < 2048, "nor does a longer piece make it look bad");
            lm::engine::PieceBeside ended, bounded;
            ended.took(1024, 1.3);
            expect(ended.tokens() == 2048, "the end of a prompt cuts nothing");
            for (int i = 0; i < 4; ++i) bounded.took(std::min<std::size_t>(bounded.tokens(), 1024), 2 * static_cast<double>(std::min<std::size_t>(bounded.tokens(), 1024)) / 1024, 1024);
            expect(bounded.tokens() == 512, "where prompts are read by less, the cuts go on until they shorten a piece");
        });
    });
}};

const Scenario twoWaysTimed{"Two ways of doing the same thing are timed against each other", [] {
    given("durations made up for each call", [&] {
        then("the best of each counts once the rounds agree, and the first round does not", [&] {
            int        calls  = 0;
            const auto steady = lm::trials::against([&] { return ++calls == 1 ? 0.1 : 2.0; }, [] { return 3.0; });
            expect(steady.first == 2.0 && steady.second == 3.0, "what the first round took is forgotten, even when it is less");
            expect(steady.settled && steady.rounds == 4, "a round gives the times, three more confirm them");
        });
        then("a machine whose clocks rise is waited for", [&] {
            double     slow   = 16;
            const auto rising = lm::trials::against([&] { return slow = std::max(1.0, slow / 2); }, [&] { return 2 * slow; });
            expect(rising.settled && rising.first == 1.0 && rising.second == 2.0, "the times are those of the clocks it reached");
        });
        then("a machine that never agrees with itself is left after sixteen rounds", [&] {
            int        calls  = 0;
            const auto uneven = lm::trials::against([&] { return ++calls % 2 == 0 ? 1.0 : 2.0; }, [] { return 1.0; });
            expect(!uneven.settled && uneven.rounds == 16 && uneven.first == 1.0, "with the best of them, and it is said");
        });
        then("neither way always goes first", [&] {
            std::string order;
            (void)lm::trials::against([&] { return order += 'a', 1.0; }, [&] { return order += 'b', 1.0; });
            expect(order == "ababbaabba", "the order is reversed from one round to the next");
        });
    });
}};

const Scenario jsonDocuments{"JSON documents", [] {
    given("a JSON text with arrays, nested objects and escaped characters", [&] {
        then("it reads back the values it holds, writes the same text again and refuses malformed input", [&] {
            const auto j = Json::parse(R"({"a":[1,2.5,true,null,"x\n\u00e9\ud83d\ude00"],"b":{"c":-3}})");
            expect(j["a"].items().size() == 5, "json array size");
            expect(j["a"].items()[1].asNumber() == 2.5, "json number");
            expect(j["b"]["c"].asInt() == -3, "json nested");
            expect(j["a"].items()[4].asString() == "x\n\xc3\xa9\xf0\x9f\x98\x80", "json unicode escapes");
            expect(Json::parse(j.dump()).dump() == j.dump(), "json round trip");
            bool threw = false;
            try {
                Json::parse("{\"a\":}");
            }
            catch (const std::exception&) {
                threw = true;
            }
            expect(threw, "json rejects malformed input");
        });
    });
}};

const Scenario safetensorsHeader{"Safetensors header", [] {
    given("a safetensors file whose header lists an expert and a trunk tensor", [&] {
        then("the header is read once it is complete, with the offsets of the tensors, and each tensor is classified", [&] {
            const std::string   header = R"({"__metadata__":{"format":"pt"},"layers.3.experts.7.w1.weight":{"dtype":"U8","shape":[4096,384],"data_offsets":[0,1572864]},"norm.weight":{"dtype":"BF16","shape":[3072],"data_offsets":[1572864,1579008]}})";
            std::string         file(8, '\0');
            const std::uint64_t n = header.size();
            std::memcpy(file.data(), &n, 8);
            file += header;
            std::vector<lm::model::Tensor> tensors;
            expect(lm::model::parseSafetensorsHeader(file.substr(0, 20), 0, tensors) == 0, "safetensors asks for more bytes");
            expect(lm::model::parseSafetensorsHeader(file, 0, tensors) == 8 + n, "safetensors header size");
            expect(tensors.size() == 2 && tensors[0].offset == 8 + n && tensors[1].size == 6144, "safetensors tensors");
            expect(lm::model::classify(tensors[0], lm::model::Family::nemochonk) == lm::model::WeightClass::expert, "expert class");
            expect(lm::model::classify(tensors[1], lm::model::Family::nemochonk) == lm::model::WeightClass::trunk, "trunk class");
        });
    });
}};

const Scenario densePlacement{"A dense model puts its head and layers in VRAM and its attention cache in RAM", [] {
    given("the parameters of Mistral Nemo, on a card too small for all of its layers", [] {});
    then("the layers are shared between VRAM and RAM, and the keys and values are counted in RAM", [] {
        constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
        lm::model::ModelInfo    info;
        info.parameters = lm::Json::parse(R"({"dim":5120,"n_layers":40,"vocab_size":131072,"n_heads":32,"n_kv_heads":8,"head_dim":160,"hidden_dim":14336})");
        info.files        = {{"consolidated.safetensors", 24 * GiB}, {"tekken.json", 1}};
        info.architecture = lm::model::detectArchitecture(info.parameters, info.files);
        info.weights      = lm::model::estimate(info.architecture, info.parameters, info.files);
        lm::plan::Machine machine;
        machine.hasGpu = true, machine.vramBytes = 16 * GiB, machine.ramBytes = 64 * GiB;
        machine.ramGBps = 50, machine.gpuGBps = 500, machine.ssdGBps = 3;
        const auto    plan  = lm::plan::place(info, machine, {.contextTokens = 8192});
        std::uint64_t cache = 0, onGpu = 0, onCpu = 0;
        for (const auto& a : plan.allocations) {
            if (a.what.starts_with("Cache d'attention")) cache = a.tier == lm::plan::Tier::ram ? a.bytes : 0;
            if (a.what == "Couches sur le GPU") onGpu = a.bytes;
            if (a.what == "Couches sur le CPU") onCpu = a.bytes;
        }
        expect(plan.fits && onGpu > 0 && onCpu > 0, "the layers are shared between the card and the memory");
        expect(cache == 8192ULL * 40 * 8 * 160 * 2 * 2, "keys and values of every position, in BF16, in RAM");
        expect(plan.vramBytes <= plan.vramBudget, "VRAM budget respected");
        const auto full = lm::plan::place(info, machine, {.contextTokens = 8192, .trainedQuantization = false});
        bool       twice = false;
        for (const auto& a : full.allocations) twice = twice || (a.what.starts_with("Cache d'attention") && a.bytes == 2 * cache);
        expect(twice, "full precision doubles the cache");
        // A card that holds a layer but not the output head still gets layers, as the engine gives it.
        auto small       = info;
        small.weights.headBytes = 30 * GiB;
        const auto without = lm::plan::place(small, machine, {.contextTokens = 8192});
        bool       layers  = false;
        for (const auto& a : without.allocations) layers = layers || (a.what == "Couches sur le GPU" && a.bytes > 0);
        expect(layers, "layers in VRAM without the head");
        small.weights.headBytes = 200 * GiB;
        const auto nowhere = lm::plan::place(small, machine, {.contextTokens = 8192});
        bool       listed  = false;
        for (const auto& a : nowhere.allocations) listed = listed || (a.what == "Tête de sortie" && a.tier == lm::plan::Tier::ssd);
        expect(!nowhere.fits && listed, "a head that fits nowhere is listed, and the model does not fit");
        const auto limited = lm::plan::place(info, machine, {.contextTokens = 8192, .vramLimitBytes = 2 * GiB});
        expect(limited.vramBudget == 2 * GiB && limited.vramBytes <= 2 * GiB, "a limit on the device memory is respected");
    });
}};

const Scenario mixturePlacement{"A model with latent attention fills the card with its layers, then with its experts", [] {
    given("the published parameters of Mistral Small 4, on a card of 32 GiB beside 96 GiB of memory", [] {});
    then("the layers are on the card, every expert is placed once, and the cache counts what the engine keeps", [] {
        constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
        lm::model::ModelInfo    info;
        info.parameters   = lm::Json::parse(R"({"dim":4096,"n_layers":36,"head_dim":128,"hidden_dim":12288,"n_heads":32,"n_kv_heads":32,"rope_theta":10000.0,"norm_eps":1e-06,"vocab_size":131072,
            "tied_embeddings":false,"max_position_embeddings":1048576,"llama_4_scaling":{"original_max_position_embeddings":8192,"beta":0.1},"q_lora_rank":1024,"qk_rope_head_dim":64,
            "qk_nope_head_dim":64,"kv_lora_rank":256,"v_head_dim":128,"quantization":{"qformat_weight":"fp8_e4m3","qscheme_act":"TENSOR"},
            "yarn":{"original_max_position_embeddings":8192,"factor":128,"apply_scale":false,"beta":32,"alpha":1},
            "moe":{"route_every_n":1,"first_k_dense_replace":0,"num_experts":128,"num_experts_per_tok":4,"num_expert_groups":1,"num_expert_groups_per_tok":1,"routed_scale":1.0,"expert_hidden_dim":2048,"num_shared_experts":1}})");
        info.files        = {{"consolidated.safetensors", 120'922'788'992}, {"tekken.json", 1}};
        info.architecture = lm::model::detectArchitecture(info.parameters, info.files);
        info.weights      = lm::model::estimate(info.architecture, info.parameters, info.files);
        expect(info.architecture.family == lm::model::Family::mistralMixture && info.architecture.engineSupported, "the model is offered to the engine");
        expect(info.weights.expertCount == 36 * 128 && info.weights.bytesPerExpert == 3ULL * 2048 * 4096, "its experts are counted");
        lm::plan::Machine machine;
        machine.hasGpu = true, machine.vramBytes = 32 * GiB, machine.ramBytes = 96 * GiB;
        machine.ramGBps = 50, machine.gpuGBps = 500, machine.ssdGBps = 3;
        const auto    plan  = lm::plan::place(info, machine, {.contextTokens = 8192});
        std::uint64_t cache = 0;
        for (const auto& a : plan.allocations)
            if (a.what.starts_with("Cache d'attention") && a.tier == lm::plan::Tier::ram) cache = a.bytes;
        expect(cache == 8192ULL * 36 * (256 * 2 + 64 * 4) + 36ULL * 32 * (64 + 128) * 256 * 2, "the latent vectors, the turned components, and the matrices the attention reads");
        expect(plan.fits && plan.expertsVram > 0 && plan.expertsVram + plan.expertsRam + plan.expertsSsd == info.weights.expertCount, "every expert is placed once, some on the card");
        expect(std::fabs(plan.hitVram + plan.hitRam + plan.hitSsd - 1.0) < 1e-9 && plan.vramBytes <= plan.vramBudget && plan.ramBytes <= plan.ramBudget, "within the budgets, their shares summing to one");
        lm::plan::Request profiled{.contextTokens = 8192};
        for (std::uint32_t i = 1; i <= info.weights.expertCount; ++i) profiled.expertShare.push_back(std::min(1.0F, static_cast<float>(i) / 1000));
        expect(lm::plan::place(info, machine, profiled).tokensPerSecond > plan.tokensPerSecond, "a profile that favours some experts makes the plan faster");
        auto shared    = machine;
        shared.unified = true, shared.vramBytes = 48 * GiB, shared.ramBytes = 64 * GiB;
        const auto pool = lm::plan::place(info, shared, {.contextTokens = 131072});
        expect(pool.fits && pool.expertsVram > 0 && lm::plan::reservedOnHost(pool, info) == info.weights.embeddingBytes + 131072ULL * 36 * 768 + 36ULL * 32 * 192 * 512,
               "on a unified memory, the cache and the embeddings are what the device leaves to the processor");
        machine.vramBytes = 3 * GiB;
        const auto small  = lm::plan::place(info, machine, {.contextTokens = 8192});
        expect(small.expertsVram == 0 && small.expertsRam + small.expertsSsd == info.weights.expertCount, "a card that lacks room for the layers gets no expert");
        machine.hasGpu = false;
        expect(lm::plan::place(info, machine, {.contextTokens = 8192}).fits, "the processor alone runs it");
    });
}};

const Scenario visionPlacement{"The weights of the vision encoder stay off the graphics card, which only gets room to work", [] {
    given("Mistral 5 Nano and a machine whose card has room to spare, the encoder asked for", [] {});
    then("it is placed in memory with its BF16 weights, and in storage when memory cannot hold it", [] {
        constexpr std::uint64_t GiB  = std::uint64_t{1} << 30;
        const auto              info = nano();
        lm::plan::Machine       machine;
        machine.hasGpu = true, machine.vramBytes = 48 * GiB, machine.ramBytes = 128 * GiB;
        machine.ramGBps = 50, machine.gpuGBps = 500, machine.ssdGBps = 3;
        const auto where = [&](const lm::plan::Machine& m) {
            std::vector<std::pair<lm::plan::Tier, std::uint64_t>> found;
            for (const auto& a : lm::plan::place(info, m, {.contextTokens = 8192, .vision = true}).allocations)
                if (a.what == "Encodeur vision") found.emplace_back(a.tier, a.bytes);
            return found;
        };
        const auto placed = where(machine);
        expect(info.weights.visionBytes > 0 && placed.size() == 1 && placed[0].first == lm::plan::Tier::ram && placed[0].second == info.weights.visionBytes, "in memory, whole");
        const auto room = [&](const lm::plan::Machine& m, bool vision) {
            for (const auto& a : lm::plan::place(info, m, {.contextTokens = 8192, .vision = vision}).allocations)
                if (a.what == "Marge de l'encodeur vision") return a.tier == lm::plan::Tier::vram ? a.bytes : 0;
            return std::uint64_t{0};
        };
        expect(room(machine, true) == GiB / 2 && room(machine, false) == 0, "room is left on the card when images are asked for");
        machine.hasGpu = false, machine.ramBytes = 4 * GiB;   // 2 GiB once the system has its share
        const auto tight = where(machine);
        expect(tight.size() == 1 && tight[0].first == lm::plan::Tier::ssd, "in storage on a machine whose memory cannot hold it");
    });
}};

const Scenario nanoPlacement{"Placement of Mistral 5 Nano", [] {
    given("the parameters of Mistral 5 Nano and the machines the planner knows", [&] {
        then("the architecture is detected and the planner places every expert once, within the budgets", [&] {
            const auto info = nano();
            const auto& a   = info.architecture;
            expect(a.family == lm::model::Family::nemochonk, "nemochonk detected");
            expect(a.layers == 40 && a.moeLayers == 28 && a.expertsPerLayer == 512 && a.expertsPerToken == 10, "nemochonk geometry");
            expect(info.weights.expertCount == 14336, "expert count");
            expect(info.weights.bytesPerExpert == 4096ULL * 768 + 4096ULL * 768 / 16, "bytes per expert");
            for (const auto& machine : lm::plan::presets()) {
                const auto plan = lm::plan::place(info, machine);
                expect(plan.expertsVram + plan.expertsRam + plan.expertsSsd == info.weights.expertCount, "every expert is placed once");
                expect(std::fabs(plan.hitVram + plan.hitRam + plan.hitSsd - 1.0) < 1e-9, "hit shares sum to one");
                expect(plan.vramBytes <= plan.vramBudget || machine.unified, "VRAM budget respected");
                expect(machine.unified ? plan.vramBytes + plan.ramBytes <= plan.ramBudget : plan.ramBytes <= plan.ramBudget, "RAM budget respected");
                expect(plan.tokensPerSecond > 0, "speed estimated");
                expect(machine.expertGBps > 0, "the machine says how fast its processor computes experts");
            }
            for (const auto& machine : lm::plan::presets()) {
                const auto placed = lm::plan::place(info, machine);
                expect(!placed.drafter || lm::expertcache::coverAll(placed.deviceArenaBytes / info.weights.bytesPerExpert, placed.expertsVram, info.weights.expertCount),
                       "no drafter beside a GPU that has not every expert in its memory or in an arena");
            }
            {
                constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
                lm::plan::Machine       cpu;
                cpu.ramGBps = 30, cpu.ssdGBps = 3;
                cpu.ramBytes = 96 * GiB;
                const auto roomy = lm::plan::place(info, cpu);
                expect(roomy.drafter && roomy.expertsSsd == 0, "a CPU with every expert in memory loads the drafter");
                expect(!lm::plan::place(info, cpu, {.drafter = false}).drafter, "a request may leave it out");
                cpu.ramBytes = 48 * GiB;
                const auto tight = lm::plan::place(info, cpu);
                expect(!tight.drafter && tight.expertsSsd > 0, "a machine that streams experts does not");
            }
            const auto presets = lm::plan::presets();
            expect(lm::plan::place(info, presets[1]).tokensPerSecond > lm::plan::place(info, presets[0]).tokensPerSecond, "32 GiB card beats 16 GiB card");
            expect(lm::plan::place(info, presets[2]).expertsSsd > 0, "a 16 GiB machine streams experts from the SSD");
        });
    });
}};

const Scenario deviceDrafter{"A plan loads the drafter beside a card that reads every expert in an arena", [] {
    given("Mistral 5 Nano, a 32 GiB card and 80 GiB of memory available", [] {
        then("the drafter is on the card, and nowhere the card would judge its tokens one layer at a time", [] {
            constexpr std::uint64_t GiB  = std::uint64_t{1} << 30;
            const auto              info = nano();
            lm::plan::Machine       machine;
            machine.hasGpu = true, machine.vramBytes = 32 * GiB, machine.ramBytes = 80 * GiB;
            machine.ramGBps = 40, machine.gpuGBps = 150, machine.ssdGBps = 3, machine.expertGBps = 6, machine.pcieGBps = 22;
            const auto with = lm::plan::place(info, machine), without = lm::plan::place(info, machine, {.drafter = false});
            expect(with.drafter && with.deviceArenaBytes > 0 && with.vramBytes <= with.vramBudget, "loaded, within the memory of the card");
            expect(with.expertsVram < without.expertsVram, "it takes the room of some experts");
            expect(with.tokensPerSecond > without.tokensPerSecond, "and the plan expects more speed");
            expect(!without.drafter, "a request may leave it out");
            expect(!lm::plan::place(info, machine, {.deviceDrafts = false}).drafter, "not with an API that has no program for it");
            lm::plan::Request request;
            lm::settings::Values values;
            values.set("deviceApi", "hip");
            lm::plan::apply(values, request);
            expect(!request.deviceDrafts, "which HIP is");
            const auto drafts = [&](const char* id, const lm::Json& value) {
                lm::settings::Values one;
                one.set(id, value);
                lm::plan::Request asked;
                lm::plan::apply(one, asked);
                return lm::plan::place(info, machine, asked).drafter;
            };
            expect(!drafts("devicePrograms", false) && !drafts("integerExperts", true) && !drafts("missingExperts", "processor"), "nor with the settings a load refuses it for");
            expect(!drafts("expertRamGiB", 10) && drafts("expertRamGiB", 60), "nor with an arena too small for every expert");
            auto slow     = machine;
            slow.pcieGBps = 5;
            expect(!lm::plan::place(info, slow).drafter, "not behind a link slower than the processor");
            auto tight     = machine;
            tight.ramBytes = 52 * GiB;
            expect(!lm::plan::place(info, tight).drafter, "not when the arena lacks many experts");
            auto small      = machine;
            small.vramBytes = 12 * GiB;
            expect(!lm::plan::place(info, small).drafter, "not on a card with little room for the experts");
            auto shared    = machine;
            shared.unified = true;
            expect(!lm::plan::place(info, shared).drafter, "not on a unified memory");
        });
    });
}};

const Scenario matrixBlocks{"The last block of matrices on a card is no larger than what is left to add", [] {
    given("blocks of 1 GiB, and matrices of 1.5 GiB announced", [] {
        then("the first block is whole, and the second holds what is left and the data of the programs", [] {
            constexpr std::uint64_t  GiB = std::uint64_t{1} << 30, besides = lm::compute::MatrixRoom::besides;
            lm::compute::MatrixRoom  silent, room{GiB + GiB / 2};
            silent.add(4 * GiB);
            expect(silent.block(GiB) == GiB, "whole blocks when nothing was announced");
            expect(room.block(GiB) == GiB, "a whole block first");
            room.add(GiB);
            expect(room.block(GiB) == GiB / 2 + besides, "then what is left");
            room.add(GiB);
            expect(room.block(GiB) == besides, "more than announced may be added");
        });
    });
}};

const Scenario deviceArena{"A plan gives the card an arena where it reads the experts it lacks, when the memory and the link allow it", [] {
    given("Mistral 5 Nano and a 32 GiB card beside a processor that computes experts at 6 GB/s", [] {
        then("the arena holds every expert, or those the card lacks, or is not asked for", [] {
            constexpr std::uint64_t GiB  = std::uint64_t{1} << 30;
            const auto              info = nano();
            const std::uint64_t     every = std::uint64_t{info.weights.expertCount} * info.weights.bytesPerExpert;
            lm::plan::Machine       machine;
            machine.hasGpu = true, machine.vramBytes = 32 * GiB, machine.ramBytes = 80 * GiB;
            machine.ramGBps = 40, machine.gpuGBps = 150, machine.ssdGBps = 3, machine.expertGBps = 6, machine.pcieGBps = 22;
            const auto roomy = lm::plan::place(info, machine);
            expect(roomy.expertsSsd == 0 && roomy.deviceArenaBytes >= every && roomy.deviceArenaBytes < every + GiB, "every expert, with 80 GiB available");
            expect(roomy.fits && roomy.ramBytes >= roomy.deviceArenaBytes && roomy.ramBytes + machine.ramBytes / 4 <= machine.ramBytes, "counted in the plan, a quarter of the memory left");
            auto slow     = machine;
            slow.pcieGBps = 5;
            const auto link = lm::plan::place(info, slow);
            expect(link.deviceArenaBytes == 0 && link.tokensPerSecond < roomy.tokensPerSecond, "none behind a link slower than the processor");
            auto bounded        = machine;
            bounded.sharedBytes = lm::hw::sharedRoom(46 * GiB, GiB / 8);   // half of 92 GiB, as amdgpu allows by default
            const auto reached  = lm::plan::place(info, bounded);
            expect(reached.deviceArenaBytes > 39 * GiB && reached.deviceArenaBytes <= bounded.sharedBytes, "no more than what the driver lets the card reach, less a margin");
            expect(reached.drafter, "with the drafter: the card holds the few experts that the arena lacks");
            bounded.sharedBytes = 32 * GiB;
            expect(lm::plan::place(info, bounded).drafter, "nor when it lacks half as many as the card holds");
            bounded.sharedBytes = 26 * GiB;
            expect(!lm::plan::place(info, bounded).drafter && lm::plan::place(info, bounded).deviceArenaBytes > 0, "but not when it lacks nearly as many as the card holds");
            expect(reached.expertsSsd == 0 && reached.notes.size() == roomy.notes.size() + 1, "which the plan says");
            bounded.sharedBytes = 8 * GiB;
            expect(lm::plan::place(info, bounded).deviceArenaBytes == 0, "none when it would lack experts that the card does not hold");
            bounded.sharedBytes = lm::hw::sharedRoom(64 * GiB, 0);
            expect(lm::plan::place(info, bounded).drafter && lm::plan::place(info, bounded).deviceArenaBytes >= every, "every expert and the drafter where the limit is higher");
            expect(lm::hw::sharedRoom(0, 0) == UINT64_MAX && lm::hw::sharedRoom(16 * GiB, GiB) == 11 * GiB && lm::hw::sharedRoom(8 * GiB, 5 * GiB) == 0, "the margin is an eighth, 4 GiB at least");
            machine.ramBytes = 52 * GiB;
            const auto tight = lm::plan::place(info, machine);
            expect(tight.expertsSsd == 0 && tight.deviceArenaBytes > std::uint64_t{tight.expertsRam} * info.weights.bytesPerExpert && tight.deviceArenaBytes < every, "those the card lacks, with 52 GiB");
            machine.ramBytes = 34 * GiB;
            expect(lm::plan::place(info, machine).deviceArenaBytes == 0, "none when it would leave less than a quarter");
            machine.ramBytes = 80 * GiB, machine.unified = true;
            expect(lm::plan::place(info, machine).deviceArenaBytes == 0, "none on a unified memory");
            machine.unified = false, machine.hasGpu = false;
            expect(lm::plan::place(info, machine).deviceArenaBytes == 0, "and none without a card");
        });
    });
}};

const Scenario expertComputeRate{"The planner counts the time the processor takes to compute experts", [] {
    given("a 16 GiB card beside a processor that computes experts much slower than its memory delivers them", [&] {
        then("the estimate follows the expert rate, never faster than the memory, and a probe measures it", [&] {
            constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
            const auto              info = nano();
            lm::plan::Machine       machine;
            machine.hasGpu = true, machine.vramBytes = 16 * GiB, machine.ramBytes = 16 * GiB;
            machine.ramGBps = 24, machine.gpuGBps = 65, machine.ssdGBps = 1.5;
            const auto memoryBound = lm::plan::place(info, machine);
            machine.expertGBps     = 2;
            const auto computeBound = lm::plan::place(info, machine);
            expect(computeBound.tokensPerSecond < memoryBound.tokensPerSecond, "computing experts takes time");
            expect(computeBound.bytesPerTokenRam == memoryBound.bytesPerTokenRam, "the same bytes are read");
            machine.expertGBps = 500;
            expect(lm::plan::place(info, machine).tokensPerSecond == memoryBound.tokensPerSecond, "the memory bounds the rate");

            lm::hw::Inventory inventory;
            inventory.cpu.physicalCores     = 6;
            inventory.memory.availableBytes = 12 * GiB;
            const lm::hw::Sample now;
            const auto cautious = lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json(), lm::Json());
            expect(cautious.expertGBps == 3.0, "half a gigabyte per second and per core until it is measured");
            const auto measured = lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json(), lm::Json::object().set("GBps", 2.5));
            expect(measured.expertGBps == 2.5, "the probe's figure");
            const auto probe = lm::hw::benchExperts();
            expect(probe.GBps > 0 && probe.threads > 0, "the probe computes experts");
        });
    });
}};

const Scenario unifiedRoundedTrunk{"On a unified memory the plan counts the trunk as the device rounds it", [] {
    given("an Apple-like machine, and a trunk and a head of which most is in BF16", [&] {
        constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
        auto                    info = nano();
        info.weights.trunkRoundableBytes = info.weights.trunkCompactBytes / 2;
        info.weights.headRoundableBytes  = info.weights.headBytes;
        const std::uint64_t whole = info.weights.trunkCompactBytes + info.weights.headBytes, roundable = info.weights.trunkRoundableBytes + info.weights.headRoundableBytes;
        lm::plan::Machine   machine;
        machine.hasGpu = true, machine.unified = true, machine.vramBytes = machine.ramBytes = 64 * GiB;
        machine.ramGBps = 75, machine.gpuGBps = 110, machine.ssdGBps = 3, machine.expertGBps = 5;
        const auto matrices = [](const lm::plan::Plan& plan) {
            std::uint64_t bytes = 0;
            for (const auto& a : plan.allocations)
                if (a.tier == lm::plan::Tier::vram && (a.what.starts_with("Tronc") || a.what.starts_with("Tête de sortie"))) bytes += a.bytes;
            return bytes;
        };
        then("each matrix takes its codes and a byte of scale for 32 weights, or what the model stores when nothing rounds it", [&] {
            const auto held = [&](unsigned bits) { return matrices(lm::plan::place(info, machine, {.deviceTrunkBits = bits})); };
            expect(held(0) == whole, "as stored");
            expect(held(8) == whole - roundable + roundable / 2 + roundable / 64, "on eight bits");
            expect(held(6) == whole - roundable + roundable / 2 * 6 / 8 + roundable / 64, "on six");
            auto discrete = machine;
            discrete.unified = false;
            expect(matrices(lm::plan::place(info, discrete, {.deviceTrunkBits = 8})) == whole, "a card with its own memory is counted as before");
        });
        then("where the trunk lacks room, the reserve of the system and the arena shrink for it, and the budget is kept", [&] {
            machine.vramBytes = machine.ramBytes = 6 * GiB;
            const auto stored = lm::plan::place(info, machine, {.deviceTrunkBits = 0}), tight = lm::plan::place(info, machine, {.deviceTrunkBits = 6});
            expect(!stored.fits && tight.fits, "only the rounded trunk fits");
            expect(!tight.embeddingsHeld && tight.expertsRam > 0, "beside a small arena, the table of embeddings in its file");
            expect(tight.vramBytes + tight.ramBytes <= tight.ramBudget, "within what the plan may use");
            expect(tight.ramBudget <= machine.ramBytes - GiB / 2, "half a GiB at least is left to the system");
            expect(tight.tokensPerSecond > stored.tokensPerSecond, "and it is said to be faster");
            const auto limited = lm::plan::place(info, machine, {.vramLimitBytes = GiB, .deviceTrunkBits = 6});
            expect(limited.vramBytes <= GiB && limited.vramBudget <= GiB, "a limit of the caller is kept");
            machine.vramBytes = machine.ramBytes = GiB;
            const auto none = lm::plan::place(info, machine, {.deviceTrunkBits = 6});
            expect(!none.fits && none.vramBytes + none.ramBytes <= std::max(none.ramBudget, none.ramBytes), "a machine with nothing left is said not to fit");
        });
        then("the settings say what the device will round", [&] {
            const auto bits = [](const char* values) {
                lm::plan::Request request;
                lm::settings::Values chosen;
                const auto json = lm::Json::parse(values);
                for (const char* id : {"deviceApi", "wholeTrunk", "sixBitTrunk"})
                    if (!json[id].isNull()) chosen.set(id, json[id]);
                lm::plan::apply(chosen, request);
                return request.deviceTrunkBits;
            };
            expect(bits("{}") == 8 && bits(R"({"sixBitTrunk":"on"})") == 6, "eight bits unless six are asked for");
            expect(bits(R"({"wholeTrunk":false,"sixBitTrunk":"on"})") == 0 && bits(R"({"deviceApi":"metal"})") == 8 && bits(R"({"deviceApi":"cuda"})") == 8 && bits(R"({"deviceApi":"hip"})") == 0, "none without the setting, nor through an API without these products");
        });
    });
}};

const Scenario unifiedPartialTrunk{"On a unified memory a trunk too large for it still goes to the device as far as it fits", [] {
    given("an Apple-like machine whose available memory is smaller than the trunk and head of Mistral 5 Nano", [&] {
        then("the device takes what fits beside a small expert arena, within the budget the engine is given", [&] {
            constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
            const auto              info = nano();
            lm::plan::Machine       machine;
            machine.hasGpu = true, machine.unified = true, machine.vramBytes = 8 * GiB, machine.ramBytes = 8 * GiB;
            machine.ramGBps = 75, machine.gpuGBps = 110, machine.ssdGBps = 3, machine.expertGBps = 5;
            const auto plan  = lm::plan::place(info, machine);
            const auto arena = std::uint64_t{plan.expertsRam} * info.weights.bytesPerExpert;
            std::uint64_t device = 0;
            for (const auto& a : plan.allocations)
                if (a.tier == lm::plan::Tier::vram) device += a.bytes;
            expect(!plan.fits, "the trunk as a whole does not fit");
            expect(device > 2 * GiB, "most of what is left goes to the device");
            expect(arena <= GiB && plan.expertsRam > 0, "the arena is kept small");
            // What the application gives the engine is the budget less the host's share (deviceLimit in Api.cpp).
            expect(!plan.embeddingsHeld && device + arena <= plan.ramBudget, "the engine's cap holds the planned part, and the table of embeddings stays in its file");
            expect(plan.bytesPerTokenVram > 0, "and it is read from the device");

            // With room for the whole trunk, the arena still comes before the device's cache of experts.
            machine.vramBytes = machine.ramBytes = 16 * GiB;
            const auto roomy = lm::plan::place(info, machine);
            expect(roomy.expertsSsd > 0 && roomy.expertsVram > 0, "experts on the device and on the SSD");
            expect((std::uint64_t{roomy.expertsRam} + 1) * info.weights.bytesPerExpert > GiB, "beside an arena of 1 GiB");
            const auto capped = lm::plan::place(info, machine, {.vramLimitBytes = roomy.vramBytes});
            expect(capped.expertsVram == roomy.expertsVram, "a device limit that the pool exceeds does not pay for the arena");

            machine.vramBytes = machine.ramBytes = 8 * GiB;
            const auto limited = lm::plan::place(info, machine, {.vramLimitBytes = GiB});
            expect(limited.vramBytes <= GiB, "a limit of the caller is kept");
        });
    });
}};

const Scenario integratedGpuMemory{"Memory of an integrated GPU", [] {
    given("an integrated GPU, with unified memory or with a carve-out reserved by the firmware", [&] {
        then("the planner counts the carve-out as the memory of the GPU and the rest as shared", [&] {
            constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
            lm::hw::Inventory inventory;
            inventory.cpu.physicalCores     = 16;
            inventory.memory.totalBytes     = 32 * GiB;
            inventory.memory.availableBytes = 7 * GiB;
            lm::hw::Gpu gpu;
            gpu.name        = "Radeon 8060S";
            gpu.kind        = lm::hw::GpuKind::integrated;
            gpu.vulkanIndex = 0;
            gpu.vramTotalBytes   = 96 * GiB;   // Windows, 96 GiB set aside in the firmware
            gpu.sharedTotalBytes = 16 * GiB;
            inventory.gpus.push_back(gpu);
            const lm::hw::Sample now;
            const auto carveOut = lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json(), lm::Json());
            expect(!carveOut.unified && carveOut.vramBytes == 96 * GiB, "a firmware carve-out is the GPU's own memory");
            expect(lm::plan::place(nano(), carveOut).expertsVram > 0, "experts go to a firmware carve-out");
            inventory.gpus[0].vramTotalBytes   = 512 << 20;   // Linux, small carve-out and a large GTT
            inventory.gpus[0].sharedTotalBytes = 24 * GiB;
            const auto unified = lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json(), lm::Json());
            expect(unified.unified && unified.vramBytes == 7 * GiB, "a small carve-out with a large GTT is unified memory");
            inventory.gpus[0].vramTotalBytes   = 16 * GiB;   // one device-local heap that is part of the system memory
            inventory.gpus[0].sharedTotalBytes = 0;
            const auto single = lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json(), lm::Json());
            expect(single.unified && single.vramBytes == 7 * GiB, "a single device-local heap inside the system memory is unified memory");
        });
    });
}};

const Scenario pcieLinks{"The PCIe links of the discrete adapters and of the NVMe disks are read", [] {
    given("the inventory of this machine", [&] {
        then("each discrete adapter has a link of a PCIe speed and width, and an NVMe link is whole or absent", [&] {
            const auto inventory = lm::hw::probe();
            const auto isSpeed   = [](double gts) { return gts == 2.5 || gts == 5 || gts == 8 || gts == 16 || gts == 32 || gts == 64; };
            const auto isWidth   = [](unsigned width) { return width >= 1 && width <= 32; };
            // A virtual disk may show as NVMe and have no link to report.
            for (const auto& disk : inventory.disks)
                if (disk.linkWidth != 0 || disk.linkSpeedGTs != 0) expect(isSpeed(disk.linkSpeedGTs) && isWidth(disk.linkWidth), "the link of an NVMe disk");
            int adapters = 0;
            for (const auto& gpu : inventory.gpus) {
#if defined(__APPLE__)
                (void)gpu;   // macOS does not tell
#else
                if (gpu.kind != lm::hw::GpuKind::discrete || gpu.pciAddress.empty()) continue;
                if (gpu.linkSpeedGTs == 0 && gpu.linkWidth == 0) continue;   // a virtual machine may not tell
                ++adapters;
                std::printf("%s: PCIe %g GT/s x%u (now %g GT/s x%u)\n", gpu.name.c_str(), gpu.linkMaxSpeedGTs, gpu.linkWidth, gpu.linkSpeedGTs, gpu.linkWidth);
                expect(isSpeed(gpu.linkSpeedGTs) && isSpeed(gpu.linkMaxSpeedGTs) && isWidth(gpu.linkWidth), "the link of a discrete adapter");
                expect(gpu.linkTheoreticalGBps > 0, "and the throughput it allows");
#endif
            }
            if (adapters == 0) skip("no discrete adapter whose PCIe link the system tells");
        });
    });
}};

const Scenario downloadSpace{"Space for a download", [] {
    given("a hub cache on one volume and a roomier volume elsewhere", [&] {
        then("the space a download needs is looked for on the volume of the cache, not on the roomiest one", [&] {
            constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
            lm::hw::Inventory inventory;
            lm::hw::Disk cache, other;
            cache.mountPoint = "C:\\";
            cache.freeBytes  = 100 * GiB;
            cache.holdsModelCache = true;
            other.mountPoint = "D:\\";
            other.freeBytes  = 900 * GiB;
            inventory.disks  = {other, cache};
            const lm::hw::Sample now;
            expect(lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json(), lm::Json()).ssdFreeBytes == 100 * GiB, "free space is the one of the cache volume");
            inventory.disks[1].freeBytes = 0;
            expect(lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json(), lm::Json()).ssdFreeBytes > 0, "a full cache volume is not an unknown one");
            inventory.disks[1].freeBytes = 100 * GiB;
            inventory.disks[1].holdsModelCache = false;
            expect(lm::plan::describe(inventory, now, lm::Json(), lm::Json(), lm::Json(), lm::Json()).ssdFreeBytes == 900 * GiB, "without a cache volume, the roomiest one");
        });
    });
}};

const Scenario conversationResume{"Resuming a conversation", [] {
    given("the tokens a state has read and the checkpoint it keeps", [&] {
        then("the new prompt resumes from the longest prefix the state still holds", [&] {
            using Ids         = std::vector<std::int32_t>;
            const auto resume = [](const Ids& fed, std::size_t checkpoint, const Ids& prompt) { return lm::engine::resumePoint(fed, checkpoint, prompt); };
            expect(resume({}, 0, {1, 2, 3}) == 0, "resume: nothing was fed");
            expect(resume({1, 2, 3, 4}, 2, {1, 2, 3, 4, 5}) == 4, "resume: the prompt extends the live state");
            expect(resume({1, 2, 3, 90, 91, 4}, 2, {1, 2, 3, 4, 5}) == 2, "resume: dropped reasoning goes back to the checkpoint");
            expect(resume({1, 2, 3, 4}, 2, {1, 2, 3}) == 2, "resume: the same prompt again feeds its last token");
            expect(resume({1, 2, 3}, 0, {1, 2, 3}) == 0, "resume: no logits are kept for a prompt already read");
            expect(resume({1, 2, 3, 4}, 3, {1, 2, 9, 4, 5}) == 0, "resume: a change before the checkpoint starts over");
            expect(resume({1, 2}, 1, {7, 8, 9}) == 0, "resume: another conversation starts over");
            expect(resume({1, 2}, 1, {}) == 0, "resume: empty prompt");
        });
    });
}};

}   // namespace

const Scenario utf8Names{"A file whose name has accents is opened from that name written in UTF-8", [] {
    given("a file the system created under an accented name, as a user folder or a model directory may have", [&] {
        const auto path = std::filesystem::temp_directory_path() / u8"localmind-été-Ωmega.bin";
        std::ofstream(path, std::ios::binary) << "x";
        then("its UTF-8 name, as the interface and the command line give it, opens it", [&] {
            const auto name = path.u8string();
            expect(lm::io::DirectFile(std::string(name.begin(), name.end()), false).valid(), "the file opens from its UTF-8 name");
        });
        std::filesystem::remove(path);
    });
}};

const Scenario liveSample{"A live sample gives the load of each processor, the cached memory and the activity of the disks", [] {
    given("a sampler of this machine, a moment after its first sample", [&] {
        then("the loads are percentages, one per processor, and the rates of the disks are never negative", [&] {
#if defined(__APPLE__)
            skip("macOS gives no load per processor yet");
#else
            const auto      inventory = lm::hw::probe();
            lm::hw::Sampler sampler(inventory);
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            const auto sample = sampler.sample();
            expect(!sample.corePercent.empty(), "one load per processor");
            for (const double percent : sample.corePercent) expect(percent >= 0 && percent <= 100, "a load is a percentage");
            expect(sample.memoryCachedBytes > 0, "the memory of the file cache");
            for (const auto& disk : sample.disks)
                expect(disk.readBytesPerSecond >= 0 && disk.writeBytesPerSecond >= 0 && disk.busyPercent >= 0 && disk.busyPercent <= 100, "the activity of a disk");
            std::printf("%zu processors, %zu disks sampled\n", sample.corePercent.size(), sample.disks.size());
#endif
        });
    });
}};
