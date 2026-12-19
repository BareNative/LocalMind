// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — tests
// Role: What the test files share: expect(), the parameters of Mistral 5 Nano and a SHA-256.
// Thread: any (inline helpers) | Alloc: heap
// LLM: expect() puts the message of a check in the failure report next to the line of the call

#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <source_location>
#include <string>

#include <webfront/testing/bdd/Core.hpp>

import lm.json;
import lm.model;

/// A check that says what it checks: the message is part of the failure report, next to the line of the call.
inline void expect(bool condition, const char* what, std::source_location where = std::source_location::current()) {
    const auto context = webfront::bdd::info(what);
    webfront::bdd::check(condition, where);
}

inline constexpr const char* nanoParameters = R"({"dim":3072,"n_layers":72,"vocab_size":262144,"max_position_embeddings":1048576,"tied_embeddings":false,
 "moe":{"num_experts":512,"num_experts_per_tok":10,"num_shared_experts":1,"expert_hidden_dim":4096,"expert_latent_dim":768},
 "vision_encoder":{"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":30},
 "mtp":{"n_layers":1,"depth":3},"gdp":{"n_qk_heads":24},
 "hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"})";

inline lm::model::ModelInfo nano() {
    lm::model::ModelInfo info;
    info.repository   = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
    info.parameters   = lm::Json::parse(nanoParameters);
    info.files        = {{"consolidated-00001-of-00001.safetensors", 63283851710ULL}, {"params.json", 3908}};
    info.architecture = lm::model::detectArchitecture(info.parameters, info.files);
    info.weights      = lm::model::estimate(info.architecture, info.parameters, info.files);
    info.complete     = true;
    return info;
}

/// SHA-256 of a text (FIPS 180-4), to tell which tekken.json the reference ids were made from.
inline std::string sha256(const std::string& message) {
    static const std::uint32_t k[64] = {0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74,
        0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70,
        0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f,
        0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    std::uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string   data = message;
    data += '\x80';
    while (data.size() % 64 != 56) data += '\0';
    const std::uint64_t bits = static_cast<std::uint64_t>(message.size()) * 8;
    for (int i = 7; i >= 0; --i) data += static_cast<char>(bits >> (8 * i) & 0xFF);
    const auto rotate = [](std::uint32_t x, int n) { return x >> n | x << (32 - n); };
    for (std::size_t block = 0; block < data.size(); block += 64) {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = static_cast<std::uint32_t>(static_cast<unsigned char>(data[block + 4 * i])) << 24 | static_cast<std::uint32_t>(static_cast<unsigned char>(data[block + 4 * i + 1])) << 16 |
                   static_cast<std::uint32_t>(static_cast<unsigned char>(data[block + 4 * i + 2])) << 8 | static_cast<unsigned char>(data[block + 4 * i + 3]);
        for (int i = 16; i < 64; ++i)
            w[i] = w[i - 16] + (rotate(w[i - 15], 7) ^ rotate(w[i - 15], 18) ^ w[i - 15] >> 3) + w[i - 7] + (rotate(w[i - 2], 17) ^ rotate(w[i - 2], 19) ^ w[i - 2] >> 10);
        std::uint32_t v[8];
        std::copy(h, h + 8, v);
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t t1 = v[7] + (rotate(v[4], 6) ^ rotate(v[4], 11) ^ rotate(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
            const std::uint32_t t2 = (rotate(v[0], 2) ^ rotate(v[0], 13) ^ rotate(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            std::copy_backward(v, v + 7, v + 8);
            v[4] += t1;
            v[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    }
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
    return out;
}
