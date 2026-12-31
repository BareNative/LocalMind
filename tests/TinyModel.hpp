// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: A NemoChonk checkpoint (trunk and drafter) of a few hundred KiB with random weights, written to a temporary directory, so that the engine is tested without the 59 GiB model.
// Thread: any (each instance owns its directory) | Alloc: heap
// LLM: The shapes must keep what the engine requires: scaled matrices and experts a multiple of 32 wide, widths a multiple of 8 for the GPU

#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

import lm.model;

namespace tiny {

/// Special tokens of the tiny tokeniser, at their ids; the 256 byte tokens follow.
inline constexpr const char* specials[] = {"<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[THINK]",
                                           "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "<pad>"};

/// The specials of a tokeniser that sees images, after the others: the byte tokens follow them.
inline constexpr const char* imageSpecials[] = {"[IMG]", "[IMG_BREAK]", "[IMG_END]", "<pad1>", "<pad2>", "<pad3>", "<pad4>", "<pad5>"};
inline constexpr std::size_t visionVocabulary = 280;

struct Shape {
    std::size_t dim = 64, vocabulary = 272;
    std::size_t gdpHeads = 2, keyDim = 8, valueDim = 8, updates = 3;
    std::size_t queryHeads = 2, headDim = 32, topK = 8, indexHeads = 2, indexDim = 16;
    std::size_t maxPositions = 8192;   // more than a prompt takes in one block
    std::size_t experts = 8, expertsPerToken = 2, latent = 32, hidden = 64, denseHidden = 96;
    /// Two blocks of each mixer, with a dense feed-forward and a mixture of experts behind each kind.
    std::string pattern = "M-*EME*-";
    bool        scattered = false;   // another tensor between the two matrices of each expert
    bool        variedScales = false;   // a scale drawn for each block of the scaled matrices, instead of one for all
    bool        fewLevels = false;   // BF16 values that whole numbers on six bits hold: -31 to 31 times a step, each block of 32 reaching 31 (LoadOptions::sixBitTrunk)
    bool        coarse = false;   // BF16 values with few digits, that whole numbers on one byte hold too (LoadOptions::wholeTrunk)
    /// A vision tower of one layer, and a tokeniser that cuts images into patches of 2 pixels merged two by two, 16 pixels at
    /// most. The vocabulary must then be `visionVocabulary`.
    bool        vision = false;
    /// Bytes the data of the tensors is moved off a multiple of 8 in the file.
    std::size_t misalignment = 0;
};

class Checkpoint {
public:
    explicit Checkpoint(Shape shape = {}, std::uint32_t seed = 1) : s(shape), random(seed) {
        std::mt19937 names(std::random_device{}());
        for (int attempt = 0; attempt < 16; ++attempt) {
            directory = std::filesystem::temp_directory_path() / ("localmind-tiny-" + std::to_string(names()));
            if (std::filesystem::create_directory(directory)) break;
        }
        writeTokenizer();
        writeParameters();
        writeWeights();
    }
    ~Checkpoint() {
        std::error_code ignored;
        std::filesystem::remove_all(directory, ignored);
    }
    Checkpoint(const Checkpoint&)            = delete;
    Checkpoint& operator=(const Checkpoint&) = delete;

    lm::model::ModelInfo info() const { return lm::model::inspectDirectory(directory.string(), "test/tiny-nemochonk"); }

    Shape                 s;
    std::filesystem::path directory;

private:
    static std::string base64(const std::string& in) {
        static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string           out;
        std::uint32_t         buffer = 0;
        int                   bits   = 0;
        for (const unsigned char c : in) {
            buffer = buffer << 8 | c;
            bits += 8;
            while (bits >= 6) {
                bits -= 6;
                out += alphabet[buffer >> bits & 63];
            }
        }
        if (bits > 0) out += alphabet[buffer << (6 - bits) & 63];
        while (out.size() % 4 != 0) out += '=';
        return out;
    }

    static void save(const std::filesystem::path& path, const std::string& content) {
        std::ofstream out(path, std::ios::binary);
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        if (!out) throw std::runtime_error("cannot write " + path.string());
    }

    void writeTokenizer() {
        std::string special, vocabulary;
        std::vector<const char*> names(std::begin(specials), std::end(specials));
        if (s.vision) names.insert(names.end(), std::begin(imageSpecials), std::end(imageSpecials));
        const auto count = names.size();
        for (std::size_t i = 0; i < count; ++i)
            special += std::string(i ? "," : "") + "{\"rank\":" + std::to_string(i) + ",\"token_str\":\"" + names[i] + "\"}";
        for (int byte = 0; byte < 256; ++byte) vocabulary += std::string(byte ? "," : "") + "{\"token_bytes\":\"" + base64(std::string(1, static_cast<char>(byte))) + "\"}";
        save(directory / "tekken.json", "{\"config\":{\"version\":\"v15\",\"default_num_special_tokens\":" + std::to_string(count) + ",\"default_vocab_size\":" + std::to_string(count + 256) +
                                            "}," + (s.vision ? "\"image\":{\"image_patch_size\":2,\"spatial_merge_size\":2,\"max_image_size\":16}," : "") + "\"special_tokens\":[" + special +
                                            "],\"vocab\":[" + vocabulary + "]}");
    }

    void writeParameters() {
        const auto n = [](std::size_t v) { return std::to_string(v); };
        save(directory / "params.json",
             std::string("{") +
                 (s.vision ? "\"vision_encoder\":{\"patch_size\":2,\"spatial_merge_size\":2,\"hidden_size\":32,\"intermediate_size\":48,\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_channels\":3,"
                             "\"rope_theta\":10000.0,\"mm_projector_id\":\"patch_merge\",\"adapter_bias\":false,\"add_pre_mm_projector_layer_norm\":true,\"projector_gelu_tanh_approximate\":true},"
                           : "") +
                 "\"dim\":" + n(s.dim) + ",\"vocab_size\":" + n(s.vocabulary) + ",\"norm_eps\":1e-05,\"max_position_embeddings\":" + n(s.maxPositions) + ",\"n_heads\":" + n(s.queryHeads) + ",\"n_kv_heads\":1,\"head_dim\":" + n(s.headDim) +
                 ",\"dsa\":{\"topk\":" + n(s.topK) + ",\"n_heads\":" + n(s.indexHeads) + ",\"head_dim\":" + n(s.indexDim) + ",\"norm_eps\":1e-06}" +
                 ",\"moe\":{\"num_experts\":" + n(s.experts) + ",\"num_experts_per_tok\":" + n(s.expertsPerToken) + ",\"num_shared_experts\":1,\"expert_latent_dim\":" + n(s.latent) + ",\"expert_hidden_dim\":" + n(s.hidden) +
                 ",\"routed_scale\":1.5,\"router_bias_space\":\"score\"}" +
                 ",\"gdp\":{\"n_qk_heads\":" + n(s.gdpHeads) + ",\"qk_head_dim\":" + n(s.keyDim) + ",\"v_head_dim\":" + n(s.valueDim) + ",\"num_householder\":" + n(s.updates) + ",\"conv_kernel_size\":4,\"output_gate\":\"mamba2\"}" +
                 ",\"residual\":{\"wide_residual\":{\"num_residuals\":3,\"retention\":{\"max_forget\":0.1}}},\"squared_relu_tanh_clamp_scale\":16.0,\"ffn_type\":\"squared_relu\",\"hybrid_layer_pattern\":\"" + s.pattern + "\"" +
                 ",\"mtp\":{\"n_layers\":1,\"depth\":3,\"dsa\":{\"topk\":" + n(s.topK) + ",\"n_heads\":" + n(s.indexHeads) + ",\"head_dim\":" + n(s.indexDim) + ",\"fp8_kv_cache\":false}}}");
    }

    // --- Tensors -----------------------------------------------------------------------------------------------------

    void add(const std::string& name, const char* type, const std::vector<std::size_t>& shape, const void* values, std::size_t bytes) {
        std::string dimensions;
        for (const auto d : shape) dimensions += (dimensions.empty() ? "" : ",") + std::to_string(d);
        header += std::string(header.empty() ? "" : ",") + "\"" + name + "\":{\"dtype\":\"" + type + "\",\"shape\":[" + dimensions + "],\"data_offsets\":[" + std::to_string(data.size()) + "," +
                  std::to_string(data.size() + bytes) + "]}";
        data.append(static_cast<const char*>(values), bytes);
    }
    static std::size_t elements(const std::vector<std::size_t>& shape) {
        std::size_t n = 1;
        for (const auto d : shape) n *= d;
        return n;
    }
    /// BF16 values drawn from centre +- spread.
    void half(const std::string& name, const std::vector<std::size_t>& shape, float spread, float centre = 0) {
        std::uniform_real_distribution<float> draw(centre - spread, centre + spread);
        std::vector<std::uint16_t>            values(elements(shape));
        const float step = std::ldexp(1.0F, std::ilogb(std::fabs(centre) + spread) - 5);   // the draws are at most 64 of them
        for (auto& v : values) {
            const float drawn = draw(random);
            v                 = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(s.coarse ? std::nearbyint(drawn / step) * step : drawn) >> 16);
        }
        if (s.fewLevels)
            for (std::size_t i = 0; i < values.size(); ++i) {
                const float unit = std::ldexp(1.0F, std::ilogb(std::fabs(centre) + spread) - 5);
                values[i]        = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(i % 32 == 0 ? 31 * unit : std::clamp(std::nearbyint(draw(random) / unit), -31.0F, 31.0F) * unit) >> 16);
            }
        add(name, "BF16", shape, values.data(), values.size() * 2);
    }
    void full(const std::string& name, const std::vector<std::size_t>& shape, float spread, float centre = 0) {
        std::uniform_real_distribution<float> draw(centre - spread, centre + spread);
        std::vector<float>                    values(elements(shape));
        for (auto& v : values) v = draw(random);
        add(name, "F32", shape, values.data(), values.size() * 4);
    }
    /// A matrix of the trunk; `scaled` adds the FP8 block scales that make the engine quantise its input.
    void matrix(const std::string& prefix, std::size_t rows, std::size_t columns, float spread, bool scaled = false) {
        half(prefix + ".weight", {rows, columns}, spread);
        if (!scaled) return;
        std::vector<float> scales(rows * (columns / 32), 1.0F / 512.0F);
        if (s.variedScales)   // from a generator of their own: the weights are those of the checkpoint with one scale
            for (auto& scale : scales) scale = std::ldexp(1.0F, -11 + static_cast<int>(scaleRandom() % 5));
        add(prefix + ".qscale_weight", "F32", {rows, columns / 32}, scales.data(), scales.size() * 4);
    }
    void mxfp4(const std::string& prefix, std::size_t rows, std::size_t columns) {
        std::vector<std::uint8_t> codes(rows * columns / 2), scales(rows * columns / 32);
        for (auto& c : codes) c = static_cast<std::uint8_t>(random());
        for (auto& e : scales) e = static_cast<std::uint8_t>(122 + random() % 4);
        add(prefix + ".weight", "U8", {rows, columns / 2}, codes.data(), codes.size());
        add(prefix + ".weight_scale", "U8", {rows, columns / 32}, scales.data(), scales.size());
    }
    void connection(const std::string& prefix) {
        full(prefix + ".reader.read_logit", {3}, 1.0F);
        full(prefix + ".writer.write_logit", {3}, 1.0F);
        full(prefix + ".writer.discount.retention_logit", {3}, 1.0F, 4.0F);
    }

    void sparseAttention(const std::string& a) {
        matrix(a + ".wq", s.queryHeads * s.headDim, s.dim, 0.3F, true);
        matrix(a + ".wk", s.headDim, s.dim, 0.3F, true);
        matrix(a + ".wv", s.headDim, s.dim, 0.3F, true);
        matrix(a + ".wo", s.dim, s.queryHeads * s.headDim, 0.3F, true);
        matrix(a + ".indexer.wq_b", s.indexHeads * s.indexDim, s.dim, 0.3F, true);
        matrix(a + ".indexer.wk", s.indexDim, s.dim, 0.3F);
        matrix(a + ".indexer.weights_proj", s.indexHeads, s.dim, 0.3F);
        half(a + ".indexer.k_norm.weight", {s.indexDim}, 0.2F, 1.0F);
        half(a + ".indexer.k_norm.bias", {s.indexDim}, 0.1F);
        half(a + ".indexer.q_input_norm.weight", {s.dim}, 0.2F, 1.0F);
        half(a + ".indexer.q_input_norm.bias", {s.dim}, 0.1F);
    }

    void experts(const std::string& ffn) {
        matrix(ffn + ".shared_experts.w1", s.denseHidden, s.dim, 0.3F, true);
        matrix(ffn + ".shared_experts.w2", s.dim, s.denseHidden, 0.3F, true);
        matrix(ffn + ".gate", s.experts, s.dim, 0.5F);
        matrix(ffn + ".routed_expert_down_proj", s.latent, s.dim, 0.3F);
        matrix(ffn + ".routed_expert_up_proj", s.dim, s.latent, 0.3F);
        half(ffn + ".routed_expert_norm.weight", {s.latent}, 0.2F, 1.0F);
        full(ffn + ".router_biases", {s.experts}, 0.05F);
        for (std::size_t e = 0; e < s.experts; ++e) {
            mxfp4(ffn + ".experts." + std::to_string(e) + ".w1", s.hidden, s.latent);
            if (s.scattered) {   // constant, so that the weights drawn after it are those of the checkpoint in one piece
                const std::vector<std::uint16_t> gap(8, 0);
                add(ffn + ".experts." + std::to_string(e) + ".gap", "BF16", {8}, gap.data(), gap.size() * 2);
            }
            mxfp4(ffn + ".experts." + std::to_string(e) + ".w2", s.latent, s.hidden);
        }
    }

    /// The drafter of multi-token prediction: its own norms and input projection, a sparse attention block and its experts.
    void drafter() {
        half("mtp_norm_e.weight", {s.dim}, 0.2F, 1.0F);
        half("mtp_norm_h.weight", {s.dim}, 0.2F, 1.0F);
        half("mtp_norm.weight", {s.dim}, 0.2F, 1.0F);
        matrix("mtp_linear", s.dim, 2 * s.dim, 0.3F, true);
        const std::string layer = "mtp_layers.0";
        half(layer + ".attention_norm.weight", {s.dim}, 0.2F, 1.0F);
        half(layer + ".ffn_norm.weight", {s.dim}, 0.2F, 1.0F);
        sparseAttention(layer + ".attention");
        half(layer + ".shortcut_moe_pre_norm.weight", {s.dim}, 0.2F, 1.0F);
        experts(layer);
    }

    void tower() {
        const std::size_t dim = 32, hidden = 48;
        half("vision_encoder.patch_conv.weight", {dim, 3, 2, 2}, 0.5F);
        half("vision_encoder.ln_pre.weight", {dim}, 0.2F, 1.0F);
        const std::string layer = "vision_encoder.transformer.layers.0.";
        half(layer + "attention_norm.weight", {dim}, 0.2F, 1.0F);
        for (const char* name : {"wq", "wk", "wv", "wo"}) half(layer + "attention." + name + ".weight", {dim, dim}, 0.3F);
        half(layer + "ffn_norm.weight", {dim}, 0.2F, 1.0F);
        half(layer + "feed_forward.w1.weight", {hidden, dim}, 0.3F);
        half(layer + "feed_forward.w2.weight", {dim, hidden}, 0.3F);
        half(layer + "feed_forward.w3.weight", {hidden, dim}, 0.3F);
        half("pre_mm_projector_norm.weight", {dim}, 0.2F, 1.0F);
        half("patch_merger.merging_layer.weight", {dim, 4 * dim}, 0.2F);
        half("vision_language_adapter.w_in.weight", {s.dim, dim}, 0.5F);
        half("vision_language_adapter.w_out.weight", {s.dim, s.dim}, 0.5F);
    }

    void writeWeights() {
        half("tok_embeddings.weight", {s.vocabulary, s.dim}, 1.0F);
        half("norm.weight", {s.dim}, 0.2F, 1.0F);
        matrix("output", s.vocabulary, s.dim, 0.5F);
        full("wide_residual_readout.read_logit", {3}, 1.0F);

        std::size_t index = 0;
        for (std::size_t i = 0; i < s.pattern.size(); ++i, ++index) {
            const bool linear = s.pattern[i] == 'M';
            const auto layer  = "layers." + std::to_string(index);
            const auto a      = layer + ".attention";
            connection(layer + ".attention_connection");
            half(layer + ".attention_norm.weight", {s.dim}, 0.2F, 1.0F);
            if (linear) {
                const std::size_t q = s.gdpHeads * s.keyDim, k = q * s.updates, v = s.gdpHeads * s.valueDim * s.updates, out = s.gdpHeads * s.valueDim;
                matrix(a + ".wq", q, s.dim, 0.3F);
                matrix(a + ".wk", k, s.dim, 0.3F);
                matrix(a + ".wv", v, s.dim, 0.3F);
                matrix(a + ".wo_gate", out, s.dim, 0.3F);
                matrix(a + ".w_decay", s.gdpHeads, s.dim, 0.3F);
                matrix(a + ".w_beta", s.gdpHeads * s.updates, s.dim, 0.3F);
                matrix(a + ".wo", s.dim, out, 0.3F);
                half(a + ".q_conv1d.weight", {q, 4}, 0.5F);
                half(a + ".k_conv1d.weight", {k, 4}, 0.5F);
                half(a + ".v_conv1d.weight", {v, 4}, 0.5F);
                half(a + ".o_norm.weight", {out}, 0.2F, 1.0F);
                full(a + ".decay.A_log", {s.gdpHeads}, 0.5F, -1.0F);
                full(a + ".decay.dt_bias", {s.gdpHeads}, 0.5F);
            }
            else
                sparseAttention(a);
            if (i + 1 >= s.pattern.size() || (s.pattern[i + 1] != '-' && s.pattern[i + 1] != 'E')) continue;
            // Megatron naming: a dense feed-forward is a sublayer of its own, a mixture of experts is stored under its mixer.
            const bool dense = s.pattern[++i] == '-';
            ++index;
            const auto ffn = "layers." + std::to_string(dense ? index : index - 1);
            connection(ffn + ".ffn_connection");
            half(ffn + ".ffn_norm.weight", {s.dim}, 0.2F, 1.0F);
            if (dense) {
                matrix(ffn + ".ffn.ffn.w1", s.denseHidden, s.dim, 0.3F, true);
                matrix(ffn + ".ffn.ffn.w2", s.dim, s.denseHidden, 0.3F, true);
            }
            else {
                half(ffn + ".shortcut_moe_pre_norm.weight", {s.dim}, 0.2F, 1.0F);
                full(ffn + ".shortcut_moe_reader.read_logit", {3}, 1.0F);
                experts(ffn);
            }
        }

        drafter();
        if (s.vision) tower();

        std::string json = "{" + header + "}";
        json.append((8 - json.size() % 8) % 8 + s.misalignment, ' ');
        const std::uint64_t length = json.size();
        std::string         file(8, '\0');
        std::memcpy(file.data(), &length, 8);
        save(directory / "consolidated.safetensors", file + json + data);
        header.clear();
        data.clear();
    }

    std::mt19937 random, scaleRandom{97};
    std::string  header, data;
};

}   // namespace tiny
