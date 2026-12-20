// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — tests
// Role: One small dense model written twice to temporary directories: as a GGUF file of Q4_K, Q6_K and Q8_0 blocks, and as a BF16 checkpoint of the floats those blocks decode to.
// Thread: any (each instance owns its directories) | Alloc: heap
// LLM: The blocks are random but their scales are small whole numbers and powers of two, so that every decoded weight is a number of BF16: both files then hold the same model, and the engine
//      that reads one is compared with the engine that reads the other

#pragma once
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "GgufWriter.hpp"

import lm.kernels;
import lm.model;

namespace tiny {

struct DenseShape {
    std::size_t dim = 256, heads = 4, kvHeads = 2, headDim = 64, hidden = 512, layers = 3, vocabulary = 273;
    bool        tied = false;   // no output matrix: the head is the embeddings
    /// "": no sliding window. Otherwise the text of the `sliding_window` member of a params.json, which the GGUF directory gets beside its file.
    std::string window;
    /// With a window: the GGUF file gives it in its metadata and has no params.json beside it, as the files of llama.cpp do.
    bool windowInMetadata = false;
    // What a file that the engine refuses is made of.
    std::string   architecture = "llama";
    std::string   ropeScaling;               // the metadata `llama.rope.scaling.type`, when not empty
    std::string   fileName = "tiny-Q4_K_M.gguf";
    std::uint32_t outputType = 0;            // a type code for the output matrix, in place of Q8_0
    std::size_t   cut = 0;                   // bytes taken off the end of the file
    std::size_t   ropeDimension = 0;         // `llama.rope.dimension_count`, when not zero (else the head dimension)
};

class DenseCheckpoint {
public:
    explicit DenseCheckpoint(DenseShape shape = {}, std::uint32_t seed = 1) : s(shape), random(seed) {
        std::mt19937 names(std::random_device{}());
        for (int attempt = 0; attempt < 16; ++attempt) {
            directory = std::filesystem::temp_directory_path() / ("localmind-dense-" + std::to_string(names()));
            if (std::filesystem::create_directory(directory)) break;
        }
        std::filesystem::create_directory(directory / "bf16");
        std::filesystem::create_directory(directory / "gguf");
        build();
    }
    ~DenseCheckpoint() {
        std::error_code ignored;
        std::filesystem::remove_all(directory, ignored);
    }
    DenseCheckpoint(const DenseCheckpoint&)            = delete;
    DenseCheckpoint& operator=(const DenseCheckpoint&) = delete;

    lm::model::ModelInfo bf16() const { return lm::model::inspectDirectory((directory / "bf16").string(), "test/tiny-dense"); }
    lm::model::ModelInfo gguf() const { return lm::model::inspectDirectory((directory / "gguf").string(), "test/tiny-dense-GGUF"); }
    std::filesystem::path ggufFile() const { return directory / "gguf" / s.fileName; }

    DenseShape            s;
    std::filesystem::path directory;

private:
    enum class Kind { q4, q6, q8 };

    static std::uint16_t half(int exponent) { return static_cast<std::uint16_t>((15 + exponent) << 10); }   // 2^exponent as an IEEE half
    void                 put16(std::vector<std::uint8_t>& out, std::size_t at, std::uint16_t v) { out[at] = static_cast<std::uint8_t>(v), out[at + 1] = static_cast<std::uint8_t>(v >> 8); }

    /// `rows` rows of `columns` weights as blocks of `kind`.
    std::vector<std::uint8_t> blocks(Kind kind, std::size_t rows, std::size_t columns) {
        using lm::kernels::QuantFormat;
        const QuantFormat format = kind == Kind::q4 ? QuantFormat::q4_k : kind == Kind::q6 ? QuantFormat::q6_k : QuantFormat::q8_0;
        const std::size_t size = lm::kernels::quantBlockBytes(format), count = rows * columns / lm::kernels::quantBlockWeights(format);
        std::vector<std::uint8_t> out(count * size);
        for (std::size_t b = 0; b < count; ++b) {
            std::uint8_t* block = out.data() + b * size;
            for (std::size_t i = 0; i < size; ++i) block[i] = static_cast<std::uint8_t>(random());
            std::vector<std::uint8_t> one(block, block + size);
            if (kind == Kind::q8) put16(one, 0, half(-11));
            else if (kind == Kind::q4) {
                put16(one, 0, half(-8));
                put16(one, 2, half(-8));
                // Scales and minima below 4: the six-bit fields keep their high bits at zero.
                for (std::size_t j = 0; j < 4; ++j) one[4 + j] = static_cast<std::uint8_t>(random() % 4), one[8 + j] = static_cast<std::uint8_t>(random() % 4);
                for (std::size_t j = 0; j < 4; ++j) one[12 + j] = static_cast<std::uint8_t>((random() % 4) | ((random() % 4) << 4));
            }
            else {
                put16(one, 208, half(-10));
                for (std::size_t j = 0; j < 16; ++j) one[192 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(static_cast<int>(random() % 7) - 3));
            }
            std::memcpy(block, one.data(), size);
        }
        return out;
    }

    static std::vector<float> decode(Kind kind, const std::vector<std::uint8_t>& data, std::size_t rows, std::size_t columns) {
        using lm::kernels::QuantFormat;
        const QuantFormat format = kind == Kind::q4 ? QuantFormat::q4_k : kind == Kind::q6 ? QuantFormat::q6_k : QuantFormat::q8_0;
        const std::size_t rowBytes = columns / lm::kernels::quantBlockWeights(format) * lm::kernels::quantBlockBytes(format);
        std::vector<float> out(rows * columns);
        for (std::size_t r = 0; r < rows; ++r) lm::kernels::dequantizeRow(format, data.data() + r * rowBytes, columns, out.data() + r * columns);
        return out;
    }

    static std::uint16_t bf16Of(float value) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        if ((bits & 0xFFFFU) != 0) throw std::runtime_error("a decoded weight is not a BF16 number");
        return static_cast<std::uint16_t>(bits >> 16);
    }

    static void save(const std::filesystem::path& path, const std::string& content) {
        std::ofstream out(path, std::ios::binary);
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        if (!out) throw std::runtime_error("cannot write " + path.string());
    }

    struct Tensor {
        std::string                name;   // Mistral layout
        std::string                ggufName;
        std::vector<std::uint64_t> shape;
        std::vector<float>         floats;
        std::vector<std::uint8_t>  blocks;   // empty: a gain, stored as floats in the GGUF file
        Kind                       kind = Kind::q8;
    };

    void build() {
        std::vector<Tensor> tensors;
        const auto          matrix = [&](std::string name, std::string ggufName, Kind kind, std::size_t rows, std::size_t columns) {
            Tensor t;
            t.name = std::move(name), t.ggufName = std::move(ggufName), t.shape = {rows, columns}, t.kind = kind;
            t.blocks = blocks(kind, rows, columns);
            t.floats = decode(kind, t.blocks, rows, columns);
            tensors.push_back(std::move(t));
        };
        const auto gain = [&](std::string name, std::string ggufName, std::size_t count) {
            Tensor t;
            t.name = std::move(name), t.ggufName = std::move(ggufName), t.shape = {count};
            for (std::size_t i = 0; i < count; ++i) t.floats.push_back(std::bit_cast<float>(std::bit_cast<std::uint32_t>(0.8F + static_cast<float>(random() % 100) / 250.0F) & 0xFFFF0000U));
            tensors.push_back(std::move(t));
        };
        const std::size_t inner = s.heads * s.headDim, kv = s.kvHeads * s.headDim;
        matrix("tok_embeddings.weight", "token_embd.weight", Kind::q6, s.vocabulary, s.dim);
        for (std::size_t i = 0; i < s.layers; ++i) {
            const std::string at = "layers." + std::to_string(i) + ".", blk = "blk." + std::to_string(i) + ".";
            // The first layer mixes Q4_K and Q6_K as a Q4_K_M file does, the second is Q6_K, the third Q8_0.
            const Kind main = i % 3 == 0 ? Kind::q4 : i % 3 == 1 ? Kind::q6 : Kind::q8, other = i % 3 == 0 ? Kind::q6 : main;
            gain(at + "attention_norm.weight", blk + "attn_norm.weight", s.dim);
            matrix(at + "attention.wq.weight", blk + "attn_q.weight", main, inner, s.dim);
            matrix(at + "attention.wk.weight", blk + "attn_k.weight", main, kv, s.dim);
            matrix(at + "attention.wv.weight", blk + "attn_v.weight", other, kv, s.dim);
            matrix(at + "attention.wo.weight", blk + "attn_output.weight", main, s.dim, inner);
            gain(at + "ffn_norm.weight", blk + "ffn_norm.weight", s.dim);
            matrix(at + "feed_forward.w1.weight", blk + "ffn_gate.weight", main, s.hidden, s.dim);
            matrix(at + "feed_forward.w2.weight", blk + "ffn_down.weight", other, s.dim, s.hidden);
            matrix(at + "feed_forward.w3.weight", blk + "ffn_up.weight", main, s.hidden, s.dim);
        }
        gain("norm.weight", "output_norm.weight", s.dim);
        if (!s.tied) matrix("output.weight", "output.weight", Kind::q8, s.vocabulary, s.dim);

        // The tokeniser is the one of the reference checkpoints of the dense engine.
        const std::string tekken = std::string(LOCALMIND_TEST_DATA) + "/dense/window/mistral/tekken.json";
        std::filesystem::copy_file(tekken, directory / "bf16" / "tekken.json");
        std::filesystem::copy_file(tekken, directory / "gguf" / "tekken.json");

        // BF16 checkpoint, Mistral layout.
        std::string header = "{", payload;
        for (const auto& t : tensors) {
            const std::size_t first = payload.size();
            for (const float v : t.floats) {
                const std::uint16_t bits = bf16Of(v);
                payload += static_cast<char>(bits & 0xFF);
                payload += static_cast<char>(bits >> 8);
            }
            std::string shape;
            for (const auto d : t.shape) shape += (shape.empty() ? "" : ",") + std::to_string(d);
            header += std::string(header.size() > 1 ? "," : "") + "\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(first) + "," + std::to_string(payload.size()) + "]}";
        }
        header += "}";
        std::string file;
        GgufWriter::number(file, static_cast<std::uint64_t>(header.size()));
        save(directory / "bf16" / "consolidated.safetensors", file + header + payload);
        std::string parameters = "{\"dim\":" + std::to_string(s.dim) + ",\"n_layers\":" + std::to_string(s.layers) + ",\"head_dim\":" + std::to_string(s.headDim) + ",\"hidden_dim\":" + std::to_string(s.hidden) +
                                 ",\"n_heads\":" + std::to_string(s.heads) + ",\"n_kv_heads\":" + std::to_string(s.kvHeads) + ",\"norm_eps\":1e-05,\"vocab_size\":" + std::to_string(s.vocabulary) +
                                 ",\"rope_theta\":10000.0,\"max_position_embeddings\":4096" + (s.tied ? ",\"tied_embeddings\":true" : "") + (s.window.empty() ? "" : ",\"sliding_window\":" + s.window) + "}\n";
        save(directory / "bf16" / "params.json", parameters);
        // The configuration of the original repository gives the GGUF directory what the metadata of llama.cpp lacks.
        if (!s.window.empty() && !s.windowInMetadata) save(directory / "gguf" / "params.json", "{\"sliding_window\":" + s.window + "}\n");

        // GGUF file.
        GgufWriter writer;
        writer.entry("general.architecture", s.architecture);
        writer.entry("general.file_type", std::uint32_t{15});
        writer.entry("llama.block_count", static_cast<std::uint32_t>(s.layers));
        writer.entry("llama.context_length", std::uint32_t{4096});
        writer.entry("llama.embedding_length", static_cast<std::uint32_t>(s.dim));
        writer.entry("llama.feed_forward_length", static_cast<std::uint32_t>(s.hidden));
        writer.entry("llama.attention.head_count", static_cast<std::uint32_t>(s.heads));
        writer.entry("llama.attention.head_count_kv", static_cast<std::uint32_t>(s.kvHeads));
        writer.entry("llama.attention.key_length", static_cast<std::uint32_t>(s.headDim));
        writer.entry("llama.attention.layer_norm_rms_epsilon", 1e-5F);
        writer.entry("llama.rope.freq_base", 10000.0F);
        writer.entry("llama.rope.dimension_count", static_cast<std::uint32_t>(s.ropeDimension != 0 ? s.ropeDimension : s.headDim));
        if (s.windowInMetadata) writer.entry("llama.attention.sliding_window", static_cast<std::uint32_t>(std::stoul(s.window)));
        if (!s.ropeScaling.empty()) writer.entry("llama.rope.scaling.type", s.ropeScaling);
        writer.entry("llama.vocab_size", static_cast<std::uint32_t>(s.vocabulary));
        for (const auto& t : tensors) {
            if (t.blocks.empty()) writer.tensor(t.ggufName, 0, t.shape, t.floats.data(), t.floats.size() * 4);
            else writer.tensor(t.ggufName, t.ggufName == "output.weight" && s.outputType != 0 ? s.outputType : t.kind == Kind::q4 ? 12 : t.kind == Kind::q6 ? 14 : 8, t.shape, t.blocks.data(), t.blocks.size());
        }
        std::string content = writer.file();
        content.resize(content.size() - s.cut);
        save(ggufFile(), content);
    }

    std::mt19937 random;
};

}   // namespace tiny
