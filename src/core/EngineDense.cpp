// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — core
// Role: Dense Mistral engine (7B, Nemo, Small, Ministral, Ministral 3): a decoder with RoPE, grouped-query attention and SwiGLU, read from the Mistral or the Hugging Face layout, in BF16, in FP8 or from a GGUF file (Q8_0, Q6_K, Q4_K).
// Thread: single (one generation at a time); the kernels and the attention use the pool of lm.kernels | Alloc: heap (the attention cache grows with the conversation),
//         weight matrices of the layers that fit in VRAM copied there at load, as BF16 or as the blocks of the file
// LLM: The CPU path is the reference (docs/adr/0004); it is compared with transformers on the checkpoints of tests/data/dense. Reading tokens in chunks must give the same bits as one by
//      one; with some layers on the device the logits are only close (another order of the sums), the greedy text the same

// One layer, for the hidden state x of a token at position p:
//   x += Wo attention(rope(Wq h), rope(Wk h), Wv h)   with h = RMSNorm(x), over the cached positions of the window
//   x += W2 (silu(W1 h) * W3 h)                       with h = RMSNorm(x)
// The two layouts hold the same model. They differ by the names of the tensors and by the order of the rows of Wq and
// Wk: the Mistral layout rotates the pairs (2i, 2i+1) of a head, Hugging Face the pairs (i, i + headDim/2).
module;
#include <optional>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
module lm.engine;
import lm.compute;
import lm.hw;
import lm.io;
import lm.json;
import lm.kernels;
import lm.layout;
import lm.model;
import lm.timeline;
import lm.tokenizer;
import lm.util;

namespace lm::engine {

namespace {

    using kernels::bf16ToFloat;

    struct DenseTimer {
        explicit DenseTimer(double& total) : total(total), start(util::seconds()) {}
        ~DenseTimer() { total += util::seconds() - start; }
        double& total;
        double  start;
    };

    /// How the weights of a matrix are stored: BF16 in safetensors files, blocks of a GGUF format (docs/adr/0019).
    enum class Storage { bf16, q8_0, q6_k, q4_k, fp8 };

    kernels::QuantFormat quantFormat(Storage storage) {
        return storage == Storage::q8_0 ? kernels::QuantFormat::q8_0 : storage == Storage::q6_k ? kernels::QuantFormat::q6_k : kernels::QuantFormat::q4_k;
    }

    /// A matrix in a mapped weight file, row-major.
    struct DenseMatrix {
        const std::uint8_t*  data    = nullptr;
        Storage              storage = Storage::bf16;
        std::size_t          rows = 0, columns = 0;
        compute::MatrixId    onDevice{};   // valid when the device holds a copy
        // FP8 (ADR 0087): the weights are `codes * weightScale`, and the product reads its activation rounded to `FP8 * inputScale`.
        const std::uint8_t*  exponents  = nullptr;   // of the blocks of 32 codes, as the FP8 kernels take them: all 1
        float                inputScale = 1, weightScale = 1;
        std::uint64_t        rowBytes() const {
            if (storage == Storage::bf16) return std::uint64_t{columns} * 2;
            if (storage == Storage::fp8) return std::uint64_t{columns} + columns / 32;   // with its exponents, as the device keeps them
            const auto format = quantFormat(storage);
            return std::uint64_t{columns} / kernels::quantBlockWeights(format) * kernels::quantBlockBytes(format);
        }
        std::uint64_t        bytes() const { return std::uint64_t{rows} * rowBytes(); }
        const std::uint16_t* halves() const { return reinterpret_cast<const std::uint16_t*>(data); }   // of a BF16 matrix
    };

    /// y = W x, row by row.
    struct DenseProduct {
        const DenseMatrix* matrix;
        const float*       x;
        float*             y;
    };

    struct DenseLayer {
        DenseMatrix          wq, wk, wv, wo, w1, w2, w3;   // w1: the gate, w2: back to the model width, w3: up
        std::vector<float>   attentionNorm, ffnNorm;       // the gains, as floats: BF16 in safetensors files, FP32 in GGUF ones
        std::size_t          window = 0;   // positions a token attends to, itself included; 0: all of them
        // The cache keeps the positions that left the window too: a conversation is taken up again by cutting it anywhere.
        // One row per position, the heads of the key/value side one after the other: in BF16, as the model is served, or in
        // FP32 with full-precision intermediates (LoadOptions::trainedQuantization off). One of each pair stays empty.
        std::vector<std::uint16_t> keys, values;
        std::vector<float>         fullKeys, fullValues;
    };

    struct DenseGeometry {
        std::size_t dim = 0, layers = 0, vocabulary = 0, heads = 0, kvHeads = 0, headDim = 0, hidden = 0, maxPositions = 0;
        float       normEpsilon = 1e-5F;
        double      ropeTheta   = 10000;
        // `llama_4_scaling`: the queries grow with the logarithm of how many times the trained context the position is at. 0: they do not.
        double      queryBeta     = 0;
        std::size_t queryPositions = 0;
    };

    /// The angle by which each pair of a head turns from a position to the next.
    std::vector<double> turnsOf(const DenseGeometry& g) {
        std::vector<double> turns(g.headDim / 2);
        for (std::size_t i = 0; i < turns.size(); ++i) turns[i] = std::pow(g.ropeTheta, -2.0 * static_cast<double>(i) / static_cast<double>(g.headDim));
        return turns;
    }

    /// YaRN: the pairs that turn fast enough to have made `beta` turns in the trained context keep their speed, those that made less than
    /// `alpha` are slowed by `factor`, and those between are mixed linearly by their index.
    void applyYarn(std::vector<double>& turns, const DenseGeometry& g, double factor, double beta, double alpha, double trained) {
        const double width = static_cast<double>(g.headDim);
        const auto   pairAt = [&](double rotations) { return width * std::log(trained / (rotations * 2 * 3.14159265358979323846)) / (2 * std::log(g.ropeTheta)); };
        const double low = std::max(std::floor(pairAt(beta)), 0.0), high = std::min(std::ceil(pairAt(alpha)), width - 1), span = high > low ? high - low : 0.001;
        for (std::size_t i = 0; i < turns.size(); ++i) {
            const double slowed = std::clamp((static_cast<double>(i) - low) / span, 0.0, 1.0);
            turns[i] *= slowed / factor + (1 - slowed);
        }
    }

    class Dense final : public Engine {
    public:
        Dense(const model::ModelInfo& info, const LoadOptions& options, const std::function<void(double, const std::string&)>& progress);

        void reset() override {
            fed.clear();
            for (auto& layer : layers) layer.keys.clear(), layer.values.clear(), layer.fullKeys.clear(), layer.fullValues.clear();
            chunkStart = chunkSize = 0;
        }
        const std::vector<float>* forward(std::int32_t token, bool wantLogits) override {
            run({&token, 1}, wantLogits ? 1 : 0);
            chunkSize = 0;
            return wantLogits ? &logits.front() : nullptr;
        }
        std::vector<std::vector<float>> forwardMany(std::span<const std::int32_t> tokens) override {
            const std::size_t start = fed.size();
            run(tokens, tokens.size());
            chunkStart = start;
            chunkSize  = tokens.size();
            return logits;
        }
        void rollBack(std::size_t kept) override {
            if (kept == 0 || kept > chunkSize) throw std::runtime_error("there is nothing to take back");
            truncate(chunkStart + kept);
            chunkSize = 0;
        }
        std::uint64_t position() const override { return fed.size(); }
        void          setTimeline(timeline::Timeline* to) override { probe.attach(to); }
        timeline::DeviceActivity deviceActivity() override { return device ? device->activity() : timeline::DeviceActivity{}; }
        void          setPromptChunk(std::size_t tokens) override { promptChunk = tokens; }
        Stats         generate(const std::vector<ChatMessage>& messages, const SamplingOptions& options, const std::function<bool(const TokenEvent&)>& onToken) override;
        const Tokenizer& tokenizer() const override { return *tokens; }
        Stats            stats() const override { return withCopies(counters); }
        std::uint64_t    contextWindow() const override { return g.maxPositions; }
        Json             description() const override {
            return Json::object()
                .set("backend", !device ? std::string("cpu") : std::string(compute::nameOf(deviceApi)))
                .set("device", device ? device->name() : std::string("CPU"))
                .set("deviceFallback", deviceFallback)
                .set("rowsPerGroup", device ? device->rowsPerGroup() : 0)
                .set("vramBytes", device ? device->allocatedBytes() : 0)
                .set("layers", static_cast<std::uint64_t>(g.layers))
                .set("layersOnDevice", static_cast<std::uint64_t>(layersOnDevice))
                .set("matrixBytes", matrixBytesOnDevice)
                .set("threads", kernels::threads())
                .set("drafter", false);
        }
        const std::vector<std::vector<std::uint32_t>>& expertUsage() const override { return noExperts; }

    private:
        const model::Tensor& tensor(const std::string& name) const {
            const auto found = byName.find(name);
            if (found == byName.end()) throw std::runtime_error("missing tensor: " + name);
            return *found->second;
        }
        /// The weights of a tensor of `count` values that is not a product (a gain): as floats.
        std::vector<float> gains(const std::string& name, std::size_t count) const;
        const std::uint8_t* bytesOf(const model::Tensor& t) const;
        DenseMatrix        matrix(const std::string& name, std::size_t rows, std::size_t columns) const;
        /// The scale of a matrix in FP8, `<layer>.qscale_weight` or `<layer>.qscale_act` beside `<layer>.weight`.
        float              scaleOf(const std::string& weight, const char* which) const;

        /// Copies the head, then as many whole layers as the budget holds, into the memory of the device.
        void placeOnDevice(const LoadOptions& options, const std::function<void(double, const std::string&)>& progress);
        /// `count` rows of each product: on the device for the matrices it holds, in one submission as far as its buffers
        /// allow, with the kernels of the CPU for the others.
        void products(std::size_t count, std::initializer_list<DenseProduct> batch);
        /// Feeds the tokens through the model and keeps the logits of the last `wanted` of them.
        void run(std::span<const std::int32_t> input, std::size_t wanted);
        void attend(DenseLayer& layer, std::size_t count, std::vector<float>& x);
        void feedForward(const DenseLayer& layer, std::size_t count, std::vector<float>& x);
        /// RMSNorm of `count` rows of the model width.
        void normalize(const std::vector<float>& gain, std::size_t count, const float* in, float* out) const;
        /// Turns the pairs of every head of `count` rows of `heads` heads by the angles of their positions, from `first` on.
        void rotate(std::vector<float>& rows, std::size_t count, std::size_t heads, std::size_t first) const;
        void truncate(std::size_t length);

        std::map<std::string, const model::Tensor*> byName;
        std::vector<model::Tensor>                  tensors;
        std::vector<std::unique_ptr<io::MappedFile>> files;
        mutable layout::AlignedViews                 views;   // of the BF16 matrices a file places at odd addresses
        std::unique_ptr<Tokenizer>                  tokens;
        std::unique_ptr<compute::Device>            device;
        compute::Api deviceApi = compute::Api::vulkan;   // what drives it
        std::string  deviceFallback;                       // why it is not what was asked for
        std::size_t                                 layersOnDevice      = 0;
        std::uint64_t                               matrixBytesOnDevice = 0;
        DenseGeometry                               g;
        bool                                        interleaved = true;   // the Mistral layout
        bool                                        fullCache   = false;
        std::vector<DenseLayer>                     layers;
        DenseMatrix                                 embedding, head;   // the rows of the table are what the tokens are; the head is a product
        std::vector<float>                          finalNorm;
        std::vector<double>                         turns;               // of the pairs of a head (RoPE), per position
        float                                       turnScale = 1;       // of the turned components, with YaRN
        std::vector<std::uint8_t>                   ones;                // the exponents of the FP8 matrices, for the largest of them

        std::vector<std::int32_t>       fed;
        std::size_t                     chunkStart = 0, chunkSize = 0;   // of the last forwardMany()
        std::size_t                     promptChunk = settings::defaultPromptChunk;
        std::vector<std::vector<float>> logits;
        Stats                           counters;
        /// Dense weights are read as stored: only the views of tensors at odd addresses cost a copy.
        Stats                           withCopies(Stats stats) const {
            stats.alignmentCopyBytes = views.copiedBytes();
            return stats;
        }
        std::vector<std::vector<std::uint32_t>> noExperts;
        timeline::Probe                         probe;
    };

    const std::uint8_t* Dense::bytesOf(const model::Tensor& t) const {
        const auto& file = *files.at(t.shard);
        const auto whole = layout::slice({file.data, file.bytes}, t.offset, t.size);
        if (!whole) throw std::runtime_error("truncated weight file: " + t.name);
        return whole->data();
    }

    std::vector<float> Dense::gains(const std::string& name, std::size_t count) const {
        const auto&   t = tensor(name);
        std::uint64_t n = 1;
        for (const auto d : t.shape) n *= d;
        if ((t.dtype != model::DType::bf16 && t.dtype != model::DType::f32) || n != count || t.size != count * model::dtypeBytes(t.dtype)) throw std::runtime_error("unexpected format or shape of " + name);
        const std::uint8_t* bytes = bytesOf(t);
        std::vector<float>  values(count);
        for (std::size_t i = 0; i < count; ++i) {
            if (t.dtype == model::DType::f32) std::memcpy(&values[i], bytes + 4 * i, 4);
            else values[i] = bf16ToFloat(static_cast<std::uint16_t>(bytes[2 * i] | (bytes[2 * i + 1] << 8)));
        }
        return values;
    }

    DenseMatrix Dense::matrix(const std::string& name, std::size_t rows, std::size_t columns) const {
        const auto& t = tensor(name);
        DenseMatrix m;
        m.rows    = rows;
        m.columns = columns;
        switch (t.dtype) {
        case model::DType::bf16: m.storage = Storage::bf16; break;
        case model::DType::q8_0: m.storage = Storage::q8_0; break;
        case model::DType::q6_k: m.storage = Storage::q6_k; break;
        case model::DType::q4_k: m.storage = Storage::q4_k; break;
        case model::DType::f8e4m3: m.storage = Storage::fp8; break;
        default: throw std::runtime_error(std::string("this engine reads BF16, FP8, Q8_0, Q6_K and Q4_K weights: ") + name + " is " + model::dtypeName(t.dtype));
        }
        std::uint64_t n = 1;
        for (const auto d : t.shape) n *= d;
        if (m.storage == Storage::fp8) {
            if (n != std::uint64_t{rows} * columns || t.size != n || columns % 32 != 0 || n / 32 > ones.size()) throw std::runtime_error("unexpected shape of " + name);
            m.data        = bytesOf(t);
            m.exponents   = ones.data();
            m.weightScale = scaleOf(name, "qscale_weight");
            m.inputScale  = scaleOf(name, "qscale_act");
            return m;
        }
        if (n != std::uint64_t{rows} * columns || t.size != m.bytes() || (m.storage != Storage::bf16 && columns % kernels::quantBlockWeights(quantFormat(m.storage)) != 0))
            throw std::runtime_error("unexpected shape of " + name);
        // BF16 is read as 16-bit words; the blocks of a GGUF file byte by byte.
        m.data = views.view({bytesOf(t), static_cast<std::size_t>(t.size)}, m.storage == Storage::bf16 ? 2 : 1);
        return m;
    }

    float Dense::scaleOf(const std::string& weight, const char* which) const {
        const auto  name  = weight.substr(0, weight.rfind('.') + 1) + which;
        const float scale = gains(name, 1).front();
        if (!(scale > 0) || !std::isfinite(scale)) throw std::runtime_error("unexpected value of " + name);
        return scale;
    }

    Dense::Dense(const model::ModelInfo& info, const LoadOptions& options, const std::function<void(double, const std::string&)>& progress) {
        if (!info.complete || info.tensors.empty()) throw std::runtime_error("the model is not completely present on this machine");
        const Json& p = info.parameters;
        if (const auto refused = model::denseRefusal(p); !refused.empty()) throw std::runtime_error("this engine does not read models with `" + refused + "`");
        kernels::setThreads(options.threads);
        promptChunk = options.promptChunk;
        fullCache = !options.trainedQuantization;
        tensors = info.tensors;
        for (const auto& t : tensors) byName.emplace(t.name, &t);
        for (std::size_t i = 0; i < info.shards.size(); ++i) {
            if (progress) progress(0.5 * static_cast<double>(i) / static_cast<double>(info.shards.size()), "mapping the weight files");
            files.push_back(std::make_unique<io::MappedFile>(info.shards[i]));
        }
        if (progress) progress(0.5, "loading the tokeniser");
        auto tokenizerFile = std::filesystem::path(info.directory) / "tekken.json";
        if (!std::filesystem::exists(tokenizerFile)) tokenizerFile = std::filesystem::path(info.directory) / "tokenizer.model.v3";
        if (!std::filesystem::exists(tokenizerFile)) throw std::runtime_error("the model has no tekken.json and no tokenizer.model.v3");
        tokens = std::make_unique<Tokenizer>(tokenizerFile.string());

        // params.json (Mistral) and config.json (Hugging Face) name the same things differently.
        const auto number = [&](const char* mistral, const char* hugging, std::int64_t fallback = 0) {
            return static_cast<std::size_t>(p.contains(mistral) ? p[mistral].asInt(fallback) : p[hugging].asInt(fallback));
        };
        g.dim          = number("dim", "hidden_size");
        g.layers       = number("n_layers", "num_hidden_layers");
        g.vocabulary   = number("vocab_size", "vocab_size");
        g.heads        = number("n_heads", "num_attention_heads");
        g.kvHeads      = number("n_kv_heads", "num_key_value_heads", static_cast<std::int64_t>(g.heads));
        g.hidden       = number("hidden_dim", "intermediate_size");
        g.headDim      = number("head_dim", "head_dim", g.heads > 0 ? static_cast<std::int64_t>(g.dim / g.heads) : 0);
        g.maxPositions = number("max_position_embeddings", "max_seq_len", 32768);
        g.normEpsilon  = static_cast<float>((p.contains("norm_eps") ? p["norm_eps"] : p["rms_norm_eps"]).asNumber(1e-5));
        // Recent transformers keep the parameters of RoPE together; a scaling changes the angles and is not applied here.
        const Json& rope = p["rope_parameters"];
        g.ropeTheta      = (rope.contains("rope_theta") ? rope : p)["rope_theta"].asNumber(10000);
        for (const Json* scaling : {&p["rope_scaling"], &rope}) {
            const std::string kind = (scaling->contains("rope_type") ? (*scaling)["rope_type"] : (*scaling)["type"]).asString();
            if (!scaling->isNull() && kind != "default" && !(scaling == &rope && kind.empty())) throw std::runtime_error("this engine does not scale RoPE (" + (kind.empty() ? std::string("unnamed") : kind) + ")");
        }
        if (p.contains("rope_dimension_count") && static_cast<std::size_t>(p["rope_dimension_count"].asInt()) != g.headDim) throw std::runtime_error("this engine turns every component of the heads: RoPE on a part of them is not read");
        if (g.dim == 0 || g.layers == 0 || g.vocabulary == 0 || g.heads == 0 || g.kvHeads == 0 || g.heads % g.kvHeads != 0 || g.headDim == 0 || g.headDim % 2 != 0 || g.hidden == 0)
            throw std::runtime_error("unsupported geometry in the configuration of the model");

        turns = turnsOf(g);
        if (const Json& yarn = p["yarn"]; !yarn.isNull()) {
            const double factor = yarn["factor"].asNumber(1), trained = yarn["original_max_position_embeddings"].asNumber(0);
            if (!(factor >= 1) || !(trained > 0)) throw std::runtime_error("unsupported YaRN parameters in the configuration of the model");
            applyYarn(turns, g, factor, yarn["beta"].asNumber(32), yarn["alpha"].asNumber(1), trained);
            if (yarn["apply_scale"].asBool(true) && factor > 1) turnScale = static_cast<float>(0.1 * std::log(factor) + 1);
        }
        if (const Json& scaling = p["llama_4_scaling"]; !scaling.isNull()) {
            g.queryBeta      = scaling["beta"].asNumber(0);
            g.queryPositions = static_cast<std::size_t>(scaling["original_max_position_embeddings"].asInt(0));
            if (g.queryPositions == 0) throw std::runtime_error("unsupported `llama_4_scaling` in the configuration of the model");
        }
        if (!p["quantization"].isNull()) ones.assign(std::max(g.hidden, g.heads * g.headDim) * g.dim / 32, 127);

        interleaved = byName.contains("tok_embeddings.weight");
        const auto&       window = p["sliding_window"];
        const std::size_t inner  = g.heads * g.headDim, kv = g.kvHeads * g.headDim;
        layers.resize(g.layers);
        for (std::size_t i = 0; i < g.layers; ++i) {
            if (progress) progress(0.6 + 0.4 * static_cast<double>(i) / static_cast<double>(g.layers), "resolving the layers");
            DenseLayer& layer = layers[i];
            const auto  at    = (interleaved ? "layers." : "model.layers.") + std::to_string(i) + ".";
            const auto  name  = [&](const char* mistral, const char* hugging) { return at + (interleaved ? mistral : hugging) + ".weight"; };
            layer.wq            = matrix(name("attention.wq", "self_attn.q_proj"), inner, g.dim);
            layer.wk            = matrix(name("attention.wk", "self_attn.k_proj"), kv, g.dim);
            layer.wv            = matrix(name("attention.wv", "self_attn.v_proj"), kv, g.dim);
            layer.wo            = matrix(name("attention.wo", "self_attn.o_proj"), g.dim, inner);
            layer.w1            = matrix(name("feed_forward.w1", "mlp.gate_proj"), g.hidden, g.dim);
            layer.w2            = matrix(name("feed_forward.w2", "mlp.down_proj"), g.dim, g.hidden);
            layer.w3            = matrix(name("feed_forward.w3", "mlp.up_proj"), g.hidden, g.dim);
            layer.attentionNorm = gains(name("attention_norm", "input_layernorm"), g.dim);
            layer.ffnNorm       = gains(name("ffn_norm", "post_attention_layernorm"), g.dim);
            // A list in params.json repeats over the layers, null standing for full attention; transformers names the
            // kind of each layer and gives one length; a single number applies to every layer.
            if (!window.items().empty()) layer.window = static_cast<std::size_t>(window.items()[i % window.items().size()].asInt(0));
            else if (window.isNumber() && (!p.contains("layer_types") || p["layer_types"].items().at(i).asString() == "sliding_attention"))
                layer.window = static_cast<std::size_t>(window.asInt());
        }
        embedding = matrix(interleaved ? "tok_embeddings.weight" : "model.embed_tokens.weight", g.vocabulary, g.dim);
        if (embedding.storage == Storage::fp8) throw std::runtime_error("this engine does not read embeddings in FP8");
        finalNorm = gains(interleaved ? "norm.weight" : "model.norm.weight", g.dim);
        const std::string output = interleaved ? "output.weight" : "lm_head.weight";
        const bool        tied   = p["tie_word_embeddings"].asBool(false) || p["tied_embeddings"].asBool(false);
        head                     = tied && !byName.contains(output) ? embedding : matrix(output, g.vocabulary, g.dim);
        if (options.gpu >= 0) placeOnDevice(options, progress);
        if (progress) progress(1.0, "ready");
    }

    void Dense::placeOnDevice(const LoadOptions& options, const std::function<void(double, const std::string&)>& progress) {
        auto opened          = compute::openWith(options.deviceApi, options.gpu, options.flushHostMemory ? compute::HostMemory::flushed : compute::HostMemory::asFound, options.rowsPerGroup);
        device               = std::move(opened.device);
        deviceApi            = opened.api;
        deviceFallback       = std::move(opened.instead);
        std::uint64_t budget = options.vramBudgetBytes;
        if (budget == 0) {
            // A driver that gives no budget leaves it unknown: what a bounded reservation obtains stands in.
            budget = hw::deviceBudget(options.gpu, options.vramLimitBytes > 0 ? std::min(hw::unknownBudgetBound, options.vramLimitBytes) : hw::unknownBudgetBound).bytes;
            budget -= std::min<std::uint64_t>(budget / 2, std::uint64_t{1} << 30);
        }
        if (options.vramLimitBytes > 0) budget = std::min(budget, options.vramLimitBytes);
        const auto place = [&](DenseMatrix& m) {
            if (m.bytes() > budget || m.columns % 8 != 0) return false;
            try {
                if (m.storage == Storage::bf16) m.onDevice = device->addMatrix(m.halves(), m.rows, m.columns);
                else if (m.storage == Storage::fp8) m.onDevice = device->addMatrixFp8(m.data, m.exponents, m.rows, m.columns);
                else
                    m.onDevice = device->addMatrixBlocks(m.storage == Storage::q8_0 ? compute::BlockFormat::q8_0 : m.storage == Storage::q6_k ? compute::BlockFormat::q6_k : compute::BlockFormat::q4_k,
                                                         m.data, m.rows, m.columns);
            }
            catch (const std::exception&) {
                return false;   // too large for one buffer of the device, or no memory left: it stays on the CPU, others may still fit
            }
            budget -= m.bytes();
            matrixBytesOnDevice += m.bytes();
            return true;
        };
        place(head);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            if (progress) progress(static_cast<double>(i) / static_cast<double>(layers.size()), "copying the layers to the GPU");
            DenseLayer& l     = layers[i];
            const auto  whole = {&l.wq, &l.wk, &l.wv, &l.wo, &l.w1, &l.w2, &l.w3};
            std::uint64_t bytes = 0;
            for (const DenseMatrix* m : whole) bytes += m->bytes();
            if (bytes > budget) break;   // the layers go in order, each one whole: what the plan counts
            bool placed = true;
            for (DenseMatrix* m : whole) placed = place(*m) && placed;
            if (!placed) break;
            ++layersOnDevice;
        }
    }

    void Dense::products(std::size_t count, std::initializer_list<DenseProduct> batch) {
        // The buffers of the device hold 2^20 floats of inputs and of outputs: a larger batch goes in several submissions.
        constexpr std::size_t           capacity = std::size_t{1} << 20;
        std::vector<compute::Operation> operations;
        std::vector<const float*>       sent;   // inputs shared by operations are sent once
        std::size_t                     inputs = 0, outputs = 0;
        // The activations of the FP8 products, rounded: matrices with the same scale share them, as they share the input.
        struct Rounded {
            const float*       of;
            float              scale;
            std::vector<float> values;
        };
        std::vector<Rounded> rounded;
        rounded.reserve(batch.size());
        const auto inputOf = [&](const DenseProduct& p) -> const float* {
            const DenseMatrix& m = *p.matrix;
            if (m.storage != Storage::fp8) return p.x;
            const auto known = std::ranges::find_if(rounded, [&](const Rounded& r) { return r.of == p.x && r.scale == m.inputScale; });
            if (known != rounded.end()) return known->values.data();
            auto& made = rounded.emplace_back(Rounded{p.x, m.inputScale, std::vector<float>(count * m.columns)});
            for (std::size_t i = 0; i < made.values.size(); ++i) made.values[i] = kernels::roundE4M3(p.x[i] / m.inputScale);
            return made.values.data();
        };
        const auto flush = [&] {
            if (!operations.empty()) {
                const auto wait = probe.wait(timeline::Queue::deviceCompute);
                device->run(operations);
            }
            operations.clear();
            sent.clear();
            inputs = outputs = 0;
        };
        for (const auto& p : batch) {
            const DenseMatrix& m  = *p.matrix;
            const float* const in = inputOf(p);
            if (!m.onDevice.valid()) {
                if (m.storage == Storage::bf16) kernels::matmulBf16(m.halves(), m.rows, m.columns, p.x, count, p.y);
                else if (m.storage == Storage::fp8) kernels::matmulFp8(m.data, m.exponents, m.rows, m.columns, in, count, p.y);
                else kernels::matmulQuant(quantFormat(m.storage), m.data, m.rows, m.columns, p.x, count, p.y);
                continue;
            }
            for (std::size_t t = 0; t < count; ++t) {
                const float* x     = in + t * m.columns;
                bool         fresh = std::ranges::find(sent, x) == sent.end();
                if (inputs + (fresh ? m.columns : 0) > capacity || outputs + m.rows > capacity) flush(), fresh = true;
                if (fresh) sent.push_back(x), inputs += m.columns;
                operations.push_back({m.onDevice, x, p.y + t * m.rows});
                outputs += m.rows;
            }
        }
        flush();
        for (const auto& p : batch) {
            const DenseMatrix& m = *p.matrix;
            if (m.storage != Storage::fp8) continue;
            const float scale = m.inputScale * m.weightScale;
            for (std::size_t i = 0; i < count * m.rows; ++i) p.y[i] *= scale;
        }
    }

    void Dense::normalize(const std::vector<float>& gain, std::size_t count, const float* in, float* out) const {
        for (std::size_t t = 0; t < count; ++t, in += g.dim, out += g.dim) {
            double sum = 0;
            for (std::size_t i = 0; i < g.dim; ++i) sum += static_cast<double>(in[i]) * in[i];
            const float inverse = 1.0F / std::sqrt(static_cast<float>(sum / static_cast<double>(g.dim)) + g.normEpsilon);
            for (std::size_t i = 0; i < g.dim; ++i) out[i] = in[i] * inverse * gain[i];
        }
    }

    void Dense::rotate(std::vector<float>& rows, std::size_t count, std::size_t heads, std::size_t first) const {
        const std::size_t half = g.headDim / 2;
        std::vector<float> cosines(half), sines(half);
        for (std::size_t t = 0; t < count; ++t) {
            for (std::size_t i = 0; i < half; ++i) {
                const double angle = static_cast<double>(first + t) * turns[i];
                cosines[i]         = static_cast<float>(std::cos(angle)) * turnScale;
                sines[i]           = static_cast<float>(std::sin(angle)) * turnScale;
            }
            for (std::size_t h = 0; h < heads; ++h) {
                float* x = rows.data() + (t * heads + h) * g.headDim;
                for (std::size_t i = 0; i < half; ++i) {
                    float &     a = interleaved ? x[2 * i] : x[i], &b = interleaved ? x[2 * i + 1] : x[i + half];
                    const float u = a, v = b;
                    a = u * cosines[i] - v * sines[i];
                    b = v * cosines[i] + u * sines[i];
                }
            }
        }
    }

    void Dense::attend(DenseLayer& layer, std::size_t count, std::vector<float>& x) {
        const DenseTimer  timer(counters.sparseAttentionSeconds);
        const std::size_t first = fed.size(), inner = g.heads * g.headDim, kv = g.kvHeads * g.headDim;
        std::vector<float> h(count * g.dim), q(count * inner), k(count * kv), v(count * kv), attended(count * inner), out(count * g.dim);
        normalize(layer.attentionNorm, count, x.data(), h.data());
        products(count, {{&layer.wq, h.data(), q.data()}, {&layer.wk, h.data(), k.data()}, {&layer.wv, h.data(), v.data()}});
        rotate(q, count, g.heads, first);
        rotate(k, count, g.kvHeads, first);
        for (std::size_t t = 0; g.queryBeta != 0 && t < count; ++t) {
            const auto grown = static_cast<float>(1 + g.queryBeta * std::log(1 + static_cast<double>((first + t) / g.queryPositions)));
            for (std::size_t i = 0; i < inner; ++i) q[t * inner + i] *= grown;
        }
        if (fullCache) {
            layer.fullKeys.insert(layer.fullKeys.end(), k.begin(), k.end());
            layer.fullValues.insert(layer.fullValues.end(), v.begin(), v.end());
        }
        else {
            const auto store = [](std::vector<std::uint16_t>& cache, const std::vector<float>& rows) {
                for (const float value : rows) cache.push_back(static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(kernels::roundBf16(value)) >> 16));
            };
            store(layer.keys, k);
            store(layer.values, v);
        }

        const float scale = 1.0F / std::sqrt(static_cast<float>(g.headDim));
        kernels::parallelFor(count * g.heads, 1, [&](std::size_t begin, std::size_t end) {
            std::vector<float> scores;
            for (std::size_t item = begin; item < end; ++item) {
                const std::size_t t = item / g.heads, head = item % g.heads;
                const std::size_t kvHead = head / (g.heads / g.kvHeads);
                const std::size_t last   = first + t;
                const std::size_t from   = layer.window > 0 && last + 1 > layer.window ? last + 1 - layer.window : 0;
                const float*      query  = q.data() + item * g.headDim;
                scores.resize(last + 1 - from);
                float best = -INFINITY;
                for (std::size_t p = from; p <= last; ++p) {
                    const std::size_t at    = p * kv + kvHead * g.headDim;
                    const float       score = (fullCache ? kernels::dot(layer.fullKeys.data() + at, query, g.headDim) : kernels::dotBf16(layer.keys.data() + at, query, g.headDim)) * scale;
                    scores[p - from]  = score;
                    best              = std::max(best, score);
                }
                double total = 0;
                for (float& score : scores) total += (score = std::exp(score - best));
                float* result = attended.data() + item * g.headDim;
                for (std::size_t p = from; p <= last; ++p) {
                    const std::size_t at     = p * kv + kvHead * g.headDim;
                    const float       weight = static_cast<float>(scores[p - from] / total);
                    if (fullCache)
                        for (std::size_t i = 0; i < g.headDim; ++i) result[i] += weight * layer.fullValues[at + i];
                    else
                        kernels::addScaledBf16(layer.values.data() + at, weight, result, g.headDim);
                }
            }
        });
        products(count, {{&layer.wo, attended.data(), out.data()}});
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += out[i];
    }

    void Dense::feedForward(const DenseLayer& layer, std::size_t count, std::vector<float>& x) {
        const DenseTimer   timer(counters.sharedExpertSeconds);
        std::vector<float> h(count * g.dim), gate(count * g.hidden), up(count * g.hidden), out(count * g.dim);
        normalize(layer.ffnNorm, count, x.data(), h.data());
        products(count, {{&layer.w1, h.data(), gate.data()}, {&layer.w3, h.data(), up.data()}});
        for (std::size_t i = 0; i < gate.size(); ++i) gate[i] = kernels::silu(gate[i]) * up[i];
        products(count, {{&layer.w2, gate.data(), out.data()}});
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += out[i];
    }

    void Dense::run(std::span<const std::int32_t> input, std::size_t wanted) {
        const std::size_t count = input.size();
        if (count == 0) return;
        if (fed.size() + count > g.maxPositions) throw std::runtime_error("the context window of " + std::to_string(g.maxPositions) + " tokens is full");
        std::vector<float> x(count * g.dim);
        for (std::size_t t = 0; t < count; ++t) {
            if (input[t] < 0 || static_cast<std::size_t>(input[t]) >= g.vocabulary) throw std::runtime_error("token outside the vocabulary");
            const std::uint8_t* row = embedding.data + static_cast<std::size_t>(input[t]) * embedding.rowBytes();
            if (embedding.storage == Storage::bf16)
                for (std::size_t i = 0; i < g.dim; ++i) x[t * g.dim + i] = bf16ToFloat(static_cast<std::uint16_t>(row[2 * i] | (row[2 * i + 1] << 8)));
            else
                kernels::dequantizeRow(quantFormat(embedding.storage), row, g.dim, x.data() + t * g.dim);
        }
        const auto part = probe.part(count == 1 ? timeline::Segment::token : timeline::Segment::chunk, timeline::noLayer, fed.size());
        try {
            for (std::size_t i = 0; i < layers.size(); ++i) {
                {
                    const auto span = probe.part(timeline::Segment::sparseAttention, static_cast<std::int32_t>(i));
                    attend(layers[i], count, x);
                }
                const auto span = probe.part(timeline::Segment::sharedExpert, static_cast<std::int32_t>(i));
                feedForward(layers[i], count, x);
            }
        }
        catch (...) {
            truncate(fed.size());   // no layer keeps a part of tokens that were not fed
            throw;
        }
        fed.insert(fed.end(), input.begin(), input.end());
        logits.assign(wanted, std::vector<float>(g.vocabulary));
        if (wanted == 0) return;
        const DenseTimer   timer(counters.headSeconds);
        const auto         span = probe.part(timeline::Segment::head);
        std::vector<float> normed(wanted * g.dim), all(wanted * g.vocabulary);
        normalize(finalNorm, wanted, x.data() + (count - wanted) * g.dim, normed.data());
        products(wanted, {{&head, normed.data(), all.data()}});
        for (std::size_t t = 0; t < wanted; ++t) std::copy_n(all.data() + t * g.vocabulary, g.vocabulary, logits[t].data());
    }

    void Dense::truncate(std::size_t length) {
        const std::size_t kv = g.kvHeads * g.headDim;
        for (auto& layer : layers) {
            if (layer.keys.size() > length * kv) layer.keys.resize(length * kv);
            if (layer.values.size() > length * kv) layer.values.resize(length * kv);
            if (layer.fullKeys.size() > length * kv) layer.fullKeys.resize(length * kv);
            if (layer.fullValues.size() > length * kv) layer.fullValues.resize(length * kv);
        }
        if (fed.size() > length) fed.resize(length);
    }

    Stats Dense::generate(const std::vector<ChatMessage>& messages, const SamplingOptions& options, const std::function<bool(const TokenEvent&)>& onToken) {
        if (showsImages(messages)) throw std::runtime_error("the model does not accept images");
        const auto prompt = tokens->encodeChat(messages, options.reasoningEffort, options.tools);
        if (prompt.size() > g.maxPositions)
            throw std::runtime_error("the prompt has " + std::to_string(prompt.size()) + " tokens, more than the context window of " + std::to_string(g.maxPositions));
        counters = {};
        // The attention caches can be cut anywhere: what the prompt shares with the conversation is kept. The last token of
        // the prompt is always fed, for its logits.
        const std::size_t shared = std::min(static_cast<std::size_t>(std::ranges::mismatch(fed, prompt).in1 - fed.begin()), prompt.size() - 1);
        truncate(shared);
        chunkSize = 0;
        const double start = util::seconds();
        std::size_t  done  = shared;
        std::optional<PromptThreads> threads(std::in_place, options.promptThreads);
        while (done < prompt.size() && !(options.cancelled && options.cancelled())) {
            const std::size_t take = std::min<std::size_t>(std::max<std::size_t>(1, promptChunk), prompt.size() - done);
            run({prompt.data() + done, take}, done + take == prompt.size() ? 1 : 0);
            done += take;
        }
        threads.reset();
        counters.promptTokens  = static_cast<std::uint32_t>(done);
        counters.reusedTokens  = static_cast<std::uint32_t>(shared);
        counters.promptSeconds = util::seconds() - start;
        if (done < prompt.size()) {   // cancelled while the prompt was read
            counters.stopReason = "cancelled";
            return withCopies(counters);
        }

        std::mt19937_64 random(seedOf(options));
        Reply           reply(*tokens, options, counters, onToken);
        if (options.maxTokens > 0 && !reply.cancelled()) {
            std::int32_t id = draw(distribution(logits.back(), options), random);
            while (reply.emit(id) && fed.size() < g.maxPositions) {   // the window is full: a length stop
                const std::vector<float>* next = forward(id, true);
                if (reply.cancelled()) break;
                id = draw(distribution(*next, options), random);
            }
        }
        reply.close();
        return withCopies(counters);
    }

}   // namespace

std::unique_ptr<Engine> loadDense(const model::ModelInfo& model, const LoadOptions& options, const std::function<void(double, const std::string&)>& progress) {
    return std::make_unique<Dense>(model, options, progress);
}

}   // namespace lm::engine
