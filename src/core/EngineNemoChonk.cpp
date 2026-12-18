// LocalMind - Mistral 5 (NemoChonk) on the CPU: the reference forward pass, one token at a time.
//
// The model, as its checkpoint and Mistral's reference implementation define it (docs/spec):
//   - three residual streams; every sublayer reads a learned mix of them through an RMSNorm and writes its output
//     back with a learned gain and retention per stream;
//   - 40 blocks, each a mixer followed by at most one feed-forward. 32 mixers are "GDP" linear attention (a
//     recurrent associative memory per head, three delta-rule writes per token), 8 are sparse attention (16 query
//     heads over one shared key/value head, restricted to the 2048 positions an indexer scores highest);
//   - 28 feed-forwards are latent mixtures of experts: the router and the 10 routed experts (of 512, MXFP4) read
//     the block input - before the mixer - projected to 768 dimensions; a shared expert reads the mixer output;
//   - FP8 (E4M3) is part of the model: the activations entering the matrices that carry scales, the attention
//     cache and the indexer are rounded to it, as during training.
module;
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
module lm.engine;
import lm.compute;
import lm.json;
import lm.kernels;
import lm.hw;
import lm.model;
import lm.tokenizer;
import lm.util;

namespace lm::engine {

namespace {

    using kernels::bf16ToFloat;
    using kernels::roundBf16;

    // --- Files ----------------------------------------------------------------------------------------------------

    /// A weight file mapped read-only. Pages come from the page cache: the system memory is the RAM tier, the
    /// file the SSD tier, with no copy between the two.
    class MappedFile {
    public:
        explicit MappedFile(const std::string& path) {
#if defined(_WIN32)
            file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
            LARGE_INTEGER length{};
            GetFileSizeEx(file, &length);
            bytes   = static_cast<std::size_t>(length.QuadPart);
            mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
            data    = mapping != nullptr ? static_cast<const std::uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0)) : nullptr;
            if (data == nullptr) throw std::runtime_error("cannot map " + path);
#else
            const int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("cannot open " + path);
            struct stat st {};
            fstat(fd, &st);
            bytes      = static_cast<std::size_t>(st.st_size);
            void* base = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
            ::close(fd);
            if (base == MAP_FAILED) throw std::runtime_error("cannot map " + path);
            data = static_cast<const std::uint8_t*>(base);
#endif
        }
        ~MappedFile() {
#if defined(_WIN32)
            if (data != nullptr) UnmapViewOfFile(data);
            if (mapping != nullptr) CloseHandle(mapping);
            if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
#else
            if (data != nullptr) munmap(const_cast<std::uint8_t*>(data), bytes);
#endif
        }
        MappedFile(const MappedFile&)            = delete;
        MappedFile& operator=(const MappedFile&) = delete;

        const std::uint8_t* data  = nullptr;
        std::size_t         bytes = 0;

    private:
#if defined(_WIN32)
        HANDLE file = INVALID_HANDLE_VALUE, mapping = nullptr;
#endif
    };

    struct Timer {
        explicit Timer(double& total) : total(total), start(std::chrono::steady_clock::now()) {}
        ~Timer() { total += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); }
        double&                               total;
        std::chrono::steady_clock::time_point start;
    };

    // --- Model description ------------------------------------------------------------------------------------------

    constexpr std::size_t streams = 3;

    /// A matrix of the trunk: BF16, row-major. `scaled`: the checkpoint carries FP8 block scales for it, so its
    /// input activation is quantised (MXFP8); without scales the matrix is plain BF16.
    struct Matrix {
        const std::uint16_t* data = nullptr;
        std::size_t          rows = 0, columns = 0;
        bool                 scaled = false;
        compute::MatrixId    onDevice;   // valid when the device holds a copy
    };

    /// One product y = W x of a batch.
    struct Product {
        const Matrix* matrix;
        const float*  x;
        float*        y;
    };

    struct Connection {
        float read[streams]{}, write[streams]{}, retention[streams]{};
    };

    struct Expert {
        const std::uint8_t *w1 = nullptr, *s1 = nullptr, *w2 = nullptr, *s2 = nullptr;
    };

    struct Block {
        bool linearAttention = true;
        int  feedForward     = 0;   // 0 none, 1 dense, 2 mixture of experts
        int  moeIndex        = -1;

        Connection           attention;
        const std::uint16_t* attentionNorm = nullptr;
        // GDP
        Matrix               wq, wk, wv, woGate, wo, wDecay, wBeta;
        const std::uint16_t *convQ = nullptr, *convK = nullptr, *convV = nullptr, *outputNorm = nullptr;
        std::vector<float>   aLog, dtBias;
        std::vector<float>   memory;      // S[head][value][key], FP32
        std::vector<float>   convState;   // [channel][3]: the last three raw projections, oldest first
        // Sparse attention (wq, wk, wv, wo shared with the fields above)
        Matrix               indexQuery, indexKey, indexHeadWeights;
        const std::uint16_t *indexKeyNormGain = nullptr, *indexKeyNormBias = nullptr, *indexQueryNormGain = nullptr, *indexQueryNormBias = nullptr;
        kernels::QuantizedRows keys, values, indexKeys;   // one row per position, FP8 with the scales of the model's cache

        Connection           ffn;
        const std::uint16_t* ffnNorm = nullptr;
        Matrix               w1, w2;   // dense feed-forward, or the shared expert
        float                shortcutRead[streams]{};
        const std::uint16_t *shortcutNorm = nullptr, *latentNorm = nullptr;
        Matrix               gate, down, up;
        const float*         routerBias = nullptr;
        std::vector<Expert>  experts;
    };

    struct Geometry {
        std::size_t dim = 0, vocabulary = 0;
        // GDP
        std::size_t heads = 0, keyDim = 0, valueDim = 0, updates = 0, convWidth = 0;
        // Sparse attention
        std::size_t queryHeads = 0, headDim = 0, topK = 0, indexHeads = 0, indexDim = 0, maxPositions = 0;
        // Mixture of experts
        std::size_t experts = 0, expertsPerToken = 0, latent = 0, expertHidden = 0;
        float       routedScale = 1, clampScale = 16, normEpsilon = 1e-5F, indexEpsilon = 1e-6F, maxForget = 0.1F;
        bool        biasOnScores = true;
    };

    class NemoChonk final : public Engine {
    public:
        NemoChonk(const model::ModelInfo& info, const LoadOptions& options, const std::function<void(double, const std::string&)>& progress);

        void                      reset() override;
        const std::vector<float>* forward(std::int32_t token, bool wantLogits) override;
        std::uint64_t             position() const override { return fed.size(); }
        Stats                     generate(const std::vector<ChatMessage>& messages, const SamplingOptions& options, const std::function<bool(const TokenEvent&)>& onToken) override;
        const Tokenizer&          tokenizer() const override { return *tokens; }
        Stats                     stats() const override { return counters; }
        std::uint64_t             contextWindow() const override { return g.maxPositions; }
        Json                      description() const override {
            return Json::object()
                .set("backend", device ? "vulkan" : "cpu")
                .set("device", device ? device->name() : std::string("CPU"))
                .set("vramBytes", device ? device->allocatedBytes() : 0)
                .set("matricesOnDevice", matricesOnDevice)
                .set("expertSlots", static_cast<std::uint64_t>(slotOwner.size()))
                .set("expertsTotal", static_cast<std::uint64_t>(usage.size() * g.experts))
                .set("threads", kernels::threads());
        }
        const std::vector<std::vector<std::uint32_t>>& expertUsage() const override { return usage; }

    private:
        const model::Tensor& tensor(const std::string& name) const;
        bool                 has(const std::string& name) const { return byName.contains(name); }
        const std::uint8_t*  bytes(const std::string& name) const;
        const std::uint16_t* vector16(const std::string& name, std::size_t count) const;
        Matrix               matrix(const std::string& prefix);
        std::vector<float>   floats(const std::string& name) const;
        Connection           connection(const std::string& prefix) const;

        /// Runs products together: those whose matrix is on the device go in one submission, the others on the CPU.
        void products(std::initializer_list<Product> batch);
        void upload(Matrix& m, std::uint64_t& budget);

        /// Brings the state to the longest usable prefix of `prompt` and returns its length.
        std::size_t resume(const std::vector<std::int32_t>& prompt);
        void        saveCheckpoint();
        void        restoreCheckpoint();

        /// y = bf16(W x~): the activation is quantised first when the matrix carries scales.
        void linear(const Matrix& m, const float* x, float* y, bool round = true);
        void readNorm(const float* factors, const std::uint16_t* gain, float* out);
        void write(const Connection& c, const float* update);
        void feedForward(const Matrix& w1, const Matrix& w2, const float* in, float* out);
        void linearAttention(Block& b, const float* x, float* out);
        void sparseAttention(Block& b, const float* x, float* out);
        void routedExperts(Block& b, const float* shortcut, float* out);

        Geometry                                          g;
        bool                                              quantize = true;
        std::vector<std::unique_ptr<MappedFile>>          files;
        std::vector<std::vector<std::uint16_t>>           owned;   // FP8-rounded matrices
        std::unique_ptr<compute::Device>                  device;
        std::uint32_t                                     matricesOnDevice = 0;
        // Expert cache: which slot of the device memory holds which (layer, expert); filled on demand.
        std::vector<std::vector<std::int32_t>>            slotOf;      // [moe layer][expert], -1 when not cached
        std::vector<std::uint32_t>                        slotOwner;   // slot -> layer * experts + expert
        std::uint32_t                                     slotsUsed = 0, replacementsLeft = 0;
        std::mt19937                                      cacheRandom{12345};
        std::unordered_map<std::string_view, const model::Tensor*> byName;
        std::vector<model::Tensor>                        tensors;
        std::unique_ptr<Tokenizer>                        tokens;
        std::vector<Block>                                blocks;
        const std::uint16_t *                             embedding = nullptr, *finalNorm = nullptr;
        Matrix                                            head;
        float                                             readout[streams]{};

        std::vector<float>                      residual;   // streams x dim, BF16 values
        std::vector<float>                      logits;
        std::vector<float>                      scratch, normed, shortcut, update, extra, quantized;
        std::vector<std::int32_t>               fed;               // the tokens the state has seen
        bool                                    midToken = false;  // a token was left half computed: the state is lost
        /// The recurrent state after `position` tokens. The attention caches only grow: cutting them is enough.
        struct Checkpoint {
            std::size_t        position = 0;   // 0: none
            std::vector<float> recurrent;      // memory then convState of every GDP block
        };
        Checkpoint                              checkpoint;
        Stats                                   counters;
        std::vector<std::vector<std::uint32_t>> usage;
    };

    // --- Loading ----------------------------------------------------------------------------------------------------

    const model::Tensor& NemoChonk::tensor(const std::string& name) const {
        const auto found = byName.find(name);
        if (found == byName.end()) throw std::runtime_error("tensor missing from the checkpoint: " + name);
        return *found->second;
    }
    const std::uint8_t* NemoChonk::bytes(const std::string& name) const {
        const auto& t = tensor(name);
        return files[t.shard]->data + t.offset;
    }
    const std::uint16_t* NemoChonk::vector16(const std::string& name, std::size_t count) const {
        const auto& t = tensor(name);
        if (t.dtype != model::DType::bf16 || t.size != count * 2) throw std::runtime_error("unexpected shape or type for " + name);
        return reinterpret_cast<const std::uint16_t*>(files[t.shard]->data + t.offset);
    }
    Matrix NemoChonk::matrix(const std::string& prefix) {
        const auto& t = tensor(prefix + ".weight");
        if (t.dtype != model::DType::bf16 || t.shape.size() != 2) throw std::runtime_error("expected a BF16 matrix: " + prefix);
        const auto*       stored = reinterpret_cast<const std::uint16_t*>(files[t.shard]->data + t.offset);
        const std::size_t rows = t.shape[0], columns = t.shape[1];
        if (!has(prefix + ".qscale_weight")) return {stored, rows, columns, false, {}};

        // The checkpoint keeps the latent weights of quantisation-aware training; the weights the model runs with
        // are their FP8 rounding under the stored block scales (one power of two per 32 inputs of each output).
        // They are computed once here and kept as BF16, which represents every E4M3 value exactly.
        const auto& scaleTensor = tensor(prefix + ".qscale_weight");
        if (scaleTensor.dtype != model::DType::f32 || scaleTensor.shape.size() != 2 || scaleTensor.shape[0] != rows || scaleTensor.shape[1] * 32 != columns)
            throw std::runtime_error("unexpected FP8 scales for " + prefix);
        const auto* scales = reinterpret_cast<const float*>(files[scaleTensor.shard]->data + scaleTensor.offset);
        owned.emplace_back(rows * columns);
        std::uint16_t* effective = owned.back().data();
        kernels::parallelFor(rows, 8, [&](std::size_t begin, std::size_t end) {
            for (std::size_t r = begin; r < end; ++r)
                for (std::size_t block = 0; block < columns / 32; ++block) {
                    const float scale = scales[r * (columns / 32) + block], inverse = scale > 0 ? 1.0F / scale : 0.0F;
                    for (std::size_t i = block * 32; i < block * 32 + 32; ++i) {
                        const float value        = kernels::roundE4M3(bf16ToFloat(stored[r * columns + i]) * inverse) * scale;
                        effective[r * columns + i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
                    }
                }
        });
        return {effective, rows, columns, true, {}};
    }
    std::vector<float> NemoChonk::floats(const std::string& name) const {
        const auto&        t = tensor(name);
        std::vector<float> out;
        const auto*        p = files[t.shard]->data + t.offset;
        if (t.dtype == model::DType::bf16) {
            out.resize(t.size / 2);
            for (std::size_t i = 0; i < out.size(); ++i) {
                std::uint16_t bits;
                std::memcpy(&bits, p + 2 * i, 2);
                out[i] = bf16ToFloat(bits);
            }
        }
        else if (t.dtype == model::DType::f32) {
            out.resize(t.size / 4);
            std::memcpy(out.data(), p, t.size);
        }
        else
            throw std::runtime_error("unexpected type for " + name);
        return out;
    }
    Connection NemoChonk::connection(const std::string& prefix) const {
        Connection c;
        const auto read      = floats(prefix + ".reader.read_logit");
        const auto write     = floats(prefix + ".writer.write_logit");
        const auto retention = floats(prefix + ".writer.discount.retention_logit");
        for (std::size_t s = 0; s < streams; ++s) {
            c.read[s]      = roundBf16(kernels::sigmoid(read[s]));   // the read factor is applied in the model dtype
            c.write[s]     = 2.0F * kernels::sigmoid(write[s]);
            c.retention[s] = 1.0F - g.maxForget * kernels::sigmoid(-retention[s]);
        }
        return c;
    }

    NemoChonk::NemoChonk(const model::ModelInfo& info, const LoadOptions& options, const std::function<void(double, const std::string&)>& progress) {
        if (!info.complete || info.tensors.empty()) throw std::runtime_error("the model is not completely present on this machine");
        quantize = options.trainedQuantization;
        if (options.threads > 0) kernels::setThreads(options.threads);
        tensors = info.tensors;
        for (const auto& t : tensors) byName.emplace(t.name, &t);
        for (std::size_t i = 0; i < info.shards.size(); ++i) {
            if (progress) progress(0.1 * static_cast<double>(i) / static_cast<double>(info.shards.size()), "mapping the weight files");
            files.push_back(std::make_unique<MappedFile>(info.shards[i]));
        }
        if (progress) progress(0.1, "loading the tokeniser");
        tokens = std::make_unique<Tokenizer>((std::filesystem::path(info.directory) / "tekken.json").string());

        const Json& p        = info.parameters;
        g.dim                = static_cast<std::size_t>(p["dim"].asInt());
        g.vocabulary         = static_cast<std::size_t>(p["vocab_size"].asInt());
        g.normEpsilon        = static_cast<float>(p["norm_eps"].asNumber(1e-5));
        g.heads              = static_cast<std::size_t>(p["gdp"]["n_qk_heads"].asInt());
        g.keyDim             = static_cast<std::size_t>(p["gdp"]["qk_head_dim"].asInt());
        g.valueDim           = static_cast<std::size_t>(p["gdp"]["v_head_dim"].asInt());
        g.updates            = static_cast<std::size_t>(p["gdp"]["num_householder"].asInt());
        g.convWidth          = static_cast<std::size_t>(p["gdp"]["conv_kernel_size"].asInt());
        g.queryHeads         = static_cast<std::size_t>(p["n_heads"].asInt());
        g.headDim            = static_cast<std::size_t>(p["head_dim"].asInt());
        g.topK               = static_cast<std::size_t>(p["dsa"]["topk"].asInt());
        g.indexHeads         = static_cast<std::size_t>(p["dsa"]["n_heads"].asInt());
        g.indexDim           = static_cast<std::size_t>(p["dsa"]["head_dim"].asInt());
        g.indexEpsilon       = static_cast<float>(p["dsa"]["norm_eps"].asNumber(1e-6));
        g.maxPositions       = static_cast<std::size_t>(p["max_position_embeddings"].asInt(1048576));
        g.experts            = static_cast<std::size_t>(p["moe"]["num_experts"].asInt());
        g.expertsPerToken    = static_cast<std::size_t>(p["moe"]["num_experts_per_tok"].asInt());
        g.latent             = static_cast<std::size_t>(p["moe"]["expert_latent_dim"].asInt());
        g.expertHidden       = static_cast<std::size_t>(p["moe"]["expert_hidden_dim"].asInt());
        g.routedScale        = static_cast<float>(p["moe"]["routed_scale"].asNumber(1.0));
        g.biasOnScores       = p["moe"]["router_bias_space"].asString("score") == "score";
        g.clampScale         = static_cast<float>(p["squared_relu_tanh_clamp_scale"].asNumber(16.0));
        g.maxForget          = static_cast<float>(p["residual"]["wide_residual"]["retention"]["max_forget"].asNumber(0.1));
        if (static_cast<std::size_t>(p["residual"]["wide_residual"]["num_residuals"].asInt()) != streams) throw std::runtime_error("this engine expects three residual streams");
        if (g.convWidth != 4 || p["n_kv_heads"].asInt() != 1) throw std::runtime_error("unsupported attention geometry");
        if (p["gdp"]["output_gate"].asString() != "mamba2" || p["ffn_type"].asString() != "squared_relu") throw std::runtime_error("unsupported layer variant");

        // The pattern lists sublayers; tensors are named by sublayer index: M and * open a block, - and E complete it.
        const auto pattern = p["hybrid_layer_pattern"].asString();
        for (std::size_t i = 0; i < pattern.size(); ++i) {
            const char symbol = pattern[i];
            if (symbol != 'M' && symbol != '*') throw std::runtime_error("malformed hybrid_layer_pattern");
            if (progress) progress(0.1 + 0.9 * static_cast<double>(i) / static_cast<double>(pattern.size()), "resolving the layers");
            Block       b;
            const auto  layer     = "layers." + std::to_string(i);
            const auto  attention = layer + ".attention";
            b.linearAttention     = symbol == 'M';
            b.attention           = connection(layer + ".attention_connection");
            b.attentionNorm       = vector16(layer + ".attention_norm.weight", g.dim);
            b.wq                  = matrix(attention + ".wq");
            b.wk                  = matrix(attention + ".wk");
            b.wv                  = matrix(attention + ".wv");
            b.wo                  = matrix(attention + ".wo");
            if (b.linearAttention) {
                const std::size_t q = g.heads * g.keyDim, k = q * g.updates, v = g.heads * g.valueDim * g.updates;
                b.woGate     = matrix(attention + ".wo_gate");
                b.wDecay     = matrix(attention + ".w_decay");
                b.wBeta      = matrix(attention + ".w_beta");
                b.convQ      = vector16(attention + ".q_conv1d.weight", q * g.convWidth);
                b.convK      = vector16(attention + ".k_conv1d.weight", k * g.convWidth);
                b.convV      = vector16(attention + ".v_conv1d.weight", v * g.convWidth);
                b.outputNorm = vector16(attention + ".o_norm.weight", g.heads * g.valueDim);
                b.aLog       = floats(attention + ".decay.A_log");
                b.dtBias     = floats(attention + ".decay.dt_bias");
                if (b.wq.rows != q || b.wk.rows != k || b.wv.rows != v) throw std::runtime_error("unexpected linear attention shapes in " + layer);
            }
            else {
                b.indexQuery         = matrix(attention + ".indexer.wq_b");
                b.indexKey           = matrix(attention + ".indexer.wk");
                b.indexHeadWeights   = matrix(attention + ".indexer.weights_proj");
                b.indexKeyNormGain   = vector16(attention + ".indexer.k_norm.weight", g.indexDim);
                b.indexKeyNormBias   = vector16(attention + ".indexer.k_norm.bias", g.indexDim);
                b.indexQueryNormGain = vector16(attention + ".indexer.q_input_norm.weight", g.dim);
                b.indexQueryNormBias = vector16(attention + ".indexer.q_input_norm.bias", g.dim);
                if (b.wq.rows != g.queryHeads * g.headDim || b.wk.rows != g.headDim) throw std::runtime_error("unexpected sparse attention shapes in " + layer);
                // The cache holds FP8 with one scale per half vector for keys and values, one per key for the indexer.
                b.keys      = kernels::QuantizedRows(g.headDim, g.headDim / 2, quantize);
                b.values    = kernels::QuantizedRows(g.headDim, g.headDim / 2, quantize);
                b.indexKeys = kernels::QuantizedRows(g.indexDim, g.indexDim, quantize);
            }
            if (i + 1 < pattern.size() && (pattern[i + 1] == '-' || pattern[i + 1] == 'E')) {
                // Megatron naming: a dense feed-forward is a sublayer of its own, a mixture of experts is stored
                // under the sublayer of its mixer (the index of the E sublayer stays empty).
                const auto ffn = "layers." + std::to_string(pattern[i + 1] == '-' ? i + 1 : i);
                b.ffn          = connection(ffn + ".ffn_connection");
                b.ffnNorm      = vector16(ffn + ".ffn_norm.weight", g.dim);
                if (pattern[i + 1] == '-') {
                    b.feedForward = 1;
                    b.w1          = matrix(ffn + ".ffn.ffn.w1");
                    b.w2          = matrix(ffn + ".ffn.ffn.w2");
                }
                else {
                    b.feedForward = 2;
                    b.moeIndex    = static_cast<int>(usage.size());
                    usage.emplace_back(g.experts, 0U);
                    b.w1         = matrix(ffn + ".shared_experts.w1");
                    b.w2         = matrix(ffn + ".shared_experts.w2");
                    b.gate       = matrix(ffn + ".gate");
                    b.down       = matrix(ffn + ".routed_expert_down_proj");
                    b.up         = matrix(ffn + ".routed_expert_up_proj");
                    b.latentNorm = vector16(ffn + ".routed_expert_norm.weight", g.latent);
                    b.shortcutNorm = vector16(ffn + ".shortcut_moe_pre_norm.weight", g.dim);
                    const auto read = floats(ffn + ".shortcut_moe_reader.read_logit");
                    for (std::size_t s = 0; s < streams; ++s) b.shortcutRead[s] = roundBf16(kernels::sigmoid(read[s]));
                    const auto& bias = tensor(ffn + ".router_biases");
                    if (bias.dtype != model::DType::f32) throw std::runtime_error("router biases are expected in FP32");
                    b.routerBias = reinterpret_cast<const float*>(files[bias.shard]->data + bias.offset);
                    b.experts.resize(g.experts);
                    for (std::size_t e = 0; e < g.experts; ++e) {
                        const auto expert = ffn + ".experts." + std::to_string(e);
                        const auto& w1    = tensor(expert + ".w1.weight");
                        if (w1.dtype != model::DType::u8 || w1.shape.size() != 2 || w1.shape[0] != g.expertHidden || w1.shape[1] * 2 != g.latent)
                            throw std::runtime_error("unexpected MXFP4 expert shape in " + expert);
                        b.experts[e] = {bytes(expert + ".w1.weight"), bytes(expert + ".w1.weight_scale"), bytes(expert + ".w2.weight"), bytes(expert + ".w2.weight_scale")};
                    }
                }
                ++i;
            }
            blocks.push_back(std::move(b));
        }
        embedding = vector16("tok_embeddings.weight", g.vocabulary * g.dim);
        finalNorm = vector16("norm.weight", g.dim);
        head      = matrix("output");
        const auto read = floats("wide_residual_readout.read_logit");
        for (std::size_t s = 0; s < streams; ++s) readout[s] = roundBf16(kernels::sigmoid(read[s]));

        if (options.gpu >= 0) {
            // The trunk and the head go to the device memory, in the order the layers run; what does not fit the
            // budget stays on the CPU. The routed experts are computed by the CPU in this version.
            device               = compute::open(options.gpu);
            std::uint64_t budget = options.vramBudgetBytes;
            if (budget == 0) {
                std::uint64_t used = 0, total = 0, shared = 0;
                budget = hw::vulkanMemoryBudget(options.gpu, used, total, shared) && total > used ? total - used : std::uint64_t{8} << 30;
                budget -= std::min<std::uint64_t>(budget / 2, std::uint64_t{1} << 30);
            }
            upload(head, budget);
            for (std::size_t i = 0; i < blocks.size(); ++i) {
                if (progress) progress(static_cast<double>(i) / static_cast<double>(blocks.size()), "copying the trunk to the GPU");
                Block& b = blocks[i];
                for (Matrix* m : {&b.wq, &b.wk, &b.wv, &b.wo, &b.woGate, &b.wDecay, &b.wBeta, &b.indexQuery, &b.indexKey, &b.indexHeadWeights, &b.w1, &b.w2, &b.gate, &b.down, &b.up})
                    upload(*m, budget);
            }
            // What is left of the budget becomes the expert cache. Unless it holds every expert, it starts empty and
            // fills as the router asks: no waiting at load, and the cache holds what this conversation uses.
            const std::uint64_t expertBytes = g.expertHidden * g.latent + g.expertHidden * g.latent / 16;
            const auto          wanted      = static_cast<std::uint32_t>(std::min<std::uint64_t>(budget / expertBytes, usage.size() * g.experts));
            if (wanted > 0 && g.expertsPerToken <= 16) {
                device->configureExperts(g.latent, g.expertHidden, g.clampScale, quantize, wanted);
                slotOf.assign(usage.size(), std::vector<std::int32_t>(g.experts, -1));
                slotOwner.assign(device->expertSlots(), UINT32_MAX);
                // When every expert fits there is nothing to choose: copy them all now, rather than have the CPU compute
                // each one the first time the router asks for it.
                if (slotOwner.size() >= usage.size() * g.experts) {
                    std::vector<compute::Device::ExpertUpload> uploads(g.experts);
                    for (const Block& b : blocks) {
                        if (b.feedForward != 2) continue;
                        const auto layer = static_cast<std::size_t>(b.moeIndex);
                        if (progress) progress(static_cast<double>(layer) / static_cast<double>(usage.size()), "copying the experts to the GPU");
                        for (std::size_t e = 0; e < g.experts; ++e) {
                            const std::uint32_t slot = slotsUsed++;
                            slotOf[layer][e]         = static_cast<std::int32_t>(slot);
                            slotOwner[slot]          = static_cast<std::uint32_t>(layer * g.experts + e);
                            uploads[e]               = {slot, b.experts[e].w1, b.experts[e].s1, b.experts[e].w2, b.experts[e].s2};
                        }
                        device->storeExperts(uploads);
                    }
                }
            }
        }

        residual.resize(streams * g.dim);
        logits.resize(g.vocabulary);
        normed.resize(g.dim);
        shortcut.resize(g.dim);
        update.resize(g.dim);
        extra.resize(g.dim);
        reset();
        if (progress) progress(1.0, "ready");
    }

    void NemoChonk::reset() {
        fed.clear();
        midToken            = false;
        checkpoint.position = 0;
        counters            = Stats{};
        for (auto& b : blocks) {
            if (b.linearAttention) {
                b.memory.assign(g.heads * g.valueDim * g.keyDim, 0.0F);
                b.convState.assign((b.wq.rows + b.wk.rows + b.wv.rows) * (g.convWidth - 1), 0.0F);
            }
            else {
                b.keys.clear();
                b.values.clear();
                b.indexKeys.clear();
            }
        }
    }

    void NemoChonk::saveCheckpoint() {
        checkpoint.recurrent.clear();
        for (const auto& b : blocks) {
            if (!b.linearAttention) continue;
            checkpoint.recurrent.insert(checkpoint.recurrent.end(), b.memory.begin(), b.memory.end());
            checkpoint.recurrent.insert(checkpoint.recurrent.end(), b.convState.begin(), b.convState.end());
        }
        checkpoint.position = fed.size();
    }

    void NemoChonk::restoreCheckpoint() {
        const float* from = checkpoint.recurrent.data();
        for (auto& b : blocks) {
            if (b.linearAttention) {
                for (auto* state : {&b.memory, &b.convState}) {
                    std::copy_n(from, state->size(), state->data());
                    from += state->size();
                }
            }
            else {
                b.keys.truncate(checkpoint.position);
                b.values.truncate(checkpoint.position);
                b.indexKeys.truncate(checkpoint.position);
            }
        }
        fed.resize(checkpoint.position);
    }

    std::size_t NemoChonk::resume(const std::vector<std::int32_t>& prompt) {
        const std::size_t from = midToken ? 0 : resumePoint(fed, checkpoint.position, prompt);
        if (from == 0) reset();
        else if (from < fed.size()) restoreCheckpoint();
        counters = Stats{};
        return from;
    }

    // --- Building blocks --------------------------------------------------------------------------------------------

    void NemoChonk::upload(Matrix& m, std::uint64_t& budget) {
        const std::uint64_t bytes = static_cast<std::uint64_t>(m.rows) * m.columns * 2;
        if (m.data == nullptr || bytes > budget || m.columns % 8 != 0) return;
        try {
            m.onDevice = device->addMatrix(m.data, m.rows, m.columns);
            budget -= bytes;
            ++matricesOnDevice;
        }
        catch (const std::exception&) {
            budget = 0;   // the device is full: everything else stays on the CPU
        }
    }

    void NemoChonk::products(std::initializer_list<Product> batch) {
        std::vector<compute::Operation> onDevice;
        for (const auto& p : batch) {
            if (device && p.matrix->onDevice.valid()) onDevice.push_back({p.matrix->onDevice, p.x, p.y});
            else kernels::matvecBf16(p.matrix->data, p.matrix->rows, p.matrix->columns, p.x, p.y);
        }
        if (!onDevice.empty()) device->run(onDevice);
    }

    void NemoChonk::linear(const Matrix& m, const float* x, float* y, bool round) {
        const float* input = x;
        if (m.scaled && quantize) {
            quantized.assign(x, x + m.columns);
            kernels::fakeQuantFp8(quantized.data(), m.columns, 32);
            input = quantized.data();
        }
        products({{&m, input, y}});
        if (round)
            for (std::size_t i = 0; i < m.rows; ++i) y[i] = roundBf16(y[i]);
    }

    void NemoChonk::readNorm(const float* factors, const std::uint16_t* gain, float* out) {
        scratch.resize(g.dim);
        for (std::size_t i = 0; i < g.dim; ++i) {
            float mix = 0;
            for (std::size_t s = 0; s < streams; ++s) mix = std::fma(factors[s], residual[s * g.dim + i], mix);
            scratch[i] = roundBf16(mix);
        }
        kernels::rmsNorm(scratch.data(), gain, g.dim, g.normEpsilon, out);
    }

    void NemoChonk::write(const Connection& c, const float* u) {
        for (std::size_t s = 0; s < streams; ++s) {
            float* stream = residual.data() + s * g.dim;
            for (std::size_t i = 0; i < g.dim; ++i) stream[i] = roundBf16(std::fma(u[i], c.write[s], stream[i] * c.retention[s]));
        }
    }

    void NemoChonk::feedForward(const Matrix& w1, const Matrix& w2, const float* in, float* out) {
        std::vector<float> hidden(w1.rows);
        linear(w1, in, hidden.data());
        kernels::clampedRelu2(hidden.data(), hidden.size(), g.clampScale);
        linear(w2, hidden.data(), out);
    }

    /// Gated DeltaProduct: per head, a matrix memory S (value x key). Each token decays S once, writes three
    /// (key, value) pairs with the delta rule, then reads with its query.
    void NemoChonk::linearAttention(Block& b, const float* x, float* out) {
        const std::size_t qDim = b.wq.rows, kDim = b.wk.rows, vDim = b.wv.rows, channels = qDim + kDim + vDim, outDim = g.heads * g.valueDim;
        std::vector<float> mixed(channels), gateLogits(outDim), decayLogits(g.heads), betaLogits(g.heads * g.updates);
        // None of these matrices carries scales: plain BF16 products of the same input, rounded to BF16.
        products({{&b.wq, x, mixed.data()}, {&b.wk, x, mixed.data() + qDim}, {&b.wv, x, mixed.data() + qDim + kDim},
                  {&b.woGate, x, gateLogits.data()}, {&b.wDecay, x, decayLogits.data()}, {&b.wBeta, x, betaLogits.data()}});
        for (auto* v : {&mixed, &gateLogits, &decayLogits, &betaLogits})
            for (auto& e : *v) e = roundBf16(e);

        // Causal depthwise convolution over the last four raw projections (column 3 is the current token), then SiLU.
        std::vector<float> conv(channels);
        const auto         convolve = [&](const std::uint16_t* filter, std::size_t first, std::size_t count) {
            for (std::size_t c = 0; c < count; ++c) {
                float*        state = b.convState.data() + (first + c) * 3;
                const float   raw   = mixed[first + c];
                float         acc   = state[0] * bf16ToFloat(filter[c * 4]);
                acc += state[1] * bf16ToFloat(filter[c * 4 + 1]);
                acc += state[2] * bf16ToFloat(filter[c * 4 + 2]);
                acc += raw * bf16ToFloat(filter[c * 4 + 3]);
                conv[first + c] = roundBf16(kernels::silu(acc));
                state[0]        = state[1];
                state[1]        = state[2];
                state[2]        = raw;
            }
        };
        convolve(b.convQ, 0, qDim);
        convolve(b.convK, qDim, kDim);
        convolve(b.convV, qDim + kDim, vDim);

        std::vector<float> read(outDim);
        const float        readScale = 1.0F / std::sqrt(static_cast<float>(g.keyDim));
        const auto         normalize = [&](const float* v, float* unit) {
            const float inverse = 1.0F / std::sqrt(kernels::dot(v, v, g.keyDim) + 1e-6F);
            for (std::size_t i = 0; i < g.keyDim; ++i) unit[i] = v[i] * inverse;
        };
        kernels::parallelFor(g.heads, 2, [&](std::size_t begin, std::size_t end) {
            std::vector<float> unit(g.keyDim);
            for (std::size_t h = begin; h < end; ++h) {
                float*      memory = b.memory.data() + h * g.valueDim * g.keyDim;
                const float t      = decayLogits[h] + b.dtBias[h];
                const float decay  = std::exp(-std::exp(b.aLog[h]) * (t <= 20.0F ? std::log1p(std::exp(t)) : t));
                for (std::size_t i = 0; i < g.valueDim * g.keyDim; ++i) memory[i] *= decay;
                for (std::size_t j = 0; j < g.updates; ++j) {
                    normalize(conv.data() + qDim + (h * g.updates + j) * g.keyDim, unit.data());
                    const float* value = conv.data() + qDim + kDim + (h * g.updates + j) * g.valueDim;
                    const float  beta  = kernels::sigmoid(betaLogits[h * g.updates + j]);
                    for (std::size_t v = 0; v < g.valueDim; ++v) {
                        float*      row      = memory + v * g.keyDim;
                        const float residue  = beta * (value[v] - kernels::dot(row, unit.data(), g.keyDim));
                        for (std::size_t k = 0; k < g.keyDim; ++k) row[k] += residue * unit[k];
                    }
                }
                normalize(conv.data() + h * g.keyDim, unit.data());
                for (std::size_t v = 0; v < g.valueDim; ++v) read[h * g.valueDim + v] = roundBf16(kernels::dot(memory + v * g.keyDim, unit.data(), g.keyDim) * readScale);
            }
        });

        // Output gate (SiLU of its own projection) before a per-head RMSNorm, then the output projection.
        std::vector<float> gated(outDim);
        for (std::size_t h = 0; h < g.heads; ++h) {
            float* group = gated.data() + h * g.valueDim;
            double sum   = 0;
            for (std::size_t v = 0; v < g.valueDim; ++v) {
                group[v] = read[h * g.valueDim + v] * kernels::silu(gateLogits[h * g.valueDim + v]);
                sum += static_cast<double>(group[v]) * group[v];
            }
            const float inverse = 1.0F / std::sqrt(static_cast<float>(sum / static_cast<double>(g.valueDim)) + g.normEpsilon);
            for (std::size_t v = 0; v < g.valueDim; ++v) group[v] = roundBf16(group[v] * inverse * bf16ToFloat(b.outputNorm[h * g.valueDim + v]));
        }
        linear(b.wo, gated.data(), out);
    }

    /// Sparse multi-query attention without positional encoding: the indexer chooses at most topK past positions;
    /// below topK tokens every position is taken and this is plain causal attention.
    void NemoChonk::sparseAttention(Block& b, const float* x, float* out) {
        const std::size_t d = g.headDim, queryDim = g.queryHeads * d;
        // q, k and v share one quantisation of the input.
        std::vector<float> xq(x, x + g.dim);
        const float*       input = x;
        if (quantize && b.wq.scaled) {
            kernels::fakeQuantFp8(xq.data(), g.dim, 32);
            input = xq.data();
        }
        std::vector<float> query(queryDim), key(d), value(d), indexed(g.indexDim + g.indexHeads);
        products({{&b.wq, input, query.data()}, {&b.wk, input, key.data()}, {&b.wv, input, value.data()},
                  {&b.indexKey, x, indexed.data()}, {&b.indexHeadWeights, x, indexed.data() + g.indexDim}});   // the indexer reads the unquantised input
        for (auto* v : {&query, &key, &value, &indexed})
            for (auto& e : *v) e = roundBf16(e);
        // The attention cache is FP8 with one scale per half vector; the current token is read back from it like the others.
        b.keys.push(key.data());
        b.values.push(value.data());

        // Indexer key of this position: LayerNorm of its projection, stored in FP8 with one scale.
        {
            double mean = 0, variance = 0;
            for (std::size_t i = 0; i < g.indexDim; ++i) mean += indexed[i];
            mean /= static_cast<double>(g.indexDim);
            for (std::size_t i = 0; i < g.indexDim; ++i) variance += (indexed[i] - mean) * (indexed[i] - mean);
            const float inverse = 1.0F / std::sqrt(static_cast<float>(variance / static_cast<double>(g.indexDim)) + g.indexEpsilon);
            std::vector<float> normedKey(g.indexDim);
            for (std::size_t i = 0; i < g.indexDim; ++i)
                normedKey[i] = roundBf16((indexed[i] - static_cast<float>(mean)) * inverse * bf16ToFloat(b.indexKeyNormGain[i]) + bf16ToFloat(b.indexKeyNormBias[i]));
            b.indexKeys.push(normedKey.data());
        }

        const std::size_t          positions = b.keys.rows();
        std::vector<std::uint32_t> selected;
        if (positions > g.topK) {
            // Query side of the indexer: its own LayerNorm, an FP8 projection to indexHeads x indexDim, one scale per head.
            std::vector<float> queryInput(g.dim), indexQuery(g.indexHeads * g.indexDim);
            double             mean = 0, variance = 0;
            for (std::size_t i = 0; i < g.dim; ++i) mean += x[i];
            mean /= static_cast<double>(g.dim);
            for (std::size_t i = 0; i < g.dim; ++i) variance += (x[i] - mean) * (x[i] - mean);
            const float inverse = 1.0F / std::sqrt(static_cast<float>(variance / static_cast<double>(g.dim)) + g.indexEpsilon);
            for (std::size_t i = 0; i < g.dim; ++i)
                queryInput[i] = roundBf16((x[i] - static_cast<float>(mean)) * inverse * bf16ToFloat(b.indexQueryNormGain[i]) + bf16ToFloat(b.indexQueryNormBias[i]));
            linear(b.indexQuery, queryInput.data(), indexQuery.data());
            if (quantize) kernels::fakeQuantFp8(indexQuery.data(), indexQuery.size(), g.indexDim);
            const float        headScale = 1.0F / std::sqrt(static_cast<float>(g.indexDim)) / std::sqrt(static_cast<float>(g.indexHeads));
            std::vector<float> headWeights(g.indexHeads);
            for (std::size_t h = 0; h < g.indexHeads; ++h) headWeights[h] = indexed[g.indexDim + h] * headScale;
            selected = kernels::indexerSelect(indexQuery.data(), headWeights.data(), g.indexHeads, b.indexKeys, g.topK);
            // The selection must be topK distinct cached positions, in increasing order.
            ++counters.indexerRuns;
            if (selected.size() != g.topK || selected.back() >= positions || std::adjacent_find(selected.begin(), selected.end(), std::greater_equal<>{}) != selected.end())
                ++counters.selectionFaults;
        }
        else {
            selected.resize(positions);
            std::iota(selected.begin(), selected.end(), 0U);
        }

        // The selected keys and values, decoded once for the sixteen query heads.
        std::vector<float> keyRows(selected.size() * d), valueRows(selected.size() * d);
        b.keys.gather(selected.data(), selected.size(), keyRows.data());
        b.values.gather(selected.data(), selected.size(), valueRows.data());

        std::vector<float> attended(queryDim);
        const float        scale = 1.0F / std::sqrt(static_cast<float>(d));
        kernels::parallelFor(g.queryHeads, selected.size() > 256 ? 1 : g.queryHeads, [&](std::size_t begin, std::size_t end) {
            std::vector<float> weight(selected.size());
            for (std::size_t h = begin; h < end; ++h) {
                const float* q       = query.data() + h * d;
                float        maximum = -INFINITY;
                for (std::size_t n = 0; n < selected.size(); ++n) {
                    weight[n] = kernels::dot(q, keyRows.data() + n * d, d) * scale;
                    maximum   = std::max(maximum, weight[n]);
                }
                double total = 0;
                for (auto& w : weight) {
                    w = std::exp(w - maximum);
                    total += w;
                }
                float* o = attended.data() + h * d;
                std::fill(o, o + d, 0.0F);
                for (std::size_t n = 0; n < selected.size(); ++n) {
                    const float  p = roundBf16(weight[n]);
                    const float* v = valueRows.data() + n * d;
                    if (p != 0.0F)
                        for (std::size_t i = 0; i < d; ++i) o[i] += p * v[i];
                }
                const float inverse = static_cast<float>(1.0 / total);
                for (std::size_t i = 0; i < d; ++i) o[i] = roundBf16(o[i] * inverse);
            }
        });
        linear(b.wo, attended.data(), out);
    }

    /// The routed half of a mixture of experts: sigmoid router with load-balancing biases, top-k experts evaluated
    /// in the 768-dimensional latent space, weighted sum, norm, projection back to the model width.
    void NemoChonk::routedExperts(Block& b, const float* in, float* out) {
        std::vector<float> routerLogits(g.experts), latent(g.latent);
        products({{&b.gate, in, routerLogits.data()}, {&b.down, in, latent.data()}});   // router logits stay FP32
        for (auto& e : latent) e = roundBf16(e);
        std::vector<float>         sortKey(g.experts);
        std::vector<std::uint32_t> order(g.experts);
        for (std::size_t e = 0; e < g.experts; ++e) sortKey[e] = g.biasOnScores ? kernels::sigmoid(routerLogits[e]) + b.routerBias[e] : routerLogits[e] + b.routerBias[e];
        std::iota(order.begin(), order.end(), 0U);
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(g.expertsPerToken), order.end(),
                          [&](std::uint32_t l, std::uint32_t r) { return sortKey[l] != sortKey[r] ? sortKey[l] > sortKey[r] : l < r; });
        std::vector<float> weight(g.expertsPerToken);
        float              total = 0;
        for (std::size_t k = 0; k < g.expertsPerToken; ++k) total += weight[k] = kernels::sigmoid(routerLogits[order[k]]);
        for (auto& w : weight) w = w / total * g.routedScale;

        if (quantize) kernels::fakeQuantFp8(latent.data(), g.latent, 32);   // W4A8: the experts read an FP8 activation

        // Experts present in the device cache are evaluated there while the CPU computes the others in place.
        std::vector<float>         outputs(g.expertsPerToken * g.latent), fromDevice;
        std::vector<std::uint32_t> cachedSlots, cachedIndex, missing;
        const auto                 layer = static_cast<std::size_t>(b.moeIndex);
        for (std::size_t k = 0; k < g.expertsPerToken; ++k) {
            if (!slotOf.empty() && slotOf[layer][order[k]] >= 0) {
                cachedSlots.push_back(static_cast<std::uint32_t>(slotOf[layer][order[k]]));
                cachedIndex.push_back(static_cast<std::uint32_t>(k));
            }
            else
                missing.push_back(static_cast<std::uint32_t>(k));
        }
        if (!cachedSlots.empty()) device->submitExperts(cachedSlots, latent.data());
        kernels::parallelFor(missing.size(), 1, [&](std::size_t begin, std::size_t end) {
            std::vector<float> hidden(g.expertHidden);
            for (std::size_t m = begin; m < end; ++m) {
                const std::size_t k      = missing[m];
                const Expert&     expert = b.experts[order[k]];
                kernels::matvecMxfp4(expert.w1, expert.s1, g.expertHidden, g.latent, latent.data(), hidden.data());
                for (auto& hValue : hidden) hValue = roundBf16(hValue);
                kernels::clampedRelu2(hidden.data(), g.expertHidden, g.clampScale);
                if (quantize) kernels::fakeQuantFp8(hidden.data(), g.expertHidden, 32);
                kernels::matvecMxfp4(expert.w2, expert.s2, g.latent, g.expertHidden, hidden.data(), outputs.data() + k * g.latent);
            }
        });
        if (!cachedSlots.empty()) {
            fromDevice.resize(cachedSlots.size() * g.latent);
            device->collectExperts(fromDevice.data());
            for (std::size_t i = 0; i < cachedIndex.size(); ++i) std::copy_n(fromDevice.data() + i * g.latent, g.latent, outputs.data() + cachedIndex[i] * g.latent);
        }
        counters.expertHits += cachedSlots.size();
        counters.expertMisses += slotOf.empty() ? 0 : missing.size();

        // Admission: a missed expert takes a free slot, or the slot of a less used expert (the least used of a few
        // drawn at random), within a per-token allowance so that a change of subject cannot flood the PCIe link.
        if (!slotOf.empty() && !missing.empty()) {
            std::vector<compute::Device::ExpertUpload> uploads;
            for (const auto k : missing) {
                const std::uint32_t expert = order[k];
                std::int32_t        slot   = -1;
                if (slotsUsed < slotOwner.size()) slot = static_cast<std::int32_t>(slotsUsed++);
                else if (replacementsLeft > 0) {
                    std::uint32_t victim = UINT32_MAX, victimUse = UINT32_MAX;
                    for (int draw = 0; draw < 8; ++draw) {
                        const auto          candidate = static_cast<std::uint32_t>(cacheRandom() % slotOwner.size());
                        const std::uint32_t owner     = slotOwner[candidate];
                        if (owner / g.experts == layer && std::find(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(g.expertsPerToken), owner % g.experts) != order.begin() + static_cast<std::ptrdiff_t>(g.expertsPerToken))
                            continue;   // in use by this very token
                        const std::uint32_t use = usage[owner / g.experts][owner % g.experts];
                        if (use < victimUse) victim = candidate, victimUse = use;
                    }
                    if (victim != UINT32_MAX && victimUse < usage[layer][expert] + 1) {
                        slotOf[slotOwner[victim] / g.experts][slotOwner[victim] % g.experts] = -1;
                        slot                                                                 = static_cast<std::int32_t>(victim);
                        --replacementsLeft;
                    }
                }
                if (slot < 0) continue;
                slotOwner[static_cast<std::size_t>(slot)] = static_cast<std::uint32_t>(layer * g.experts + expert);
                slotOf[layer][expert]                     = slot;
                const Expert& e                           = b.experts[expert];
                uploads.push_back({static_cast<std::uint32_t>(slot), e.w1, e.s1, e.w2, e.s2});
            }
            if (!uploads.empty()) {
                device->storeExperts(uploads);
                counters.expertUploads += uploads.size();
                counters.expertUploadBytes += uploads.size() * (g.expertHidden * g.latent + g.expertHidden * g.latent / 16);
            }
        }
        counters.cacheSlots = static_cast<std::uint32_t>(slotOwner.size());
        counters.cacheUsed  = slotsUsed;
        std::vector<float> mixed(g.latent, 0.0F);
        for (std::size_t k = 0; k < g.expertsPerToken; ++k) {
            ++usage[static_cast<std::size_t>(b.moeIndex)][order[k]];
            for (std::size_t i = 0; i < g.latent; ++i) mixed[i] += weight[k] * outputs[k * g.latent + i];
        }
        for (auto& m : mixed) m = roundBf16(m);
        counters.expertReads += g.expertsPerToken;
        counters.expertBytes += g.expertsPerToken * (g.expertHidden * g.latent + g.expertHidden * g.latent / 16);

        std::vector<float> normedLatent(g.latent);
        kernels::rmsNorm(mixed.data(), b.latentNorm, g.latent, g.normEpsilon, normedLatent.data());
        linear(b.up, normedLatent.data(), out);
    }

    // --- Forward ----------------------------------------------------------------------------------------------------

    const std::vector<float>* NemoChonk::forward(std::int32_t token, bool wantLogits) {
        if (token < 0 || static_cast<std::size_t>(token) >= g.vocabulary) throw std::runtime_error("token id out of range");
        if (fed.size() >= g.maxPositions) throw std::runtime_error("the context window of " + std::to_string(g.maxPositions) + " tokens is full");
        midToken                 = true;
        replacementsLeft         = 24;   // experts that may replace cached ones while this token is computed
        const std::uint16_t* row = embedding + static_cast<std::size_t>(token) * g.dim;
        for (std::size_t s = 0; s < streams; ++s)
            for (std::size_t i = 0; i < g.dim; ++i) residual[s * g.dim + i] = bf16ToFloat(row[i]);

        for (auto& b : blocks) {
            {
                const Timer timer(counters.residualSeconds);
                readNorm(b.attention.read, b.attentionNorm, normed.data());
                if (b.feedForward == 2) readNorm(b.shortcutRead, b.shortcutNorm, shortcut.data());   // before the mixer writes
            }
            if (b.linearAttention) {
                const Timer timer(counters.linearAttentionSeconds);
                linearAttention(b, normed.data(), update.data());
            }
            else {
                const Timer timer(counters.sparseAttentionSeconds);
                sparseAttention(b, normed.data(), update.data());
            }
            {
                const Timer timer(counters.residualSeconds);
                write(b.attention, update.data());
                if (b.feedForward != 0) readNorm(b.ffn.read, b.ffnNorm, normed.data());
            }
            if (b.feedForward == 1) {
                const Timer timer(counters.sharedExpertSeconds);
                feedForward(b.w1, b.w2, normed.data(), update.data());
            }
            else if (b.feedForward == 2) {
                {
                    const Timer timer(counters.routedExpertSeconds);
                    routedExperts(b, shortcut.data(), extra.data());
                }
                const Timer timer(counters.sharedExpertSeconds);
                feedForward(b.w1, b.w2, normed.data(), update.data());
                for (std::size_t i = 0; i < g.dim; ++i) update[i] += extra[i];
            }
            if (b.feedForward != 0) {
                const Timer timer(counters.residualSeconds);
                write(b.ffn, update.data());
            }
        }
        fed.push_back(token);
        midToken = false;
        counters.attentionCacheBytes = 0;
        for (const auto& b : blocks)
            if (!b.linearAttention) counters.attentionCacheBytes += b.keys.bytes() + b.values.bytes() + b.indexKeys.bytes();
        if (!wantLogits) return nullptr;
        const Timer timer(counters.headSeconds);
        readNorm(readout, finalNorm, normed.data());
        products({{&head, normed.data(), logits.data()}});   // the head works in FP32
        return &logits;
    }

    // --- Generation -------------------------------------------------------------------------------------------------

    std::int32_t sample(const std::vector<float>& logits, const SamplingOptions& options, std::mt19937_64& random) {
        const auto best = static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (options.temperature <= 0) return best;
        const float              peak = logits[static_cast<std::size_t>(best)];
        // Candidates within min_p of the most likely token (in probability), then nucleus, then a draw.
        const float              floor = options.minP > 0 ? std::log(options.minP) * options.temperature : -INFINITY;
        std::vector<std::pair<float, std::int32_t>> candidates;
        for (std::size_t i = 0; i < logits.size(); ++i)
            if (logits[i] - peak >= floor) candidates.emplace_back(std::exp((logits[i] - peak) / options.temperature), static_cast<std::int32_t>(i));
        std::sort(candidates.begin(), candidates.end(), [](const auto& l, const auto& r) { return l.first > r.first; });
        double total = 0;
        for (const auto& c : candidates) total += c.first;
        if (options.topP < 1.0F) {
            double      kept = 0;
            std::size_t keep = 0;
            while (keep < candidates.size() && kept < options.topP * total) kept += candidates[keep++].first;
            candidates.resize(std::max<std::size_t>(1, keep));
            total = kept;
        }
        double draw = std::uniform_real_distribution<double>(0.0, total)(random);
        for (const auto& c : candidates) {
            draw -= c.first;
            if (draw <= 0) return c.second;
        }
        return candidates.back().second;
    }

    Stats NemoChonk::generate(const std::vector<ChatMessage>& messages, const SamplingOptions& options, const std::function<bool(const TokenEvent&)>& onToken) {
        const auto                prompt = tokens->encodeChat(messages, options.reasoningEffort, options.tools);
        if (prompt.size() > g.maxPositions) throw std::runtime_error("the prompt has " + std::to_string(prompt.size()) + " tokens, more than the context window of " + std::to_string(g.maxPositions));
        const std::size_t         reused = resume(prompt);
        const double              start  = util::seconds();
        const std::vector<float>* next   = nullptr;
        std::size_t               done   = reused;
        for (; done < prompt.size(); ++done) {
            if (options.cancelled && options.cancelled()) break;
            // The next turn starts with this prompt, but not with what follows: the chat format drops the reasoning
            // from the history. Saved before the last token, so that the same prompt can also be answered again.
            if (done + 1 == prompt.size()) saveCheckpoint();
            next = forward(prompt[done], done + 1 == prompt.size());
        }
        counters.promptTokens  = static_cast<std::uint32_t>(done);
        counters.reusedTokens  = static_cast<std::uint32_t>(reused);
        counters.promptSeconds = util::seconds() - start;
        if (done < prompt.size()) {   // cancelled while the prompt was read
            counters.stopReason = "cancelled";
            return counters;
        }

        std::mt19937_64    random(options.seed != 0 ? options.seed : static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
        const std::int32_t thinkBegin = tokens->control("[THINK]"), thinkEnd = tokens->control("[/THINK]");
        bool               reasoning  = false;
        const double       generationStart = util::seconds();
        counters.stopReason                = "length";
        while (counters.generatedTokens < options.maxTokens) {
            if (options.cancelled && options.cancelled()) {
                counters.stopReason = "cancelled";
                break;
            }
            const std::int32_t id = sample(*next, options, random);
            ++counters.generatedTokens;
            counters.generationSeconds = util::seconds() - generationStart;
            if (id == tokens->eos()) {
                counters.stopReason = "eos";
                break;
            }
            if (id == thinkBegin) reasoning = true;
            else if (id == thinkEnd) reasoning = false;
            else if (onToken && !onToken({id, tokens->piece(id), reasoning})) {
                counters.stopReason = "cancelled";
                break;
            }
            if (counters.generatedTokens >= options.maxTokens || fed.size() >= g.maxPositions) break;   // the window is full: a length stop
            next                       = forward(id, true);
            counters.generationSeconds = util::seconds() - generationStart;
        }
        std::uint64_t distinct = 0;
        for (const auto& layer : usage)
            for (const auto count : layer) distinct += count > 0 ? 1 : 0;
        counters.distinctExperts = distinct;
        return counters;
    }

}   // namespace

std::unique_ptr<Engine> load(const model::ModelInfo& model, const LoadOptions& options, const std::function<void(double, const std::string&)>& progress) {
    if (model.architecture.family == model::Family::nemochonk) return std::make_unique<NemoChonk>(model, options, progress);
    throw std::runtime_error("LocalMind has no engine for this architecture yet: " + model.architecture.familyName);
}

Json toJson(const Stats& s) {
    return Json::object()
        .set("promptTokens", s.promptTokens)
        .set("reusedTokens", s.reusedTokens)
        .set("generatedTokens", s.generatedTokens)
        .set("promptSeconds", s.promptSeconds)
        .set("generationSeconds", s.generationSeconds)
        .set("promptTokensPerSecond", s.promptSeconds > 0 ? (s.promptTokens - s.reusedTokens) / s.promptSeconds : 0.0)
        .set("tokensPerSecond", s.generationSeconds > 0 ? s.generatedTokens / s.generationSeconds : 0.0)
        .set("linearAttentionSeconds", s.linearAttentionSeconds)
        .set("sparseAttentionSeconds", s.sparseAttentionSeconds)
        .set("routedExpertSeconds", s.routedExpertSeconds)
        .set("sharedExpertSeconds", s.sharedExpertSeconds)
        .set("headSeconds", s.headSeconds)
        .set("residualSeconds", s.residualSeconds)
        .set("expertReads", s.expertReads)
        .set("expertBytes", s.expertBytes)
        .set("distinctExperts", s.distinctExperts)
        .set("expertHits", s.expertHits)
        .set("expertMisses", s.expertMisses)
        .set("expertUploads", s.expertUploads)
        .set("expertUploadBytes", s.expertUploadBytes)
        .set("cacheSlots", s.cacheSlots)
        .set("cacheUsed", s.cacheUsed)
        .set("attentionCacheBytes", s.attentionCacheBytes)
        .set("indexerRuns", s.indexerRuns)
        .set("selectionFaults", s.selectionFaults)
        .set("stopReason", s.stopReason);
}

}   // namespace lm::engine
