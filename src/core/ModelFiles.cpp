// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Model repositories: safetensors headers, architecture detection, weight classes.
// Thread: any (pure functions) | Alloc: heap
// LLM: A new family of models starts with detectArchitecture and classify; the planner reads only their result

module;
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
module lm.model;
import lm.gguf;
import lm.json;
import lm.layout;
import lm.util;

namespace fs = std::filesystem;

namespace lm::model {

namespace {
    DType parseDType(std::string_view name) {
        static const std::map<std::string_view, DType> names{
            {"BF16", DType::bf16}, {"F16", DType::f16}, {"F32", DType::f32}, {"F64", DType::f64}, {"U8", DType::u8},        {"I8", DType::i8},
            {"I16", DType::i16},   {"I32", DType::i32}, {"I64", DType::i64}, {"BOOL", DType::boolean}, {"F8_E4M3", DType::f8e4m3},
        };
        const auto found = names.find(name);
        return found == names.end() ? DType::unknown : found->second;
    }

    std::string lower(std::string text) {
        for (auto& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return text;
    }
    bool startsWith(std::string_view s, std::string_view prefix) {
        return s.substr(0, prefix.size()) == prefix;
    }
    bool endsWith(std::string_view s, std::string_view suffix) {
        return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
    }

    std::uint64_t elements(const Tensor& tensor) {
        std::uint64_t n = 1;
        for (const auto d : tensor.shape) n *= d;
        return n;
    }

    /// "layers.12.experts.3.w1.weight" with prefix "layers." -> 12; -1 when the name does not start with it.
    int indexAfter(std::string_view name, std::string_view prefix) {
        if (!startsWith(name, prefix)) return -1;
        int        value  = -1;
        const auto result = std::from_chars(name.data() + prefix.size(), name.data() + name.size(), value);
        return result.ec == std::errc{} ? value : -1;
    }

    /// The Mistral name of a tensor of a GGUF file of the llama architecture (llama.cpp's own are `blk.N.attn_q.weight`...).
    std::string mistralName(const std::string& name) {
        static const std::map<std::string_view, std::string_view> whole{{"token_embd.weight", "tok_embeddings.weight"}, {"output_norm.weight", "norm.weight"}};
        static const std::map<std::string_view, std::string_view> inLayer{
            {"attn_norm.weight", "attention_norm.weight"}, {"attn_q.weight", "attention.wq.weight"}, {"attn_k.weight", "attention.wk.weight"}, {"attn_v.weight", "attention.wv.weight"},
            {"attn_output.weight", "attention.wo.weight"}, {"ffn_norm.weight", "ffn_norm.weight"}, {"ffn_gate.weight", "feed_forward.w1.weight"}, {"ffn_down.weight", "feed_forward.w2.weight"},
            {"ffn_up.weight", "feed_forward.w3.weight"}};
        if (const auto found = whole.find(name); found != whole.end()) return std::string(found->second);
        if (const int layer = indexAfter(name, "blk."); layer >= 0) {
            const auto dot = name.find('.', 4);
            if (dot != std::string::npos)
                if (const auto found = inLayer.find(std::string_view(name).substr(dot + 1)); found != inLayer.end()) return "layers." + std::to_string(layer) + "." + std::string(found->second);
        }
        return name;
    }

    DType dtypeOf(gguf::Type type) {
        switch (type) {
        case gguf::Type::f32: return DType::f32;
        case gguf::Type::f16: return DType::f16;
        case gguf::Type::bf16: return DType::bf16;
        case gguf::Type::q8_0: return DType::q8_0;
        case gguf::Type::q6_k: return DType::q6_k;
        case gguf::Type::q4_k: return DType::q4_k;
        default: return DType::unknown;
        }
    }

    /// `general.file_type` of llama.cpp: the name of the mix of formats a file was quantised to.
    std::string fileTypeName(std::int64_t type) {
        static const std::map<std::int64_t, const char*> names{{0, "F32"},    {1, "F16"},    {2, "Q4_0"},   {3, "Q4_1"},   {7, "Q8_0"},   {8, "Q5_0"},   {9, "Q5_1"},   {10, "Q2_K"},
                                                              {11, "Q3_K_S"}, {12, "Q3_K_M"}, {13, "Q3_K_L"}, {14, "Q4_K_S"}, {15, "Q4_K_M"}, {16, "Q5_K_S"}, {17, "Q5_K_M"}, {18, "Q6_K"}, {32, "BF16"}};
        const auto found = names.find(type);
        return found == names.end() ? std::string() : std::string(found->second);
    }

    /// The header of a GGUF file, read as far as it goes: the bytes of a tokeniser take megabytes.
    std::optional<gguf::Header> readGgufHeader(const std::string& path, std::uint64_t size) {
        std::ifstream in(path, std::ios::binary);
        std::string   data;
        for (std::uint64_t want = std::uint64_t{1} << 20;; want *= 2) {
            want = std::min(want, size);
            data.resize(static_cast<std::size_t>(want));
            in.clear();
            in.seekg(0);
            in.read(data.data(), static_cast<std::streamsize>(want));
            data.resize(static_cast<std::size_t>(in.gcount()));
            try {
                if (auto header = gguf::parseHeader(data)) return header;
            }
            catch (const std::exception&) {
                return std::nullopt;
            }
            if (want >= size) return std::nullopt;
        }
    }
    /// Whether the dense engine runs this model: weights and a RoPE it reads (denseRefusal), and a tokeniser.
    void supportDense(Architecture& a, const Json& p, const std::vector<File>& files) {
        if (const auto refused = denseRefusal(p); !refused.empty()) {
            a.supportNote = "les modèles denses avec « " + refused + " » ne sont pas encore pris en charge";
            return;
        }
        // The same two forms of scaling the engine refuses (EngineDense.cpp).
        for (const char* key : {"rope_scaling", "rope_parameters"}) {
            if (!p.contains(key) || p[key].isNull()) continue;
            const Json&       scaling = p[key];
            const std::string kind    = (scaling.contains("rope_type") ? scaling["rope_type"] : scaling["type"]).asString();
            if (kind != "default" && !(kind.empty() && std::string_view(key) == "rope_parameters")) {
                a.supportNote = "les modèles denses à RoPE étendue ne sont pas encore pris en charge";
                return;
            }
        }
        if (std::none_of(files.begin(), files.end(), [](const File& f) { return endsWith(f.name, ".safetensors") || endsWith(f.name, ".gguf"); })) {
            a.supportNote = "le moteur dense lit des poids safetensors ou GGUF : placement et téléchargement disponibles";
            return;
        }
        if (p.contains("rope_dimension_count") && p["rope_dimension_count"].asInt() != p["head_dim"].asInt(-1)) {
            a.supportNote = "les modèles dont la RoPE ne tourne qu'une partie des têtes ne sont pas encore pris en charge";
            return;
        }
        const bool tokenizer = std::any_of(files.begin(), files.end(), [](const File& f) { return f.name == "tekken.json" || f.name == "tokenizer.model.v3"; });
        if (!tokenizer) {
            a.supportNote = "aucun tokenizer lu (tekken.json ou tokenizer.model.v3) : placement et téléchargement disponibles";
            return;
        }
        a.engineSupported = true;
        a.supportNote.clear();
    }
}   // namespace

std::string denseRefusal(const Json& p) {
    const auto given = [&](const char* key) { return p.contains(key) && !p[key].isNull(); };
    if (given("quantization_config")) return "quantization_config";
    // Latent attention and routed experts come together, in the Mistral layout: one without the other is another model.
    const bool mixture = given("moe") && given("kv_lora_rank") && p.contains("n_layers");
    for (const char* key : {"moe", "q_lora_rank", "kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim"})
        if (given(key) != mixture) return key;
    if (mixture && given("sliding_window")) return "sliding_window";   // the latent attention reads every position
    const Json& quantization = p["quantization"];
    if (!quantization.isNull() && (quantization["qformat_weight"].asString() != "fp8_e4m3" || quantization["qscheme_act"].asString() != "TENSOR")) return "quantization";
    return {};
}

const char* dtypeName(DType dtype) {
    switch (dtype) {
    case DType::bf16: return "BF16";
    case DType::f16: return "F16";
    case DType::f32: return "F32";
    case DType::f64: return "F64";
    case DType::u8: return "U8";
    case DType::i8: return "I8";
    case DType::i16: return "I16";
    case DType::i32: return "I32";
    case DType::i64: return "I64";
    case DType::boolean: return "BOOL";
    case DType::f8e4m3: return "F8_E4M3";
    case DType::q8_0: return "Q8_0";
    case DType::q6_k: return "Q6_K";
    case DType::q4_k: return "Q4_K";
    default: return "?";
    }
}

std::uint32_t dtypeBytes(DType dtype) {
    switch (dtype) {
    case DType::bf16:
    case DType::f16:
    case DType::i16: return 2;
    case DType::f32:
    case DType::i32: return 4;
    case DType::f64:
    case DType::i64: return 8;
    default: return 1;
    }
}

std::uint64_t parseSafetensorsHeader(const std::string& data, std::uint32_t shard, std::vector<Tensor>& tensors) {
    if (data.size() < 8) return 0;
    std::uint64_t length = 0;
    std::memcpy(&length, data.data(), 8);   // little endian, as every platform LocalMind targets
    if (length > (std::uint64_t{1} << 30)) throw std::runtime_error("safetensors: implausible header size");
    if (data.size() < 8 + length) return 0;
    const Json          header = Json::parse(std::string_view(data).substr(8, length));
    const std::uint64_t base   = 8 + length;
    for (const auto& [name, description] : header.members()) {
        if (name == "__metadata__") continue;
        Tensor tensor;
        tensor.name  = name;
        tensor.dtype = parseDType(description["dtype"].asString());
        std::optional<std::uint64_t> elements = 1;
        for (const auto& d : description["shape"].items()) {
            const std::int64_t extent = d.asInt(-1);
            if (extent < 0) throw std::runtime_error("safetensors: negative or missing dimension: " + name);
            tensor.shape.push_back(static_cast<std::uint64_t>(extent));
            if (elements) elements = layout::multiply(*elements, static_cast<std::uint64_t>(extent));
        }
        const auto& offsets = description["data_offsets"].items();
        if (offsets.size() != 2) throw std::runtime_error("safetensors: tensor without data_offsets: " + name);
        const std::int64_t begin = offsets[0].asInt(-1), end = offsets[1].asInt(-1);
        if (begin < 0 || end < begin) throw std::runtime_error("safetensors: data_offsets out of order: " + name);
        const auto offset = layout::add(base, static_cast<std::uint64_t>(begin));
        if (!offset || !layout::add(*offset, static_cast<std::uint64_t>(end - begin))) throw std::runtime_error("safetensors: data_offsets out of range: " + name);
        tensor.shard  = shard;
        tensor.offset = *offset;
        tensor.size   = static_cast<std::uint64_t>(end - begin);
        // A type LocalMind has no name for has no width here either: it is left to whoever reads it, which refuses it.
        if (tensor.dtype != DType::unknown && (!elements || layout::multiply(*elements, dtypeBytes(tensor.dtype)) != tensor.size))
            throw std::runtime_error("safetensors: the data of " + name + " is not the size its shape and type give");
        tensors.push_back(std::move(tensor));
    }
    return base;
}

GgufModel readGguf(const gguf::Header& header, const Json& original) {
    GgufModel         out;
    const Json&       m    = header.metadata;
    const std::string arch = m["general.architecture"].asString();
    const std::string type = fileTypeName(m["general.file_type"].asInt(-1));
    out.weightFormat       = type.empty() ? "GGUF" : "GGUF " + type;
    for (const auto& t : header.tensors) {
        Tensor tensor;
        tensor.name   = mistralName(t.name);
        tensor.dtype  = dtypeOf(t.type);
        tensor.shape  = t.shape;
        tensor.shard  = 0;
        tensor.offset = t.offset;
        tensor.size   = t.size;
        out.tensors.push_back(std::move(tensor));
    }
    if (arch != "llama") {
        out.refusal = "l'architecture « " + (arch.empty() ? std::string("inconnue") : arch) + " » de ce fichier GGUF n'est pas prise en charge (seule « llama », celle des modèles Mistral denses, l'est)";
        return out;
    }
    const auto number = [&](const char* key) { return m[std::string("llama.") + key].asInt(0); };
    if (number("block_count") <= 0 || number("embedding_length") <= 0 || number("feed_forward_length") <= 0 || number("attention.head_count") <= 0) {
        out.refusal = "les métadonnées de ce fichier GGUF ne donnent pas la géométrie du modèle";
        return out;
    }
    // Weights the kernels read: blocks of the three formats or BF16 for the matrices, floats for the gains.
    for (const auto& t : header.tensors) {
        const bool matrix = t.shape.size() >= 2;
        const bool read   = matrix ? (t.type == gguf::Type::q8_0 || t.type == gguf::Type::q6_k || t.type == gguf::Type::q4_k || t.type == gguf::Type::bf16)
                                   : (t.type == gguf::Type::f32 || t.type == gguf::Type::bf16);
        if (!read) {
            out.refusal = "ce fichier GGUF contient des poids en " + gguf::typeName(t.type) + " (" + t.name + ") : seuls Q8_0, Q6_K et Q4_K sont lus (ADR 0019)";
            return out;
        }
    }
    const bool tied = std::none_of(out.tensors.begin(), out.tensors.end(), [](const Tensor& t) { return t.name == "output.weight"; });
    const auto embedding = std::find_if(out.tensors.begin(), out.tensors.end(), [](const Tensor& t) { return t.name == "tok_embeddings.weight"; });
    const std::int64_t heads = number("attention.head_count"), dim = number("embedding_length");
    Json p = Json::object();
    p.set("dim", dim).set("n_layers", number("block_count")).set("n_heads", heads).set("n_kv_heads", number("attention.head_count_kv") > 0 ? number("attention.head_count_kv") : heads);
    p.set("hidden_dim", number("feed_forward_length")).set("head_dim", number("attention.key_length") > 0 ? number("attention.key_length") : dim / heads);
    p.set("vocab_size", number("vocab_size") > 0 ? number("vocab_size") : embedding != out.tensors.end() && !embedding->shape.empty() ? static_cast<std::int64_t>(embedding->shape.front()) : 0);
    p.set("norm_eps", m["llama.attention.layer_norm_rms_epsilon"].asNumber(1e-5)).set("rope_theta", m["llama.rope.freq_base"].asNumber(10000));
    p.set("max_position_embeddings", number("context_length") > 0 ? number("context_length") : 32768).set("tie_word_embeddings", tied);
    if (m.contains("llama.rope.dimension_count")) p.set("rope_dimension_count", number("rope.dimension_count"));
    // A scaled RoPE is refused as it is in the safetensors layouts; llama.cpp also keeps its factors in a tensor.
    const std::string scaling = m["llama.rope.scaling.type"].asString();
    if (!scaling.empty() && scaling != "none") p.set("rope_scaling", Json::object().set("rope_type", scaling));
    else if (std::any_of(out.tensors.begin(), out.tensors.end(), [](const Tensor& t) { return t.name == "rope_freqs.weight"; })) p.set("rope_scaling", Json::object().set("rope_type", "freq_factors"));
    // The window of attention: llama.cpp writes one for the models that have the same in every layer; the configuration of the original
    // repository, when beside the file, gives it per layer and is the more precise.
    if (number("attention.sliding_window") > 0) p.set("sliding_window", number("attention.sliding_window"));
    for (const char* key : {"sliding_window", "layer_types"})
        if (original.contains(key) && !original[key].isNull()) p.set(key, original[key]);
    out.parameters = std::move(p);
    return out;
}

Architecture detectArchitecture(const Json& p, const std::vector<File>& files) {
    Architecture a;
    const bool   hasGguf = std::any_of(files.begin(), files.end(), [](const File& f) { return endsWith(f.name, ".gguf"); });
    const bool   hasSafetensors = std::any_of(files.begin(), files.end(), [](const File& f) { return endsWith(f.name, ".safetensors"); });

    if (p.contains("hybrid_layer_pattern") && p.contains("gdp") && p.contains("moe")) {
        a.family              = Family::nemochonk;
        a.familyName          = "Mistral 5 (NemoChonk)";
        const auto pattern    = p["hybrid_layer_pattern"].asString();
        const auto count      = [&](char c) { return static_cast<std::uint32_t>(std::count(pattern.begin(), pattern.end(), c)); };
        a.dim                 = static_cast<std::uint32_t>(p["dim"].asInt());
        a.layers              = count('M') + count('*');
        a.vocabulary          = static_cast<std::uint32_t>(p["vocab_size"].asInt());
        a.contextLength       = static_cast<std::uint64_t>(p["max_position_embeddings"].asInt());
        a.moeLayers           = count('E');
        a.expertsPerLayer     = static_cast<std::uint32_t>(p["moe"]["num_experts"].asInt());
        a.expertsPerToken     = static_cast<std::uint32_t>(p["moe"]["num_experts_per_tok"].asInt());
        a.sharedExperts       = static_cast<std::uint32_t>(p["moe"]["num_shared_experts"].asInt());
        a.multimodal          = p.contains("vision_encoder") && !p["vision_encoder"].isNull();
        a.drafter             = p.contains("mtp") && !p["mtp"].isNull();
        a.drafterDepth        = static_cast<std::uint32_t>(p["mtp"]["depth"].asInt());
        a.weightFormat        = "experts MXFP4, tronc BF16/FP8";
        a.description         = std::to_string(a.layers) + " blocs (" + std::to_string(count('M')) + " à attention linéaire GDP, " + std::to_string(count('*')) +
                                " à attention sparse), " + std::to_string(a.moeLayers) + " couches MoE de " + std::to_string(a.expertsPerLayer) + " experts (" +
                                std::to_string(a.expertsPerToken) + " routés + " + std::to_string(a.sharedExperts) + " partagé par token), résiduel large à 3 flux";
        a.engineSupported     = true;
        a.supportNote         = "";
        return a;
    }
    if (p.contains("dim") && p.contains("n_layers")) {   // Mistral layout (params.json)
        a.dim           = static_cast<std::uint32_t>(p["dim"].asInt());
        a.layers        = static_cast<std::uint32_t>(p["n_layers"].asInt());
        a.vocabulary    = static_cast<std::uint32_t>(p["vocab_size"].asInt());
        a.contextLength = static_cast<std::uint64_t>(p["max_position_embeddings"].asInt(p["max_seq_len"].asInt(32768)));
        a.multimodal    = p.contains("vision_encoder") && !p["vision_encoder"].isNull();
        if (p.contains("moe") && !p["moe"].isNull()) {
            const bool latent = denseRefusal(p).empty();
            a.family          = latent ? Family::mistralMixture : Family::unknown;
            a.familyName      = latent ? "Mistral Small 4" : "Mistral MoE (non pris en charge)";
            a.expertsPerLayer = static_cast<std::uint32_t>(p["moe"]["num_experts"].asInt());
            a.expertsPerToken = static_cast<std::uint32_t>(p["moe"]["num_experts_per_tok"].asInt());
            a.supportNote     = "cette architecture à mélange d'experts n'est pas encore prise en charge";
            if (latent) {
                a.moeLayers     = a.layers;
                a.sharedExperts = static_cast<std::uint32_t>(p["moe"]["num_shared_experts"].asInt());
                a.description   = std::to_string(a.layers) + " couches à attention latente, largeur " + std::to_string(a.dim) + ", " + std::to_string(a.expertsPerLayer) + " experts par couche (" +
                                std::to_string(a.expertsPerToken) + " routés + " + std::to_string(a.sharedExperts) + " partagé par token)";
                supportDense(a, p, files);
            }
        }
        else {
            a.family      = Family::mistralDense;
            a.familyName  = "Mistral dense";
            a.description = std::to_string(a.layers) + " couches, largeur " + std::to_string(a.dim);
            supportDense(a, p, files);
        }
        a.weightFormat = hasSafetensors ? "safetensors" : hasGguf ? "GGUF" : "?";
        return a;
    }
    if (p.contains("hidden_size") && p.contains("num_hidden_layers")) {   // Hugging Face layout (config.json)
        const auto type = p["model_type"].asString();
        a.dim           = static_cast<std::uint32_t>(p["hidden_size"].asInt());
        a.layers        = static_cast<std::uint32_t>(p["num_hidden_layers"].asInt());
        a.vocabulary    = static_cast<std::uint32_t>(p["vocab_size"].asInt());
        a.contextLength = static_cast<std::uint64_t>(p["max_position_embeddings"].asInt());
        if (type == "mistral") {
            a.family      = Family::mistralDense;
            a.familyName  = "Mistral dense";
            supportDense(a, p, files);
        }
        else {
            a.familyName  = type.empty() ? "unknown" : type;
            a.supportNote = "ce n'est pas une architecture Mistral";
        }
        a.description  = std::to_string(a.layers) + " couches, largeur " + std::to_string(a.dim);
        a.weightFormat = hasSafetensors ? "safetensors" : hasGguf ? "GGUF" : "?";
        return a;
    }
    if (hasGguf) {
        a.family       = Family::gguf;
        a.familyName   = "GGUF";
        a.weightFormat = "GGUF";
        a.supportNote  = "ce fichier GGUF n'est pas celui d'un modèle Mistral dense : il est listé, pas exécuté";
    }
    else
        a.supportNote = "aucun fichier de configuration reconnu";
    return a;
}

WeightClass classify(const Tensor& tensor, Family family) {
    const std::string_view name = tensor.name;
    if (startsWith(name, "vision_encoder.") || startsWith(name, "patch_merger.") || startsWith(name, "pre_mm_projector_norm.") ||
        startsWith(name, "vision_language_adapter.") || startsWith(name, "vision_tower.") || startsWith(name, "multi_modal_projector."))
        return WeightClass::vision;
    if (name == "tok_embeddings.weight" || name == "model.embed_tokens.weight") return WeightClass::embedding;
    if (name == "output.weight" || name == "lm_head.weight") return WeightClass::head;
    if (family == Family::nemochonk) {
        if (startsWith(name, "mtp_layers.") && name.find(".experts.") != std::string_view::npos) return WeightClass::drafterExpert;
        if (startsWith(name, "mtp_")) return WeightClass::drafterTrunk;
        if (startsWith(name, "layers.") && name.find(".experts.") != std::string_view::npos) return WeightClass::expert;
        return WeightClass::trunk;
    }
    if (family == Family::mistralMixture) return startsWith(name, "layers.") && name.find(".experts.") != std::string_view::npos ? WeightClass::expert : WeightClass::trunk;
    if (indexAfter(name, "layers.") >= 0 || indexAfter(name, "model.layers.") >= 0) return WeightClass::layer;
    return WeightClass::trunk;
}

WeightSummary summarize(const std::vector<Tensor>& tensors, const Architecture& architecture) {
    WeightSummary s;
    if (architecture.family != Family::nemochonk && architecture.family != Family::mistralMixture) s.layerBytes.assign(architecture.layers, 0);
    // A matrix stored in BF16 beside a `qscale_weight` is fake-quantised: it packs losslessly to FP8 with block scales,
    // which is how it is kept in VRAM. Matrices without scales (the linear-attention projections, the head) stay BF16.
    std::set<std::string_view> scaled;
    for (const auto& t : tensors)
        if (endsWith(t.name, ".qscale_weight")) scaled.insert(std::string_view(t.name).substr(0, t.name.size() - 14));
    for (const auto& t : tensors) {
        s.totalBytes += t.size;
        const std::uint64_t n = elements(t);
        // Packed MXFP4 holds two weights per byte; scales and vectors are not parameters worth counting apart.
        s.parameterCount += t.dtype == DType::u8 && endsWith(t.name, ".weight") ? n * 2 : (endsWith(t.name, "scale") || endsWith(t.name, "qscale_weight") ? 0 : n);
        // What it takes once loaded: a scaled matrix holds one byte per weight and one per 32 inputs; its scales are in them.
        const bool          packs   = t.dtype == DType::bf16 && endsWith(t.name, ".weight") && scaled.contains(std::string_view(t.name).substr(0, t.name.size() - 7));
        const std::uint64_t compact = packs ? n + n / 32 : (endsWith(t.name, "qscale_weight") ? 0 : t.size);
        // As NemoChonk::upload(): blocks of 32 weights of a row share a scale.
        const bool          rounds  = architecture.family == Family::nemochonk && !packs && t.dtype == DType::bf16 && endsWith(t.name, ".weight") && t.shape.size() == 2 && t.shape[1] % 32 == 0;
        switch (classify(t, architecture.family)) {
        case WeightClass::trunk: {
            s.trunkBytes += t.size;
            if (rounds) s.trunkRoundableBytes += t.size;
            s.trunkCompactBytes += compact;
            break;
        }
        case WeightClass::head:
            s.headBytes += t.size;
            if (rounds) s.headRoundableBytes += t.size;
            break;
        case WeightClass::embedding: s.embeddingBytes += t.size; break;
        case WeightClass::vision: s.visionBytes += t.size; break;
        case WeightClass::drafterTrunk: s.drafterTrunkBytes += t.size, s.drafterTrunkCompactBytes += compact; break;
        case WeightClass::drafterExpert: s.drafterExpertBytes += t.size; break;
        case WeightClass::expert: s.expertBytes += t.size; break;
        case WeightClass::layer: {
            int index = indexAfter(t.name, "layers.");
            if (index < 0) index = indexAfter(t.name, "model.layers.");
            if (index >= 0 && static_cast<std::size_t>(index) < s.layerBytes.size()) s.layerBytes[static_cast<std::size_t>(index)] += t.size + (t.dtype == DType::f8e4m3 ? t.size / 32 : 0);   // with the exponents the FP8 kernels read
            else s.trunkBytes += t.size, s.trunkCompactBytes += t.size;
            break;
        }
        }
    }
    s.expertCount = architecture.moeLayers * architecture.expertsPerLayer;
    if (s.expertCount > 0) s.bytesPerExpert = s.expertBytes / s.expertCount;
    return s;
}

WeightSummary estimate(const Architecture& a, const Json& p, const std::vector<File>& files) {
    WeightSummary s;
    for (const auto& f : neededFiles(files))
        if (endsWith(f.name, ".safetensors") || endsWith(f.name, ".gguf")) s.totalBytes += f.size;
    const std::uint64_t embedding = std::uint64_t{a.vocabulary} * a.dim * 2;
    if (a.family == Family::nemochonk) {
        const std::uint64_t hidden = static_cast<std::uint64_t>(p["moe"]["expert_hidden_dim"].asInt());
        const std::uint64_t latent = static_cast<std::uint64_t>(p["moe"]["expert_latent_dim"].asInt(a.dim));
        s.bytesPerExpert           = hidden * latent + hidden * latent / 16;   // w1 + w2: 4 bits per weight, one scale byte per 32
        s.expertCount              = a.moeLayers * a.expertsPerLayer;
        s.expertBytes              = s.bytesPerExpert * s.expertCount;
        s.drafterExpertBytes       = a.drafter ? s.bytesPerExpert * a.expertsPerLayer : 0;
        s.headBytes                = embedding;
        s.embeddingBytes           = p["tied_embeddings"].asBool() ? 0 : embedding;
        if (a.multimodal) {
            const auto&         v     = p["vision_encoder"];
            const std::uint64_t width = static_cast<std::uint64_t>(v["hidden_size"].asInt());
            const std::uint64_t inter = static_cast<std::uint64_t>(v["intermediate_size"].asInt());
            s.visionBytes             = static_cast<std::uint64_t>(v["num_hidden_layers"].asInt()) * (4 * width * width + 3 * width * inter) * 2;
        }
        const std::uint64_t known = s.expertBytes + s.drafterExpertBytes + s.headBytes + s.embeddingBytes + s.visionBytes;
        s.trunkBytes              = s.totalBytes > known ? s.totalBytes - known : 0;
        s.trunkCompactBytes       = s.trunkBytes * 3 / 4;   // only a part of the trunk carries FP8 scales
    }
    else if (a.family == Family::mistralMixture) {
        s.bytesPerExpert = 3 * static_cast<std::uint64_t>(p["moe"]["expert_hidden_dim"].asInt()) * a.dim;   // w1, w2 and w3 in FP8
        s.expertCount    = a.moeLayers * a.expertsPerLayer;
        s.expertBytes    = s.bytesPerExpert * s.expertCount;
        s.headBytes      = embedding;
        s.embeddingBytes = embedding;
        const std::uint64_t known = s.expertBytes + 2 * embedding;   // the vision encoder, a hundredth of the rest, counts with the trunk
        s.trunkBytes              = s.totalBytes > known ? s.totalBytes - known : 0;
        s.trunkCompactBytes       = s.trunkBytes;
    }
    else if (a.layers > 0) {
        s.headBytes      = embedding;
        s.embeddingBytes = embedding;
        const auto rest  = s.totalBytes > 2 * embedding ? s.totalBytes - 2 * embedding : s.totalBytes;
        s.layerBytes.assign(a.layers, rest / a.layers);
    }
    return s;
}

std::string applyGguf(ModelInfo& info, const gguf::Header& header, const std::string& shard, std::uint64_t size) {
    auto          gguf = readGguf(header, info.parameters);
    std::uint64_t end  = header.dataOffset;
    for (const auto& t : gguf.tensors) end = std::max(end, t.offset + t.size);
    if (gguf.refusal.empty()) info.parameters = std::move(gguf.parameters);
    info.tensors      = std::move(gguf.tensors);
    info.shards       = {shard};
    info.complete     = end <= size;
    info.architecture = detectArchitecture(info.parameters, info.files);
    if (info.architecture.family == Family::mistralDense) info.architecture.weightFormat = gguf.weightFormat;
    if (!gguf.refusal.empty()) {
        info.architecture.engineSupported = false;
        info.architecture.supportNote     = gguf.refusal;
    }
    return gguf.refusal;
}

RepositoryRef splitRepository(std::string_view id) {
    const auto at = id.find(':');
    if (at == std::string_view::npos) return {std::string(id), {}};
    return {std::string(id.substr(0, at)), std::string(id.substr(at + 1))};
}

std::string originalRepository(std::string_view repository) {
    const auto slash = repository.find('/');
    if (slash == std::string_view::npos) return {};
    std::string name(repository.substr(slash + 1));
    if (name.size() > 5 && lower(name.substr(name.size() - 5)) == "-gguf") name.resize(name.size() - 5);
    static const char* const families[] = {"mistral", "ministral", "magistral", "devstral", "codestral", "pixtral", "mixtral"};
    const auto               low        = lower(name);
    for (const char* family : families)
        if (startsWith(low, family)) return "mistralai/" + name;
    return {};
}

std::string quantisationOf(std::string_view fileName) {
    if (!endsWith(fileName, ".gguf") || fileName.find("-of-") != std::string_view::npos) return {};
    const auto stem = fileName.substr(0, fileName.size() - 5);
    const auto at   = stem.find_last_of("-.");
    return std::string(at == std::string_view::npos ? stem : stem.substr(at + 1));
}

std::vector<File> ggufFile(const std::vector<File>& files, std::string_view quantisation) {
    std::vector<File> found;
    if (quantisation.empty()) return found;
    for (const auto& f : files)
        if (f.name.find('/') == std::string::npos && lower(quantisationOf(f.name)) == lower(std::string(quantisation))) found.push_back(f);
    if (found.size() != 1) found.clear();
    return found;
}

std::vector<File> neededFiles(const std::vector<File>& files) {
    static const char* const exact[] = {"params.json", "config.json", "tekken.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
                                        "tokenizer.model", "tokenizer.model.v3", "special_tokens_map.json", "chat_template.jinja", "preprocessor_config.json"};
    // Mistral repositories often ship the same weights twice: their own consolidated layout and the transformers one.
    const bool consolidated = std::any_of(files.begin(), files.end(), [](const File& f) { return startsWith(f.name, "consolidated") && endsWith(f.name, ".safetensors"); });
    std::vector<File> needed;
    for (const auto& f : files) {
        if (f.name.find('/') != std::string::npos) continue;
        const bool listed = std::any_of(std::begin(exact), std::end(exact), [&](const char* name) { return f.name == name; });
        const bool weights = endsWith(f.name, ".safetensors") && (!consolidated || startsWith(f.name, "consolidated"));
        const bool index   = endsWith(f.name, ".safetensors.index.json") && (!consolidated || startsWith(f.name, "consolidated"));
        if (listed || weights || index) needed.push_back(f);
    }
    return needed;
}

ModelInfo inspectDirectory(const std::string& directory, const std::string& repository) {
    ModelInfo info;
    info.directory  = directory;
    info.repository = repository;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(directory, ec)) {
        std::error_code sizeError;
        const auto      size = fs::file_size(entry.path(), sizeError);   // follows the links of a hub cache snapshot
        if (!sizeError) info.files.push_back({entry.path().filename().string(), size});
    }
    std::sort(info.files.begin(), info.files.end(), [](const File& a, const File& b) { return a.name < b.name; });
    for (const char* name : {"params.json", "config.json"})
        if (const auto text = util::readFile(fs::path(directory) / name)) {
            try {
                info.parameters = Json::parse(*text);
                break;
            }
            catch (const std::exception&) {
            }
        }
    // Weights in GGUF only: its header gives the tensors and, for a dense model, the parameters.
    std::string ggufRefusal;
    if (const auto weights = std::find_if(info.files.begin(), info.files.end(), [](const File& f) { return endsWith(f.name, ".gguf"); });
        weights != info.files.end() && std::none_of(info.files.begin(), info.files.end(), [](const File& f) { return endsWith(f.name, ".safetensors"); })) {
        const auto path = (fs::path(directory) / weights->name).string();
        const auto files = std::count_if(info.files.begin(), info.files.end(), [](const File& f) { return endsWith(f.name, ".gguf"); });
        if (files > 1) ggufRefusal = "ce répertoire contient " + std::to_string(files) + " fichiers GGUF : gardez-en un seul par répertoire pour dire lequel exécuter";
        else if (weights->name.find("-of-") != std::string::npos) ggufRefusal = "ce fichier GGUF est l'une des parties d'un modèle découpé : les modèles en plusieurs fichiers ne sont pas pris en charge";
        else if (const auto header = readGgufHeader(path, weights->size)) ggufRefusal = applyGguf(info, *header, path, weights->size);
        else
            ggufRefusal = "l'en-tête de ce fichier GGUF est illisible ou incomplet";
        if (info.shards.empty()) info.architecture = detectArchitecture(info.parameters, info.files);
        if (!ggufRefusal.empty()) {
            info.architecture.engineSupported = false;
            info.architecture.supportNote     = ggufRefusal;
        }
        info.complete = info.complete && ggufRefusal.empty() && !info.parameters.isNull();
        if (!info.complete) info.tensors.clear();   // a partial copy tells nothing reliable about the whole
        info.weights = info.tensors.empty() ? estimate(info.architecture, info.parameters, info.files) : summarize(info.tensors, info.architecture);
        return info;
    }
    info.architecture = detectArchitecture(info.parameters, info.files);
    const auto needed = neededFiles(info.files);
    bool       sound  = false;
    unsigned   expectedShards = 0;
    for (const auto& f : needed) {
        info.downloadBytes += f.size;
        if (!endsWith(f.name, ".safetensors")) continue;
        if (const auto of = f.name.find("-of-"); of != std::string::npos) expectedShards = static_cast<unsigned>(std::atoi(f.name.c_str() + of + 4));
        const auto    shard = static_cast<std::uint32_t>(info.shards.size());
        const auto    path  = (fs::path(directory) / f.name).string();
        std::ifstream in(path, std::ios::binary);
        std::string   data(8, '\0');
        in.read(data.data(), 8);
        std::uint64_t length = 0;
        std::memcpy(&length, data.data(), 8);
        if (!in || length > (std::uint64_t{1} << 30) || 8 + length > f.size) {
            sound = false;
            info.shards.push_back(path);
            continue;
        }
        data.resize(8 + length);
        in.read(data.data() + 8, static_cast<std::streamsize>(length));
        const std::size_t before = info.tensors.size();
        parseSafetensorsHeader(data, shard, info.tensors);
        std::uint64_t end = 8 + length;
        for (std::size_t i = before; i < info.tensors.size(); ++i) end = std::max(end, info.tensors[i].offset + info.tensors[i].size);
        if (shard == 0) sound = true;
        if (end > f.size) sound = false;   // partially downloaded
        info.shards.push_back(path);
    }
    if (expectedShards > 0 && info.shards.size() != expectedShards) sound = false;
    info.complete = sound && !info.parameters.isNull();
    if (!info.complete) info.tensors.clear();   // a partial copy tells nothing reliable about the whole
    info.weights  = info.tensors.empty() ? estimate(info.architecture, info.parameters, info.files) : summarize(info.tensors, info.architecture);
    return info;
}

Json toJson(const ModelInfo& info) {
    const auto& a = info.architecture;
    Json architecture = Json::object();
    architecture.set("family", a.familyName).set("description", a.description).set("dim", a.dim).set("layers", a.layers).set("vocabulary", a.vocabulary);
    architecture.set("contextLength", a.contextLength).set("moeLayers", a.moeLayers).set("expertsPerLayer", a.expertsPerLayer);
    architecture.set("expertsPerToken", a.expertsPerToken).set("sharedExperts", a.sharedExperts).set("multimodal", a.multimodal);
    architecture.set("drafter", a.drafter).set("drafterDepth", a.drafterDepth).set("weightFormat", a.weightFormat);
    architecture.set("engineSupported", a.engineSupported).set("supportNote", a.supportNote);

    const auto& w = info.weights;
    Json weights = Json::object();
    weights.set("totalBytes", w.totalBytes).set("trunkBytes", w.trunkBytes).set("trunkCompactBytes", w.trunkCompactBytes).set("headBytes", w.headBytes);
    weights.set("embeddingBytes", w.embeddingBytes).set("visionBytes", w.visionBytes).set("drafterTrunkBytes", w.drafterTrunkBytes);
    weights.set("drafterExpertBytes", w.drafterExpertBytes).set("expertBytes", w.expertBytes).set("bytesPerExpert", w.bytesPerExpert);
    weights.set("expertCount", w.expertCount).set("parameterCount", w.parameterCount).set("exact", !info.tensors.empty());
    std::uint64_t layers = 0;
    for (const auto b : w.layerBytes) layers += b;
    weights.set("layerBytes", layers).set("layerCount", w.layerBytes.size());

    Json files = Json::array();
    for (const auto& f : info.files) files.push(Json::object().set("name", f.name).set("size", f.size));
    // The quantisations of a repository of GGUF files, for the user to choose one (the name of the repository then takes ":<quantisation>").
    // Only for a repository of GGUF alone: with safetensors beside them, the hub downloads those.
    Json       quantisations = Json::array();
    const bool onlyGguf      = std::none_of(info.files.begin(), info.files.end(), [](const File& f) { return endsWith(f.name, ".safetensors"); });
    for (const auto& f : info.files)
        if (const auto name = quantisationOf(f.name); onlyGguf && !name.empty()) quantisations.push(Json::object().set("name", name).set("bytes", f.size));
    Json out = Json::object();
    out.set("quantisations", std::move(quantisations));
    out.set("repository", info.repository).set("directory", info.directory).set("architecture", std::move(architecture)).set("weights", std::move(weights));
    out.set("files", std::move(files)).set("tensorCount", info.tensors.size()).set("downloadBytes", info.downloadBytes).set("complete", info.complete);
    return out;
}

}   // namespace lm::model
