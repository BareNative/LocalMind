// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: What a model repository contains: files, tensors, architecture, and the classes its weights split into for placement.
// Thread: any (values and pure functions) | Alloc: heap
// LLM: Implemented by ModelFiles.cpp

module;
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
export module lm.model;
import lm.gguf;
import lm.json;

export namespace lm::model {

struct File {
    std::string   name;
    std::uint64_t size = 0;
};

/// q8_0, q6_k and q4_k are the block formats of GGUF files (docs/adr/0019): a tensor holds blocks, not values.
enum class DType { bf16, f16, f32, f64, u8, i8, i16, i32, i64, boolean, f8e4m3, q8_0, q6_k, q4_k, unknown };

struct Tensor {
    std::string                name;
    DType                      dtype = DType::unknown;
    std::vector<std::uint64_t> shape;
    std::uint32_t              shard  = 0;   // index in ModelInfo::shards
    std::uint64_t              offset = 0;   // absolute offset in the shard file
    std::uint64_t              size   = 0;   // bytes
};

/// How often, and by what, a tensor is read during generation.
enum class WeightClass {
    trunk,       // read for every token: mixers, shared experts, routers, norms
    head,        // output projection: read for every token
    embedding,   // one row per token: can stay on a slow tier
    expert,      // one routed expert: read only when the router selects it
    vision,      // image tower: read only when the prompt carries an image
    drafterTrunk,
    drafterExpert,
    layer,       // dense models: one transformer layer, the unit of placement
};

enum class Family {
    nemochonk,      // Mistral 5 Nano / Flash: hybrid GDP + sparse attention, latent MXFP4 MoE, wide residual, MTP
    mistralDense,   // Mistral 7B, Nemo, Small 3.x, Ministral: dense decoder, Mistral or Hugging Face layout
    mistralMixture, // Mistral Small 4: latent attention, routed experts beside a shared one, FP8 (Mistral layout)
    gguf,           // a GGUF file of any architecture
    unknown,
};

struct Architecture {
    Family        family = Family::unknown;
    std::string   familyName;
    std::string   description;
    std::uint32_t dim = 0, layers = 0, vocabulary = 0;
    std::uint64_t contextLength = 0;
    // Mixture of experts (0 when dense)
    std::uint32_t moeLayers = 0, expertsPerLayer = 0, expertsPerToken = 0, sharedExperts = 0;
    bool          multimodal = false;
    bool          drafter    = false;        // multi-token prediction head in the checkpoint
    std::uint32_t drafterDepth = 0;
    std::string   weightFormat;              // "MXFP4 experts + BF16 trunk", "safetensors", "GGUF Q4_K_M", ...
    bool          engineSupported = false;   // the LocalMind engine runs this family
    std::string   supportNote;
};

struct WeightSummary {
    std::uint64_t totalBytes = 0;
    std::uint64_t trunkBytes = 0;          // as stored
    std::uint64_t trunkCompactBytes = 0;   // trunk with its fake-quantised BF16 matrices packed as FP8 (1 byte / weight)
    std::uint64_t headBytes = 0, embeddingBytes = 0, visionBytes = 0;
    std::uint64_t trunkRoundableBytes = 0, headRoundableBytes = 0;   // of trunkCompactBytes and headBytes, the BF16 matrices a device may round (docs/adr/0120); 0 before the tensors are known
    std::uint64_t drafterTrunkBytes = 0, drafterExpertBytes = 0;
    std::uint64_t drafterTrunkCompactBytes = 0;   // as trunkCompactBytes, for the drafter's own matrices
    std::uint64_t expertBytes = 0;         // all routed experts
    std::uint64_t bytesPerExpert = 0;
    std::uint32_t expertCount = 0;
    std::vector<std::uint64_t> layerBytes; // dense models
    std::uint64_t parameterCount = 0;
};

struct ModelInfo {
    std::string              repository;    // "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    std::string              directory;     // local directory, empty when not downloaded
    std::vector<File>        files;
    std::vector<std::string> shards;        // weight files, in tensor shard order
    std::vector<Tensor>      tensors;       // empty when only the file list is known
    Json                     parameters;    // params.json or config.json
    Architecture             architecture;
    WeightSummary            weights;
    std::uint64_t            downloadBytes = 0;   // files LocalMind needs
    bool                     complete      = false;   // every needed file is present locally with its full size
};

/// Parses the header of a safetensors file (the first `8 + n` bytes are enough) and appends its tensors.
/// Returns the number of bytes of the header (8 + n), or 0 when `data` is too short to hold it: call again with more.
std::uint64_t parseSafetensorsHeader(const std::string& data, std::uint32_t shard, std::vector<Tensor>& tensors);

/// Architecture from params.json (Mistral layout) or config.json (Hugging Face layout) and the file list.
Architecture detectArchitecture(const Json& parameters, const std::vector<File>& files);

WeightClass   classify(const Tensor& tensor, Family family);
WeightSummary summarize(const std::vector<Tensor>& tensors, const Architecture& architecture);
/// Summary from the configuration alone, when the tensors are not known yet (nothing downloaded, no network).
WeightSummary estimate(const Architecture& architecture, const Json& parameters, const std::vector<File>& files);

/// The tensors, parameters and weight format a GGUF file gives, `header` being parsed from the start of that file. `parameters` is what a
/// params.json or config.json beside it holds, if any. Fails with the reason when the file is not one of a dense Mistral model.
struct GgufModel {
    std::vector<Tensor> tensors;
    Json                parameters;
    std::string         weightFormat;   // "GGUF Q4_K_M"
    std::string         refusal;        // why the engine does not run it, empty when it does
};
GgufModel readGguf(const gguf::Header& header, const Json& parameters);

/// Files of a repository LocalMind needs to run it (weights, configuration, tokenizer), out of the file list.
std::vector<File> neededFiles(const std::vector<File>& files);

/// A repository as the user names it: "owner/name", or "owner/name:Q4_K_M" to say which GGUF file of a repository of quantisations to run.
struct RepositoryRef {
    std::string repository, quantisation;
};
RepositoryRef splitRepository(std::string_view id);
/// The repository of the original model of a GGUF one, where its tokenizer and configuration are (docs/adr/0031): the name without its
/// "-GGUF" under mistralai/, for the families of Mistral AI; empty when it cannot be told.
std::string originalRepository(std::string_view repository);
/// "Q4_K_M" for "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf" (or "...v0.3.Q4_K_M.gguf"); empty for a file that is not a whole GGUF model (one part of several).
std::string quantisationOf(std::string_view fileName);
/// The GGUF file of that quantisation in a listing, empty when there is none or when several match.
std::vector<File> ggufFile(const std::vector<File>& files, std::string_view quantisation);
/// Reads the tensors and the parameters of a model out of the header of its GGUF file, as inspectDirectory does for a local one: sets the
/// tensors, the shard, the parameters (those of the metadata over the ones already there), the architecture and `complete` (the file is
/// whole). Returns the reason why the engine does not run it, empty when it does.
std::string applyGguf(ModelInfo& info, const gguf::Header& header, const std::string& shard, std::uint64_t size);

/// Reads a model directory: file list, configuration, and the tensor table of every safetensors shard, or of the GGUF file of a dense
/// model (its tensors then carry the names of the Mistral layout, and its parameters come from the metadata of the file; a
/// params.json or config.json beside it adds what the metadata lacks).
ModelInfo inspectDirectory(const std::string& directory, const std::string& repository = {});

Json toJson(const ModelInfo& info);
/// The member of a dense model's configuration that asks for something the dense engine does not compute; empty when there is none.
/// FP8 weights with one scale per matrix, YaRN, `llama_4_scaling`, and latent attention with routed experts are read in the Mistral layout.
std::string denseRefusal(const Json& parameters);
const char* dtypeName(DType dtype);
std::uint32_t dtypeBytes(DType dtype);

}   // namespace lm::model
