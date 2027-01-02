// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Placement of the weights of a model between VRAM, RAM and SSD, from what the machine measured.
// Thread: any (pure functions) | Alloc: heap
// LLM: Implemented by PlannerImpl.cpp; see docs/adr/0003 and docs/adr/0014

module;
#include <cstdint>
#include <string>
#include <vector>
export module lm.plan;
import lm.hw;
import lm.json;
import lm.model;
import lm.settings;

export namespace lm::plan {

/// What the planner knows of a machine. Throughputs at 0 are replaced by cautious defaults derived from the links.
struct Machine {
    std::string   name;
    std::string   gpuName;
    std::string   accelerator;              // its identity in the catalogue (lm.hw), empty on the processor alone
    int           vulkanIndex = -1;         // how this session reaches it
    bool          hasGpu  = false;
    bool          unified = false;          // one memory pool for the CPU and the GPU
    bool          vramKnown = true;         // false: nothing told how much of the device memory is free
    std::uint64_t vramBytes = 0;            // usable now by LocalMind (free device memory)
    std::uint64_t ramBytes  = 0;            // usable now (available system memory)
    std::uint64_t sharedBytes = UINT64_MAX; // of that memory, what a discrete card may still be given to read (hw::sharedRoom); no limit when unknown
    std::uint64_t ssdFreeBytes = 0;
    unsigned      cores = 0;
    double        ramGBps  = 0;             // memory bandwidth the CPU kernels read weights at
    double        pcieGBps = 0;             // host -> device
    double        ssdGBps  = 0;             // parallel expert-sized direct reads
    double        gpuGBps  = 0;             // weight bytes the GPU kernels read per second
    double        expertGBps = 0;           // weight bytes of routed experts the CPU computes per second; 0: as fast as the memory
    bool          measured = false;         // the throughputs come from the probes of this machine
    std::string   assumptions;              // what was assumed, for presets
};

struct Request {
    std::uint64_t contextTokens = settings::defaultContextTokens;
    bool          drafter = true;    // use the multi-token prediction head when the checkpoint has one
    bool          deviceDrafts = true;   // the device judges the drafter's tokens in one program: of the backends, Vulkan alone, and not with every setting
    std::uint64_t arenaLimitBytes = ~std::uint64_t{0};   // for the experts in memory, when a setting says how much
    bool          vision  = false;   // keep the image tower loaded
    /// As engine::LoadOptions::trainedQuantization: without it a dense model keeps its attention cache in FP32.
    bool          trainedQuantization = true;
    /// As engine::LoadOptions::vramBudgetBytes: a limit on the device memory, 0: what the machine has free.
    std::uint64_t vramLimitBytes = 0;
    /// Bits per weight the device rounds the BF16 matrices of the trunk and the head to (docs/adr/0120, 0173), 0: it holds them as they are.
    /// Only counted on a unified memory (docs/adr/0190).
    unsigned deviceTrunkBits = settings::defaultWholeTrunk ? 8 : 0;
    /// Share of the expert selections the n hottest experts received, n from 1 on, as measured on this model
    /// (profile::Profile::cumulativeShare); empty, or of another size than the model: a power law stands in.
    std::vector<float> expertShare;
};

enum class Tier { vram, ram, ssd };

struct Allocation {
    std::string   what;
    Tier          tier = Tier::ram;
    std::uint64_t bytes = 0;
    std::string   note;
};

enum class Verdict { fluent, usable, slow, impractical };

struct Plan {
    std::vector<Allocation>  allocations;
    std::uint64_t            vramBytes = 0, ramBytes = 0, ssdBytes = 0;          // what the plan uses
    std::uint64_t            vramBudget = 0, ramBudget = 0;                        // what it may use
    std::uint32_t            expertsVram = 0, expertsRam = 0, expertsSsd = 0;
    std::uint64_t            deviceArenaBytes = 0;   // memory of the host in which the device reads the experts it lacks (docs/adr/0114); 0: they stay in the mapped files
    double                   hitVram = 0, hitRam = 0, hitSsd = 0;                  // share of expert reads served per tier
    bool                     profiled = false;                                     // those shares come from the measured profile
    double                   tokensPerSecond = 0;                                  // estimate, decode
    double                   bytesPerTokenVram = 0, bytesPerTokenRam = 0, bytesPerTokenSsd = 0, bytesPerTokenPcie = 0;
    bool                     drafter = false;
    bool                     embeddingsHeld = false;   // the table of embeddings is counted in memory; otherwise its pages come and go
    bool                     deviceUnusable = false;   // the device cannot even hold the buffers any use of it allocates
    bool                     fits = true;
    Verdict                  verdict = Verdict::impractical;
    std::vector<std::string> notes;
};

/// Puts the chosen settings (lm.settings) into what the planner is asked. What was not chosen is left as it is.
void apply(const settings::Values& values, Request& request);

/// The ways LocalMind can compute on the machine it runs on: one for each accelerator that can compute, the one with the
/// most memory first, then the processor alone. A card two APIs show is one of them. The figures of the GPU probe only
/// apply to the accelerator they were measured on.
std::vector<Machine> candidates(const hw::Inventory& inventory, const hw::Sample& now, const Json& memoryBench, const Json& gpuBench, const Json& diskBench,
                                const Json& expertBench);
/// The first of the candidates: the machine as it is described when no model says otherwise.
Machine describe(const hw::Inventory& inventory, const hw::Sample& now, const Json& memoryBench, const Json& gpuBench, const Json& diskBench,
                 const Json& expertBench);

/// Reference configurations LocalMind targets, to compare a model across machines without owning them.
std::vector<Machine> presets();

Plan place(const model::ModelInfo& model, const Machine& machine, const Request& request = {});
/// What a plan keeps in the memory of the host whatever else is read: all of it but the experts, for a model whose engine leaves them in
/// the file cache. On a unified memory the device must not take it.
std::uint64_t reservedOnHost(const Plan& plan, const model::ModelInfo& model);

/// Which candidate computes a model, and what each would do with it.
struct Choice {
    std::size_t       selected = 0;
    std::vector<Plan> plans;   // one per candidate, in their order
};
/// Keeps the adapter with the most memory, as long as the model fits and it holds some of what every token reads; else
/// the next one that does; else the first candidate the model fits on. `candidates` must not be empty.
Choice choose(const model::ModelInfo& model, const std::vector<Machine>& candidates, const Request& request = {});

/// "fluent", "usable", "slow" or "impractical".
const char* nameOf(Verdict verdict);
Json toJson(const Machine& machine);
Json toJson(const Plan& plan);

}   // namespace lm::plan
