// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Placement policy: what every token reads goes to the fastest tier first, then the routed experts fill what is left, hottest first.
// Thread: any (pure functions) | Alloc: heap
// LLM: The hit rates are those of the usage profile, a power law without one; keep the plan tests in tests/CoreTests.cpp and tests/ProfileTests.cpp in step

// Mixture-of-experts models (Mistral 5): what every token reads goes to the fastest tier first (output head, trunk,
// attention state), then the routed experts fill what is left, hottest first: VRAM, then RAM, then SSD. An expert
// missing from the VRAM is computed in place by the CPU, at the rate measured for its expert products; an expert missing
// from the RAM is first read from the SSD with direct I/O.
// Dense models (older Mistral): the unit is the layer; the head then the layers go to the VRAM in order, the rest runs on
// the CPU, which also holds the attention cache and attends on it (EngineDense.cpp).
//
// The decode speed is an estimate from throughputs (bytes of weights read per token on each tier); it is meant to
// rank configurations and to warn, and is replaced by measurements once a model runs.
module;
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
module lm.plan;
import lm.compute;
import lm.expertcache;
import lm.hw;
import lm.json;
import lm.model;

namespace lm::plan {

namespace {
    constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
    constexpr std::uint64_t MiB = std::uint64_t{1} << 20;

    /// What the expert arena keeps of a unified memory that cannot hold every expert: 320 experts of Mistral 5 Nano.
    constexpr std::uint64_t unifiedArena = GiB;
    /// On a unified memory too small for the trunk beside that arena and the reserve of the system: what both shrink to, so that the device
    /// holds more of the trunk. What it does not hold, the processor reads at every token, in up to two and a half times the bytes (docs/adr/0190).
    constexpr std::uint64_t tightArena = GiB / 4, tightReserve = GiB / 2;

    /// Share of the expert reads that the hottest `fraction` of the experts serves. Routers of 512-expert, top-10
    /// models concentrate their choices: Strata measures 86 to 95 % of hits with 42 % of the experts cached and an
    /// adaptive tier. A power law through that point, for a model whose profile is not known yet.
    double hitRate(double fraction) {
        return fraction <= 0 ? 0 : fraction >= 1 ? 1 : std::pow(fraction, 0.2);
    }

    /// The floats the GDP mixers of a model carry from one token to the next (their memories and the tails of their
    /// convolutions), in bytes; 0 when the checkpoint does not give the sizes.
    std::uint64_t recurrentBytes(const model::ModelInfo& model) {
        const Json& p = model.parameters;
        if (!p.contains("gdp") || !p.contains("hybrid_layer_pattern")) return 0;
        const Json& gdp    = p["gdp"];
        const auto  number = [&](const char* name) { return static_cast<std::uint64_t>(std::max<std::int64_t>(0, gdp[name].asInt(0))); };
        const std::uint64_t heads = number("n_qk_heads"), key = number("qk_head_dim"), value = number("v_head_dim"), updates = number("num_householder"),
                            width = number("conv_kernel_size");
        const std::string pattern = p["hybrid_layer_pattern"].asString();
        const auto        mixers  = static_cast<std::uint64_t>(std::count(pattern.begin(), pattern.end(), 'M'));
        const std::uint64_t channels = heads * key * (1 + updates) + heads * value * updates;
        return mixers * (heads * key * value + channels * (width > 0 ? width - 1 : 0)) * sizeof(float);
    }

    std::string gib(std::uint64_t bytes) {
        char text[32];
        std::snprintf(text, sizeof text, "%.1f Gio", static_cast<double>(bytes) / static_cast<double>(GiB));
        return text;
    }

    void finish(Plan& plan) {
        for (const auto& a : plan.allocations) {
            if (a.tier == Tier::vram) plan.vramBytes += a.bytes;
            else if (a.tier == Tier::ram) plan.ramBytes += a.bytes;
            else plan.ssdBytes += a.bytes;
        }
        if (!plan.fits) plan.verdict = Verdict::impractical;
        else if (plan.tokensPerSecond >= 20) plan.verdict = Verdict::fluent;
        else if (plan.tokensPerSecond >= 5) plan.verdict = Verdict::usable;
        else if (plan.tokensPerSecond >= 0.7) plan.verdict = Verdict::slow;
        else plan.verdict = Verdict::impractical;
    }
}   // namespace

namespace {
    /// The machine computing on the adapter `index` of the inventory, or on the processor alone when negative.
    Machine machineOn(int index, const hw::Accelerator* accelerator, const hw::Inventory& inventory, const hw::Sample& now, const Json& memoryBench, const Json& gpuBench,
                      const Json& diskBench, const Json& expertBench) {
        Machine m;
        m.name     = inventory.hostName.empty() ? "this machine" : inventory.hostName;
        m.cores    = inventory.cpu.physicalCores;
        m.unified  = inventory.memory.unified;
        m.ramBytes = now.memoryAvailableBytes > 0 ? now.memoryAvailableBytes : inventory.memory.availableBytes;

        bool integrated = false;
        if (index >= 0) {
            const auto& g = inventory.gpus[static_cast<std::size_t>(index)];
            m.hasGpu      = true;
            m.gpuName     = g.name;
            m.accelerator = accelerator->id;
            m.vulkanIndex = g.vulkanIndex;
            // Where the adapter computes from is the business of the catalogue: an integrated one computes out of the system
            // memory unless the firmware has set a pool aside for it, and a discrete card never does, whatever an integrated
            // adapter beside it made the inventory say of the machine.
            integrated = g.kind == hw::GpuKind::integrated;
            m.unified  = accelerator->domain == "host" || (inventory.memory.unified && g.kind == hw::GpuKind::other);
            std::uint64_t used  = 0;
            bool          known = true;   // without a sample of the card there is nothing to go by: its whole memory
            if (static_cast<std::size_t>(index) < now.gpus.size()) {
                used  = now.gpus[static_cast<std::size_t>(index)].vramUsedBytes;
                known = now.gpus[static_cast<std::size_t>(index)].vramUsedKnown;
            }
            m.vramKnown = m.unified || known;
            m.vramBytes = m.unified ? m.ramBytes : (g.vramTotalBytes > used ? g.vramTotalBytes - used : 0);
            if (!m.unified) m.sharedBytes = hw::sharedRoom(g.sharedTotalBytes, static_cast<std::size_t>(index) < now.gpus.size() ? now.gpus[static_cast<std::size_t>(index)].sharedUsedBytes : 0);
            // The driver may offer less than what is not taken.
            if (!m.unified && static_cast<std::size_t>(index) < now.gpus.size()) m.vramBytes = std::min(m.vramBytes, now.gpus[static_cast<std::size_t>(index)].vramBudgetLeftBytes);
            // What is free of the card is unknown: no more is counted than the engine will try to reserve.
            if (!m.vramKnown) m.vramBytes = std::min(m.vramBytes, hw::unknownBudgetBound);
            // A link measured on another adapter, or on one a previous version did not name, says nothing of this one.
            if (gpuBench["accelerator"].asString() == accelerator->id && gpuBench["name"].asString() == g.name) m.pcieGBps = gpuBench["uploadGBps"].asNumber();
            const bool measuredLink = m.pcieGBps > 0;
            if (!measuredLink) m.pcieGBps = m.unified ? 0 : g.linkTheoreticalGBps * 0.7;
            // Bytes of weights the GPU kernels read per second. Not measured yet: a discrete card reads its own memory
            // at hundreds of GB/s, of which decode kernels reach a part; a unified machine shares the CPU's bandwidth.
            m.gpuGBps = m.unified ? 0 : 150.0;   // 160 GB/s measured on a Radeon AI PRO R9700 with the Vulkan engine
            m.measured = m.unified || measuredLink;
        }
        else
            m.measured = true;
        m.ramGBps = memoryBench["copyGBpsAllThreads"].asNumber() * 2.0;   // a read-only stream moves twice what a copy does
        if (m.ramGBps <= 0) m.ramGBps = 30.0;
        if (m.hasGpu && (m.unified || integrated)) m.gpuGBps = m.ramGBps * 1.5;   // a carve-out sits in the same memory chips
        // Not measured: half a gigabyte per second and per core, about what the scalar kernels reach.
        m.expertGBps = expertBench["GBps"].asNumber();
        if (m.expertGBps <= 0) m.expertGBps = std::min(m.ramGBps, 0.5 * std::max(1U, m.cores));
        m.ssdGBps = std::max(diskBench["parallelGBps"].asNumber(), diskBench["sequentialGBps"].asNumber());
        // A download goes to the volume of the hub cache; when the inventory does not say which it is, the roomiest volume.
        const auto cacheDisk = std::find_if(inventory.disks.begin(), inventory.disks.end(), [](const hw::Disk& d) { return d.holdsModelCache; });
        if (cacheDisk != inventory.disks.end()) m.ssdFreeBytes = std::max<std::uint64_t>(cacheDisk->freeBytes, 1);   // a full volume is known: zero would mean unknown
        else for (const auto& d : inventory.disks) m.ssdFreeBytes = std::max(m.ssdFreeBytes, d.freeBytes);
        if (m.ssdGBps <= 0) {
            m.ssdGBps = 1.5;
            for (const auto& d : inventory.disks)
                if (d.transport == "nvme" && d.linkSpeedGTs > 0) m.ssdGBps = std::max(m.ssdGBps, d.linkSpeedGTs * d.linkWidth / 8.0 * 0.6);
        }
        m.measured = m.measured && memoryBench.isObject() && diskBench.isObject() && expertBench.isObject();
        return m;
    }
}   // namespace

std::vector<Machine> candidates(const hw::Inventory& inventory, const hw::Sample& now, const Json& memoryBench, const Json& gpuBench, const Json& diskBench,
                                const Json& expertBench) {
    const auto catalogue = hw::catalogue(inventory);
    struct Adapter {
        const hw::Accelerator* accelerator;
        int                    index;
        std::uint64_t          memory;
    };
    std::vector<Adapter> adapters;
    for (const auto& a : catalogue.accelerators) {
        if (!a.unavailable.empty()) continue;
        for (std::size_t i = 0; i < inventory.gpus.size(); ++i) {
            const auto& g = inventory.gpus[i];
            if (g.vulkanIndex < 0 || g.vulkanIndex != a.vulkanIndex() || g.kind == hw::GpuKind::software) continue;
            adapters.push_back({&a, static_cast<int>(i), g.kind == hw::GpuKind::integrated ? std::max(g.vramTotalBytes, g.sharedTotalBytes) : g.vramTotalBytes});
            break;
        }
    }
    std::stable_sort(adapters.begin(), adapters.end(), [](const Adapter& x, const Adapter& y) { return x.memory > y.memory; });
    std::vector<Machine> out;
    for (const auto& a : adapters) out.push_back(machineOn(a.index, a.accelerator, inventory, now, memoryBench, gpuBench, diskBench, expertBench));
    auto processor = machineOn(-1, nullptr, inventory, now, memoryBench, gpuBench, diskBench, expertBench);
    // Beside an adapter, the processor alone is a plan of its own: its memory is not shared with a device it does not use.
    if (!out.empty()) processor.unified = false;
    out.push_back(std::move(processor));
    return out;
}

Machine describe(const hw::Inventory& inventory, const hw::Sample& now, const Json& memoryBench, const Json& gpuBench, const Json& diskBench,
                 const Json& expertBench) {
    return candidates(inventory, now, memoryBench, gpuBench, diskBench, expertBench).front();
}

Choice choose(const model::ModelInfo& model, const std::vector<Machine>& candidates, const Request& request) {
    Choice choice;
    for (const auto& machine : candidates) choice.plans.push_back(place(model, machine, request));
    const auto first = [&](auto&& wanted) {
        const auto found = std::find_if(choice.plans.begin(), choice.plans.end(), wanted);
        if (found != choice.plans.end()) choice.selected = static_cast<std::size_t>(found - choice.plans.begin());
        return found != choice.plans.end();
    };
    if (!first([](const Plan& p) { return p.fits && p.bytesPerTokenVram > 0; })) first([](const Plan& p) { return p.fits; });
    return choice;
}

void apply(const settings::Values& values, Request& request) {
    request.contextTokens = static_cast<std::uint64_t>(values.get("contextTokens").asInt(static_cast<std::int64_t>(request.contextTokens)));
    if (const auto v = values.get("mtp"); v.isString() && v.str() != "auto") request.drafter = v.str() == "on";
    // What a load refuses the drafter for, beside a card (docs/adr/0122): the choice of the card and its budget must know it too.
    const auto api = values.get("deviceApi"), missing = values.get("missingExperts");
    request.deviceDrafts = (!api.isString() || api.str() == "auto" || api.str() == "vulkan") && !(missing.isString() && missing.str() == "processor") && values.get("devicePrograms").asBool(true) &&
                           !values.get("integerExperts").asBool(false);
    if (const auto v = values.get("expertRamGiB"); v.isNumber()) request.arenaLimitBytes = static_cast<std::uint64_t>(std::clamp(v.asNumber(), 0.0, 1.0e6) * static_cast<double>(std::uint64_t{1} << 30));
    // Vulkan, Metal and CUDA have these products. What the device chooses by itself is counted at the larger of the two sizes.
    const bool rounds       = (!api.isString() || api.str() == "auto" || api.str() == "vulkan" || api.str() == "metal" || api.str() == "cuda") && values.get("wholeTrunk").asBool(settings::defaultWholeTrunk);
    const auto six          = values.get("sixBitTrunk");
    request.deviceTrunkBits = !rounds ? 0 : six.isString() && six.str() == "on" ? 6 : 8;
    request.trainedQuantization = values.get("fp8Emulation").asBool(request.trainedQuantization);
    if (const auto v = values.get("vramGiB"); v.isNumber()) request.vramLimitBytes = static_cast<std::uint64_t>(v.asNumber() * static_cast<double>(std::uint64_t{1} << 30));
}

std::vector<Machine> presets() {
    // Throughputs measured on the target machines (issues #65 and #66, README); `assumptions` says which figures are not.
    const auto make = [](const char* name, const char* gpu, bool unified, double vramGiB, double ramGiB, unsigned cores, double ram, double pcie, double ssd, double gpuRate,
                         double expertRate, const char* assumptions) {
        Machine m;
        m.name         = name;
        m.gpuName      = gpu;
        m.hasGpu       = true;
        m.unified      = unified;
        m.vramBytes    = static_cast<std::uint64_t>(vramGiB * static_cast<double>(GiB));
        m.ramBytes     = static_cast<std::uint64_t>(ramGiB * static_cast<double>(GiB));
        m.ssdFreeBytes = 500 * GiB;
        m.cores        = cores;
        m.ramGBps      = ram;
        m.pcieGBps     = pcie;
        m.ssdGBps      = ssd;
        m.gpuGBps      = gpuRate;
        m.expertGBps   = expertRate;
        m.assumptions  = assumptions;
        return m;
    };
    return {
        make("Windows · Core i7-8700 + GeForce RTX 4060 Ti 16 Go", "GeForce RTX 4060 Ti 16 GB", false, 15.6, 12.5, 6, 23, 6.5, 1.5, 65, 12.8,
             "mesuré sur une machine de 16 Go de RAM (12,5 Gio disponibles) ; NVMe PCIe 3.0"),
        make("Linux · Ryzen 9 3900X + Radeon AI PRO R9700 32 Go", "Radeon AI PRO R9700", false, 30.5, 80.0, 12, 32, 23, 6.6, 150, 6,
             "96 Gio de DDR4 ; débits du GPU et du SSD mesurés, ceux de la mémoire, du lien PCIe et du calcul des experts supposés"),
        make("macOS · Apple M2, 16 Go unifiés", "Apple M2", true, 11.0, 11.0, 8, 75, 44, 3.4, 8, 5.7,
             "environ 11 Gio utilisables sur 16 ; SSD interne ; débit du GPU tiré d'une génération mesurée"),
        make("AMD Strix Halo, 128 Go unifiés", "Radeon 8060S", true, 110.0, 110.0, 16, 110, 0, 5, 110, 8,
             "machine non mesurée : tout est supposé (LPDDR5X-8000 quatre canaux, GTT porté à environ 112 Gio)"),
    };
}

Plan place(const model::ModelInfo& model, const Machine& machine, const Request& request) {
    Plan        plan;
    const auto& a = model.architecture;
    const auto& w = model.weights;
    const auto  add = [&](std::string what, Tier tier, std::uint64_t bytes, std::string note = {}) {
        if (bytes > 0) plan.allocations.push_back({std::move(what), tier, bytes, std::move(note)});
    };

    // Budgets. A discrete GPU keeps a margin for the driver and the desktop; the system memory keeps one for the OS.
    const std::uint64_t ramReserve = std::max<std::uint64_t>(2 * GiB, machine.ramBytes / 12);
    std::uint64_t       ram        = machine.ramBytes > ramReserve ? machine.ramBytes - ramReserve : 0;
    std::uint64_t       vram       = 0;
    // The margin is for the driver and the desktop; the buffers LocalMind itself allocates are charged below, out of what it left.
    const std::uint64_t margin = machine.vramBytes / 25 + 512 * MiB - compute::transferBytes;
    if (machine.hasGpu && !machine.unified) vram = machine.vramBytes > margin ? machine.vramBytes - margin : 0;
    // Unified memory: one pool. The GPU-visible part is taken out of the same budget as the RAM.
    if (machine.unified) vram = ram;
    std::uint64_t vramLeft = request.vramLimitBytes > 0 ? request.vramLimitBytes : UINT64_MAX;   // what the caller lets the device have
    vram                   = std::min(vram, vramLeft);
    plan.vramBudget        = vram;
    plan.ramBudget  = ram;
    const auto take = [&](std::uint64_t& budget, std::uint64_t bytes) {
        const bool onDevice = &budget == &vram;
        if (onDevice && bytes > vramLeft) return false;
        if (machine.unified) {   // both tiers draw on the pool
            if (bytes > ram) return false;
            ram -= bytes;
        }
        else {
            if (bytes > budget) return false;
            budget -= bytes;
        }
        if (onDevice) vramLeft -= bytes;
        if (machine.unified) vram = std::min(ram, vramLeft);
        return true;
    };

    if (model.downloadBytes > 0 && !model.complete && machine.ssdFreeBytes > 0 && model.downloadBytes > machine.ssdFreeBytes) {
        plan.fits = false;
        plan.notes.push_back("Espace disque insuffisant pour télécharger le modèle : " + gib(model.downloadBytes) + " nécessaires, " + gib(machine.ssdFreeBytes) + " libres.");
    }

    // Any use of the device allocates them: without room for them, nothing goes to it.
    if (machine.hasGpu) {
        if (take(vram, compute::transferBytes)) add("Tampons de transfert", Tier::vram, compute::transferBytes, "copies vers le GPU et retour");
        else {
            plan.deviceUnusable = true;
            vram = vramLeft = 0;
            plan.notes.push_back("La mémoire libre du GPU ne suffit pas à ses tampons de transfert (" + std::to_string(compute::transferBytes / MiB) + " Mio) : le modèle s'exécute sur le CPU.");
        }
    }
    if (!machine.vramKnown) plan.notes.push_back("La mémoire libre de la carte n'est pas connue : au plus " + gib(hw::unknownBudgetBound) + " en sont comptés, et réservés avant d'être employés.");

    const double gpuRate = machine.gpuGBps * 1.0e9, ramRate = machine.ramGBps * 1.0e9, ssdRate = machine.ssdGBps * 1.0e9;
    // Computing an expert is slower than reading it: the processor serves its experts at the lower of the two rates.
    const double expertRate = machine.expertGBps > 0 ? std::min(machine.expertGBps * 1.0e9, ramRate) : ramRate;
    double       seconds    = 0;   // per token

    if (a.family == model::Family::nemochonk && w.expertCount > 0 && w.bytesPerExpert > 0) {
        // Attention state: the sparse layers keep, per token, an FP8 key and value of the model's KV width and an
        // indexer key; the linear layers keep a constant-size state.
        const std::uint64_t sparseLayers  = a.layers > a.moeLayers ? std::max<std::uint64_t>(1, a.layers / 5) : 8;
        const std::uint64_t stateBytes    = request.contextTokens * sparseLayers * 640 + 64 * MiB;
        const std::uint64_t trunk         = w.trunkCompactBytes > 0 ? w.trunkCompactBytes : w.trunkBytes;
        const std::uint64_t head          = w.headBytes;
        const std::uint64_t essential     = trunk + head + stateBytes;
        // What the device holds of them: NemoChonk::upload() rounds the BF16 matrices, with one byte of scale for 32 weights.
        const std::uint64_t roundable     = machine.unified && request.deviceTrunkBits > 0 ? w.trunkRoundableBytes + w.headRoundableBytes : 0;
        const std::uint64_t rounded       = roundable / 2 * request.deviceTrunkBits / 8 + roundable / 64;
        const std::uint64_t onCard        = essential - roundable + rounded;
        const std::uint64_t headOnCard    = w.headRoundableBytes > 0 && roundable > 0 ? w.headRoundableBytes / 2 * request.deviceTrunkBits / 8 + w.headRoundableBytes / 64 + (head - w.headRoundableBytes) : head;
        std::uint64_t       arenaFloor    = unifiedArena;
        if (const std::uint64_t wanted = onCard + recurrentBytes(model) + unifiedArena; roundable > 0 && machine.hasGpu && !plan.deviceUnusable && ram < wanted) {
            arenaFloor                = tightArena;
            const std::uint64_t needs = wanted - unifiedArena + tightArena;
            const std::uint64_t spare = std::min(machine.ramBytes, ramReserve) - std::min({machine.ramBytes, ramReserve, tightReserve});
            const std::uint64_t taken = std::min(spare, needs - std::min(needs, ram));
            ram += taken;
            plan.ramBudget += taken;
            plan.vramBudget = std::min(plan.ramBudget, request.vramLimitBytes > 0 ? request.vramLimitBytes : UINT64_MAX);
            vram            = std::min(ram, vramLeft);
            plan.notes.push_back("Mémoire juste : LocalMind en laisse moins aux autres programmes et aux experts, pour que le GPU garde le plus possible du tronc.");
        }
        bool                trunkOnGpu    = machine.hasGpu && take(vram, onCard);
        bool                trunkPaged    = false;   // on one pool, too large for it: the device takes what fits of it
        std::uint64_t       onDevice      = 0;
        if (trunkOnGpu) {
            const std::string held = roundable > 0 ? "arrondi sur " + std::to_string(request.deviceTrunkBits) + " bits là où le modèle est en BF16" : "FP8 là où le modèle fournit ses échelles";
            add("Tronc (mixers, experts partagés, routeurs)", Tier::vram, onCard - headOnCard - stateBytes, "lu à chaque token ; " + held);
            add("Tête de sortie", Tier::vram, headOnCard, (headOnCard < head ? std::to_string(request.deviceTrunkBits) + " bits" : std::string("BF16")) + ", lue à chaque token");
            add("État d'attention (" + std::to_string(request.contextTokens) + " tokens)", Tier::vram, stateBytes, "clés/valeurs FP8 + état GDP");
        }
        else {
            const bool inRam = take(ram, essential);
            trunkPaged       = !inRam && machine.hasGpu && machine.unified;
            if (machine.hasGpu && !trunkPaged) plan.notes.push_back("Le tronc (" + gib(essential) + ") ne tient pas dans la mémoire du GPU : le modèle s'exécute sur le CPU.");
            if (!inRam) {
                plan.fits = false;
                plan.notes.push_back("Le tronc (" + gib(essential) + ") ne tient pas en mémoire.");
            }
            if (!trunkPaged) add("Tronc + tête + état d'attention", Tier::ram, essential, "calculé par le CPU");
        }
        // What the engine keeps to go back to: the state of the mixers at the last checkpoint and, with the drafter, after
        // each proposal (ADR 0009). It is held by the host.
        const std::uint64_t mixerState = recurrentBytes(model);
        if (mixerState > 0) {
            if (take(ram, mixerState)) add("Instantané de l'état récurrent", Tier::ram, mixerState, "pour reprendre ou corriger une génération");
            else {
                plan.fits = false;
                plan.notes.push_back("L'instantané de l'état récurrent (" + std::to_string(mixerState / MiB) + " Mio) ne tient pas en mémoire.");
            }
        }
        // One embedding row per token: never worth VRAM. Its pages come from the mapped file and go back to it: where the trunk lacks room, they are not worth a part of it (docs/adr/0190).
        plan.embeddingsHeld = !trunkPaged && arenaFloor == unifiedArena && take(ram, w.embeddingBytes);
        if (plan.embeddingsHeld) add("Table d'embeddings", Tier::ram, w.embeddingBytes, "une ligne par token");
        else add("Table d'embeddings", Tier::ssd, w.embeddingBytes, "une ligne par token, lue dans le fichier");
        // The BF16 weights of the tower are never kept in device memory: with a GPU they pass through it layer by layer (ADR 0026),
        // and without one the CPU computes it. Kept in memory, it is read once; otherwise each new image may read it again
        // from the storage.
        if (request.vision && w.visionBytes > 0) {
            if (take(ram, w.visionBytes)) add("Encodeur vision", Tier::ram, w.visionBytes, machine.hasGpu ? "BF16, passé au GPU couche par couche ; lu à la première image" : "BF16, calculé par le CPU ; lu à la première image");
            else add("Encodeur vision", Tier::ssd, w.visionBytes, "lu à la demande");
        }
        else if (w.visionBytes > 0)
            add("Encodeur vision", Tier::ssd, w.visionBytes, "non chargé (pas d'image)");
        // What the engine keeps free for the encoder's buffers while it reads an image.
        if (request.vision && w.visionBytes > 0 && machine.hasGpu && take(vram, 512 * MiB))
            add("Marge de l'encodeur vision", Tier::vram, 512 * MiB, "libre hors des images");

        // Before the experts take what is left: the engine places the layers one by one, and what of the trunk the device
        // holds is read at every token, which no expert of the arena is (ADR 0027).
        if (trunkPaged) {
            onDevice = std::min({onCard, vramLeft, ram - std::min(ram, arenaFloor)});
            take(vram, onDevice);
            add("Tronc + tête (part sur le GPU)", Tier::vram, onDevice, "couches placées une à une, tant qu'elles tiennent");
            // The processor computes the rest from the weights as they are stored.
            add("Tronc + tête + état d'attention (reste)", Tier::ram, static_cast<std::uint64_t>(static_cast<double>(essential) * (1.0 - static_cast<double>(onDevice) / static_cast<double>(onCard))), "calculé par le CPU");
            plan.notes.push_back("Le tronc (" + gib(essential) + ") ne tient qu'en partie dans la mémoire du GPU : " + gib(onDevice) + " y sont, le reste est calculé par le CPU.");
        }

        // Experts: hottest first. The drafter of multi-token prediction is loaded only where it was measured to pay: a machine that
        // computes on its CPU and keeps every routed expert in memory beside it (ADR 0010), or a discrete card that reads all of them in an
        // arena, and so judges the proposals in one program (ADR 0122). Elsewhere a pass costs as much as its tokens one by one.
        const std::uint64_t per         = w.bytesPerExpert;
        const std::uint64_t drafterCost = (w.drafterTrunkCompactBytes > 0 ? w.drafterTrunkCompactBytes : w.drafterTrunkBytes) + w.drafterExpertBytes;
        const std::uint64_t journal = std::uint64_t{a.drafterDepth} * mixerState;
        // A discrete card computes the experts it lacks where they are in the host, when its link delivers them faster than the processor
        // computes them. That memory cannot be paged out: a quarter of what is available stays free. An arena of every expert
        // lets the card keep those it reads (docs/adr/0113); else one of those it lacks, and an eighth more for what the engine places otherwise.
        const double            linkRate   = machine.pcieGBps * 1.0e9;
        constexpr std::uint64_t slotMargin = 2 * 4096;   // the arena counts its slots with the whole pages a direct read takes around an expert
        const auto              arenaFits  = [&](std::uint64_t held) { return held * (per + slotMargin) <= ram && ram - held * (per + slotMargin) >= machine.ramBytes / 4; };
        // Nor may the card reach more of it than its driver allows, for all the programs (docs/adr/0150).
        const std::uint64_t     reached    = std::min<std::uint64_t>(w.expertCount, machine.sharedBytes / (per + slotMargin));
        const bool              readsHost  = trunkOnGpu && !machine.unified && linkRate > expertRate;
        // The engine keeps every expert of the drafter on the card beside at least five layers of the others.
        const std::uint64_t     besides    = a.moeLayers > 0 ? 5 * std::uint64_t{w.expertCount} / a.moeLayers * per : 0;
        // The arena may lack some of the experts that the card holds (docs/adr/0151, 0153).
        const std::uint64_t     cached     = per > 0 && vram > drafterCost + journal ? (vram - drafterCost - journal) / per : 0, inArena = per > 0 ? std::min(reached, request.arenaLimitBytes / per) : 0;
        const bool              draftsHere = request.deviceDrafts && per > 0 && readsHost && expertcache::coverAll(inArena, cached, w.expertCount) && arenaFits(inArena) && vram >= drafterCost + journal + besides && (vram - drafterCost - journal) / per < w.expertCount;
        if (request.drafter && a.drafter && plan.fits && draftsHere && take(vram, drafterCost)) {
            plan.drafter = true;
            if (journal > 0 && take(vram, journal)) add("Journal de la prédiction multi-tokens", Tier::vram, journal, "un instantané par proposition");
            add("Tête MTP (prédiction multi-tokens)", Tier::vram, drafterCost, "au plus " + std::to_string(a.drafterDepth) + " tokens proposés, vérifiés en une passe");
        }
        else if (request.drafter && a.drafter && !machine.hasGpu && plan.fits && ram >= drafterCost + journal + std::uint64_t{w.expertCount} * per && take(ram, drafterCost)) {
            plan.drafter = true;
            if (journal > 0 && take(ram, journal)) add("Journal de la prédiction multi-tokens", Tier::ram, journal, "un instantané par proposition");
            add("Tête MTP (prédiction multi-tokens)", Tier::ram, drafterCost, "brouillon de " + std::to_string(a.drafterDepth) + " tokens, vérifié en une passe");
        }
        else if (a.drafter)
            add("Tête MTP (prédiction multi-tokens)", Tier::ssd, drafterCost,
                machine.hasGpu ? "non chargée : sur GPU, elle n'est utile que si la carte lit tous les experts dans une arène, avec Vulkan" : "non chargée : elle n'est utile que si tous les experts restent en mémoire avec elle");

        // On one pool, what the device's expert cache takes is taken from the arena the experts on the SSD are read into:
        // the arena comes first (ADR 0027). It is reserved in the pool, not in what a caller lets the device have.
        const bool          someOnSsd   = machine.unified && ram / per < w.expertCount;
        const std::uint64_t fastLeft    = trunkOnGpu ? vram : 0;   // the drafter took its part
        const std::uint64_t cacheBudget = someOnSsd ? std::min(fastLeft, ram - std::min(ram, arenaFloor)) : fastLeft;
        plan.expertsVram = static_cast<std::uint32_t>(std::min<std::uint64_t>(w.expertCount, cacheBudget / per));
        take(vram, std::uint64_t{plan.expertsVram} * per);
        plan.expertsRam = static_cast<std::uint32_t>(std::min<std::uint64_t>(w.expertCount - plan.expertsVram, ram / per));
        plan.expertsSsd = w.expertCount - plan.expertsVram - plan.expertsRam;
        if (readsHost && plan.expertsVram > 0 && plan.expertsRam > 0 && plan.expertsSsd == 0 && reached >= plan.expertsRam)
            for (const std::uint64_t held : {reached, std::min<std::uint64_t>(reached, plan.expertsRam + plan.expertsRam / 8)})
                if (plan.deviceArenaBytes == 0 && arenaFits(held)) plan.deviceArenaBytes = held * (per + slotMargin);
        if (readsHost && reached < w.expertCount && arenaFits(w.expertCount))
            plan.notes.push_back("Le pilote ne laisse au GPU qu'une partie de la mémoire vive, commune à tous les programmes : LocalMind en prend au plus " + gib(machine.sharedBytes) + ", pour que l'affichage garde la sienne.");
        take(ram, std::max(plan.deviceArenaBytes, std::uint64_t{plan.expertsRam} * per));
        add("Experts routés · cache GPU", Tier::vram, std::uint64_t{plan.expertsVram} * per, std::to_string(plan.expertsVram) + " experts les plus sollicités");
        if (plan.deviceArenaBytes > 0)
            add("Experts routés · arène RAM", Tier::ram, plan.deviceArenaBytes, std::to_string(plan.deviceArenaBytes / (per + slotMargin)) + " experts, que le GPU lit par son lien");
        else add("Experts routés · arène RAM", Tier::ram, std::uint64_t{plan.expertsRam} * per, std::to_string(plan.expertsRam) + " experts");
        add("Experts routés · SSD", Tier::ssd, std::uint64_t{plan.expertsSsd} * per, std::to_string(plan.expertsSsd) + " experts, lecture directe");

        const double fVram = static_cast<double>(plan.expertsVram) / w.expertCount;
        const double fRam  = static_cast<double>(plan.expertsVram + plan.expertsRam) / w.expertCount;
        plan.profiled      = request.expertShare.size() == w.expertCount;
        const auto served  = [&](std::uint32_t experts, double fraction) {
            if (!plan.profiled) return hitRate(fraction);
            return experts == 0 ? 0.0 : experts >= w.expertCount ? 1.0 : static_cast<double>(request.expertShare[experts - 1]);
        };
        plan.hitVram       = served(plan.expertsVram, fVram);
        plan.hitRam        = served(plan.expertsVram + plan.expertsRam, fRam) - plan.hitVram;
        plan.hitSsd        = 1.0 - plan.hitVram - plan.hitRam;

        // Bytes read per token.
        const double expertReads = static_cast<double>(a.moeLayers) * a.expertsPerToken * static_cast<double>(per);
        const double trunkReads  = static_cast<double>(trunk + head);
        const double share       = static_cast<double>(onCard) / static_cast<double>(essential);   // of those bytes, what the device reads
        if (trunkOnGpu) {
            plan.bytesPerTokenVram = trunkReads * share + expertReads * plan.hitVram;
            seconds += plan.bytesPerTokenVram / gpuRate;
            // A miss is computed by the card through its link, or by the processor; what the card then takes in serves later tokens.
            plan.bytesPerTokenRam = expertReads * (plan.hitRam + plan.hitSsd);
            seconds += plan.bytesPerTokenRam / (plan.deviceArenaBytes > 0 ? linkRate : expertRate);
        }
        else {
            const double routed   = expertReads * (plan.hitVram + plan.hitRam + plan.hitSsd);
            plan.bytesPerTokenRam = trunkReads + routed;
            const double deviceReads = trunkReads * static_cast<double>(onDevice) / static_cast<double>(onCard);   // as the processor would read them
            if (deviceReads > 0) {
                plan.bytesPerTokenVram = deviceReads * share;
                plan.bytesPerTokenRam -= deviceReads;
                seconds += plan.bytesPerTokenVram / gpuRate;
            }
            seconds += (trunkReads - deviceReads) / ramRate + routed / expertRate;
        }
        plan.bytesPerTokenSsd = expertReads * plan.hitSsd;
        seconds += plan.bytesPerTokenSsd / ssdRate;
        if (plan.expertsSsd > 0)
            plan.notes.push_back(std::to_string(plan.expertsSsd) + " experts restent sur le SSD : environ " + std::to_string(static_cast<int>(plan.hitSsd * 100)) +
                                 " % des lectures d'experts passent par des lectures directes.");
        if (plan.profiled) plan.notes.push_back("Parts des lectures d'experts tirées du profil d'usage mesuré sur ce modèle.");
        if (plan.drafter && seconds > 0) seconds /= 1.1;   // measured on a Ryzen 9 3900X (README) and a Radeon AI PRO R9700 (ADR 0122)
    }
    else if (a.family == model::Family::mistralMixture && w.expertCount > 0 && w.bytesPerExpert > 0) {
        // What EngineDense.cpp does: the head, the layers without their experts, then experts fill the card at load; the attention caches and
        // the matrices of the latent vectors are read by the CPU; the experts that are not on the card stay in the mapped files.
        const Json&         p      = model.parameters;
        const auto          size   = [&](const char* name) { return static_cast<std::uint64_t>(std::clamp<std::int64_t>(p[name].asInt(0), 0, 1 << 20)); };
        const std::uint64_t rank   = size("kv_lora_rank"), turned = size("qk_rope_head_dim");
        const std::uint64_t latent = a.layers * size("n_heads") * (size("qk_nope_head_dim") + size("v_head_dim")) * rank * 2;
        const std::uint64_t cache  = request.contextTokens * a.layers * (rank * 2 + turned * 4) + latent;
        const auto          held   = [](std::uint64_t bytes) { return bytes + bytes / 32; };   // with the exponents the FP8 kernels read
        const bool          head   = machine.hasGpu && take(vram, w.headBytes);
        const bool          trunk  = head && take(vram, held(w.trunkBytes));
        if (head) add("Tête de sortie", Tier::vram, w.headBytes, "lue à chaque token");
        if (trunk) add("Couches sans leurs experts routés", Tier::vram, held(w.trunkBytes), "attention, expert partagé, routeurs ; lues à chaque token");
        const std::uint64_t onHost = cache + (head ? 0 : w.headBytes) + (trunk ? 0 : w.trunkBytes);
        if (machine.hasGpu && !trunk) plan.notes.push_back("Les couches (" + gib(held(w.trunkBytes)) + ") ne tiennent pas toutes dans la mémoire du GPU : le CPU calcule le reste.");
        if (take(ram, onHost)) add(trunk ? "Cache d'attention (" + std::to_string(request.contextTokens) + " tokens)" : "Couches, tête et cache d'attention", Tier::ram, onHost, "lu par le CPU");
        else {
            plan.fits = false;
            plan.notes.push_back("Le cache d'attention de ce contexte et ce que le CPU calcule (" + gib(onHost) + ") ne tiennent pas en mémoire.");
        }
        if (take(ram, w.embeddingBytes)) add("Table d'embeddings", Tier::ram, w.embeddingBytes, "une ligne par token");
        else add("Table d'embeddings", Tier::ssd, w.embeddingBytes, "une ligne par token");
        if (w.visionBytes > 0) add("Encodeur vision", Tier::ssd, w.visionBytes, "non chargé : ce modèle ne lit que du texte ici");

        const std::uint64_t per = w.bytesPerExpert;
        plan.expertsVram        = trunk ? static_cast<std::uint32_t>(std::min<std::uint64_t>(w.expertCount, vram / held(per))) : 0;
        take(vram, std::uint64_t{plan.expertsVram} * held(per));
        plan.expertsRam = static_cast<std::uint32_t>(std::min<std::uint64_t>(w.expertCount - plan.expertsVram, ram / per));
        take(ram, std::uint64_t{plan.expertsRam} * per);
        plan.expertsSsd = w.expertCount - plan.expertsVram - plan.expertsRam;
        plan.profiled   = request.expertShare.size() == w.expertCount;
        add("Experts routés sur le GPU", Tier::vram, std::uint64_t{plan.expertsVram} * held(per), std::to_string(plan.expertsVram) + (plan.profiled ? " experts, les plus sollicités" : " experts, autant dans chaque couche"));
        add("Experts routés · cache de fichiers", Tier::ram, std::uint64_t{plan.expertsRam} * per, std::to_string(plan.expertsRam) + " experts, calculés par le CPU");
        add("Experts routés · SSD", Tier::ssd, std::uint64_t{plan.expertsSsd} * per, std::to_string(plan.expertsSsd) + " experts, relus à la demande");

        // Without a profile the experts of the card are any of them, and serve their share; the file cache keeps the last ones read.
        const auto   share = [&](std::uint32_t experts) { return experts == 0 ? 0.0 : experts >= w.expertCount ? 1.0 : static_cast<double>(request.expertShare[experts - 1]); };
        const double rest  = static_cast<double>(w.expertCount - plan.expertsVram);
        plan.hitVram       = plan.profiled ? share(plan.expertsVram) : static_cast<double>(plan.expertsVram) / w.expertCount;
        plan.hitRam        = plan.profiled ? share(plan.expertsVram + plan.expertsRam) - plan.hitVram : rest > 0 ? (1 - plan.hitVram) * hitRate(plan.expertsRam / rest) : 0;
        plan.hitSsd        = std::max(0.0, 1.0 - plan.hitVram - plan.hitRam);
        const double reads = static_cast<double>(a.moeLayers) * a.expertsPerToken * static_cast<double>(per);
        plan.bytesPerTokenVram = static_cast<double>((head ? w.headBytes : 0) + (trunk ? w.trunkBytes : 0)) + reads * plan.hitVram;
        plan.bytesPerTokenRam  = static_cast<double>((head ? 0 : w.headBytes) + (trunk ? 0 : w.trunkBytes)) + reads * (plan.hitRam + plan.hitSsd);
        plan.bytesPerTokenSsd  = reads * plan.hitSsd;
        if (plan.bytesPerTokenVram > 0) seconds += plan.bytesPerTokenVram / gpuRate;
        seconds += plan.bytesPerTokenRam / expertRate + plan.bytesPerTokenSsd / ssdRate;
        if (plan.expertsSsd > 0)
            plan.notes.push_back(std::to_string(plan.expertsSsd) + " experts restent sur le SSD : environ " + std::to_string(static_cast<int>(plan.hitSsd * 100)) + " % des lectures d'experts y passent.");
        if (plan.profiled) plan.notes.push_back("Parts des lectures d'experts tirées du profil d'usage mesuré sur ce modèle.");
    }
    else if (!w.layerBytes.empty()) {
        std::uint64_t gpuBytes = 0, cpuBytes = 0, ssdBytes = 0;
        unsigned      gpuLayers = 0, cpuLayers = 0;
        // Keys and values for every head of the key side, in each layer and position: BF16, or FP32 with full precision.
        const Json&         p       = model.parameters;
        const auto          number  = [&](const char* mistral, const char* hugging, std::int64_t fallback) { return p.contains(mistral) ? p[mistral].asInt(fallback) : p[hugging].asInt(fallback); };
        const std::int64_t  heads   = number("n_heads", "num_attention_heads", 32);
        const std::int64_t  kvHeads = number("n_kv_heads", "num_key_value_heads", heads);
        const std::int64_t  headDim = number("head_dim", "head_dim", heads > 0 ? a.dim / heads : 0);
        const std::uint64_t cache   = request.contextTokens * a.layers * static_cast<std::uint64_t>(std::max<std::int64_t>(0, kvHeads * headDim)) * 2 * (request.trainedQuantization ? 2 : 4);
        const bool          gpu     = machine.hasGpu && take(vram, w.headBytes);
        bool                headPaged = false;
        if (gpu) add("Tête de sortie", Tier::vram, w.headBytes);
        else if (take(ram, w.headBytes)) add("Tête de sortie", Tier::ram, w.headBytes);
        else {
            add("Tête de sortie", Tier::ssd, w.headBytes, "chaque token la relit");
            headPaged = true;
            plan.fits = false;
            plan.notes.push_back("La tête de sortie ne tient ni en VRAM ni en RAM.");
        }
        if (take(ram, cache)) add("Cache d'attention (" + std::to_string(request.contextTokens) + " tokens)", Tier::ram, cache, "clés et valeurs, lues par le CPU");
        else {
            plan.fits = false;
            plan.notes.push_back("Le cache d'attention de ce contexte ne tient pas en mémoire.");
        }
        bool layersFit = machine.hasGpu;   // the layers go to the VRAM in order, with or without the head, as the engine does
        for (const auto bytes : w.layerBytes) {
            layersFit = layersFit && take(vram, bytes);
            if (layersFit) gpuBytes += bytes, ++gpuLayers;
            else if (take(ram, bytes)) cpuBytes += bytes, ++cpuLayers;
            else ssdBytes += bytes;
        }
        add("Couches sur le GPU", Tier::vram, gpuBytes, std::to_string(gpuLayers) + " couches");
        add("Couches sur le CPU", Tier::ram, cpuBytes, std::to_string(cpuLayers) + " couches");
        add("Couches paginées depuis le SSD", Tier::ssd, ssdBytes, "chaque token relit ces couches");
        plan.embeddingsHeld = take(ram, w.embeddingBytes);
        if (plan.embeddingsHeld) add("Table d'embeddings", Tier::ram, w.embeddingBytes);
        plan.bytesPerTokenVram = static_cast<double>(gpuBytes + (gpu ? w.headBytes : 0));
        plan.bytesPerTokenRam  = static_cast<double>(cpuBytes + (gpu || headPaged ? 0 : w.headBytes));
        plan.bytesPerTokenSsd  = static_cast<double>(ssdBytes + (headPaged ? w.headBytes : 0));
        if (plan.bytesPerTokenVram > 0) seconds += plan.bytesPerTokenVram / gpuRate;
        seconds += plan.bytesPerTokenRam / ramRate + plan.bytesPerTokenSsd / ssdRate;
        if (ssdBytes > 0) plan.notes.push_back("Un modèle dense relit toutes ses couches à chaque token : celles laissées sur le SSD dominent le temps.");
    }
    else {
        plan.fits = false;
        plan.notes.push_back(a.supportNote.empty() ? "Architecture inconnue." : a.supportNote);
    }

    plan.tokensPerSecond = seconds > 0 ? 1.0 / seconds : 0;
    if (!machine.measured && machine.assumptions.empty()) plan.notes.push_back("Débits non mesurés : lancez « Mesurer les débits » pour un plan fondé sur cette machine.");
    if (!a.supportNote.empty()) plan.notes.push_back(a.supportNote);
    finish(plan);
    return plan;
}

std::uint64_t reservedOnHost(const Plan& plan, const model::ModelInfo& model) {
    const std::uint64_t pages = std::uint64_t{plan.expertsRam} * model.weights.bytesPerExpert;
    return plan.ramBytes > pages ? plan.ramBytes - pages : 0;
}

Json toJson(const Machine& m) {
    return Json::object()
        .set("name", m.name)
        .set("gpuName", m.gpuName)
        .set("accelerator", m.accelerator)
        .set("vulkanIndex", m.vulkanIndex)
        .set("hasGpu", m.hasGpu)
        .set("unified", m.unified)
        .set("vramKnown", m.vramKnown)
        .set("vramBytes", m.vramBytes)
        .set("sharedBytes", m.sharedBytes == UINT64_MAX ? Json() : Json(m.sharedBytes))
        .set("ramBytes", m.ramBytes)
        .set("ssdFreeBytes", m.ssdFreeBytes)
        .set("cores", m.cores)
        .set("ramGBps", m.ramGBps)
        .set("pcieGBps", m.pcieGBps)
        .set("ssdGBps", m.ssdGBps)
        .set("gpuGBps", m.gpuGBps)
        .set("expertGBps", m.expertGBps)
        .set("measured", m.measured)
        .set("assumptions", m.assumptions);
}

const char* nameOf(Verdict verdict) { return verdict == Verdict::fluent ? "fluent" : verdict == Verdict::usable ? "usable" : verdict == Verdict::slow ? "slow" : "impractical"; }

Json toJson(const Plan& plan) {
    Json allocations = Json::array();
    for (const auto& a : plan.allocations)
        allocations.push(Json::object().set("what", a.what).set("tier", a.tier == Tier::vram ? "vram" : a.tier == Tier::ram ? "ram" : "ssd").set("bytes", a.bytes).set("note", a.note));
    Json notes = Json::array();
    for (const auto& n : plan.notes) notes.push(n);
    return Json::object()
        .set("allocations", std::move(allocations))
        .set("vramBytes", plan.vramBytes)
        .set("ramBytes", plan.ramBytes)
        .set("ssdBytes", plan.ssdBytes)
        .set("vramBudget", plan.vramBudget)
        .set("ramBudget", plan.ramBudget)
        .set("expertsVram", plan.expertsVram)
        .set("expertsRam", plan.expertsRam)
        .set("expertsSsd", plan.expertsSsd)
        .set("deviceArenaBytes", plan.deviceArenaBytes)
        .set("hitVram", plan.hitVram)
        .set("hitRam", plan.hitRam)
        .set("hitSsd", plan.hitSsd)
        .set("profiled", plan.profiled)
        .set("tokensPerSecond", plan.tokensPerSecond)
        .set("bytesPerTokenVram", plan.bytesPerTokenVram)
        .set("bytesPerTokenRam", plan.bytesPerTokenRam)
        .set("bytesPerTokenSsd", plan.bytesPerTokenSsd)
        .set("bytesPerTokenPcie", plan.bytesPerTokenPcie)
        .set("drafter", plan.drafter)
        .set("deviceUnusable", plan.deviceUnusable)
        .set("fits", plan.fits)
        .set("verdict", nameOf(plan.verdict))
        .set("notes", std::move(notes));
}

}   // namespace lm::plan
