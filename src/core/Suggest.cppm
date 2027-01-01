// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2027-01-01
//
// LocalMind — core
// Role: The models LocalMind proposes to download, and their ranking for a machine from the plans of lm.plan.
// Thread: any (pure functions) | Alloc: heap
// LLM: Every repository of shelf() must be one the engine runs: check a new one with --inspect, quantisation by quantisation. Speeds are estimates of the planner, and said to be

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module lm.suggest;
import lm.hw;
import lm.json;
import lm.plan;

export namespace lm::suggest {

/// A model LocalMind runs. The shelf goes from the most capable to the least, newer generations first: a choice of ours, not a measurement.
struct Title {
    std::string_view              repository, name, about;   // `about` in French, for the user
    std::vector<std::string_view> quantisations;             // of a repository of GGUF files; none: the weights as published
};
const std::vector<Title>& shelf() {
    static const std::vector<Title> titles = {
        {"mistralai/NemoChonk-Flash-422B-A24B-Preview", "Mistral 5 Flash", "422 milliards de paramètres, mélange d'experts, lit les images. Pour une station de travail.", {}},
        {"mistralai/NemoChonk-Nano-95B-A7B-Preview", "Mistral 5 Nano", "95 milliards de paramètres, mélange d'experts, lit les images. Les experts attendent sur le disque quand la mémoire manque.", {}},
        {"mistralai/Mistral-Small-4-119B-2603", "Mistral Small 4", "119 milliards de paramètres, mélange d'experts.", {}},
        {"mistralai/Magistral-Small-2509-GGUF", "Magistral Small 24B", "24 milliards de paramètres, entraîné à raisonner avant de répondre.", {"Q8_0", "Q4_K_M"}},
        {"mistralai/Ministral-3-14B-Instruct-2512", "Ministral 3 14B", "14 milliards de paramètres, lit les images.", {}},
        {"bartowski/Mistral-Nemo-Instruct-2407-GGUF", "Mistral Nemo 12B", "12 milliards de paramètres, à l'aise dans plusieurs langues.", {"Q8_0", "Q6_K", "Q4_K_M"}},
        {"mistralai/Ministral-3-8B-Instruct-2512", "Ministral 3 8B", "8 milliards de paramètres, lit les images.", {}},
        {"bartowski/Ministral-8B-Instruct-2410-GGUF", "Ministral 8B", "8 milliards de paramètres, génération de 2024.", {"Q8_0", "Q6_K", "Q4_K_M"}},
        {"bartowski/Mistral-7B-Instruct-v0.3-GGUF", "Mistral 7B", "7 milliards de paramètres, le plus éprouvé.", {"Q8_0", "Q6_K", "Q4_K_M"}},
        {"mistralai/Ministral-3-3B-Instruct-2512", "Ministral 3 3B", "3 milliards de paramètres, lit les images. Pour les petites machines.", {}},
    };
    return titles;
}

/// The repository as the other calls name it: "owner/name", or "owner/name:Q4_K_M".
std::string nameOf(const Title& title, std::string_view quantisation) {
    return std::string(title.repository) + (quantisation.empty() ? "" : ":" + std::string(quantisation));
}

/// One way to run a title here.
struct Option {
    std::size_t   title = 0;   // in shelf()
    std::string   quantisation;
    std::uint64_t downloadBytes = 0;
    bool          local = false;   // already on this machine
    plan::Plan    plan;
};

/// A sample of the machine once its other programs are closed: what it has in memory less a share for the system. Somebody who looks for a model should not be told
/// that none fits because a browser is open. Never less than what is free now.
hw::Sample atRest(const hw::Inventory& inventory, hw::Sample now) {
    now.memoryAvailableBytes = std::max(now.memoryAvailableBytes, inventory.memory.totalBytes / 10 * 7);
    now.gpus.resize(inventory.gpus.size());
    for (std::size_t i = 0; i < inventory.gpus.size(); ++i) {
        auto&               gpu   = now.gpus[i];
        const std::uint64_t total = gpu.vramTotalBytes > 0 ? gpu.vramTotalBytes : inventory.gpus[i].vramTotalBytes;
        if (inventory.gpus[i].kind != hw::GpuKind::discrete || total == 0) continue;
        const std::uint64_t kept = std::min(gpu.vramUsedBytes, total / 20), freed = gpu.vramUsedBytes - kept;
        gpu.vramUsedBytes        = kept;
        // What the driver offers grows by what is given back, and by no more: it may offer less than the card has.
        if (gpu.vramBudgetLeftBytes != UINT64_MAX) gpu.vramBudgetLeftBytes = std::min(gpu.vramBudgetLeftBytes + freed, total - kept);
    }
    return now;
}

/// The titles in the order they suit the machine: those that answer at a usable pace from the most capable on, then the slow ones, then those it cannot run.
/// Each comes with its least compressed quantisation that is fluent, else usable, else the fastest. [{repository, name, about, quantisation, bytes, tokensPerSecond
/// (an estimate), verdict, local, recommended, why (not, in French), others: [{repository, quantisation, bytes, tokensPerSecond, verdict, local}]}]
Json rank(const std::vector<Option>& options) {
    const auto level = [](const Option& o) { return 3 - static_cast<int>(o.plan.verdict); };   // 3 fluent, 2 usable, 1 slow, 0 impractical
    struct Ranked {
        const Option*              best = nullptr;
        std::vector<const Option*> others;
    };
    std::vector<Ranked> ranked;
    for (std::size_t t = 0; t < shelf().size(); ++t) {
        std::vector<const Option*> mine;
        for (const auto& o : options)
            if (o.title == t) mine.push_back(&o);
        if (mine.empty()) continue;
        std::ranges::stable_sort(mine, [&](const Option* a, const Option* b) {
            if (level(*a) != level(*b)) return level(*a) > level(*b);
            return level(*a) >= 2 ? a->downloadBytes > b->downloadBytes : a->plan.tokensPerSecond > b->plan.tokensPerSecond;
        });
        ranked.push_back({mine.front(), {mine.begin() + 1, mine.end()}});
    }
    std::ranges::stable_sort(ranked, std::greater{}, [&](const Ranked& r) { return std::min(level(*r.best), 2); });
    const auto describe = [&](const Option& o) {
        return Json::object()
            .set("repository", nameOf(shelf()[o.title], o.quantisation))
            .set("quantisation", o.quantisation)
            .set("bytes", o.downloadBytes)
            .set("tokensPerSecond", o.plan.tokensPerSecond)
            .set("verdict", plan::nameOf(o.plan.verdict))
            .set("local", o.local);
    };
    const auto reason = [&](const Option& o) -> std::string {
        if (level(o) > 0) return {};
        if (o.plan.fits) return "Trop lent sur cette machine : moins d'un token par seconde.";
        return o.plan.notes.empty() ? "Ne tient pas sur cette machine." : o.plan.notes.front();
    };
    Json out = Json::array();
    for (const auto& r : ranked) {
        Json others = Json::array();
        for (const auto* o : r.others) others.push(describe(*o));
        const auto& title = shelf()[r.best->title];
        out.push(describe(*r.best)
                     .set("name", std::string(title.name))
                     .set("about", std::string(title.about))
                     .set("recommended", out.items().empty() && level(*r.best) > 0)
                     .set("why", reason(*r.best))
                     .set("others", std::move(others)));
    }
    return out;
}

}   // namespace lm::suggest
