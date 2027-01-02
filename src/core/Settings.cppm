// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — core
// Role: Every setting that affects speed or memory, declared once: what the engine, the planner, the command line, the benchmark and the interface read.
// Thread: any (constant declarations and value types) | Alloc: heap
// LLM: An id is a stored and public name (result files, command line, interface): never rename one. A new setting is one entry of all() plus the line of apply() that reads it; see docs/adr/0028

module;
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module lm.settings;
import lm.json;

export namespace lm::settings {

/// The defaults the engine and the sampler start from: declared here so that the list and the code cannot disagree.
inline constexpr std::size_t   defaultPromptChunk   = 0;     // what the engine chooses
inline constexpr std::size_t   usualPromptChunk     = 32;
inline constexpr std::size_t   groupedPromptChunk   = 4096;  // when the device computes each expert once for all the tokens that chose it, halved until there is room (docs/adr/0155)
inline constexpr std::size_t   groupedPromptRest    = 16;    // one token more for so many of them, in the last chunk of a prompt rather than in one of their own
inline constexpr std::size_t   maxPromptChunk       = 4096;
inline constexpr std::uint32_t defaultDraftTokens   = 3;
/// For the conversations left for another (docs/adr/0149): one of 100,000 tokens of Mistral 5 Nano takes about 600.
inline constexpr std::uint32_t defaultKeptMiB = 1024;
inline constexpr bool          defaultWholeTrunk = true;   // docs/adr/0152
/// Tokens copied at once from an earlier passage: with the one they follow, a pass of eight, as many as share a read of the weights (docs/adr/0146).
inline constexpr std::uint32_t mostRepeatTokens = 7;
inline constexpr std::uint32_t maxRowsPerGroup      = 64;   // compute::maxRowsPerGroup
inline constexpr std::uint64_t defaultContextTokens = 32768;

enum class Type {
    boolean,   // true or false
    integer,   // a whole number within [minimum, maximum]
    number,    // a number within [minimum, maximum]
    choice,    // one of `choices`
    device,    // "cpu", or the Vulkan index of an adapter
};

/// Whether another value of a setting gives the same results. `identical`: bit for bit. `tolerance`: the same arithmetic
/// of the model in another order or on another device, whose outputs differ in their last bits. `different`: what the
/// model computes changes. Only the first two may be chosen automatically (docs/adr/0028).
enum class Results { identical, tolerance, different };

/// What a setting speeds up: the reading of the prompt, the generation, or both. What acts on one of them only is chosen
/// from the speed of that one.
enum class Use { both, prompt, generation };

/// The part of the machine a setting acts on, for the interface.
enum class Part { cpu, gpu, ram, vram, ssd };

/// What a value of a setting that changes the results costs in fidelity: the share of the positions of a fixed text where the token the model
/// prefers is no longer that of its own arithmetic, as measured once. It says how far the value goes, not that the answers are worse.
struct Cost {
    Json             value;
    double           changed = 0;   // 0 to 1
    std::string_view source;        // where it was measured, in French
};

struct Setting {
    std::string_view id;
    std::string_view label;         // shown to the user, in French like the interface
    std::string_view description;   // what it does, in French
    Type             type    = Type::boolean;
    Results          results = Results::identical;
    Part             part    = Part::cpu;
    Json             fallback;      // the value LocalMind uses when nobody chose one; null: decided from the machine and the model
    std::vector<std::string_view> choices;
    double           minimum = 0, maximum = 0;
    std::string_view unit;          // of a number or an integer, in French
    bool             reload       = true;    // a change takes a new load of the model
    bool             needsGpu     = false;
    bool             needsExperts = false;   // a mixture-of-experts model
    bool             needsDrafter = false;   // a model with a multi-token prediction head
    std::string_view dependsOn;     // id of a setting that must not be `dependsOff` for this one to act; empty: none
    Json             dependsOff;
    std::string_view flag;          // command line: `--flag <value>`, or `--flag` alone when `flagValue` is not null
    Json             flagValue;
    std::string_view flagHelp;      // in English, like the rest of the usage
    Use              use = Use::both;
    std::vector<Json> tries;        // what the automatic search compares with the value in use (see candidates())
    bool             experimental = false;   // it switches on what the driver calls an experiment: measured when somebody asks, never kept by a search (docs/adr/0134)
    std::vector<Cost> costs;        // of a setting of `different` results: each value that leaves the arithmetic of the model (see alternatives())
};

/// The settings, in the order they build on each other: a setting comes after those it depends on.
const std::vector<Setting>& all() {
    static const std::vector<Setting> list = [] {
        std::vector<Setting> s;
        s.push_back({.id = "device", .label = "Périphérique de calcul", .description = "Le GPU qui garde le tronc et calcule ses produits, ou le processeur seul.",
                     .type = Type::device, .results = Results::tolerance, .part = Part::gpu, .fallback = {}, .needsGpu = true,
                     .flag = "device", .flagHelp = "cpu, or the Vulkan index of the adapter (default: the one the planner chose)"});
        s.push_back({.id = "deviceApi", .label = "API du GPU", .description = "Ce qui pilote le GPU : Vulkan, CUDA pour une carte NVIDIA, HIP pour une carte AMD avec ROCm, Metal pour une puce Apple, ou Direct3D 12 sous Windows. Sans choix : Metal sur une puce Apple qu'il sait employer, CUDA sur une carte NVIDIA si LocalMind a été construit avec lui et que la carte ne vérifie pas les propositions de la tête MTP, Vulkan ailleurs. Si l'API choisie ne peut pas, Vulkan calcule et la raison est affichée.",
                     .type = Type::choice, .results = Results::tolerance, .part = Part::gpu, .fallback = {}, .choices = {"vulkan", "cuda", "hip", "metal", "d3d12"}, .needsGpu = true,   // compute::preferredApi chooses
                     .dependsOn = "device", .dependsOff = "cpu",
                     .flag = "device-api", .flagHelp = "vulkan, cuda, hip, metal or d3d12: what drives the adapter (default: metal on an Apple chip, cuda on an NVIDIA card where LocalMind was built with it\n and the card does not check the tokens of the MTP head, vulkan elsewhere; the others fall back to vulkan, and say why)"});
        s.push_back({.id = "rowsPerGroup", .label = "Lignes par groupe du GPU", .description = "Lignes d'une matrice que Vulkan confie à un groupe de travail du GPU. Peu de lignes occupent mieux une grande carte, beaucoup ménagent sa mémoire. 0 : le choix de LocalMind.",
                     .type = Type::integer, .results = Results::tolerance, .part = Part::gpu, .fallback = 0, .minimum = 0, .maximum = static_cast<double>(maxRowsPerGroup), .needsGpu = true,
                     .dependsOn = "device", .dependsOff = "cpu",
                     .flag = "rows-per-group", .flagHelp = "rows of a matrix one workgroup of the adapter computes with Vulkan, up to 64 (0: what LocalMind chooses)",
                     .tries = {1, 64}});
        s.push_back({.id = "threads", .label = "Fils d'exécution", .description = "Fils du processeur qui se partagent les noyaux de calcul. 0 : les cœurs physiques.",
                     .type = Type::integer, .part = Part::cpu, .fallback = 0, .minimum = 0, .maximum = 512, .reload = false,
                     .flag = "threads", .flagHelp = "threads of the CPU kernels (0: the physical cores)",
                     .use = Use::generation});
        s.push_back({.id = "promptThreads", .label = "Fils pour lire le prompt", .description = "Fils du processeur pendant la lecture du prompt. 0 : comme pour le reste.",
                     .type = Type::integer, .part = Part::cpu, .fallback = 0, .minimum = 0, .maximum = 512, .reload = false, .dependsOff = {},
                     .flag = "prompt-threads", .flagHelp = "threads of the CPU kernels while the prompt is read (0: as --threads)", .use = Use::prompt});
        s.push_back({.id = "vramGiB", .label = "Mémoire du GPU", .description = "Mémoire du GPU donnée aux poids ; ce qui reste du tronc devient le cache d'experts. 0 : la mémoire libre.",
                     .type = Type::number, .results = Results::tolerance, .part = Part::vram, .fallback = 0, .minimum = 0, .maximum = 1.0e6, .unit = "Gio", .needsGpu = true,
                     .flag = "vram", .flagHelp = "GiB of device memory given to the weights (0: what is free)"});
        s.push_back({.id = "expertRamGiB", .label = "Arène des experts", .description = "Mémoire vive où les experts sont lus du SSD par E/S directes, et où le GPU lit ceux qu'il n'a pas. 0 : les fichiers de poids sont projetés en mémoire.",
                     .type = Type::number, .part = Part::ram, .fallback = {}, .minimum = 0, .maximum = 1.0e6, .unit = "Gio", .needsExperts = true,
                     .flag = "expert-ram", .flagHelp = "read the routed experts with direct I/O into this much memory (0: map the files;\n default: as the placement plan says)"});
        s.push_back({.id = "missingExperts", .label = "Experts absents du GPU", .description = "Qui calcule, pendant la génération, un expert que le cache du GPU n'a pas : le processeur (processor), ou le GPU, qui le lit en mémoire vive par son lien (link, avec une arène). auto : mesuré au chargement ; le processeur si le pilote ne peut pas donner toute l'arène.",
                     .type = Type::choice, .results = Results::tolerance, .part = Part::gpu, .fallback = "auto", .choices = {"auto", "processor", "link"}, .needsGpu = true, .needsExperts = true,
                     .dependsOn = "device", .dependsOff = "cpu",
                     .flag = "missing-experts", .flagHelp = "auto, processor or link: what computes the experts the adapter lacks during a\n generation (link: the adapter, from the expert arena; default: measured at load)"});
        s.push_back({.id = "contextTokens", .label = "Taille du contexte", .description = "Tokens que le placement prévoit pour le cache d'attention : un plus grand contexte laisse moins de place aux poids. Au-delà, une conversation continue bien plus lentement. Sans choix, Mistral 5 Nano en garde plus si la carte a de la place.",
                     .type = Type::integer, .results = Results::tolerance, .part = Part::ram, .fallback = static_cast<double>(defaultContextTokens), .minimum = 1024, .maximum = 1048576, .unit = "tokens",
                     .flag = "context", .flagHelp = "tokens of context the placement plans for"});
        s.push_back({.id = "keptMiB", .label = "Conversations gardées", .description = "Mémoire vive où garder l'état des conversations quittées pour une autre, afin de les reprendre sans les relire. 0 : aucune. Jamais plus du quart de la mémoire libre.",
                     .type = Type::integer, .part = Part::ram, .fallback = static_cast<double>(defaultKeptMiB), .minimum = 0, .maximum = 65536, .unit = "Mio", .reload = false, .needsExperts = true,
                     .flag = "kept-conversations", .flagHelp = "MiB of memory for the conversations left for another, to come back to without\n reading them again (0: none)",
                     .use = Use::prompt});
        s.push_back({.id = "promptChunk", .label = "Lot de lecture du prompt", .description = "Tokens du prompt traités ensemble, couche par couche. 1 : un par un. 0 : le choix de LocalMind.",
                     .type = Type::integer, .part = Part::cpu, .fallback = static_cast<double>(defaultPromptChunk), .minimum = 0, .maximum = static_cast<double>(maxPromptChunk), .unit = "tokens", .reload = false,
                     .flag = "prompt-chunk", .flagHelp = "tokens of the prompt processed together (1: one by one; 0: what LocalMind chooses)",
                     .use = Use::prompt, .tries = {8, 128, 1024, 2048}});
        s.push_back({.id = "mtp", .label = "Prédiction multi-tokens", .description = "Une petite tête propose les tokens suivants, que le modèle vérifie en une passe. auto : selon le placement.",
                     .type = Type::choice, .results = Results::tolerance, .part = Part::cpu, .fallback = "auto", .choices = {"auto", "on", "off"}, .needsDrafter = true,
                     .flag = "mtp", .flagHelp = "multi-token prediction: auto, on or off (default: as the placement plan says)",
                     .tries = {"on", "off"}});
        s.push_back({.id = "draftTokens", .label = "Longueur du brouillon", .description = "Tokens proposés avant chaque passe de vérification.",
                     .type = Type::integer, .results = Results::tolerance, .part = Part::cpu, .fallback = static_cast<double>(defaultDraftTokens), .minimum = 0, .maximum = 3, .unit = "tokens", .reload = false,
                     .needsDrafter = true, .dependsOn = "mtp", .dependsOff = "off",
                     .flag = "draft-tokens", .flagHelp = "tokens the drafter proposes before each pass (0 to 3)",
                     .use = Use::generation, .tries = {1, 2}});
        s.push_back({.id = "draftRepeats", .label = "Reprise des passages déjà lus", .description = "Quand les derniers tokens ont déjà été lus dans le même ordre, proposer ce qui les suivait plutôt que d'interroger la petite tête. Le modèle vérifie toujours.",
                     .type = Type::boolean, .results = Results::tolerance, .part = Part::cpu, .fallback = true, .reload = false,
                     .needsDrafter = true, .dependsOn = "mtp", .dependsOff = "off",
                     .flag = "draft-repeats", .flagHelp = "on or off: where the text repeats itself, propose what followed the first time",
                     .use = Use::generation, .tries = {false}});
        s.push_back({.id = "repeatTokens", .label = "Longueur des reprises", .description = "Tokens repris d'un coup d'un passage déjà lu. Au-delà de 3, seulement après un long passage identique et quand la carte calcule le tronc entier.",
                     .type = Type::integer, .results = Results::tolerance, .part = Part::cpu, .fallback = static_cast<double>(mostRepeatTokens), .minimum = 1, .maximum = static_cast<double>(mostRepeatTokens), .unit = "tokens", .reload = false,
                     .needsDrafter = true, .dependsOn = "draftRepeats", .dependsOff = false,
                     .flag = "repeat-tokens", .flagHelp = "tokens copied at once from a passage already read (1 to 7)",
                     .use = Use::generation, .tries = {3}});
        s.push_back({.id = "prefetch", .label = "Experts préparés d'avance", .description = "Démarrer les experts routés d'un bloc pendant que son attention calcule et, pendant la lecture d'un prompt par la carte, lire d'avance sur le disque ceux que le bloc suivant demandera probablement.",
                     .type = Type::boolean, .part = Part::cpu, .fallback = true, .needsExperts = true,
                     .flag = "no-prefetch", .flagValue = false, .flagHelp = "start the routed experts after the mixer of their block, not beside it, and read none\n from the disk before the router of a prompt has asked for it",
                     .tries = {false}});
        s.push_back({.id = "packedTrunk", .label = "Tronc FP8 sur un octet", .description = "Garder les matrices FP8 du tronc sur un octet par poids, au lieu de leur arrondi en BF16, deux fois plus gros.",
                     .type = Type::boolean, .part = Part::ram, .fallback = true, .needsExperts = true,
                     .flag = "packed-trunk", .flagHelp = "on or off: hold the FP8 matrices of the trunk on one byte per weight",
                     .tries = {false}});
        s.push_back({.id = "wholeTrunk", .label = "Attention et tête sur un octet", .description = "Arrondir sur la carte les matrices que le modèle garde en BF16 : la moitié de la place, une génération plus rapide, des réponses un peu différentes. Désactivé : les valeurs du modèle.",
                     .type = Type::boolean, .results = Results::different, .part = Part::vram, .fallback = defaultWholeTrunk, .needsGpu = true, .needsExperts = true,
                     .flag = "whole-trunk", .flagHelp = "on or off: round the BF16 matrices of the trunk to one byte per weight on the device (Vulkan, Metal, CUDA; faster, the outputs differ; default: on)",
                     .costs = {{true, 0.044, "ADR 0173 : Mistral 5 Nano, Radeon AI PRO R9700, Vulkan"}}});
        s.push_back({.id = "sixBitTrunk", .label = "Attention et tête sur six bits", .description = "Arrondir ces mêmes matrices sur six bits au lieu de huit : une génération plus rapide encore, des réponses un peu plus éloignées de celles du modèle. Demande le réglage précédent. auto : avec CUDA, et avec Vulkan si la carte lit aussi les prompts de cette façon.",
                     .type = Type::choice, .results = Results::different, .part = Part::vram, .fallback = "auto", .choices = {"auto", "on", "off"}, .needsGpu = true, .needsExperts = true,
                     .dependsOn = "wholeTrunk", .dependsOff = false,
                     .flag = "six-bit-trunk", .flagHelp = "auto, on or off: with --whole-trunk, round these matrices to six bits per weight instead of eight\n (Vulkan, Metal, CUDA; faster again, the outputs differ more; default: with CUDA, and with Vulkan where the adapter has cooperative matrices for them)",
                     .costs = {{"on", 0.057, "ADR 0173 : Mistral 5 Nano, Radeon AI PRO R9700, Vulkan"}, {"off", 0.044, "ADR 0173 : Mistral 5 Nano, Radeon AI PRO R9700, Vulkan"}}});
        s.push_back({.id = "pairedExperts", .label = "Experts décodés ensemble", .description = "Pendant la lecture d'un prompt, décoder les poids des experts plusieurs à la fois sur le GPU : plus rapide sur certaines cartes, plus lent ou impossible sur d'autres. auto : mesuré au chargement.",
                     .type = Type::choice, .part = Part::gpu, .fallback = "auto", .choices = {"auto", "on", "off"}, .needsGpu = true, .needsExperts = true,
                     .dependsOn = "device", .dependsOff = "cpu",
                     .flag = "paired-experts", .flagHelp = "auto, on or off: decode the weights of the experts of a prompt several at a time\n (Vulkan, where the adapter can; default: measured at load)",
                     .use = Use::prompt});
        s.push_back({.id = "copyEngines", .label = "Moteurs de copie de la carte", .description = "Demander au pilote Mesa de montrer les moteurs de la carte AMD qui ne font que copier, pour amener les experts pendant qu'elle calcule. Le pilote dit cette fonction expérimentale : la carte peut se bloquer. Les réponses sont les mêmes.",
                     .type = Type::boolean, .part = Part::gpu, .fallback = false, .needsGpu = true, .needsExperts = true,
                     .dependsOn = "device", .dependsOff = "cpu",
                     .flag = "copy-engines", .flagValue = true, .flagHelp = "ask the Mesa driver for the engines of an AMD card that only copy, which it hides as an\n experiment: prompts are read faster (Linux, Vulkan; default: off)",
                     .experimental = true});
        s.push_back({.id = "devicePrograms", .label = "Programmes GPU", .description = "Enchaîner sur le GPU les étapes d'une sous-couche en une soumission, au lieu de n'y faire que les produits.",
                     .type = Type::boolean, .results = Results::tolerance, .part = Part::gpu, .fallback = true, .needsGpu = true, .needsExperts = true,
                     .flag = "device-programs", .flagHelp = "on or off: chain the steps of a sublayer on the device",
                     .tries = {false}});
        s.push_back({.id = "fp8Emulation", .label = "Émulation FP8 de l'entraînement", .description = "Reproduire la quantification FP8 des activations, du cache d'attention et de l'indexeur avec laquelle le modèle a été entraîné.",
                     .type = Type::boolean, .results = Results::different, .part = Part::cpu, .fallback = true,
                     .flag = "full-precision", .flagValue = false, .flagHelp = "full-precision intermediates instead of the FP8 of training (the outputs differ)",
                     .costs = {{false, 0.042, "ADR 0016 : Mistral 5 Nano, Ryzen 9 3900X"}}});
        s.push_back({.id = "integerExperts", .label = "Experts entiers (W4A8)", .description = "Calculer les experts routés en entiers : plus rapide sur le processeur, mais ce n'est pas l'arithmétique de l'entraînement.",
                     .type = Type::boolean, .results = Results::different, .part = Part::cpu, .fallback = false, .needsExperts = true,
                     .flag = "int8-experts", .flagValue = true, .flagHelp = "integer W4A8 products for the routed experts (the outputs differ; default: the float reference)",
                     .costs = {{true, 0.053, "ADR 0016 : Mistral 5 Nano, Ryzen 9 3900X"}}});
        return s;
    }();
    return list;
}

const Setting* find(std::string_view id) {
    for (const auto& setting : all())
        if (setting.id == id) return &setting;
    return nullptr;
}

/// `value` as this setting stores it; throws std::invalid_argument when it is not one of its values.
Json checked(const Setting& setting, const Json& value) {
    const auto refuse = [&](const std::string& expected) -> Json {
        throw std::invalid_argument(std::string(setting.id) + " takes " + expected + ", not " + value.dump());
    };
    const auto range = [&](const char* what) { return std::string(what) + " from " + Json(setting.minimum).dump() + " to " + Json(setting.maximum).dump(); };
    switch (setting.type) {
    case Type::boolean: return value.isBool() ? value : refuse("true or false");
    case Type::integer:
    case Type::number: {
        const bool   whole = setting.type == Type::integer;
        const double n     = value.asNumber(-1.0e300);
        if (!value.isNumber() || !(n >= setting.minimum && n <= setting.maximum) || (whole && n != std::floor(n))) return refuse(range(whole ? "a whole number" : "a number"));
        return value;
    }
    case Type::choice:
        if (value.isString() && std::ranges::find(setting.choices, std::string_view(value.str())) != setting.choices.end()) return value;
        {
            std::string all;
            for (const auto choice : setting.choices) all += (all.empty() ? "" : ", ") + std::string(choice);
            return refuse("one of " + all);
        }
    case Type::device:
        if (value.isString() && value.str() == "cpu") return value;
        if (value.isNumber() && value.asNumber() >= 0 && value.asNumber() < 64 && value.asNumber() == std::floor(value.asNumber())) return value;
        return refuse("cpu or the index of an adapter");
    }
    return refuse("another value");
}

/// The value a text of the command line stands for.
Json parsed(const Setting& setting, std::string_view text) {
    const auto number = [&]() -> std::optional<double> {
        double     out    = 0;
        const auto result = std::from_chars(text.data(), text.data() + text.size(), out);
        if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) return std::nullopt;
        return out;
    };
    if (setting.type == Type::boolean) {
        if (text == "on" || text == "true" || text == "1") return checked(setting, true);
        if (text == "off" || text == "false" || text == "0") return checked(setting, false);
    }
    else if (setting.type != Type::choice)
        if (const auto n = number()) return checked(setting, *n);
    return checked(setting, std::string(text));
}

/// The settings somebody chose, by hand or from a measurement. A setting that is not here is left to what LocalMind would
/// do without it: its fallback, or what the planner makes of the machine and the model.
class Values {
public:
    /// Chooses a value; null or "auto" for a setting that has no such choice gives the setting back to LocalMind.
    void set(std::string_view id, const Json& value) {
        const Setting* setting = find(id);
        if (setting == nullptr) throw std::invalid_argument("there is no setting '" + std::string(id) + "'");
        const bool automatic = value.isNull() || (value.isString() && value.str() == "auto" &&
                                                  std::ranges::find(setting->choices, std::string_view("auto")) == setting->choices.end());
        const auto at = std::ranges::find(chosen, setting->id, &std::pair<std::string_view, Json>::first);
        if (automatic) {
            if (at != chosen.end()) chosen.erase(at);
            return;
        }
        Json stored = checked(*setting, value);
        if (at != chosen.end()) at->second = std::move(stored);
        else chosen.emplace_back(setting->id, std::move(stored));
    }
    /// "id=value", as the command line writes it.
    void parse(std::string_view assignment) {
        const auto equals = assignment.find('=');
        if (equals == std::string_view::npos) throw std::invalid_argument("a setting is written id=value, not '" + std::string(assignment) + "'");
        const auto     id = assignment.substr(0, equals), text = assignment.substr(equals + 1);
        const Setting* setting = find(id);
        if (setting == nullptr) throw std::invalid_argument("there is no setting '" + std::string(id) + "'");
        if (text == "auto" && std::ranges::find(setting->choices, text) == setting->choices.end()) set(id, {});
        else set(id, parsed(*setting, text));
    }
    /// Every member of a JSON object, {id: value}.
    void merge(const Json& object) {
        for (const auto& [id, value] : object.members()) set(id, value);
    }
    /// The values of `over` win.
    void merge(const Values& over) {
        for (const auto& [id, value] : over.chosen) set(id, value);
    }
    /// The value chosen for `id`; null when none was.
    Json get(std::string_view id) const {
        for (const auto& [name, value] : chosen)
            if (name == id) return value;
        return {};
    }
    bool has(std::string_view id) const { return !get(id).isNull(); }
    bool empty() const { return chosen.empty(); }
    /// {id: value}, in the order of the list.
    Json toJson() const {
        Json out = Json::object();
        for (const auto& setting : all())
            if (has(setting.id)) out.set(std::string(setting.id), get(setting.id));
        return out;
    }

private:
    std::vector<std::pair<std::string_view, Json>> chosen;   // the id is that of the declaration
};

/// What the machine and the model at hand have, to tell which settings can act.
struct Context {
    bool     gpu      = false;   // an adapter Vulkan can compute on
    bool     hip      = false;   // LocalMind was built with HIP
    bool     metal    = false;   // the same with Metal
    bool     cuda     = false;   // the same with CUDA
    bool     d3d12    = false;   // the same with the kernels of Direct3D 12
    bool     experts  = true;    // the model is a mixture of experts, whose engine moves them between the memories
    bool     placed   = false;   // it is one, and its engine places them once, at load
    bool     drafter  = true;    // the model has a multi-token prediction head
    int      adapter  = -1;      // Vulkan index of the one the planner computes on
    unsigned cores    = 0;       // physical
    unsigned threads  = 0;       // logical
    /// What drives the adapter of a Vulkan index beside Vulkan (lm.compute); only given to a search, which tries them.
    std::function<std::vector<std::string>(int adapter)> nativeApis;
    /// Whether the driver of that adapter hides its copy engines, and shows them when asked (hw::hidesCopyEngines()); empty: none does.
    std::function<bool(int adapter)> hidesEngines;
};

/// The values the automatic search compares with the one in use: those the setting declares, and for the device and the
/// threads those of this machine. Those of the API are what drives `device`, the one in use (null: the planner's). None for a setting an automatic choice may not change (docs/adr/0028).
std::vector<Json> candidates(const Setting& setting, const Context& context, const Json& device = {}) {
    if (setting.results == Results::different || setting.experimental) return {};
    if (setting.type == Type::device) {
        if (context.adapter < 0) return {};
        return {Json("cpu"), Json(context.adapter)};
    }
    if (setting.id == "threads" || setting.id == "promptThreads") {
        std::vector<Json> out;
        for (const unsigned n : {context.cores / 2, context.cores, context.threads})
            if (n > 0 && std::ranges::none_of(out, [&](const Json& v) { return v.asInt() == n; })) out.emplace_back(n);
        return out;
    }
    if (setting.id == "deviceApi") {
        const int adapter = device.isNumber() ? static_cast<int>(device.asInt()) : device.isNull() ? context.adapter : -1;
        if (!context.nativeApis || adapter < 0) return {};
        const auto apis = context.nativeApis(adapter);
        if (apis.empty()) return {};
        std::vector<Json> out{Json("vulkan")};   // which another may have replaced before anything was measured
        out.insert(out.end(), apis.begin(), apis.end());
        return out;
    }
    return setting.tries;
}

/// Whether a search only offers what this setting brings, and measures it when somebody asks: it changes the results, or is an experiment of the driver.
bool offered(const Setting& setting) { return setting.results == Results::different || setting.experimental; }

/// The values other than the one in use of a setting a search never keeps, for a measurement somebody asked for: of one that changes the results, those
/// with a cost and the one that gives the arithmetic of the model back; of an experimental one, the other. None for the other settings, whose values are candidates().
std::vector<Json> alternatives(const Setting& setting, const Json& inUse) {
    std::vector<Json> out;
    if (!offered(setting)) return out;
    const auto add = [&](const Json& value) {
        if (value.dump() != inUse.dump()) out.push_back(value);
    };
    if (setting.type == Type::boolean) add(true), add(false);
    else
        for (const auto choice : setting.choices)
            if (choice != "auto") add(std::string(choice));
    return out;
}

/// What `value` costs in fidelity; null when it is the arithmetic of the model. `inUse`: what the engine then ran with, when it is known. A setting that
/// builds on this one may go further by itself (six bits where eight were asked for): the cost is then that of what ran.
const Cost* costOf(const Setting& setting, const Json& value, const Json& inUse = {}) {
    const auto among = [](const Setting& s, const Json& v) -> const Cost* {
        const auto at = std::ranges::find_if(s.costs, [&](const Cost& cost) { return cost.value.dump() == v.dump(); });
        return at == s.costs.end() ? nullptr : &*at;
    };
    const Cost* cost = among(setting, value);
    for (const auto& other : all()) {
        if (other.dependsOn != setting.id || other.dependsOff.dump() == value.dump()) continue;
        if (const Cost* further = among(other, inUse[std::string(other.id)]); further && (!cost || further->changed > cost->changed)) cost = further;
    }
    return cost;
}

/// Why `setting` cannot act here, in French; empty when it can.
std::string unavailable(const Setting& setting, const Context& context, const Values& values = {}) {
    if (setting.needsGpu && !context.gpu) return "Aucun GPU utilisable par Vulkan sur cette machine.";
    if (setting.id == "deviceApi" && !context.hip && !context.metal && !context.cuda && !context.d3d12) return "LocalMind a été construit sans CUDA, HIP, Metal ni Direct3D 12 : Vulkan pilote le GPU.";
    if (setting.needsExperts && context.placed) return "Le moteur de ce modèle place ses experts une fois, au chargement.";
    if (setting.needsExperts && !context.experts) return "Ce modèle n'est pas un mélange d'experts.";
    if (setting.needsDrafter && !context.drafter) return "Ce modèle n'a pas de tête de prédiction multi-tokens.";
    if (setting.id == "copyEngines") {
        const Json device  = values.get("device");   // the card somebody chose, or the planner's
        const int  adapter = device.isNumber() ? static_cast<int>(device.asInt()) : context.adapter;
        if (!context.hidesEngines || !context.hidesEngines(adapter)) return "Le pilote de cette carte ne cache pas de moteurs de copie : soit il les montre déjà, soit elle n'en a pas.";
        if (const auto api = values.get("deviceApi"); api.isString() && api.asString() != "vulkan") return "Sans effet quand Vulkan ne pilote pas le GPU.";
    }
    if (!setting.dependsOn.empty() && values.get(setting.dependsOn).dump() == setting.dependsOff.dump())
        if (const auto* other = find(setting.dependsOn)) return "Sans effet tant que « " + std::string(other->label) + " » est désactivé.";
    return {};
}

/// Why these values cannot all act here together, for a configuration chosen at once: the first setting that cannot, and its reason. Empty when they can.
std::string refusal(const Values& values, const Context& context) {
    for (const auto& setting : all()) {
        if (!values.has(setting.id)) continue;
        if (setting.needsGpu && setting.type != Type::device && values.get("device").asString() == "cpu") return std::string(setting.label) + " : Sans effet sur le processeur seul.";
        if (const auto why = unavailable(setting, context, values); !why.empty()) return std::string(setting.label) + " : " + why;
    }
    return {};
}

const char* name(Type type) {
    switch (type) {
    case Type::boolean: return "boolean";
    case Type::integer: return "integer";
    case Type::number: return "number";
    case Type::choice: return "choice";
    case Type::device: return "device";
    }
    return "";
}
const char* name(Results results) {
    return results == Results::identical ? "identical" : results == Results::tolerance ? "tolerance" : "different";
}
const char* name(Part part) {
    switch (part) {
    case Part::cpu: return "cpu";
    case Part::gpu: return "gpu";
    case Part::ram: return "ram";
    case Part::vram: return "vram";
    case Part::ssd: return "ssd";
    }
    return "";
}

Json toJson(const Setting& setting) {
    Json choices = Json::array();
    for (const auto choice : setting.choices) choices.push(std::string(choice));
    Json out = Json::object();
    out.set("id", std::string(setting.id)).set("label", std::string(setting.label)).set("description", std::string(setting.description));
    out.set("type", name(setting.type)).set("results", name(setting.results)).set("part", name(setting.part)).set("default", setting.fallback);
    out.set("choices", std::move(choices)).set("minimum", setting.minimum).set("maximum", setting.maximum).set("unit", std::string(setting.unit));
    out.set("reload", setting.reload).set("needsGpu", setting.needsGpu).set("needsExperts", setting.needsExperts).set("needsDrafter", setting.needsDrafter);
    out.set("experimental", setting.experimental).set("dependsOn", std::string(setting.dependsOn)).set("flag", std::string(setting.flag));
    Json costs = Json::array();
    for (const auto& cost : setting.costs) costs.push(Json::object().set("value", cost.value).set("changed", cost.changed).set("source", std::string(cost.source)));
    out.set("costs", std::move(costs));
    return out;
}

}   // namespace lm::settings
