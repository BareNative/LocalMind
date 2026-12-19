// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — core
// Role: The expert usage profile of a model: how often each routed expert was selected, kept from one session to the next with a decay.
// Thread: any (values and pure functions; save() and load() touch one file) | Alloc: heap
// LLM: Weights are selections, decayed by the volume of the sessions that followed, not by their number or their date (docs/adr/0014)

module;
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>
export module lm.profile;
import lm.json;
import lm.util;

export namespace lm::profile {

/// Selections after which what was seen before weighs half as much: about 3 600 tokens of Mistral 5 Nano (280 a token).
inline constexpr double halfLife = 1.0e6;

struct Profile {
    std::size_t        layers = 0, experts = 0;   // mixtures of experts of the trunk, experts in each
    std::vector<float> weight;                    // [layer * experts + expert]

    bool   empty() const { return weight.empty(); }
    double total() const { return std::accumulate(weight.begin(), weight.end(), 0.0); }

    /// Adds the selections a session counted ([layer][expert]) after having decayed what was there by their volume. A
    /// profile of another shape is replaced.
    void merge(const std::vector<std::vector<std::uint32_t>>& session, double half = halfLife) {
        std::uint64_t selections = 0;
        for (const auto& layer : session)
            for (const auto count : layer) selections += count;
        if (selections == 0) return;
        const std::size_t width = session.front().size();
        if (layers != session.size() || experts != width) {
            layers  = session.size();
            experts = width;
            weight.assign(layers * experts, 0.0F);
        }
        const auto kept = static_cast<float>(std::exp2(-static_cast<double>(selections) / half));
        for (std::size_t l = 0; l < layers; ++l)
            for (std::size_t e = 0; e < experts; ++e) weight[l * experts + e] = weight[l * experts + e] * kept + static_cast<float>(session[l][e]);
    }

    /// Share of the selections the n most used experts received, for n from 1 to the number of experts; empty while the
    /// profile has seen too little to say (fewer than ten selections per expert).
    std::vector<float> cumulativeShare() const {
        const double all = total();
        if (empty() || all < 10.0 * static_cast<double>(weight.size())) return {};
        std::vector<float> sorted = weight;
        std::sort(sorted.begin(), sorted.end(), std::greater<>{});
        double             sum = 0;
        std::vector<float> share;
        share.reserve(sorted.size());
        for (const float w : sorted) {
            sum += w;
            share.push_back(static_cast<float>(std::min(sum / all, 1.0)));
        }
        return share;
    }
};

/// Where the profile of a repository ("owner/name") is kept under a data directory.
inline std::filesystem::path pathOf(const std::filesystem::path& directory, std::string_view repository) {
    std::string name;
    for (const char c : repository) {
        const bool plain = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_';
        if (c == '/') name += "--";
        else name += plain ? c : '_';
    }
    return directory / "profiles" / (name + ".json");
}

/// Nothing when there is no file, or when it is not a whole profile.
inline std::optional<Profile> load(const std::filesystem::path& path) {
    const auto text = util::readFile(path);
    if (!text) return std::nullopt;
    try {
        const Json document = Json::parse(*text);
        Profile    out;
        const auto layers = document["layers"].asInt(), experts = document["experts"].asInt();
        if (document["version"].asInt() != 1 || layers <= 0 || experts <= 0 || layers > 4096 || experts > 65536) return std::nullopt;
        out.layers  = static_cast<std::size_t>(layers);
        out.experts = static_cast<std::size_t>(experts);
        const auto& values = document["weights"].items();
        if (values.size() != out.layers * out.experts) return std::nullopt;
        for (const auto& v : values) {
            const double w = v.asNumber(-1);
            if (!(w >= 0 && w < 1.0e30)) return std::nullopt;
            out.weight.push_back(static_cast<float>(w));
        }
        return out;
    }
    catch (const std::exception&) {
        return std::nullopt;
    }
}

/// Writes the profile beside its place and renames it there, so that a reader never sees half of it.
inline bool save(const std::filesystem::path& path, const Profile& profile) {
    Json weights = Json::array();
    for (const float w : profile.weight) weights.push(static_cast<double>(w));
    const Json document = Json::object().set("version", 1).set("layers", profile.layers).set("experts", profile.experts).set("weights", std::move(weights));
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    std::random_device random;
    const auto         beside = std::filesystem::path(path).concat("." + std::to_string(random()) + ".tmp");
    {
        std::ofstream out(beside, std::ios::binary | std::ios::trunc);
        out << document.dump();
        out.flush();
        if (!out) {
            std::filesystem::remove(beside, error);
            return false;
        }
    }
    std::filesystem::rename(beside, path, error);   // replaces the earlier profile, on Windows too
    if (!error) return true;
    std::error_code ignored;
    std::filesystem::remove(beside, ignored);
    return false;
}

/// Adds a session to the profile kept at `path`. Nothing changes when the session selected no expert.
inline void record(const std::filesystem::path& path, const std::vector<std::vector<std::uint32_t>>& session) {
    bool selected = false;
    for (const auto& layer : session) selected = selected || std::any_of(layer.begin(), layer.end(), [](std::uint32_t c) { return c > 0; });
    if (!selected) return;
    Profile profile = load(path).value_or(Profile{});
    profile.merge(session);
    save(path, profile);
}

}   // namespace lm::profile
