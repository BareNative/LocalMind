// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-20
//
// LocalMind — core
// Role: What the data directory keeps about a model: benchmark results with what they were measured on, and the settings chosen by hand.
// Thread: any (the caller serialises the writes of one process) | Alloc: heap
// LLM: A record is only used when stale() is empty; nothing here ever leaves the machine

module;
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>
export module lm.records;
import lm.hw;
import lm.json;
import lm.model;
import lm.settings;
import lm.util;

export namespace lm::records {

/// How this binary was compiled, as far as it changes what it measures: compiler, build type and flags (given by CMake, as
/// no macro tells -O2 from -O3), assertions and instruction sets assumed.
std::string build() {
    std::string out;
#if defined(__clang__)
    out = "clang " __clang_version__;
#elif defined(__GNUC__)
    out = "gcc " __VERSION__;
#elif defined(_MSC_VER)
    out = "msvc " + std::to_string(_MSC_FULL_VER);
#else
    out = "unknown compiler";
#endif
#if defined(LOCALMIND_BUILD_FLAGS)
    out += ", " LOCALMIND_BUILD_FLAGS;
#endif
#if !defined(NDEBUG)
    out += ", assertions";
#endif
#if defined(__AVX512F__)
    out += ", avx512";
#elif defined(__AVX2__)
    out += ", avx2";
#endif
    return out;
}

/// What figures depend on: the machine and its drivers, the model, the version of LocalMind, its build and its prompts.
Json context(const hw::Inventory& inventory, const model::ModelInfo& model, const std::string& version, int promptSet) {
    Json gpus = Json::array();
    // A unified memory is one physical domain: what the figures call RAM and VRAM then share it.
    for (const auto& g : inventory.gpus) gpus.push(Json::object().set("name", g.name).set("driver", g.driver).set("unified", g.kind == hw::GpuKind::integrated));
    const std::uint64_t gib = std::uint64_t{1} << 30;
    Json machine = Json::object()
                       .set("cpu", inventory.cpu.name)
                       .set("cores", inventory.cpu.physicalCores)
                       .set("memoryGiB", (inventory.memory.totalBytes + gib / 2) / gib)   // a kernel update moves the total by a little
                       .set("gpus", std::move(gpus));
    // The directory of a cache download is its revision; where it only carries the repository's name (a download of LocalMind's
    // own) weights replaced by others of the same size still change the date of their files.
    // Only a mark that changes with the files: the sum over every shard of the date of its last write (the origin of the file clock
    // depends on the library, so a single value may be negative), so that replacing any one of them shows.
    std::int64_t modified = 0;
    for (const auto& shard : model.shards) {
        std::error_code error;
        const auto      time = std::filesystem::last_write_time(std::filesystem::path(model.directory) / shard, error);
        if (!error) modified += std::chrono::duration_cast<std::chrono::seconds>(time.time_since_epoch()).count();
    }
    Json what = Json::object()
                    .set("repository", model.repository)
                    .set("revision", std::filesystem::path(model.directory).filename().string())
                    .set("bytes", model.weights.totalBytes)
                    .set("modified", modified);
    return Json::object().set("machine", std::move(machine)).set("model", std::move(what)).set("version", version).set("build", build()).set("promptSet", promptSet);
}

/// Why a record measured in `then` no longer applies now: "machine", "driver", "model", "version", "build", "prompts";
/// empty: it does. A record that does not say how it was built no longer applies. A record that names `runtimes` (HIP, CUDA) was measured
/// through them: another version of one, or none, is another driver. `now` has to give those (runtimesOf()).
std::vector<std::string> stale(const Json& then, const Json& now) {
    std::vector<std::string> reasons;
    const auto differs = [](const Json& a, const Json& b) { return a.dump() != b.dump(); };
    const auto names   = [](const Json& machine, const char* field) {
        std::string out;
        for (const auto& g : machine["gpus"].items()) out += g[field].asString() + "\n";
        return out;
    };
    const auto &a = then["machine"], &b = now["machine"];
    if (differs(a["cpu"], b["cpu"]) || differs(a["cores"], b["cores"]) || differs(a["memoryGiB"], b["memoryGiB"]) || names(a, "name") != names(b, "name")) reasons.emplace_back("machine");
    else if (names(a, "driver") != names(b, "driver")) reasons.emplace_back("driver");
    if (reasons.empty() && std::ranges::any_of(then["runtimes"].members(), [&](const auto& runtime) { return differs(runtime.second, now["runtimes"][runtime.first]); }))
        reasons.emplace_back("driver");
    if (differs(then["model"], now["model"])) reasons.emplace_back("model");
    if (differs(then["version"], now["version"])) reasons.emplace_back("version");
    if (differs(then["build"], now["build"])) reasons.emplace_back("build");
    if (differs(then["promptSet"], now["promptSet"])) reasons.emplace_back("prompts");
    return reasons;
}

/// Now, in UTC, as "2026-12-20T14:03:09Z".
std::string timestamp() {
    using namespace std::chrono;
    const auto             now = floor<seconds>(system_clock::now());
    const auto             day = floor<days>(now);
    const year_month_day   date{day};
    const hh_mm_ss         time{now - day};
    char                   out[32];
    std::snprintf(out, sizeof out, "%04d-%02u-%02uT%02d:%02d:%02dZ", static_cast<int>(date.year()), static_cast<unsigned>(date.month()), static_cast<unsigned>(date.day()),
                  static_cast<int>(time.hours().count()), static_cast<int>(time.minutes().count()), static_cast<int>(time.seconds().count()));
    return out;
}

/// Where the results of a repository ("owner/name") are kept under a data directory.
std::filesystem::path pathOf(const std::filesystem::path& directory, std::string_view repository) {
    std::string name;
    for (const char c : repository) {
        const bool plain = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_';
        if (c == '/') name += "--";
        else name += plain ? c : '_';
    }
    return directory / "results" / (name + ".json");
}

/// The records of a file, the oldest first; none when there is no file or it cannot be read.
std::vector<Json> load(const std::filesystem::path& path) {
    const auto text = util::readFile(path);
    if (!text) return {};
    try {
        const Json document = Json::parse(*text);
        if (document["version"].asInt() != 1) return {};
        return document["records"].items();
    }
    catch (const std::exception&) {
        return {};
    }
}

/// Writes a document beside its place and renames it there. False when nothing could be written.
bool write(const std::filesystem::path& path, const Json& document) {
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
    std::filesystem::rename(beside, path, error);
    if (!error) return true;
    std::error_code ignored;
    std::filesystem::remove(beside, ignored);
    return false;
}

/// Adds a record, keeping the last `keep`. The file is written beside its place and renamed there; a file that cannot be
/// read is set aside rather than overwritten. False when nothing could be written.
bool append(const std::filesystem::path& path, const Json& record, std::size_t keep = 100) {
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    auto records = load(path);
    if (records.empty() && std::filesystem::exists(path, error)) {
        // Set aside, never overwritten: without that copy the only trace of the earlier results would go.
        auto aside = std::filesystem::path(path).concat(".unreadable");
        for (int n = 2; std::filesystem::exists(aside, error) && n < 1000; ++n) aside = std::filesystem::path(path).concat(".unreadable." + std::to_string(n));   // an earlier one stays
        if (std::filesystem::exists(aside, error)) return false;
        std::filesystem::rename(path, aside, error);
        if (error) return false;
    }
    records.push_back(record);
    if (records.size() > keep) records.erase(records.begin(), records.end() - static_cast<std::ptrdiff_t>(keep));
    Json list = Json::array();
    for (auto& r : records) list.push(std::move(r));
    return write(path, Json::object().set("version", 1).set("records", std::move(list)));
}

/// Where the settings chosen by hand for a repository are kept.
std::filesystem::path manualPathOf(const std::filesystem::path& directory, std::string_view repository) {
    return directory / "settings" / pathOf(directory, repository).filename();
}

/// The settings chosen by hand; what another version of LocalMind wrote and this one does not know is left out.
settings::Values loadManual(const std::filesystem::path& path) {
    settings::Values values;
    const auto       text = util::readFile(path);
    if (!text) return values;
    try {
        const Json document = Json::parse(*text);
        for (const auto& [id, value] : document.members()) {
            try {
                values.set(id, value);
            }
            catch (const std::invalid_argument&) {
            }
        }
    }
    catch (const std::exception&) {
    }
    return values;
}

bool saveManual(const std::filesystem::path& path, const settings::Values& values) { return write(path, values.toJson()); }

/// The runtimes these records name, each with the version `versionOf` gives it now: what stale() compares. A runtime none names is not
/// asked, since opening one takes time.
Json runtimesOf(const std::vector<Json>& records, const std::function<std::string(const std::string&)>& versionOf) {
    Json out = Json::object();
    for (const auto& record : records)
        for (const auto& [name, version] : record["context"]["runtimes"].members())
            if (!out.contains(name)) out.set(name, versionOf(name));
    return out;
}

/// The records, each with `stale`: the reasons why it no longer applies to `now`.
Json withStaleness(const std::vector<Json>& records, const Json& now) {
    Json out = Json::array();
    for (const auto& record : records) {
        Json reasons = Json::array();
        for (const auto& reason : stale(record["context"], now)) reasons.push(reason);
        out.push(Json(record).set("stale", std::move(reasons)));
    }
    return out;
}

}   // namespace lm::records
