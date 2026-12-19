// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Hugging Face hub client; HTTP goes through the curl executable, so there is no TLS stack to build.
// Thread: downloads on worker threads; state guarded by a mutex | Alloc: heap
// LLM: Proxies and certificates follow the system configuration through curl; a download resumes from its .part file

module;
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
module lm.hub;
import lm.json;
import lm.model;
import lm.util;

namespace fs = std::filesystem;

namespace lm::hub {

namespace {
    const char* const endpoint = "https://huggingface.co";
#if defined(_WIN32)
    const char* const quiet = " 2>NUL";
#else
    const char* const quiet = " 2>/dev/null";
#endif

    /// Repository ids are "owner/name" with a restricted alphabet; anything else never reaches a command line.
    bool validRepository(std::string_view id) {
        if (id.empty() || id.size() > 200 || std::count(id.begin(), id.end(), '/') != 1 || id.front() == '/' || id.back() == '/') return false;
        return std::all_of(id.begin(), id.end(), [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.' || c == '/'; }) &&
               id.find("..") == std::string_view::npos;
    }
    bool validFileName(std::string_view name) {
        return !name.empty() && name.find("..") == std::string_view::npos && name.front() != '/' &&
               std::all_of(name.begin(), name.end(), [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.' || c == '/'; });
    }

    std::string urlEncode(std::string_view text) {
        std::string out;
        for (const char c : text) {
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.') out += c;
            else {
                char buffer[4];
                std::snprintf(buffer, sizeof buffer, "%%%02X", static_cast<unsigned>(static_cast<unsigned char>(c)));
                out += buffer;
            }
        }
        return out;
    }

    /// curl options carrying the access token (HF_TOKEN), through a private configuration file so that the token
    /// never appears on a command line.
    std::string authorization() {
        const auto token = util::env("HF_TOKEN");
        if (token.empty()) return {};
        const auto path = util::dataDirectory() / "curl-auth.conf";
        {
            std::ofstream out(path, std::ios::trunc);
            out << "header = \"Authorization: Bearer " << token << "\"\n";
        }
        std::error_code ec;
        fs::permissions(path, fs::perms::owner_read | fs::perms::owner_write, ec);
        return " -K " + util::shellQuote(path.string());
    }

    std::string curl(const std::string& url, const std::string& options = {}) {
        return "curl -sS -L --fail --connect-timeout 15" + authorization() + options + " " + util::shellQuote(url) + quiet;
    }

    std::string directoryName(const std::string& repository) {
        std::string name = repository;
        std::replace(name.begin(), name.end(), '/', '-');
        return name.insert(name.find('-'), "-");   // owner--name, as the hub cache does
    }
}   // namespace

struct Hub::State {
    std::string                             modelsDirectory;
    std::mutex                              mutex;
    std::map<std::string, model::ModelInfo> remote;
    struct Job {
        Download          status;
        std::atomic<bool> cancel{false};
        std::thread       worker;
    };
    std::map<std::string, std::unique_ptr<Job>> jobs;

    void run(Job& job, std::vector<model::File> files);
};

Hub::Hub(std::string modelsDirectory) : state(std::make_unique<State>()) {
    state->modelsDirectory = std::move(modelsDirectory);
    std::error_code ec;
    fs::create_directories(state->modelsDirectory, ec);
}

Hub::~Hub() {
    for (auto& [name, job] : state->jobs) {
        job->cancel = true;
        if (job->worker.joinable()) job->worker.join();
    }
}

const std::string& Hub::modelsDirectory() const {
    return state->modelsDirectory;
}

Json Hub::search(const std::string& query, const std::string& author, unsigned limit) {
    std::string url = std::string(endpoint) + "/api/models?sort=downloads&direction=-1&limit=" + std::to_string(std::min(limit, 100U));
    if (!query.empty()) url += "&search=" + urlEncode(query);
    if (!author.empty()) url += "&author=" + urlEncode(author);
    const auto result = util::run(curl(url, " --max-time 30"));
    Json       out    = Json::array();
    if (result.exitCode != 0) return out;
    try {
        for (const auto& m : Json::parse(result.output).items()) {
            Json tags = Json::array();
            for (const auto& t : m["tags"].items()) {
                const auto tag = t.asString();
                if (tag.size() > 2 && tag.find(':') == std::string::npos && tag.size() != 2) tags.push(tag);   // drop language codes and namespaced tags
            }
            out.push(Json::object()
                         .set("id", m["id"].asString())
                         .set("downloads", m["downloads"].asInt())
                         .set("likes", m["likes"].asInt())
                         .set("createdAt", m["createdAt"].asString())
                         .set("gated", !(m["gated"].isBool() && !m["gated"].asBool()) && !m["gated"].isNull())
                         .set("tags", std::move(tags)));
        }
    }
    catch (const std::exception&) {
    }
    return out;
}

model::ModelInfo Hub::remoteInfo(const std::string& repository) {
    if (!validRepository(repository)) throw std::runtime_error("invalid repository name");
    {
        const std::scoped_lock lock(state->mutex);
        if (const auto found = state->remote.find(repository); found != state->remote.end()) return found->second;
    }
    model::ModelInfo info;
    info.repository   = repository;
    const auto listing = util::run(curl(std::string(endpoint) + "/api/models/" + repository + "/tree/main?recursive=false", " --max-time 30"));
    if (listing.exitCode != 0) throw std::runtime_error("cannot list " + repository + " (not found, gated, or no network)");
    for (const auto& f : Json::parse(listing.output).items())
        if (f["type"].asString() == "file") info.files.push_back({f["path"].asString(), static_cast<std::uint64_t>(f["size"].asInt())});
    const auto resolve = [&](const std::string& file) { return std::string(endpoint) + "/" + repository + "/resolve/main/" + file; };
    for (const char* name : {"params.json", "config.json"}) {
        if (std::none_of(info.files.begin(), info.files.end(), [&](const model::File& f) { return f.name == name; })) continue;
        const auto text = util::run(curl(resolve(name), " --max-time 30"));
        if (text.exitCode != 0) continue;
        try {
            info.parameters = Json::parse(text.output);
            break;
        }
        catch (const std::exception&) {
        }
    }
    info.architecture = model::detectArchitecture(info.parameters, info.files);
    const auto needed = model::neededFiles(info.files);
    bool       exact  = info.architecture.family != model::Family::unknown && info.architecture.family != model::Family::gguf;
    for (const auto& f : needed) {
        info.downloadBytes += f.size;
        if (!exact || !f.name.ends_with(".safetensors") || !validFileName(f.name)) continue;
        // The header of a shard is a few megabytes at most: one ranged request, a second one when it is larger.
        const auto    shard = static_cast<std::uint32_t>(info.shards.size());
        std::uint64_t want  = std::uint64_t{4} << 20;
        for (int attempt = 0; attempt < 2; ++attempt) {
            const auto head = util::run(curl(resolve(f.name), " --max-time 120 -r 0-" + std::to_string(want - 1)));
            if (head.exitCode != 0 || head.output.size() < 8) {
                exact = false;
                break;
            }
            try {
                if (model::parseSafetensorsHeader(head.output, shard, info.tensors) != 0) break;
            }
            catch (const std::exception&) {
                exact = false;
                break;
            }
            std::uint64_t length = 0;
            std::memcpy(&length, head.output.data(), 8);
            want = 8 + length;
            if (attempt == 1) exact = false;
        }
        info.shards.push_back(f.name);
    }
    if (!exact) info.tensors.clear();
    info.weights = info.tensors.empty() ? model::estimate(info.architecture, info.parameters, info.files) : model::summarize(info.tensors, info.architecture);
    const std::scoped_lock lock(state->mutex);
    state->remote[repository] = info;
    return info;
}

std::vector<model::ModelInfo> Hub::localModels() {
    std::vector<model::ModelInfo> models;
    std::error_code               ec;
    const auto                    consider = [&](const fs::path& directory, const std::string& repository) {
        if (!fs::exists(directory / "params.json", ec) && !fs::exists(directory / "config.json", ec)) return;
        // Cheap test first: only Mistral architectures are inspected in full (the hub cache may hold anything).
        Json parameters;
        for (const char* name : {"params.json", "config.json"})
            if (const auto text = util::readFile(directory / name)) {
                try {
                    parameters = Json::parse(*text);
                    break;
                }
                catch (const std::exception&) {
                }
            }
        const auto architecture = model::detectArchitecture(parameters, {});
        if (architecture.family != model::Family::nemochonk && architecture.family != model::Family::mistralDense) return;
        if (std::any_of(models.begin(), models.end(), [&](const model::ModelInfo& m) { return m.repository == repository; })) return;
        try {
            models.push_back(model::inspectDirectory(directory.string(), repository));
        }
        catch (const std::exception&) {
        }
    };
    for (const auto& entry : fs::directory_iterator(state->modelsDirectory, ec)) {
        if (!entry.is_directory()) continue;
        auto       name = entry.path().filename().string();
        const auto at   = name.find("--");
        if (at == std::string::npos) continue;
        consider(entry.path(), name.replace(at, 2, "/"));
    }
    for (const auto& entry : fs::directory_iterator(util::hubCacheDirectory(), ec)) {
        auto name = entry.path().filename().string();
        if (!name.starts_with("models--")) continue;
        name          = name.substr(8);
        const auto at = name.find("--");
        if (at == std::string::npos) continue;
        name.replace(at, 2, "/");
        std::error_code inner;
        for (const auto& snapshot : fs::directory_iterator(entry.path() / "snapshots", inner)) consider(snapshot.path(), name);
    }
    return models;
}

bool Hub::findLocal(const std::string& repository, model::ModelInfo& info) {
    for (auto& candidate : localModels())
        if (candidate.repository == repository) {
            info = std::move(candidate);
            return true;
        }
    return false;
}

void Hub::State::run(Job& job, std::vector<model::File> files) {
    const auto setState = [&](const char* value, const std::string& error = {}) {
        const std::scoped_lock lock(mutex);
        job.status.state = value;
        job.status.error = error;
        job.status.bytesPerSecond = 0;
    };
    const fs::path directory = job.status.directory;
    std::error_code ec;
    fs::create_directories(directory, ec);
    std::uint64_t done = 0;
    setState("running");
    for (const auto& file : files) {
        if (!validFileName(file.name)) continue;
        const fs::path target = directory / file.name;
        const fs::path part   = target.string() + ".part";
        if (fs::exists(target, ec) && fs::file_size(target, ec) == file.size) {
            done += file.size;
            const std::scoped_lock lock(mutex);
            job.status.bytesDone = done;
            continue;
        }
        std::uint64_t offset = fs::exists(part, ec) ? fs::file_size(part, ec) : 0;
        if (offset > file.size) offset = 0;
        {
            const std::scoped_lock lock(mutex);
            job.status.currentFile = file.name;
            job.status.bytesDone   = done + offset;
        }
        if (offset < file.size) {
            std::FILE* out = std::fopen(part.string().c_str(), offset > 0 ? "ab" : "wb");
            if (out == nullptr) {
                setState("failed", "cannot write " + part.string());
                return;
            }
            double        windowStart = util::seconds();
            std::uint64_t windowBytes = 0;
            bool          writeError  = false;
            const auto    url         = std::string(endpoint) + "/" + job.status.repository + "/resolve/main/" + file.name;
            const auto    result      = util::run(curl(url, " --retry 5 --retry-delay 2 -C " + std::to_string(offset)), [&](std::string_view chunk) {
                if (std::fwrite(chunk.data(), 1, chunk.size(), out) != chunk.size()) {
                    writeError = true;
                    return false;
                }
                offset += chunk.size();
                windowBytes += chunk.size();
                const double now = util::seconds();
                if (now - windowStart >= 0.5) {
                    const std::scoped_lock lock(mutex);
                    job.status.bytesDone      = done + offset;
                    job.status.bytesPerSecond = static_cast<double>(windowBytes) / (now - windowStart);
                    windowStart               = now;
                    windowBytes               = 0;
                }
                return !job.cancel.load();
            });
            std::fclose(out);
            if (job.cancel) {
                setState("cancelled");
                return;
            }
            if (writeError) {
                setState("failed", "disk full or not writable");
                return;
            }
            if (offset != file.size) {
                setState("failed", "transfer of " + file.name + " interrupted (curl exit " + std::to_string(result.exitCode) + "); start again to resume");
                return;
            }
        }
        fs::rename(part, target, ec);
        done += file.size;
        const std::scoped_lock lock(mutex);
        job.status.bytesDone = done;
    }
    setState("done");
}

void Hub::startDownload(const std::string& repository) {
    if (!validRepository(repository)) throw std::runtime_error("invalid repository name");
    const auto info  = remoteInfo(repository);
    auto       files = model::neededFiles(info.files);
    if (files.empty()) throw std::runtime_error("nothing LocalMind can use in " + repository);
    const std::scoped_lock lock(state->mutex);
    auto& slot = state->jobs[repository];
    if (slot) {
        if (slot->status.state == "running" || slot->status.state == "queued") return;
        if (slot->worker.joinable()) slot->worker.join();
    }
    slot                    = std::make_unique<State::Job>();
    slot->status.repository = repository;
    slot->status.state      = "queued";
    slot->status.directory  = (fs::path(state->modelsDirectory) / directoryName(repository)).string();
    slot->status.bytesTotal = info.downloadBytes;
    State::Job* job         = slot.get();
    slot->worker            = std::thread([this, job, files = std::move(files)]() mutable { state->run(*job, std::move(files)); });
}

void Hub::cancelDownload(const std::string& repository) {
    const std::scoped_lock lock(state->mutex);
    if (const auto found = state->jobs.find(repository); found != state->jobs.end()) found->second->cancel = true;
}

std::vector<Download> Hub::downloads() {
    const std::scoped_lock lock(state->mutex);
    std::vector<Download>  out;
    for (const auto& [name, job] : state->jobs) out.push_back(job->status);
    return out;
}

Json toJson(const Download& d) {
    return Json::object()
        .set("repository", d.repository)
        .set("state", d.state)
        .set("currentFile", d.currentFile)
        .set("directory", d.directory)
        .set("error", d.error)
        .set("bytesDone", d.bytesDone)
        .set("bytesTotal", d.bytesTotal)
        .set("bytesPerSecond", d.bytesPerSecond);
}

}   // namespace lm::hub
