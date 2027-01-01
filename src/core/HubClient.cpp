// SPDX-License-Identifier: EUPL-1.2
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
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>
module lm.hub;
import lm.gguf;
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
    bool validRepository(std::string_view whole) {
        // "owner/name", or "owner/name:Q4_K_M" for one file of a repository of GGUF files.
        const auto colon = whole.find(':');
        const auto id    = whole.substr(0, colon);
        if (colon != std::string_view::npos) {
            const auto quantisation = whole.substr(colon + 1);
            if (quantisation.empty() || quantisation.size() > 40 ||
                !std::all_of(quantisation.begin(), quantisation.end(), [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.'; }))
                return false;
        }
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

    /// Bytes [first, end) of a file. A connection that stops giving anything is opened again once rather than waited for. Not with curl's own --retry, which
    /// would write the beginning twice to a pipe.
    auto ranged(const std::string& url, std::uint64_t first, std::uint64_t end) {
        const auto command = curl(url, " --speed-limit 1000 --speed-time 8 --max-time 120 -r " + std::to_string(first) + "-" + std::to_string(end - 1));
        auto       read    = util::run(command);
        return read.exitCode == 0 ? read : util::run(command);
    }

    std::string directoryName(const std::string& repository) {
        const auto  ref  = model::splitRepository(repository);
        const auto  slash = ref.repository.find('/');
        std::string name = ref.repository.substr(0, slash) + "--" + ref.repository.substr(slash + 1);   // owner--name, as the hub cache does
        // A repository of quantisations holds one directory per file: the repository names of the hub never contain "--".
        return ref.quantisation.empty() ? name : name + "--" + ref.quantisation;
    }

    /// Where a file of a download comes from: the repository itself, or the original model of a GGUF one.
    struct Source {
        std::string repository;
        model::File file;
    };
    std::string lowered(std::string text) {
        for (auto& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return text;
    }
    bool isConfiguration(std::string_view name) { return name == "params.json" || name == "config.json"; }
    bool isTokenizer(std::string_view name) { return name == "tekken.json" || name == "tokenizer.model.v3"; }
}   // namespace

struct Hub::State {
    std::string                             modelsDirectory;
    std::mutex                              mutex;
    std::map<std::string, model::ModelInfo> remote;
    std::map<std::string, std::vector<Source>> sources;   // what a download of a repository fetches, from where
    struct Job {
        Download          status;
        std::atomic<bool> cancel{false};
        std::thread       worker;
    };
    std::map<std::string, std::unique_ptr<Job>> jobs;

    void run(Job& job, std::vector<Source> files);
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

model::ModelInfo Hub::remoteInfo(const std::string& id) {
    if (!validRepository(id)) throw std::runtime_error("invalid repository name");
    {
        const std::scoped_lock lock(state->mutex);
        if (const auto found = state->remote.find(id); found != state->remote.end()) return found->second;
    }
    const auto        ref        = model::splitRepository(id);
    const std::string repository = ref.repository;
    const auto        list       = [&](const std::string& name) {
        const auto listing = util::run(curl(std::string(endpoint) + "/api/models/" + name + "/tree/main?recursive=false", " --max-time 30"));
        if (listing.exitCode != 0) throw std::runtime_error("cannot list " + name + " (not found, gated, or no network)");
        std::vector<model::File> files;
        for (const auto& f : Json::parse(listing.output).items())
            if (f["type"].asString() == "file") files.push_back({f["path"].asString(), static_cast<std::uint64_t>(f["size"].asInt())});
        return files;
    };
    const auto fetch = [&](const std::string& name, const std::string& file, const std::string& options) {
        return util::run(curl(std::string(endpoint) + "/" + name + "/resolve/main/" + file, options));
    };
    model::ModelInfo info;
    info.repository = id;
    info.files      = list(repository);
    const bool whole = std::any_of(info.files.begin(), info.files.end(), [](const model::File& f) { return f.name.ends_with(".gguf"); }) &&
                       std::none_of(info.files.begin(), info.files.end(), [](const model::File& f) { return f.name.ends_with(".safetensors"); });
    if (whole) {
        // A repository of quantised files (docs/adr/0031): the tokenizer and the configuration come with the original model when this
        // repository has none, and the weights are the one file of the quantisation asked for, whose header says what it holds.
        const auto               original = model::originalRepository(repository);
        std::vector<model::File> originalFiles;
        bool                     transient = false;   // the network or the access failed: the answer must not be kept
        if (!original.empty() && original != repository && validRepository(original)) {
            try {
                originalFiles = list(original);
            }
            catch (const std::exception&) {
                transient = true;
            }
        }
        const auto has = [](const std::vector<model::File>& files, const std::string& name) {
            return std::find_if(files.begin(), files.end(), [&](const model::File& f) { return f.name == name; });
        };
        std::vector<Source> sources;
        auto weights = model::ggufFile(info.files, ref.quantisation);
        if (!weights.empty() && !validFileName(weights.front().name)) weights.clear();   // a name the publisher chose is checked before it builds a request
        if (!weights.empty()) sources.push_back({repository, weights.front()});
        // One configuration, the original model's before the quantisation repository's (windows of attention, RoPE), and one tokenizer, the
        // quantisation repository's before the original's; each by its own order of names.
        const auto pick = [&](std::initializer_list<const char*> names, bool originalFirst, bool both = true) {
            const std::pair<const std::vector<model::File>*, const std::string*> places[2] = {
                {originalFirst ? &originalFiles : &info.files, originalFirst ? &original : &repository}, {originalFirst ? &info.files : &originalFiles, originalFirst ? &repository : &original}};
            for (const auto& [files, from] : places) {
                if (!both && files != (originalFirst ? &originalFiles : &info.files)) break;
                for (const char* name : names)
                    if (const auto f = has(*files, name); f != files->end() && validFileName(name)) {
                        sources.push_back({*from, *f});
                        return;
                    }
            }
        };
        // The quantisation repository's own configuration stands in only for an official one: a third party's need not carry what the original does.
        pick({"params.json", "config.json"}, true, repository.starts_with("mistralai/"));
        pick({"tekken.json", "tokenizer.model.v3"}, false);
        for (const auto& source : sources) {
            if (isConfiguration(source.file.name) && info.parameters.isNull()) {
                const auto text = fetch(source.repository, source.file.name, " --max-time 30");
                if (text.exitCode != 0) transient = true;
                else {
                    try {
                        info.parameters = Json::parse(text.output);
                    }
                    catch (const std::exception&) {
                    }
                }
            }
            info.downloadBytes += source.file.size;
        }
        // The architecture looks for the tokenizer in the list of files: it includes those that come from the original model.
        for (const auto& source : sources)
            if (has(info.files, source.file.name) == info.files.end()) info.files.push_back(source.file);
        info.architecture = model::detectArchitecture(info.parameters, info.files);
        std::string reason;
        if (weights.empty())
            reason = ref.quantisation.empty() ? "ce dépôt contient plusieurs quantifications : indiquez laquelle exécuter (dépôt:quantification)"
                                              : "aucun fichier GGUF de ce dépôt n'est de la quantification " + ref.quantisation;
        else if (info.parameters.isNull())
            reason = "la configuration du modèle d'origine (params.json ou config.json) est introuvable : le dépôt d'origine n'a pas pu être déduit du nom de ce dépôt";
        else if (std::none_of(sources.begin(), sources.end(), [](const Source& s) { return isTokenizer(s.file.name); }))
            reason = "le tokenizer (tekken.json ou tokenizer.model.v3) n'est ni dans ce dépôt ni dans celui du modèle d'origine";
        else {
            // The header is a few hundred kilobytes for a 7B model, several megabytes for a large vocabulary: read more until it is whole.
            std::optional<gguf::Header> header;
            std::string                 read;
            for (std::uint64_t want = std::uint64_t{1} << 20; want <= (std::uint64_t{64} << 20) && !header; want = std::max(want * 2, std::uint64_t{8} << 20)) {
                const auto more = ranged(std::string(endpoint) + "/" + repository + "/resolve/main/" + weights.front().name, read.size(), want);
                // A server that ignores the range sends the file from its start: that is no continuation.
                if (more.exitCode != 0 || more.output.size() > want - read.size() || read.size() + more.output.size() < 24) {
                    transient = true;
                    break;
                }
                read += more.output;
                try {
                    header = gguf::parseHeader(read);
                }
                catch (const std::exception& error) {
                    reason = std::string("l'en-tête du fichier GGUF est invalide : ") + error.what();
                    break;
                }
                if (read.size() < want) break;   // the whole file was read
            }
            if (header) reason = model::applyGguf(info, *header, weights.front().name, weights.front().size);
            else if (reason.empty()) reason = "l'en-tête du fichier GGUF est illisible ou trop grand";
        }
        if (info.architecture.family == model::Family::unknown && reason.empty()) reason = "ce modèle n'est pas un modèle Mistral dense";
        info.complete = false;   // nothing is downloaded yet
        if (!reason.empty()) {
            info.architecture.engineSupported = false;
            info.architecture.supportNote     = reason;
        }
        info.weights = info.tensors.empty() ? model::estimate(info.architecture, info.parameters, info.files) : model::summarize(info.tensors, info.architecture);
        const std::scoped_lock lock(state->mutex);
        state->sources[id] = std::move(sources);
        if (!transient) state->remote[id] = info;
        return info;
    }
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
    // The header of a shard is some kilobytes, several megabytes for some models: a short read says how long it is. A model of hundreds of gigabytes has dozens
    // of shards, whose headers are read a few at a time.
    const auto headerOf = [&](const std::string& file) -> std::string {
        std::uint64_t want = std::uint64_t{128} << 10;
        for (int attempt = 0; attempt < 2; ++attempt) {
            const auto head = ranged(resolve(file), 0, want);
            if (head.exitCode != 0 || head.output.size() < 8) break;
            std::uint64_t length = 0;
            std::memcpy(&length, head.output.data(), 8);
            if (length <= head.output.size() - 8) return head.output;
            if (length > (std::uint64_t{1} << 30)) break;   // no header is that long
            want = 8 + length;
        }
        return {};
    };
    std::vector<std::string> shards;
    for (const auto& f : needed) {
        info.downloadBytes += f.size;
        if (exact && f.name.ends_with(".safetensors") && validFileName(f.name)) shards.push_back(f.name);
    }
    std::vector<std::string> heads(shards.size());
    std::atomic<std::size_t> next{0};
    const auto               work = [&] {
        for (std::size_t i = next++; i < shards.size(); i = next++) try {
                heads[i] = headerOf(shards[i]);
            }
            catch (const std::exception&) {   // as one that could not be read
            }
    };
    {
        std::vector<std::thread> others;
        try {
            for (std::size_t i = 1; i < std::min<std::size_t>(shards.size(), 6); ++i) others.emplace_back(work);
        }
        catch (const std::system_error&) {   // those that started do
        }
        work();
        for (auto& o : others) o.join();
    }
    for (std::size_t i = 0; i < shards.size(); ++i) {
        try {
            if (heads[i].empty() || model::parseSafetensorsHeader(heads[i], static_cast<std::uint32_t>(i), info.tensors) == 0) exact = false;
        }
        catch (const std::exception&) {
            exact = false;
        }
        info.shards.push_back(shards[i]);
    }
    if (!exact) info.tensors.clear();
    info.weights = info.tensors.empty() ? model::estimate(info.architecture, info.parameters, info.files) : model::summarize(info.tensors, info.architecture);
    const std::scoped_lock lock(state->mutex);
    state->remote[id] = info;
    for (const auto& f : model::neededFiles(info.files)) state->sources[id].push_back({repository, f});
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
        if (architecture.family != model::Family::nemochonk && architecture.family != model::Family::mistralDense && architecture.family != model::Family::mistralMixture) return;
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
        name.replace(at, 2, "/");
        // owner--name--Q4_K_M: a file of a repository of quantisations (the names of the hub never hold "--")
        if (const auto quantisation = name.find("--"); quantisation != std::string::npos) name.replace(quantisation, 2, ":");
        consider(entry.path(), name);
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

bool sameModel(const std::string& a, const std::string& b) { return lowered(a) == lowered(b); }

bool Hub::findLocal(const std::string& repository, model::ModelInfo& info) {
    for (auto& candidate : localModels())
        if (sameModel(candidate.repository, repository)) {
            info = std::move(candidate);
            return true;
        }
    return false;
}

void Hub::State::run(Job& job, std::vector<Source> files) {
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
    for (const auto& [from, file] : files) {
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
            const auto    url         = std::string(endpoint) + "/" + from + "/resolve/main/" + file.name;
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
    const auto info = remoteInfo(repository);
    std::vector<Source> files;
    {
        const std::scoped_lock lock(state->mutex);
        if (const auto found = state->sources.find(repository); found != state->sources.end()) files = found->second;
    }
    if (files.empty()) throw std::runtime_error("nothing LocalMind can use in " + repository);
    // A repository of quantisations downloads one file of weights, and only a model that can run: otherwise the reason says what to ask for or what is missing.
    const bool ggufRepository = std::any_of(info.files.begin(), info.files.end(), [](const model::File& f) { return f.name.ends_with(".gguf"); }) &&
                                std::none_of(info.files.begin(), info.files.end(), [](const model::File& f) { return f.name.ends_with(".safetensors"); });
    if (ggufRepository && !info.architecture.engineSupported) throw std::runtime_error(info.architecture.supportNote);
    // The spelling of the quantisation is the file's own, whatever the case the user typed: one model, one directory, one download.
    std::string key = repository;
    for (const auto& source : files)
        if (source.file.name.ends_with(".gguf")) key = model::splitRepository(repository).repository + ":" + model::quantisationOf(source.file.name);
    const std::scoped_lock lock(state->mutex);
    // A job of the same model under another spelling is the same job (and the same directory, on a file system that ignores the case).
    for (const auto& [name, job] : state->jobs)
        if (sameModel(name, key)) {
            key = name;
            break;
        }
    auto& slot = state->jobs[key];
    if (slot) {
        if (slot->status.state == "running" || slot->status.state == "queued") return;
        if (slot->worker.joinable()) slot->worker.join();
    }
    slot                    = std::make_unique<State::Job>();
    slot->status.repository = key;
    slot->status.state      = "queued";
    // A directory of this model already on the disk, whatever the case it was made with, is the one to fill (case-sensitive file systems keep both).
    std::string directory = directoryName(key);
    {
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(state->modelsDirectory, ec))
            if (entry.is_directory() && sameModel(entry.path().filename().string(), directory)) {
                directory = entry.path().filename().string();
                break;
            }
    }
    slot->status.directory  = (fs::path(state->modelsDirectory) / directory).string();
    slot->status.bytesTotal = info.downloadBytes;
    State::Job* job         = slot.get();
    slot->worker            = std::thread([this, job, files = std::move(files)]() mutable { state->run(*job, std::move(files)); });
}

void Hub::cancelDownload(const std::string& repository) {
    const std::scoped_lock lock(state->mutex);
    for (auto& [name, job] : state->jobs)
        if (sameModel(name, repository)) job->cancel = true;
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
