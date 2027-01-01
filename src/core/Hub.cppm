// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Hugging Face hub: search, repository inspection without downloading, resumable downloads, local models.
// Thread: any (downloads run on their own worker thread) | Alloc: heap
// LLM: Implemented by HubClient.cpp

module;
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
export module lm.hub;
import lm.json;
import lm.model;

export namespace lm::hub {

struct Download {
    std::string   repository;
    std::string   state;   // queued, running, done, failed, cancelled
    std::string   currentFile;
    std::string   directory;
    std::string   error;
    std::uint64_t bytesDone = 0, bytesTotal = 0;
    double        bytesPerSecond = 0;
};

/// Whether two names are one model: those of repositories and of quantisations do not depend on the case.
bool sameModel(const std::string& a, const std::string& b);

class Hub {
public:
    /// `modelsDirectory`: where LocalMind stores what it downloads (one sub-directory per repository).
    explicit Hub(std::string modelsDirectory);
    ~Hub();
    Hub(const Hub&)            = delete;
    Hub& operator=(const Hub&) = delete;

    /// Repositories matching `query` among those of `author` (empty: any author); most downloaded first.
    /// The JSON array of the hub API, reduced to: id, downloads, likes, createdAt, tags, gated.
    Json search(const std::string& query, const std::string& author, unsigned limit = 40);

    /// File list, configuration and (for safetensors) the exact tensor table, read with range requests:
    /// a few megabytes of traffic for a model of tens of gigabytes. Results are kept for the session.
    model::ModelInfo remoteInfo(const std::string& repository);

    /// Models present on this machine: LocalMind's directory and the Hugging Face cache.
    std::vector<model::ModelInfo> localModels();
    /// The local copy of a repository, when there is one (complete or not).
    bool findLocal(const std::string& repository, model::ModelInfo& info);

    void                  startDownload(const std::string& repository);
    void                  cancelDownload(const std::string& repository);
    std::vector<Download> downloads();

    const std::string& modelsDirectory() const;

private:
    struct State;
    std::unique_ptr<State> state;
};

Json toJson(const Download& download);

}   // namespace lm::hub
