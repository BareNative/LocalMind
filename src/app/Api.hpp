// LocalMind - the application services behind the interface. Plain header: the core is made of C++ modules, and
// this facade is what header-based code (the WebFront front end, tools) calls. Everything travels as JSON text.
#pragma once

#include <functional>
#include <string>

namespace lm::api {

struct Options {
    std::string modelsDirectory;   // empty: LOCALMIND_MODELS, else <data directory>/models
};

/// Starts the services: hardware inventory, telemetry sampling, worker threads.
void start(const Options& options);
/// Stops every thread started by start(). No callback runs after it returns.
void stop();

/// Receives a telemetry document about twice per second, from a thread of the services.
void onTelemetry(std::function<void(const std::string& json)> sink);

/// Receives the events of a generation: {"type":"token","text":...,"reasoning":bool}, then {"type":"done", ...}.
void onGeneration(std::function<void(const std::string& json)> sink);

/// Runs `method` with its JSON `arguments` on a worker thread and hands the JSON result to `done`
/// ({"error": "..."} on failure). Never blocks the caller: network and disk work happen on the worker.
///
///   hardware                                   inventory, benchmark results, planner view of the machine
///   bench                                      runs the throughput probes (memory, PCIe, SSD) and stores them
///   search    {query, author}                  repositories of the hub
///   local                                      models on this machine, each with its placement plan
///   inspect   {repository, contextTokens, drafter, vision}
///                                              repository content and placement, here and on reference machines
///   download  {repository}   /   cancel {repository}
///   load      {repository, trainedQuantization, gpu}   loads a local model in the engine (one at a time)
///   unload
///   chat      {messages: [{role, content}], maxTokens, temperature, reasoningEffort, seed}
///                                              answers with the loaded model; the text streams through
///                                              onGeneration, the result holds the statistics
///   stop                                       interrupts the generation in progress
void call(const std::string& method, const std::string& arguments, std::function<void(const std::string& json)> done);

/// One-shot variants for the command line (blocking).
std::string callNow(const std::string& method, const std::string& arguments);

/// Command-line generation: loads a local model and answers one prompt, streaming the text to `out`.
struct RunOptions {
    std::string repository, prompt, system, reasoningEffort;
    unsigned    maxTokens = 256, threads = 0;
    float       temperature = 1.0F;
    unsigned long long seed = 0;
    bool        trainedQuantization = true;
    int         gpu = -2;   // Vulkan index; -1: CPU only; -2: the adapter the planner chose
};
/// Returns the statistics of the run as JSON ({"error": ...} on failure). `out(text, reasoning)` gets each piece.
std::string run(const RunOptions& options, const std::function<void(const std::string& text, bool reasoning)>& out,
                const std::function<void(double fraction, const std::string& stage)>& progress = {});

const char* version();

}   // namespace lm::api
