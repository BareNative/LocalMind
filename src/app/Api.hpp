// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — app
// Role: Facade of the application services behind the interface; a plain header, everything travels as JSON text.
// Thread: any (the calls are asynchronous; the services run on workers) | Alloc: heap
// LLM: Header-based code (WebFront, tools) includes this and never imports lm.* modules (docs/adr/0002); a change of the JSON contract goes with Api.cpp, Main.cpp and ui/app.js

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
// The settings themselves are in lm.settings: this header only carries their ids and texts.
#include <vector>

namespace lm::api {

struct Options {
    std::string modelsDirectory;   // empty: LOCALMIND_MODELS, else <data directory>/models
    std::string mockTokenizer;     // a tekken.json: loads a scripted model instead of reading weights (development, tests)
    std::string apiToken;          // the bearer token the HTTP API requires; empty: none (only for a server that listens on this machine alone)
    bool        remote = false;    // the server listens beyond this machine: the Host header is not checked, the token is required
    std::string toolsDirectory;    // the folder the built-in file tools see; empty: only the date is offered (docs/adr/0012)
    bool        opensOnBenchmark = false;   // the interface opens on its benchmark mode (docs/adr/0203)
};

/// Starts the services: hardware inventory, telemetry sampling, worker threads. Throws when the options cannot be served.
void start(const Options& options);
/// Stops every thread started by start(). No callback runs after it returns.
void stop();

/// Admits a request of the API: the ticket it holds keeps the services alive, stop() waits for every ticket. Null once the server
/// is stopping. Take it where the request arrives, before it goes to a thread of its own.
std::shared_ptr<void> admitHttp();

/// First step of a shutdown: the requests of the API in flight are asked to leave, the services stop calling the application.
void quiesce();

/// Receives a telemetry document about twice per second, from a thread of the services.
void onTelemetry(std::function<void(const std::string& json)> sink);

/// Receives the events of a generation, all with the `requestId` of the request (the one the interface gave, or the id of a completion
/// of the HTTP API): {"type":"token","text":...,"reasoning":bool} (requests of the interface), {"type":"phase","phase":"prompt|reasoning|tools|answer|done",
/// "t":seconds}, {"type":"stats", ...figures so far, see lm.trace}, {"type":"tool_call", ...} and {"type":"tool_result", ...} (the functions the model
/// calls, and the results a request brings back), then {"type":"done", ...} (requests of the interface). Built-in tools add
/// {"type":"tool_approval","calls":[{callId, name, arguments}]} (calls that wait for runTool or refuseTool), {"type":"tool_state",
/// "callId","state":"running"} and the {"type":"tool_result","callId","content","state":"done|failed|refused","duration",
/// "truncated"} of a decision.
void onGeneration(std::function<void(const std::string& json)> sink);

/// What the loaded model computes, for a view that asks (lm.insight): the only answer that is not JSON, since its figures are arrays a
/// page takes as they are (docs/adr/0094). It holds no word of the request.
struct ModelNews {
    /// "none": no model; "unsupported": this one cannot be looked at; "waiting": the figures start with the next request;
    /// "following": they are recorded.
    std::string   state;
    double        opened = 0, serial = 0;   // to give back with the next call
    bool          more   = false;           // others wait: ask again at once
    double        first = 0, end = 0;       // the positions that are kept, [first, end)
    std::uint32_t layers = 0, streams = 0, routedLayers = 0, expertsPerToken = 0, experts = 0;
    // One entry per token, oldest first; a token replaces what was known of its position and of what follows it.
    std::vector<double>        positions;
    std::vector<float>         norms;     // [token][layer][stream]
    std::vector<std::uint32_t> chosen;    // [token][routed layer][rank]: the expert, with the high bit set when the processor computed it
    std::vector<float>         weights;   // [token][routed layer][rank]
};

/// What changed since the call that gave `opened` and `serial` (0 and 0 at first). Asking is what makes the engine record: it does from
/// the next request on, and stops with the first one that comes ten seconds after the last call. Never blocks.
ModelNews modelNews(double opened, double serial);

/// The tokens whose hidden states are kept, seen from the plane that spreads them most (docs/adr/0095). Unlike ModelNews, it holds the text
/// of these tokens: a page only asks for it when its user wants to see it.
struct ModelCloud {
    std::string   state;                    // as ModelNews; "unsupported" also for a model whose states cannot be read
    double        opened = 0, serial = 0;   // of the probe (ModelNews), and of the last token of the cloud
    bool          same   = false;           // the cloud the view has is still right: the arrays are left empty
    std::uint32_t capacity = 0;             // tokens whose states are kept at most
    double        share = 0;                // of the variance of the states, what the plane shows: 0 to 1
    std::vector<double> positions;          // oldest first
    std::vector<float>  x, y;
    std::string         words;              // JSON: the text of each token, in the same order
};

/// The cloud after `layer`, from 0 on; `opened` and `serial` are those of the cloud the view has for this layer, or 0. Asking is what makes the engine keep the states, in memory only, from the next token on; ten
/// seconds without a call and they are forgotten. Never waits for the engine.
ModelCloud modelCloud(double layer, double opened, double serial);

/// Runs `method` with its JSON `arguments` on a worker thread and hands the JSON result to `done`
/// ({"error": "..."} on failure). Never blocks the caller: network and disk work happen on the worker.
///
///   hardware                                   inventory, benchmark results, planner view of the machine; opensOn: "benchmark" or "full", the view to start with
///   bench                                      runs the throughput probes (memory, PCIe, SSD) and stores them
///   search    {query, author}                  repositories of the hub
///   local                                      models on this machine, each with its placement plan
///   inspect   {repository, contextTokens, drafter, vision}
///                                              repository content and placement, here and on reference machines
///   suggest   {contextTokens, drafter}         the models proposed for this machine, the best suited first (lm.suggest, docs/adr/0202):
///                                              {models: [...], missing: how many the hub said nothing of}
///   download  {repository}   /   cancel {repository}
///   settings  {repository}                     every setting of speed and memory: {settings: [{id, label, type, results, default,
///                                              choices, reload, ..., unavailable, manual, value, source, why, effects,
///                                              unmeasured, pendingReload}], inUse: {id: value}, loaded, devices, memory, warnings}
///   setSetting {repository, id, value | assignment: "id=value"}   chooses a setting by hand for a model, kept in the data directory; "auto" or
///                                              null goes back to automatic, {repository, reset: true} does for all, {repository,
///                                              values: {id: value}} makes those the only ones chosen by hand. Those that
///                                              need no load apply at once. Returns what `settings` does
///   load      {repository, contextTokens, drafter, settings: {id: value}}
///                                              loads a local model in the engine (one at a time) with the settings chosen; the
///                                              drafter of multi-token prediction is loaded when the plan says so; drafter true or
///                                              false forces it. trainedQuantization, integerExperts, gpu, prefetch and
///                                              expertArenaGiB are still read, and settings wins over them
///   unload
///   chat      {messages: [{role, content, toolCallId, toolCalls: [{id, name, arguments}]}], tools, builtinTools, maxTokens, temperature, reasoningEffort, seed}
///                                              `content` is a text, or for a user message the parts of the HTTP API: {type:"text",text} and
///                                              {type:"image_url",image_url:{url:"data:..."}} of PNG or JPEG files, when the engine says `images`
///                                              answers with the loaded model; the text streams through
///                                              onGeneration, the result holds the statistics
///   timeline  {enabled}                        while enabled, the engine records the spans of each generation and its record in the history
///                                              carries `criticalPath`: what the engine waited for, by queue, and the segments
///                                              (lm.timeline). It holds no word of the request
///   modelReading {opened, position}            what the head of the model reads of a token after each layer, while modelCloud() is asked for:
///                                              {layers: [[{text, probability}]]}, the likeliest first; {gone: true} when its states are
///                                              no longer kept, {busy: true} when the engine cannot answer now. Between two tokens of a
///                                              generation when there is one
///   history   {includeText}                   the last requests (timeline, prompt tokens reused, cache samples, result), oldest first;
///                                              the conversations are left out unless includeText is true
///   exportHistory {includeText}                the same as JSON lines: {jsonl, count}. Memory only, never written to disk by LocalMind
///   benchmark {repository, level: "quick"|"thorough", configurations: [{id: value}], assignments: ["id=value"], reference, optimise, altering: [id]}
///                                              measures each configuration with a fixed set of prompts, after the reference one
///                                              (CPU, no multi-token prediction) unless reference is false; progress comes with
///                                              the telemetry ({benchmark: {repository, level, optimise, fraction, stage,
///                                              elapsedSeconds, expectedSeconds, live: {prompt, generation} (tokens per second of what
///                                              is being measured, as far as it is known), search (lm.optimise, Followed: what is
///                                              tried, what came out, the speeds and the scores of what is
///                                              kept)}}). The
///                                              loaded model is put away meanwhile and requests are refused. With optimise, the
///                                              fastest settings are searched and kept as `choice`, which later loads apply under
///                                              what they ask; `settings` then says which values come from it (`measured`).
///                                              `altering` names settings that change the answers, to measure them too: they come
///                                              back as `choice.offers` with their cost, and are never kept
///   benchmarkEstimate {same as benchmark}      {expectedSeconds, configurations}: what it would take, an estimate, nothing runs
///   cancelBenchmark
///   benchmarkResults {repository}              the kept results of a model, the oldest first, each with `stale`: why it no longer
///                                              applies ("machine", "driver", "model", "version", "prompts"); empty: it does
///                                              and `summary` (lm.score): the score, and the best configurations
///   clearHistory
///   stop                                       interrupts the generation in progress
///   builtinTools                               {enabled, directory, definitions}: the functions LocalMind can run; none
///                                              beyond the local machine. chat offers them to the model with builtinTools true
///   pendingTools                               {calls: [{requestId, callId, name, arguments}]} waiting for a decision
///   runTool    {callId}                        runs a call that waits, once, as the model wrote it
///   refuseTool {callId}                        never runs it; the result says the user refused
void call(const std::string& method, const std::string& arguments, std::function<void(const std::string& json)> done);

/// A request of the OpenAI-compatible HTTP API (/v1/...), as the server hands it over.
struct HttpRequest {
    std::string method, path, body;
    std::string host, origin, authorization;   // the Host, Origin and Authorization headers, empty when absent
    std::function<bool()> clientGone;   // true once the client has left: the generation stops
};

/// Answers a request of the HTTP API, blocking until the answer is complete. `begin(status, contentType)` is called
/// once, before the first byte; `write(bytes)` then sends the body piece by piece (a stream of server-sent events
/// writes as the model speaks) and returns false once the client is gone, which stops the generation.
void handleHttp(const HttpRequest& request, const std::function<void(int status, const std::string& contentType)>& begin, const std::function<bool(const std::string& bytes)>& write);

/// Loads a local model with these settings ("<id>=<value>"), as the interface does. Empty, or why it could not.
std::string load(const std::string& repository, const std::vector<std::string>& assignments);
/// One-shot variants for the command line (blocking).
std::string callNow(const std::string& method, const std::string& arguments);

/// A command-line flag that chooses a setting of lm.settings (docs/adr/0028).
struct SettingFlag {
    std::string name;    // "--threads"
    std::string id;      // "threads"
    std::string value;   // the value a switch stands for; empty: the flag takes one
    std::string help;
};
/// The flag of every setting, in the order of the list.
std::vector<SettingFlag> settingFlags();
/// Why an "id=value" assignment is not one; empty when it is.
std::string checkSetting(const std::string& assignment);

/// Command-line generation: loads a local model and answers one prompt, streaming the text to `out`.
struct RunOptions {
    std::string repository, prompt, system, reasoningEffort;
    std::vector<std::string> images;   // PNG or JPEG files shown with the prompt
    std::string recordRoutes;          // file the routed experts and the cache decisions are written to (lm.routes)
    std::string followRoutes;          // file of routes to follow in place of the router (docs/inference/routes.md)
    unsigned    maxTokens = 256;
    float       temperature = 1.0F;
    unsigned long long seed = 0;
    std::vector<std::string> settings;   // "id=value" assignments of lm.settings; what is not chosen is left to LocalMind
};
/// Replays the cache decisions of a recording of routes against the policy of this build: the counts and the differences as
/// JSON ({"error": ...} on failure). Needs no model and no start().
std::string replayRoutes(const std::string& file);
/// Command-line read benchmark (lm.readbench): replays expert reads through each read route.
struct ReadBenchmarkOptions {
    std::string              target;       // a weight file, a model directory or a local repository
    std::string              recording;    // routes to replay (--record-routes); empty: a synthetic pattern
    std::vector<std::string> routes;       // names; empty: all of them
    double                   gapSeconds = -1;   // pause before each burst; negative: those of the recording, else 10 ms
    unsigned                 bursts = 256, passes = 2, loadThreads = 0;
    bool                     keepAwake = true, verify = true;
    bool                     byPosition = false;   // the experts of a burst are asked in the order they lie in the files
};
/// The figures of each route as JSON ({"error": ...} on failure). A repository needs start(); a path does not.
std::string readBenchmark(const ReadBenchmarkOptions& options);

/// What an arena of experts left alone under memory pressure costs to use again, pageable and locked (lm.readbench), as
/// JSON; same targets and failures as readBenchmark.
std::string arenaPaging(const std::string& target, unsigned long long arenaMib = 1024, unsigned long long pressureMib = 1024);

/// What each weight file of the target and its volume offer to expert reads (lm.readcaps), with the read times by size
/// and number in flight on the largest one; same targets and failures as readBenchmark.
std::string readCapability(const std::string& target);

/// What other ways of scheduling expert reads could have done on a recording of routes (lm.readsched), as JSON
/// ({"error": ...} on failure). Needs no model and no start().
std::string scheduleRoutes(const std::string& file);

/// What each Vulkan adapter does of host memory given to it (VK_EXT_external_memory_host), compared with the staged upload,
/// as JSON ({"error": ...} without an adapter). Needs no model and no start().
std::string hostImport(unsigned long long arenaMib = 256);

/// Copies this much between the CUDA cards, in both directions, straight and through the host, as JSON.
std::string cudaCopies(unsigned long long mib = 256);

/// Returns the statistics of the run as JSON ({"error": ...} on failure). `out(text, reasoning)` gets each piece.
std::string run(const RunOptions& options, const std::function<void(const std::string& text, bool reasoning)>& out,
                const std::function<void(double fraction, const std::string& stage)>& progress = {});

/// Command-line benchmark: measures the chosen settings of a local model, after the reference configuration.
struct BenchmarkOptions {
    std::string              repository, level = "quick";
    std::vector<std::string> settings;    // "id=value"; none: what LocalMind would do
    bool                     reference = true;
    bool                     optimise  = false;   // search the fastest settings (lm.optimise); `settings` are then held fixed
    std::vector<std::string> altering;            // ids of settings that change the answers, measured at the end of the search and never kept
    // The paired protocol (docs/inference/mesures.md), when `against` is not empty or `traceOverhead`: `settings` are the
    // first arm, the same changed by `against` the second.
    std::vector<std::string> against;
    bool                     traceOverhead = false;   // the second arm records its spans
    bool                     withImage = false, fixedRoutes = false;
    unsigned                 pairs     = 10;
    // The quality gates (docs/inference/qualite.md): a workload file, over which what the two arms compute is compared.
    std::string              quality;
    std::vector<std::string> prompts;   // names; empty: all of them
    bool                     noTasks = false;
    std::string              answers;   // those of other engines, judged by `settings` instead of a comparison
};
/// Returns the measurements as JSON ({"error": ...} on failure); blocks until they are done or `cancelled` says so.
std::string benchmark(const BenchmarkOptions& options, const std::function<void(double fraction, const std::string& stage)>& progress = {},
                      const std::function<bool()>& cancelled = {});

const char* version();

}   // namespace lm::api
