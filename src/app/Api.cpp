// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — app
// Role: Application services: the one unit that joins the modules of the core to header-based callers.
// Thread: worker pool, telemetry thread and a thread that serves the engine; engineMutex keeps loading and generation apart | Alloc: heap
// LLM: Keep the JSON contract in sync with ui/app.js and Main.cpp; the OpenAI rules live in lm.openai, this file only carries them over HTTP

#include "Api.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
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
#include <utility>
#include <vector>

import lm.bench;
import lm.timeline;
import lm.engine;
import lm.cuda;
import lm.d3d12;
import lm.hip;
import lm.metal;
import lm.hub;
import lm.compute;
import lm.hw;
import lm.image;
import lm.insight;
import lm.json;
import lm.model;
import lm.openai;
import lm.optimise;
import lm.plan;
import lm.profile;
import lm.quality;
import lm.routes;
import lm.readbench;
import lm.readcaps;
import lm.readsched;
import lm.io;
import lm.records;
import lm.score;
import lm.settings;
import lm.suggest;
import lm.tokenizer;
import lm.tools;
import lm.trace;
import lm.util;

namespace lm::api {

namespace {

    /// What the head reads of a token after each layer, asked while a generation may hold the engine.
    struct Reading {
        std::uint64_t opened = 0, position = 0;
        bool          done   = false;   // guarded by the mutex of the services, as the answer
        Json          answer;
    };

    /// A request on its way to the engine. The thread that asked owns it and waits; the one that serves does the rest.
    struct Order {
        engine::Engine::Request     request;
        std::function<void()>       check;    // what may refuse it, before it is answered: throws
        std::function<void(bool)>   seat;     // it is being answered, alone or beside others
        std::function<void()>       leave;    // it no longer is
        std::function<void()>       start;    // the client may be told that the answer begins
        std::mutex                  mutex;    // start() and the client are for one thread at a time
        bool                        held = false, done = false;   // guarded by the mutex of the services. While held, it is the serving thread's and stays in the queue
        std::optional<std::uint64_t> checkedFor;   // the engine check() was asked for, the serving thread's
        std::atomic<bool>           seated = false;
        std::atomic<std::uint64_t>  stops  = 0;   // the count when it was let in
        engine::Stats               stats;
        std::exception_ptr          failure;   // may be set while it is answered, which stops it
    };

    struct Services {
        hw::Inventory                 inventory;
        std::unique_ptr<hw::Sampler>  sampler;
        std::unique_ptr<hub::Hub>     hub;
        std::mutex                    mutex;   // guards everything below
        hw::Sample                    lastSample;
        Json                          memoryBench, gpuBench, diskBench, expertBench;
        std::map<int, std::uint64_t>  reserved;   // by Vulkan index, of the adapters whose budget nothing tells; set at start
        std::string                   benchStage;
        double                        benchFraction = -1;   // < 0: no probe running
        std::function<void(const std::string&)> sink, generationSink;
        trace::History                history;   // the last requests, in memory only (docs/adr/0008)
        std::optional<tools::Builtins> builtins;   // set once at start; none beyond the local machine (docs/adr/0012)
        tools::Approvals               approvals;  // the calls of the interface that wait for the user

        // Engine: one model. A thread of its own holds it while it answers requests, several together where the engine can (docs/adr/0199).
        std::mutex                      engineMutex;        // held while loading or generating
        std::deque<Order*>              orders;             // that wait, guarded by `mutex`
        std::condition_variable         ordered, orderDone;
        int                             engineReserved = 0;   // threads that want the engine for themselves, guarded by `mutex`: the requests that wait let them pass
        int                             answering = 0;          // requests being answered, guarded by `mutex`
        int                             interfaceRequests = 0;  // those of the interface, waiting or being answered, guarded by `mutex`
        std::thread                     server;
        // What the engine computes, while a view of the interface asks for it. Declared before the engine, which writes in it.
        insight::Probe                  probe;
        std::atomic<double>             probeUntil{0};      // the view counts as gone after that, in util::seconds()
        std::atomic<bool>               probed{false};      // the loaded engine fills the probe; written with engineMutex held
        std::atomic<bool>               probeRefused{false};   // the loaded engine cannot
        double                          statesUntil = 0;    // as probeUntil, for the hidden states; guarded by `mutex`
        std::vector<std::shared_ptr<Reading>> readings;     // those a view waits for, guarded by `mutex`
        std::atomic<bool>               readingWanted{false};
        std::condition_variable         readingDone;
        std::unique_ptr<engine::Engine> engine;
        std::string                     engineRepository;   // guarded by `mutex`
        // A copy of the tokenizer and the context window of the loaded model, to refuse a prompt that is too long before a request
        // queues for its turn (the engine itself is busy then). Guarded by `mutex`.
        std::shared_ptr<const Tokenizer> promptTokenizer;
        std::uint64_t                    promptWindow = 0;
        std::string                     engineStage;        // loading stage, guarded by `mutex`
        double                          engineFraction = -1;
        std::atomic<std::uint64_t>      stops{0}, stopsOfInterface{0};   // a request stops when the count is no longer the one it began with
        std::atomic<bool>               tracing{false};   // the next generations record the spans of the engine
        // A benchmark owns the engine slot while it runs: the model in memory is put away, and requests are refused.
        std::atomic<bool>               benchmarking{false};
        std::atomic<bool>               stopBenchmark{false};
        Json                            benchmarkState;      // {repository, fraction, stage, expectedSeconds} while one runs, guarded by `mutex`
        std::string                     mockTokenizer;       // set once at start
        bool                            opensOnBenchmark = false;   // the same
        std::atomic<int>                engineWanted{0};   // requests waiting for engineMutex: the warm-up gives way to them
        std::uint64_t                   engineEpoch = 0;   // which engine is loaded, guarded by engineMutex
        engine::Stats                   liveStats;           // guarded by `mutex`
        Json                            engineDescription;   // guarded by `mutex`
        settings::Values                engineAsked;         // the settings the load request named, guarded by `mutex`
        settings::Values                engineLoaded;        // what it was loaded with, to tell what waits for a reload, guarded by `mutex`
        settings::Values                engineValues;        // the settings chosen for the loaded engine, guarded by `mutex`
        Json                            engineSettings;      // those it runs with, guarded by `mutex`
        Json                            engineMeasured;      // the measured choice it was loaded with, null without one, guarded by `mutex`
        plan::Request                   engineRequest;       // what its placement was asked, guarded by `mutex`
        double                          liveTokensPerSecond = 0;

        std::string                       apiToken;       // set once at start
        bool                              remote = false;

        std::vector<std::thread>          workers;
        std::thread                       telemetry;
        std::thread                       warmer;          // fills the expert caches, off the pool the calls run on
        std::uint64_t                     warmEpoch = 0;   // the engine it has to warm up, guarded by `mutex`; 0: none
        std::deque<std::function<void()>> queue;
        std::condition_variable           wake;
        // The queue has its own: a notify_one() on `wake` could wake the telemetry or the warm-up instead of a worker.
        std::condition_variable           queued;
        bool                              stopping = false;
        std::atomic<bool>                 shuttingDown{false};   // set by stop(): requests of the API leave
        int                               httpActive = 0;        // requests of the API in flight, guarded by `mutex`
        std::condition_variable           httpIdle;

        std::filesystem::path benchFile() const { return util::dataDirectory() / "benchmarks.json"; }

        /// Vulkan index of the adapter the planner computes on when no model says otherwise, or -1.
        int defaultGpu() { return machine().vulkanIndex; }

        /// The ways to compute on this machine (lm.plan), the default one first.
        std::vector<plan::Machine> machines(bool atRest = false) {
            const std::scoped_lock lock(mutex);
            auto                   found = plan::candidates(inventory, atRest ? suggest::atRest(inventory, lastSample) : lastSample, memoryBench, gpuBench, diskBench, expertBench);
            // A card whose free memory nothing tells counts for what a reservation obtained at start.
            for (auto& m : found)
                if (const auto known = reserved.find(m.vulkanIndex); !m.vramKnown && known != reserved.end()) m.vramBytes = std::min(m.vramBytes, known->second);
            return found;
        }
        plan::Machine machine() { return machines().front(); }

        /// The machine computing on the adapter of that Vulkan index of this session, or on the processor alone when
        /// negative. An index that no candidate has (a rasteriser named by hand) is planned as the default one.
        plan::Machine machineOn(int gpu) {
            const auto found = machines();
            if (gpu < 0) return found.back();
            const auto        catalogue = hw::catalogue(inventory);
            const auto* const named     = hw::byVulkanIndex(catalogue, gpu);
            for (const auto& m : found)
                if (named != nullptr && m.accelerator == named->id) return m;
            return found.front();
        }
    };

    std::unique_ptr<Services> services;

    std::filesystem::path profilePath(const std::string& repository) {
        return profile::pathOf(util::dataDirectory(), repository);
    }

    /// Says that a request waits for the engine, for as long as it lives.
    struct Wanted {
        explicit Wanted(Services& s) : count(s.engineWanted) { ++count; }
        ~Wanted() { --count; }
        Wanted(const Wanted&)            = delete;
        Wanted& operator=(const Wanted&) = delete;
        std::atomic<int>& count;
    };

    /// Holds the engine for something else than an answer: the requests being answered end first, or stop when `stopping`; those that wait come after.
    class EngineAlone {
    public:
        explicit EngineAlone(Services& s, bool stopping = false) : services(s) {
            {
                const std::scoped_lock lock(s.mutex);   // at once: no request is let in between that would not stop
                ++s.engineReserved;
                if (stopping) ++s.stops;
            }
            s.engineMutex.lock();
        }
        ~EngineAlone() {
            services.engineMutex.unlock();
            {
                const std::scoped_lock lock(services.mutex);
                --services.engineReserved;
            }
            services.ordered.notify_all();
        }
        EngineAlone(const EngineAlone&)            = delete;
        EngineAlone& operator=(const EngineAlone&) = delete;

    private:
        Services& services;
    };

    /// Fills the expert caches of the engine of that epoch from its profile, a few experts at a time while no request wants
    /// the engine.
    void warmUp(Services& s, std::uint64_t epoch) {
        while (!s.shuttingDown) {
            if (s.engineWanted == 0) {
                const std::scoped_lock engineLock(s.engineMutex);
                if (s.engineEpoch != epoch || !s.engine) return;
                try {
                    if (!s.engine->warm(32)) return;
                }
                catch (const std::exception& e) {
                    std::fprintf(stderr, "LocalMind: the expert caches could not be filled: %s\n", e.what());
                    return;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(s.engineWanted == 0 ? 1 : 20));
        }
    }

    void warmLoop(Services& s) {
        while (true) {
            std::uint64_t epoch = 0;
            {
                std::unique_lock lock(s.mutex);
                s.wake.wait(lock, [&] { return s.stopping || s.warmEpoch != 0; });
                if (s.stopping) return;
                epoch = std::exchange(s.warmEpoch, 0);
            }
            warmUp(s, epoch);
        }
    }

    /// Adds what the loaded model selected to its saved profile; called once, before the engine goes. `engineMutex` held.
    void saveProfile(Services& s) {
        std::string repository;
        {
            const std::scoped_lock lock(s.mutex);
            repository = s.engineRepository;
        }
        if (s.engine && !repository.empty()) profile::record(profilePath(repository), s.engine->expertUsage());
    }

    /// The request with the hit rates measured on this model, when a profile of it was saved.
    plan::Request profiled(const model::ModelInfo& info, plan::Request request) {
        if (const auto saved = profile::load(profilePath(info.repository))) request.expertShare = saved->cumulativeShare();
        return request;
    }

    Json benchmarksJson(Services& s) {
        const std::scoped_lock lock(s.mutex);
        return Json::object().set("memory", s.memoryBench).set("gpu", s.gpuBench).set("disk", s.diskBench).set("experts", s.expertBench);
    }

    plan::Request requestFrom(const Json& arguments) {
        plan::Request request;
        if (arguments["contextTokens"].isNumber()) request.contextTokens = static_cast<std::uint64_t>(std::max<std::int64_t>(1024, arguments["contextTokens"].asInt()));
        request.drafter = arguments["drafter"].asBool(true);
        request.vision  = arguments["vision"].asBool(false);
        request.trainedQuantization = arguments["trainedQuantization"].asBool(true);
        return request;
    }

    /// The plan for the way the engine will compute: on the adapter `gpu`, or on the CPU alone when negative.
    plan::Plan planFor(Services& s, const model::ModelInfo& info, const plan::Request& request, int gpu) {
        return plan::place(info, s.machineOn(gpu), profiled(info, request));
    }

    /// The Vulkan index of the adapter the planner computes this model on, or -1.
    int gpuFor(Services& s, const model::ModelInfo& info, const plan::Request& request) {
        const auto machines = s.machines();
        return machines[plan::choose(info, machines, profiled(info, request)).selected].vulkanIndex;
    }

    /// The memory of the expert arena: while every routed expert fits in memory, what the device reads them in, if anything; else what the plan
    /// leaves for them.
    std::uint64_t arenaOf(const plan::Plan& plan, const model::ModelInfo& info) {
        if (plan.deviceArenaBytes > 0) return plan.deviceArenaBytes;
        if (plan.expertsSsd == 0 || info.architecture.family == model::Family::mistralMixture) return 0;   // its engine reads the mapped files
        return std::max<std::uint64_t>(std::uint64_t{plan.expertsRam} * info.weights.bytesPerExpert, 1);
    }

    /// What the engine may take of a unified memory: what the plan found available, less what stays on the host (the
    /// embedding table when the plan counts it, and the expert arena). The result never exceeds a limit the caller gave the plan. 0, no cap, on the CPU alone and on an adapter with a memory of its own.
    std::uint64_t deviceLimit(Services& s, const model::ModelInfo& info, const plan::Plan& placement, int gpu, std::uint64_t arenaBytes) {
        if (gpu < 0 || !s.machineOn(gpu).unified) return 0;
        // And what the plan charges to the pool that the engine does not count against its own budget.
        // The attention cache of a mixture read by the dense engine is on the host, and its experts would take the room of it.
        const bool          mixture = info.architecture.family == model::Family::mistralMixture;
        const std::uint64_t host    = (mixture ? plan::reservedOnHost(placement, info) : (placement.embeddingsHeld ? info.weights.embeddingBytes : 0) + arenaBytes) + compute::transferBytes;
        const std::uint64_t pool = placement.ramBudget > host ? placement.ramBudget - host : 1;   // 1: nothing fits, which 0 would not say
        return std::min(pool, std::max<std::uint64_t>(placement.vramBudget, 1));   // vramBudget holds the caller's limit
    }

    /// An arena of `gib` GiB.
    std::uint64_t arenaOfGiB(double gib) {
        return gib > 0 ? static_cast<std::uint64_t>(std::min(gib, 1.0e6) * static_cast<double>(std::uint64_t{1} << 30)) : 0;
    }

    /// What a model is loaded with: the choices, then what the planner says of the machine for the rest, the adapter
    /// included when no setting names one.
    engine::LoadOptions loadOptions(Services& s, const model::ModelInfo& info, const settings::Values& values, plan::Request request) {
        engine::LoadOptions options;
        plan::apply(values, request);
        options.gpu        = gpuFor(s, info, request);
        options.wholeTrunk = settings::defaultWholeTrunk;
        options.sixBitTrunk.reset();   // as the device allows (docs/adr/0175)
        engine::apply(values, options);
        const auto placement = planFor(s, info, request, options.gpu);
        if (!values.get("deviceApi").isString()) options.deviceApi = compute::preferredApi(options.gpu, placement.drafter);
        if (options.gpu >= 0) options.deviceHostBytes = s.machineOn(options.gpu).sharedBytes;
        // An adapter nobody named and that has no room at all is not opened.
        if (placement.deviceUnusable && !values.has("device")) options.gpu = -1;
        if (const auto v = values.get("mtp"); !v.isString() || v.str() == "auto") options.drafter = placement.drafter;
        if (const auto saved = profile::load(profilePath(info.repository))) options.expertProfile = saved->weight;
        if (!values.has("expertRamGiB")) {
            const bool forDevice         = placement.deviceArenaBytes > 0;
            const bool usable            = !forDevice || (options.missingExperts != engine::MissingExperts::processor && !options.integerExperts && options.gpu >= 0);
            options.expertArenaBytes     = usable ? arenaOf(placement, info) : 0;
            options.expertArenaForDevice = forDevice && usable;
        }
        // Beside a card the drafter only pays with whole programs and an arena of every expert (docs/adr/0122), which the settings may refuse.
        const bool readsAll = options.devicePrograms && options.missingExperts != engine::MissingExperts::processor && !options.integerExperts &&
                              options.expertArenaBytes > 0;   // the plan knows whether it is large enough
        if (const auto v = values.get("mtp"); options.gpu >= 0 && (!v.isString() || v.str() == "auto")) {
            options.drafter          = options.drafter && readsAll;
            options.drafterIfInPlace = true;   // the engine may still find that the device cannot read there, or that the processor is faster
        }
        options.vramLimitBytes = deviceLimit(s, info, placement, options.gpu, options.expertArenaBytes);
        return options;
    }

    /// The version of the runtime of an API beside Vulkan, opened when it was not; empty when there is none, or none that says.
    std::string runtimeVersion(const std::string& api) { return api == "hip" ? hip::runtime().version : api == "cuda" ? cuda::runtime().version : std::string(); }

    /// The choice of the last search on this model that still applies to this machine, with its date; null when there is none.
    Json measuredChoice(Services& s, const model::ModelInfo& info) {
        const auto kept = records::load(records::pathOf(util::dataDirectory(), info.repository));
        auto       now  = records::context(s.inventory, info, version(), bench::promptSet);
        now.set("runtimes", records::runtimesOf(kept, runtimeVersion));
        for (auto record = kept.rbegin(); record != kept.rend(); ++record)
            if (const auto& choice = (*record)["result"]["choice"]; !choice.isNull() && records::stale((*record)["context"], now).empty())
                return Json(choice).set("date", (*record)["date"]);
        return {};
    }

    /// What a load uses of the measured choice, what was asked winning over it, and which measurement it came from.
    std::pair<settings::Values, Json> withMeasured(Services& s, const model::ModelInfo& info, const settings::Values& asked) {
        const Json measured = measuredChoice(s, info);
        bool       used     = false;
        auto       values   = optimise::applied(measured, asked, &used);
        return {std::move(values), used ? measured : Json()};
    }

    /// A benchmark owns the engine while it runs.
    void refuseWhileBenchmarking(const Services& s) {
        if (s.benchmarking) throw std::runtime_error("a benchmark is running: cancel it first");
    }

    std::filesystem::path manualPath(const std::string& repository) { return records::manualPathOf(util::dataDirectory(), repository); }

    /// What a load is asked: the settings chosen by hand for the model, under those of this request.
    settings::Values askedOf(const std::string& repository, const settings::Values& explicitly) {
        auto asked = records::loadManual(manualPath(repository));
        asked.merge(explicitly);
        return asked;
    }

    /// The settings a `load` asks for: the arguments that predate the list, then its `settings`, which win.
    settings::Values valuesFrom(const Json& arguments) {
        settings::Values values;
        if (arguments["gpu"].isNumber()) values.set("device", arguments["gpu"].asInt() < 0 ? Json("cpu") : arguments["gpu"]);
        if (arguments["contextTokens"].isNumber()) values.set("contextTokens", std::clamp<std::int64_t>(arguments["contextTokens"].asInt(), 1024, 1048576));
        if (arguments["drafter"].isBool()) values.set("mtp", arguments["drafter"].asBool() ? "on" : "off");
        if (arguments["trainedQuantization"].isBool()) values.set("fp8Emulation", arguments["trainedQuantization"]);
        if (arguments["integerExperts"].isBool()) values.set("integerExperts", arguments["integerExperts"]);
        if (arguments["prefetch"].isBool()) values.set("prefetch", arguments["prefetch"]);
        if (arguments["expertArenaGiB"].isNumber()) values.set("expertRamGiB", std::clamp(arguments["expertArenaGiB"].asNumber(), 0.0, 1.0e6));
        values.merge(arguments["settings"]);
        return values;
    }

    Json describeModel(Services& s, const model::ModelInfo& info, const plan::Request& request, bool withPresets) {
        const auto machines = s.machines();
        const auto measured = profiled(info, request);
        const auto choice   = plan::choose(info, machines, measured);
        auto       chosen   = choice.plans[choice.selected];
        // What cannot compute is said, rather than left out without a word.
        for (const auto& a : hw::catalogue(s.inventory).accelerators)
            if (!a.unavailable.empty()) chosen.notes.push_back(a.name + " n'est pas utilisé : " + a.unavailable + ".");
        Json out = Json::object();
        out.set("info", model::toJson(info));
        out.set("machine", plan::toJson(machines[choice.selected]));
        out.set("plan", plan::toJson(chosen));
        Json considered = Json::array();
        for (std::size_t i = 0; i < machines.size(); ++i)
            considered.push(Json::object()
                                .set("accelerator", machines[i].accelerator)
                                .set("name", machines[i].hasGpu ? machines[i].gpuName : std::string("CPU"))
                                .set("vulkanIndex", machines[i].vulkanIndex)
                                .set("fits", choice.plans[i].fits)
                                .set("tokensPerSecond", choice.plans[i].tokensPerSecond)
                                .set("vramBytes", choice.plans[i].vramBytes)
                                .set("ramBytes", choice.plans[i].ramBytes)
                                .set("selected", i == choice.selected));
        out.set("candidates", std::move(considered));
        if (withPresets) {
            Json presets = Json::array();
            for (const auto& preset : plan::presets()) {
                model::ModelInfo remote = info;
                remote.complete         = true;   // disk space of a reference machine is not this machine's
                presets.push(Json::object().set("machine", plan::toJson(preset)).set("plan", plan::toJson(plan::place(remote, preset, measured))));
            }
            out.set("presets", std::move(presets));
        }
        return out;
    }

    /// The models proposed for this machine (lm.suggest). The hub is asked for what each weighs, several at a time; what it does not answer is counted.
    Json suggestModels(Services& s, const plan::Request& request) {
        std::vector<suggest::Option> wanted;
        for (std::size_t title = 0; title < suggest::shelf().size(); ++title) {
            const auto& quantisations = suggest::shelf()[title].quantisations;
            if (quantisations.empty()) wanted.push_back({.title = title});
            for (const auto& q : quantisations) wanted.push_back({.title = title, .quantisation = std::string(q)});
        }
        const auto               machines = s.machines(true);
        const auto               here     = s.hub->localModels();   // read once: each look reads every model of the disk
        std::vector<char>        known(wanted.size(), 0);   // not vector<bool>: each worker writes its own
        std::atomic<std::size_t> next{0};
        const auto               work = [&] {
            for (std::size_t i = next++; i < wanted.size(); i = next++) {
                auto& option = wanted[i];
                try {
                    const auto       repository = suggest::nameOf(suggest::shelf()[option.title], option.quantisation);
                    const auto       copy       = std::ranges::find_if(here, [&](const model::ModelInfo& m) { return m.complete && hub::sameModel(m.repository, repository); });
                    option.local                = copy != here.end();
                    const auto info             = option.local ? *copy : s.hub->remoteInfo(repository);
                    if (!info.architecture.engineSupported) continue;
                    option.downloadBytes = info.downloadBytes;
                    const auto choice    = plan::choose(info, machines, profiled(info, request));
                    option.plan          = choice.plans[choice.selected];
                    known[i]             = 1;
                }
                catch (const std::exception&) {   // not found, gated, or no network
                }
            }
        };
        {
            std::vector<std::thread> others;
            try {
                for (int i = 0; i < 7; ++i) others.emplace_back(work);
            }
            catch (const std::system_error&) {   // those that started do
            }
            work();
            for (auto& o : others) o.join();
        }
        std::vector<suggest::Option> options;
        for (std::size_t i = 0; i < wanted.size(); ++i)
            if (known[i]) options.push_back(std::move(wanted[i]));
        const auto missing = wanted.size() - options.size();
        return Json::object().set("models", suggest::rank(options)).set("missing", missing);
    }

    /// The memory domain of an accelerator of the catalogue.
    std::string domainOf(const Services& s, const std::string& accelerator) {
        const auto        catalogue = hw::catalogue(s.inventory);
        const auto* const found     = hw::byId(catalogue, accelerator);
        return found != nullptr ? found->domain : accelerator;
    }

    Json runBenchmarks(Services& s) {
        const auto progress = [&](double base, double span) {
            return [&s, base, span](double fraction, const std::string& stage) {
                const std::scoped_lock lock(s.mutex);
                s.benchFraction = base + span * fraction;
                s.benchStage    = stage;
            };
        };
        const auto memory = hw::toJson(hw::benchMemory(s.inventory, progress(0.0, 0.25)));
        // The storage that matters is the one holding the models: read a weight file when there is one.
        std::string target = s.hub->modelsDirectory();
        for (const auto& local : s.hub->localModels())
            if (!local.shards.empty()) {
                std::error_code ec;
                std::string     largest;
                std::uintmax_t  size = 0;
                for (const auto& shard : local.shards)
                    if (const auto n = std::filesystem::file_size(shard, ec); !ec && n > size) size = n, largest = shard;
                if (size > (std::uintmax_t{1} << 30)) {
                    target = largest;
                    break;
                }
            }
        // Every card is measured, the chosen one first: a route between two cards is made of the links of both. The
        // throughputs are those of the chosen one.
        Json                         gpu;
        std::vector<hw::DirectedLink> links;
        const auto                   machines = s.machines();
        const auto                   loads    = hw::backgroundLoads(s.inventory, target);
        const auto                   cards    = static_cast<double>(std::ranges::count_if(machines, [](const plan::Machine& m) { return m.vulkanIndex >= 0; }));
        double                       done     = 0;
        for (const auto& machine : machines) {
            if (machine.vulkanIndex < 0) continue;
            auto       beside    = loads;
            beside.push_back(compute::deviceLoad(machine.vulkanIndex));
            auto       transfers = hw::benchGpuTransfer(machine.vulkanIndex, progress(0.25 + 0.25 * done++ / cards, 0.25 / cards), beside);
            const auto domain    = domainOf(s, machine.accelerator);
            // An adapter on the memory of the processor has no link: its copies stay there.
            if (domain != "host")
                for (auto& link : transfers.links) {   // the probe knows the adapter by its queue, the catalogue by its domain
                    if (link.from.empty()) link.from = domain;
                    if (link.to.empty()) link.to = domain;
                    links.push_back(std::move(link));
                }
            if (gpu.isObject()) continue;
            gpu = hw::toJson(transfers);
            gpu.set("accelerator", machine.accelerator).set("name", machine.gpuName);   // what the figures are those of
        }
        if (gpu.isObject()) gpu.set("links", hw::toJson(links));
        const auto disk    = hw::toJson(hw::benchDisk(target, std::uint64_t{4} << 30, progress(0.5, 0.4)));
        const auto experts = hw::toJson(hw::benchExperts(progress(0.9, 0.1)));
        {
            const std::scoped_lock lock(s.mutex);
            s.memoryBench   = memory;
            s.gpuBench      = gpu;
            s.diskBench     = disk;
            s.expertBench   = experts;
            s.benchFraction = -1;
            s.benchStage.clear();
        }
        const auto all = benchmarksJson(s);
        std::ofstream(s.benchFile(), std::ios::trunc) << all.dump();
        return all;
    }

    std::string repositoryName(Services& s) {
        const std::scoped_lock lock(s.mutex);
        return s.engineRepository;
    }

    /// Every setting, with why it cannot act on this machine with this model, and what the loaded engine runs with.
    /// What the machine and a model can do, for the list of settings.
    settings::Context contextOf(Services& s, const model::ModelInfo* info) {
        settings::Context context;
        for (const auto& g : s.inventory.gpus) context.gpu = context.gpu || g.vulkanIndex >= 0;
        context.hip     = hip::built();
        context.metal   = metal::built();
        context.cuda    = cuda::built();
        context.d3d12   = d3d12::hasKernels();
        context.adapter = s.defaultGpu();
        context.hidesEngines = [](int adapter) { return hw::hidesCopyEngines(adapter); };
        context.cores   = s.inventory.cpu.physicalCores;
        context.threads = s.inventory.cpu.logicalCores;
        if (info) {
            context.placed  = info->architecture.family == model::Family::mistralMixture;
            context.experts = info->architecture.moeLayers > 0 && !context.placed;
            context.drafter = info->architecture.drafter;
        }
        return context;
    }

    /// The list of settings of a model: for each what it is, whether it was chosen by hand, the value in use (of the loaded
    /// engine, else what a load would take), what the last search measured of it, and whether it waits for a reload.
    Json settingsJson(Services& s, const Json& arguments) {
        std::string repository = arguments["repository"].asString();
        if (repository.empty()) repository = repositoryName(s);
        model::ModelInfo info;
        const bool       local   = !repository.empty() && s.hub->findLocal(repository, info);
        const auto       context = contextOf(s, local ? &info : nullptr);

        settings::Values chosen, loadedWith, named;
        Json             inUse, measuredInUse;
        bool             loaded = false;
        {
            const std::scoped_lock lock(s.mutex);
            loaded = s.engine && s.engineRepository == repository;
            if (loaded) {
                chosen        = s.engineValues;
                loadedWith    = s.engineLoaded;
                named         = s.engineAsked;
                inUse         = s.engineSettings;
                measuredInUse = s.engineMeasured;
            }
        }
        const auto manual             = repository.empty() ? settings::Values{} : records::loadManual(manualPath(repository));
        const auto asked              = repository.empty() ? settings::Values{} : askedOf(repository, named);
        auto [next, measured]         = local ? withMeasured(s, info, asked) : std::pair<settings::Values, Json>(asked, Json());
        const Json search             = local ? measuredChoice(s, info) : Json();
        Json       memory             = Json::object();
        Json       warnings           = Json::array();
        if (local) {
            plan::Request request;
            const auto    options = loadOptions(s, info, next, request);
            if (!loaded) inUse = engine::inUse(options), chosen = next, measuredInUse = measured;
            plan::apply(next, request);
            const auto placement = planFor(s, info, request, options.gpu);
            memory.set("fits", placement.fits).set("vramBytes", placement.vramBytes).set("ramBytes", placement.ramBytes).set("tokensPerSecond", placement.tokensPerSecond);
            if (!placement.fits)
                for (const auto& note : placement.notes) warnings.push(note);
            const double gib       = static_cast<double>(std::uint64_t{1} << 30);
            const auto   catalogue = hw::catalogue(s.inventory);
            if (const auto device = next.get("device"); device.isNumber() && device.asInt() >= 0) {
                const auto* named = hw::byVulkanIndex(catalogue, static_cast<int>(device.asInt()));
                if (named == nullptr) warnings.push("Aucun adaptateur Vulkan n'a l'indice " + std::to_string(device.asInt()) + " dans cette session.");
                else if (!named->unavailable.empty()) warnings.push(named->name + " : " + named->unavailable + ".");
            }
            for (const auto& g : s.inventory.gpus)
                if (g.vulkanIndex == options.gpu && g.vramTotalBytes > 0 && next.get("vramGiB").asNumber(0) * gib > static_cast<double>(g.vramTotalBytes))
                    warnings.push("La mémoire de GPU demandée dépasse celle de " + g.name + ".");
            if (next.get("expertRamGiB").asNumber(0) * gib > static_cast<double>(s.inventory.memory.totalBytes))
                warnings.push("La mémoire demandée pour les experts dépasse celle de la machine.");
        }

        Json list = Json::array();
        for (const auto& setting : settings::all()) {
            const std::string id(setting.id);
            const Json        value = chosen.has(id) ? chosen.get(id) : inUse.contains(id) ? inUse[id] : setting.fallback;
            const bool        waits = loaded && setting.reload && next.get(id).dump() != loadedWith.get(id).dump();
            list.push(settings::toJson(setting)
                          .set("unavailable", settings::unavailable(setting, context, next))
                          .set("manual", manual.get(id))
                          .set("value", value)
                          .set("source", named.has(id) ? "request" : manual.has(id) ? "manual" : measuredInUse["values"].contains(id) ? "measured" : "automatic")
                          .set("why", search["why"][id])
                          .set("effects", search["effects"][id])
                          .set("unmeasured", search["unmeasured"][id])
                          .set("pendingReload", waits));
        }
        Json devices = Json::array();
        for (const auto& g : s.inventory.gpus)
            if (g.vulkanIndex >= 0) devices.push(Json::object().set("index", g.vulkanIndex).set("name", g.name));
        return Json::object()
            .set("repository", repository)
            .set("loaded", loaded)
            .set("settings", std::move(list))
            .set("chosen", chosen.toJson())
            .set("inUse", inUse)
            .set("measured", measuredInUse)
            .set("measuredOn", search["date"])
            .set("devices", std::move(devices))
            .set("memory", std::move(memory))
            .set("warnings", std::move(warnings));
    }

    /// Keeps a setting chosen by hand for a model ({id, value}; "auto" or null goes back to automatic, {reset: true} for all
    /// of them). Those that act without a load are applied to the loaded engine at once.
    Json chooseSetting(Services& s, const Json& arguments) {
        const auto       repository = arguments["repository"].asString();
        model::ModelInfo info;
        if (!s.hub->findLocal(repository, info)) throw std::runtime_error(repository + " is not on this machine");
        const EngineAlone engineLock(s);
        refuseWhileBenchmarking(s);
        auto manual = records::loadManual(manualPath(repository));
        if (arguments["reset"].asBool(false)) manual = {};
        else if (!arguments["values"].isNull()) {
            if (!arguments["values"].isObject()) throw std::invalid_argument("values takes an object, {id: value}");
            manual = {};
            manual.merge(arguments["values"]);
            if (const auto why = settings::refusal(manual, contextOf(s, &info)); !why.empty()) throw std::runtime_error(why);
        }
        else {
            std::string id = arguments["id"].asString();
            if (const auto assignment = arguments["assignment"].asString(); !assignment.empty()) {
                settings::Values one;
                one.parse(assignment);
                id = assignment.substr(0, assignment.find('='));
                manual.set(id, one.get(id));
            }
            else {
                if (!settings::find(id)) throw std::invalid_argument("unknown setting " + id);
                manual.set(id, arguments["value"]);
            }
            if (manual.has(id))
                if (const auto why = settings::unavailable(*settings::find(id), contextOf(s, &info), manual); !why.empty()) throw std::runtime_error(why);
        }
        if (!records::saveManual(manualPath(repository), manual)) throw std::runtime_error("the setting could not be saved");

        std::unique_lock lock(s.mutex);
        if (s.engine && s.engineRepository == repository) {
            auto asked = manual;
            asked.merge(s.engineAsked);
            lock.unlock();
            const auto now = withMeasured(s, info, asked);
            lock.lock();
            auto values = s.engineValues;
            for (const auto& setting : settings::all())
                if (!setting.reload) values.set(std::string(setting.id), now.first.get(std::string(setting.id)));
            const auto threads = values.get("threads").asInt(0);
            const auto chunk   = values.get("promptChunk").asInt(static_cast<std::int64_t>(settings::defaultPromptChunk));
            s.engine->setThreads(static_cast<unsigned>(threads));
            s.engine->setPromptChunk(static_cast<std::size_t>(chunk));
            s.engineSettings.set("threads", threads).set("promptChunk", chunk);
            s.engineValues   = std::move(values);
            s.engineMeasured = now.second;
        }
        lock.unlock();
        return settingsJson(s, arguments);
    }

    /// Keeps the request in the history: a request that has a name (the panels follow it by that name) and has reached the model.
    void remember(Services& s, const trace::Recorder& recorder, const engine::Stats& stats) {
        if (recorder.requestId().empty() || (recorder.generatedTokens() == 0 && stats.stopReason.empty())) return;
        s.history.add(recorder.record(stats, false), recorder.record(stats, true));
    }

    /// Gives the engine the probe while a view asks for what it computes, and takes it back once none does: it costs a little of the
    /// speed. `engineMutex` held, before a generation.
    void followModel(Services& s) {
        const bool wanted = util::seconds() < s.probeUntil && !s.probeRefused;
        if (wanted == s.probed) return;
        try {
            s.engine->setProbe(wanted ? &s.probe : nullptr);
            s.probed = wanted;
        }
        catch (const std::runtime_error&) {   // an engine without this view answers all the same
            s.probeRefused = true;
        }
    }

    /// The text of a token as JSON can carry it: a token may hold a part of a character, whose bytes are then shown as U+FFFD.
    std::string shownText(std::string_view text) {
        std::string out;
        for (std::size_t at = 0; at < text.size();) {
            const auto length = tools::utf8Length(text, at);
            if (length == 0) out += "\xEF\xBF\xBD";
            else out += text.substr(at, length);
            at += std::max<std::size_t>(length, 1);
        }
        return out;
    }

    /// `engineMutex` held, or called by the generation that holds it, between two tokens.
    Json readToken(Services& s, std::uint64_t opened, std::uint64_t position) {
        constexpr std::size_t guesses = 5;
        const auto            states  = s.probe.states(opened, position);
        if (states.empty() || !s.engine) return Json::object().set("gone", true);
        Json layers = Json::array();
        for (const auto& layer : s.engine->readStates(states, guesses)) {
            Json row = Json::array();
            for (const auto& guess : layer) row.push(Json::object().set("text", shownText(s.engine->tokenizer().piece(guess.token, true))).set("probability", guess.probability));
            layers.push(std::move(row));
        }
        return Json::object().set("layers", std::move(layers));
    }

    /// Answers the views that wait, as readToken(). A reading that fails only fails for the view.
    void answerReadings(Services& s) {
        if (!s.readingWanted) return;
        std::vector<std::shared_ptr<Reading>> waiting;
        {
            const std::scoped_lock lock(s.mutex);
            waiting.swap(s.readings);
            s.readingWanted = false;
        }
        for (const auto& reading : waiting) {
            Json answer;
            try {
                answer = readToken(s, reading->opened, reading->position);
            }
            catch (const std::exception& e) {
                answer = Json::object().set("error", e.what());
            }
            const std::scoped_lock lock(s.mutex);
            reading->answer = std::move(answer);
            reading->done   = true;
        }
        s.readingDone.notify_all();
    }

    /// Where the engine finds the requests that wait. One thread serves.
    class Counter final : public engine::Engine::Desk {
    public:
        explicit Counter(Services& s) : services(s) {}
        ~Counter() override {
            const std::scoped_lock lock(services.mutex);
            release();
        }
        Counter(const Counter&)            = delete;
        Counter& operator=(const Counter&) = delete;

        engine::Engine::Request* waiting() override {
            while (true) {
                {
                    const std::scoped_lock lock(services.mutex);
                    release();   // the engine did not take it: its client may go
                    if (services.orders.empty() || services.engineReserved > 0) return nullptr;
                    next        = services.orders.front();
                    next->held  = true;
                    next->stops = services.stops.load();
                }
                engine::Stats      stats;
                std::exception_ptr refused;
                try {
                    const std::scoped_lock lock(next->mutex);
                    if (!services.engine || next->checkedFor != services.engineEpoch) {   // another model may have been loaded since
                        next->request.prompt.clear();
                        next->check();
                        if (next->start) next->start();
                        next->checkedFor = services.engineEpoch;
                    }
                    if (!next->request.options.cancelled()) return &next->request;
                    stats.stopReason = "cancelled";   // its client went while it waited
                }
                catch (...) {
                    refused = std::current_exception();
                }
                Order& order = *next;
                taken(false);
                done(order, stats, refused);
            }
        }
        void taken() override {
            Order& order = *next;
            taken(true);
            order.seated = true;
            try {
                order.seat(inHand.size() == 1);
            }
            catch (...) {
                order.failure = std::current_exception();
            }
        }
        void answered(engine::Engine::Request& request, const engine::Stats& stats, std::exception_ptr failure) override {
            Order& order = **std::ranges::find(inHand, &request, [](Order* o) { return &o->request; });
            std::erase(inHand, &order);
            order.leave();
            done(order, stats, order.failure ? order.failure : failure);
        }
        /// The engine gave up: none of those it was answering will be.
        void abandon(const std::exception_ptr& failure) {
            while (!inHand.empty()) answered(inHand.back()->request, {}, failure);
        }

    private:
        void taken(bool answers) {
            const std::scoped_lock lock(services.mutex);
            services.orders.pop_front();
            if (answers) inHand.push_back(next);
            next = nullptr;
        }
        void release() {
            if (next != nullptr) next->held = false;
            next = nullptr;
        }
        void done(Order& order, const engine::Stats& stats, const std::exception_ptr& failure) {
            order.stats   = stats;
            order.failure = failure;
            {
                const std::scoped_lock lock(services.mutex);
                order.done = true;   // the thread that waits may let go of it from now on
            }
            services.orderDone.notify_all();
        }

        Services&           services;
        Order*              next = nullptr;   // held, and not taken yet
        std::vector<Order*> inHand;
    };

    /// Answers the requests as they come, until the end.
    void serveLoop(Services& s) {
        while (true) {
            {
                std::unique_lock lock(s.mutex);
                s.ordered.wait(lock, [&] { return s.orders.empty() ? s.stopping : s.engineReserved == 0; });
                if (s.orders.empty()) return;
            }
            const std::scoped_lock engineLock(s.engineMutex);
            Counter                desk(s);
            if (s.engine) {
                try {
                    s.engine->serve(desk);
                }
                catch (...) {
                    desk.abandon(std::current_exception());
                }
            }
            else
                while (desk.waiting() != nullptr) {}   // refused one by one: no model is loaded
        }
    }

    /// Has the loaded model answer, beside other requests where the engine can, and hands `sink` the events with whole characters only
    /// (a token may end in the middle of a UTF-8 character; control tokens arrive with an empty text). `sink` returns
    /// false to stop. Throws when no model is loaded.
    engine::Stats generate(Services& s, const std::vector<ChatMessage>& messages, const engine::SamplingOptions& request, const std::function<bool(const engine::TokenEvent&, const Tokenizer&)>& sink, const std::string& expectedModel = {}, const std::function<void()>& start = {}, const std::string& traceId = {}, const std::string& source = {}, std::vector<ToolCall>* calls = nullptr) {
        const auto busy = [&] {
            if (s.benchmarking) throw openai::Error(503, "server_error", "a benchmark is running: the model is back when it ends");
        };
        busy();
        const bool                 interface = source == "interface";
        const Wanted               wanted(s);
        Order                      order;
        engine::SamplingOptions&   sampling = order.request.options;
        const std::uint64_t        stopsOfInterface = s.stopsOfInterface;
        struct Asking {
            Services& s;
            int       one;
            Asking(Services& services, bool interface) : s(services), one(interface ? 1 : 0) {
                const std::scoped_lock lock(s.mutex);
                s.interfaceRequests += one;
            }
            ~Asking() {
                const std::scoped_lock lock(s.mutex);
                s.interfaceRequests -= one;
            }
            Asking(const Asking&)            = delete;
            Asking& operator=(const Asking&) = delete;
        } const asking{s, interface};
        sampling = request;
        // The stop of the interface and the departure of a client of the API both interrupt a generation, even while it reads its prompt.
        const auto stopped      = [&] { return (order.seated && s.stops != order.stops) || (interface && s.stopsOfInterface != stopsOfInterface) || s.shuttingDown; };
        sampling.cancelled      = [&, outer = request.cancelled] { return stopped() || order.failure || (outer && outer()); };
        order.request.messages  = messages;
        order.start             = start;
        std::function<void(const std::string&)> events;
        std::optional<trace::Recorder>          recorder;
        const auto                              publish = [&](const std::vector<Json>& list) {
            if (events && !traceId.empty())
                for (const auto& e : list) events(e.dump());
        };
        // The spans of this generation, when they are asked for: the engine records into them for as long as it answers, this request alone.
        std::optional<timeline::Timeline> spans;
        order.request.apart = s.tracing;

        order.check = [&] {
            busy();
            if (!s.engine) throw openai::Error(503, "server_error", "no model is loaded: load one in the LocalMind interface");
            // A request that waited for its turn may find another model loaded: it is not answered by it.
            if (!expectedModel.empty()) {
                const std::scoped_lock lock(s.mutex);
                if (s.engineRepository != expectedModel) throw openai::Error(409, "invalid_request_error", "the model '" + expectedModel + "' was unloaded while the request waited", "model");
            }
            // The request is whole: what can be known before the model starts is checked while the status is still free to say it.
            if (engine::showsImages(messages) && !s.engine->acceptsImages()) throw openai::Error(400, "invalid_request_error", "the loaded model does not accept images", "messages");
            if (const auto window = s.engine->contextWindow(); window > 0) {
                const auto prompt = s.engine->tokenizer().encodeChat(messages, sampling.reasoningEffort, sampling.tools);
                if (prompt.size() > window)
                    throw openai::Error(400, "invalid_request_error", "the prompt has " + std::to_string(prompt.size()) + " tokens, more than the context window of " + std::to_string(window), "messages");
            }
            const std::scoped_lock lock(s.mutex);
            engine::apply(s.engineValues, sampling);
        };
        order.seat = [&](bool alone) {
            {
                const std::scoped_lock lock(s.mutex);
                ++s.answering;
                s.liveStats           = {};
                s.liveTokensPerSecond = 0;
                events                = s.generationSink;   // the phases and figures go to the panels of the interface, whoever asked
            }
            if (alone) followModel(s);   // not while another answer is computed
            if (alone && order.request.apart) s.engine->setTimeline(&spans.emplace());
            // The page chooses the id of its requests and may choose one again: its calls are named after a fresh one.
            recorder.emplace(traceId, sampling.maxTokens, trace::Recorder::Clock{}, interface ? openai::newCompletionId() : std::string{});
            recorder->describe(source, repositoryName(s), messages, sampling);
            publish(recorder->begin());
            publish(trace::Recorder::results(traceId, messages));
        };
        order.leave = [&] {
            if (spans) s.engine->setTimeline(nullptr);
            const std::scoped_lock lock(s.mutex);
            --s.answering;
        };
        std::string pending;   // bytes of an unfinished UTF-8 character
        order.request.onToken = [&](const engine::TokenEvent& event) {
            answerReadings(s);
            recorder->observe(s.engine->stats());
            publish(recorder->feed(event, s.engine->tokenizer()));
            pending += event.text;
            std::size_t whole = pending.size();
            for (std::size_t back = 1; back <= 3 && back <= pending.size(); ++back) {
                const auto byte = static_cast<unsigned char>(pending[pending.size() - back]);
                if ((byte & 0xC0) == 0x80) continue;
                const std::size_t need = byte >= 0xF0 ? 4 : byte >= 0xE0 ? 3 : byte >= 0xC0 ? 2 : 1;
                if (need > back) whole = pending.size() - back;
                break;
            }
            engine::TokenEvent out = event;
            out.text               = pending.substr(0, whole);
            pending.erase(0, whole);
            {
                const std::scoped_lock lock(s.mutex);
                s.liveStats = s.engine->stats();
            }
            // The text goes to the panels for every request, the interface's own or a client's of the API.
            if (!out.text.empty()) publish({Json::object().set("type", "token").set("requestId", traceId).set("text", out.text).set("reasoning", out.reasoning).set("call", recorder->writingCall())});
            const bool keepGoing = sink(out, s.engine->tokenizer());
            return keepGoing && !stopped();
        };

        {
            const std::scoped_lock lock(s.mutex);
            s.orders.push_back(&order);
        }
        s.ordered.notify_all();
        for (std::unique_lock lock(s.mutex); !s.orderDone.wait_for(lock, std::chrono::milliseconds(50), [&] { return order.done; });) {
            if (order.held || order.seated) continue;   // the thread that serves sees that its client goes
            lock.unlock();
            bool               gone = false;
            std::exception_ptr failure;
            {
                // A request queued behind others tells its client that the answer starts, to notice that it goes, and then leaves the queue.
                const std::scoped_lock client(order.mutex);
                lock.lock();
                const bool held = order.held || order.seated;
                lock.unlock();
                if (!held) {
                    try {
                        if (start) start();
                        gone = sampling.cancelled();
                    }
                    catch (...) {   // it has to leave the queue before it goes
                        gone    = true;
                        failure = std::current_exception();
                    }
                }
            }
            lock.lock();
            if (!gone || order.held || order.seated) continue;
            std::erase(s.orders, &order);
            lock.unlock();
            s.ordered.notify_all();
            if (failure) std::rethrow_exception(failure);
            engine::Stats left;
            left.stopReason = "cancelled";
            return left;
        }
        engine::Stats stats = order.stats;
        if (!recorder) {   // refused, or gone before its turn
            if (order.failure) std::rethrow_exception(order.failure);
            return stats;
        }
        if (order.failure) stats = {}, stats.stopReason = "error";
        const auto closing = recorder->finish(stats);
        if (spans) recorder->attach(timeline::summarise(*spans));
        remember(s, *recorder, stats);
        publish(closing);   // after the record is kept: a panel that refreshes at the end finds it
        if (order.failure) std::rethrow_exception(order.failure);
        // A generation the user stopped asks for nothing.
        if (calls && stats.stopReason != "cancelled") *calls = recorder->readyCalls();
        const std::scoped_lock lock(s.mutex);
        s.liveStats = stats;
        return stats;
    }

    void notify(Services& s, const Json& event) {
        std::function<void(const std::string&)> sink;
        {
            const std::scoped_lock lock(s.mutex);
            sink = s.generationSink;
        }
        if (sink) sink(event.dump());
    }

    /// The end of a call, told to every window: the conversation that made the call gives `content` back to the model.
    Json settle(Services& s, const tools::Pending& pending, const tools::Outcome& outcome, const char* state, double duration) {
        Json event = Json::object();
        event.set("type", "tool_result").set("requestId", pending.requestId).set("callId", pending.call.id).set("content", outcome.content);
        event.set("state", state).set("duration", duration).set("truncated", outcome.truncated);
        notify(s, event);
        return event;
    }

    /// The calls of an answer of the interface that offered the built-in tools. When one of them is a built-in, every call of
    /// the answer needs a result before the model can go on: the built-in ones wait for the user, the others fail at once.
    /// A call that is not whole, or whose arguments are no JSON, is not among `calls`: the interface leaves it out of the
    /// conversation it sends back, so it needs no result.
    void awaitApproval(Services& s, const std::string& requestId, const std::vector<ToolCall>& calls) {
        std::vector<tools::Pending> others, evicted;
        Json                        waiting = Json::array();
        for (const auto& call : calls)
            if (s.builtins->has(call.name)) {
                for (auto& old : s.approvals.add(requestId, call)) evicted.push_back(std::move(old));
                waiting.push(Json::object().set("callId", call.id).set("name", call.name).set("arguments", call.arguments));
            }
            else
                others.push_back({requestId, call});
        if (waiting.items().empty()) return;
        notify(s, Json::object().set("type", "tool_approval").set("requestId", requestId).set("calls", std::move(waiting)));
        for (const auto& other : others) settle(s, other, {false, "LocalMind cannot run this function"}, "failed", 0);
        for (const auto& old : evicted) settle(s, old, {false, "too many calls were waiting for a decision: this one was not run"}, "failed", 0);
    }


    /// Saves what the loaded model selected and lets it go. `engineMutex` held.
    void putAway(Services& s) {
        ++s.engineEpoch;
        saveProfile(s);
        {   // nothing is loaded from here on, so that nothing is saved twice if what follows fails
            const std::scoped_lock lock(s.mutex);
            s.engineRepository.clear();
            s.engineValues   = {};
            s.engineAsked    = {};
            s.engineLoaded   = {};
            s.engineSettings = {};
            s.engineRequest  = {};
            s.engineMeasured = {};
            s.promptTokenizer.reset();
            s.promptWindow = 0;
        }
        s.engine.reset();
        s.probe.open({});   // what it holds is of this model: a view must not show it for the next one
        s.probed       = false;
        s.probeRefused = false;
    }

    /// Makes `engine` the model the requests are answered with. `engineMutex` held.
    void install(Services& s, std::unique_ptr<engine::Engine> engine, const std::string& repository, const settings::Values& values, const plan::Request& request, Json inUse) {
        s.engine = std::move(engine);
        const std::scoped_lock lock(s.mutex);
        s.engineFraction    = -1;
        s.engineRepository  = repository;
        s.engineDescription = s.engine->description().set("images", s.engine->acceptsImages());
        s.engineValues      = values;
        s.engineSettings    = std::move(inUse);
        s.engineRequest     = request;
        s.promptTokenizer   = std::make_shared<const Tokenizer>(s.engine->tokenizer());
        s.promptWindow      = s.engine->contextWindow();
        // The model is usable at once; its expert caches fill behind it.
        s.warmEpoch = s.engineEpoch;
        s.wake.notify_all();
    }

    /// Loads a model with these choices, telling how far it is. `engineMutex` held.
    void loadEngine(Services& s, const model::ModelInfo& info, const settings::Values& explicitly, const plan::Request& request) {
        const auto asked              = askedOf(info.repository, explicitly);
        const auto [values, measured] = withMeasured(s, info, asked);
        {
            const std::scoped_lock lock(s.mutex);
            s.engineFraction = 0;
            s.engineStage    = "starting";
        }
        try {
            const auto options = loadOptions(s, info, values, request);
            auto       engine  = engine::load(info, options, [&](double fraction, const std::string& stage) {
                const std::scoped_lock lock(s.mutex);
                s.engineFraction = fraction;
                s.engineStage    = stage;
            });
            auto running = engine::inUse(options, *engine);
            install(s, std::move(engine), info.repository, values, request, std::move(running));
            const std::scoped_lock lock(s.mutex);
            s.engineAsked    = explicitly;
            s.engineLoaded   = values;
            s.engineMeasured = measured;
        }
        catch (...) {
            const std::scoped_lock lock(s.mutex);
            s.engineFraction = -1;
            throw;
        }
    }

    constexpr const char* mockRepository = "localmind/mock";

    /// What the benchmark measures a configuration against: the processor alone, without multi-token prediction, the float
    /// products and the arithmetic of training (the defaults).
    settings::Values referenceConfiguration() {
        settings::Values reference;
        reference.set("device", "cpu");
        reference.set("mtp", "off");
        return reference;
    }

    /// What measuring one configuration should take: the load from the storage, then the runs at the speed of its plan.
    double expectedSeconds(Services& s, const model::ModelInfo* info, const bench::Level& level, const settings::Values& values) {
        if (info == nullptr) return bench::expectedSeconds(level, 1, 100, 1);
        plan::Request request;
        plan::apply(values, request);
        const auto device    = values.get("device");
        const int  gpu       = device.isString() ? -1 : device.isNumber() ? static_cast<int>(device.asInt()) : gpuFor(s, *info, request);
        const auto machine   = s.machineOn(gpu);
        const auto placement = planFor(s, *info, request, gpu);
        const auto bytes     = static_cast<double>(placement.vramBytes + placement.ramBytes);
        return bench::expectedSeconds(level, 1, placement.tokensPerSecond, bytes / (std::max(machine.ssdGBps, 0.5) * 1.0e9));
    }

    /// What a paired comparison asks beyond the first configuration.
    struct Comparison {
        std::vector<std::string> against;
        bench::Protocol          protocol;
        std::string              workload = {};   // a file of the quality gates: what the two compute is compared, not their speeds
        quality::Options         gates    = {};
        std::string              answers  = {};   // a file of answers the first configuration judges, instead of a comparison
    };

    /// Where paired results are kept, apart from the results the interface shows.
    std::filesystem::path pairedPath(const std::string& repository) {
        return records::pathOf(util::dataDirectory(), repository).replace_extension(".paired.json");
    }

    /// Measures configurations of a local model (lm.bench). The model in memory is put away meanwhile and loaded again
    /// afterwards. `told` and `cancelled` are for a caller of its own, besides the telemetry and cancelBenchmark.
    Json runBenchmark(Services& s, const std::string& repository, const std::string& levelName, const std::vector<settings::Values>& asked, bool reference, bool optimising, bool estimateOnly,
                      const std::function<void(double, const std::string&)>& told, const std::function<bool()>& cancelled, const Comparison* comparison = nullptr,
                      const std::vector<std::string>& altering = {}) {
        for (const auto& id : altering)
            if (const auto* setting = settings::find(id); !setting || !settings::offered(*setting)) throw std::invalid_argument(id + " is no setting that is only offered");
        if (!altering.empty() && !optimising) throw std::invalid_argument("the settings that are only offered are measured at the end of a search");
        const bool       mock = repository == mockRepository && !s.mockTokenizer.empty();
        model::ModelInfo info;
        if (!mock && !s.hub->findLocal(repository, info)) throw std::runtime_error(repository + " is not on this machine");
        const auto level = bench::level(levelName);
        std::optional<quality::Workload> workload;   // read before the model in memory is put away
        std::vector<quality::Answer>     answers;
        Json                             answered;
        if (comparison != nullptr && !comparison->workload.empty()) {
            const auto content = util::readFile(comparison->workload);
            if (!content) throw std::runtime_error(comparison->workload + " cannot be read");
            workload = quality::parse(Json::parse(*content));
            if (!comparison->answers.empty()) {
                const auto given = util::readFile(comparison->answers);
                if (!given) throw std::runtime_error(comparison->answers + " cannot be read");
                answered = Json::parse(*given);
                answers  = quality::parseAnswers(answered, *workload);
            }
        }
        std::vector<settings::Values> configurations;
        if (reference) configurations.push_back(referenceConfiguration());
        // Nothing asked: what LocalMind would do, the measured choice included.
        const std::vector<settings::Values> what = asked.empty() ? std::vector<settings::Values>{withMeasured(s, info, askedOf(repository, {})).first} : asked;
        for (const auto& values : what)
            if (!optimising && (configurations.empty() || configurations.front().toJson().dump() != values.toJson().dump())) configurations.push_back(values);
        settings::Context context = contextOf(s, mock ? nullptr : &info);
        if (optimising && !mock)
            context.nativeApis = [](int adapter) {
                std::vector<std::string> names;
                for (const auto api : compute::nativeApis(adapter)) names.emplace_back(compute::nameOf(api));
                return names;
            };
        // A search tries about one configuration for each value it may compare: what the progress is counted against.
        std::size_t searched = 1;
        for (const auto& setting : settings::all())
            if (settings::unavailable(setting, context).empty()) searched += settings::candidates(setting, context, asked.empty() ? Json() : asked.front().get("device")).size();
        for (const auto& id : altering)
            if (const auto& setting = *settings::find(id); settings::unavailable(setting, context, asked.empty() ? settings::Values{} : asked.front()).empty()) searched += settings::alternatives(setting, setting.fallback).size();

        // Announced before anything is loaded, from what the placement plan expects of each: an estimate, and said to be one.
        double expected = 0;
        for (const auto& values : configurations) expected += expectedSeconds(s, mock ? nullptr : &info, level, values);
        if (optimising) expected += static_cast<double>(searched) * expectedSeconds(s, mock ? nullptr : &info, level, {});

        if (estimateOnly)
            return Json::object().set("repository", repository).set("level", levelName).set("expectedSeconds", expected)
                .set("configurations", configurations.size() + (optimising ? searched : 0)).set("estimate", true);
        {   // reserved under the lock the probes take theirs with: the two cannot both start
            const std::scoped_lock lock(s.mutex);
            if (s.benchFraction >= 0) throw std::runtime_error("the hardware probes are running: they would disturb the measurements");
            if (s.benchmarking.exchange(true)) throw std::runtime_error("a benchmark is already running");
        }
        struct Running {
            Services& s;
            ~Running() {
                {
                    const std::scoped_lock lock(s.mutex);
                    s.benchmarkState = {};
                }
                s.benchmarking = false;
            }
        } running{s};
        s.stopBenchmark  = false;
        const double began = util::seconds();
        {
            const std::scoped_lock lock(s.mutex);
            s.benchmarkState = Json::object().set("repository", repository).set("level", levelName).set("optimise", optimising).set("expectedSeconds", expected).set("live", Json::object());
        }
        const auto tell = [&](double fraction, const std::string& stage) {
            {
                const std::scoped_lock lock(s.mutex);
                s.benchmarkState.set("fraction", fraction).set("stage", stage).set("elapsedSeconds", util::seconds() - began);
            }
            if (told) told(fraction, stage);
        };
        const auto speeds = [&](double promptRate, double generationRate) {
            const std::scoped_lock lock(s.mutex);
            Json                   live = s.benchmarkState["live"];
            if (promptRate > 0) live.set("prompt", promptRate);
            if (generationRate > 0) live.set("generation", generationRate);
            s.benchmarkState.set("live", std::move(live));
        };
        tell(0, "waiting for the model to be free");
        const Wanted           wanted(s);
        const EngineAlone engineLock(s, true);
        std::string      previous;
        settings::Values previousValues;
        plan::Request    previousRequest;
        {
            const std::scoped_lock lock(s.mutex);
            previous        = s.engineRepository;
            previousValues  = s.engineAsked;
            previousRequest = s.engineRequest;
        }
        putAway(s);

        // The model that was there is loaded again however the measurements end, an exception included.
        std::string restoreError;
        struct Restore {
            std::function<void()> run;
            bool                  done = false;
            void now() {
                if (!std::exchange(done, true)) run();
            }
            ~Restore() { now(); }
        } restore{[&] {
            if (previous.empty() || s.shuttingDown) return;
            try {
                tell(1, "loading the model again");
                if (previous == mockRepository) install(s, engine::loadMock(s.mockTokenizer), previous, {}, {}, {});
                else {
                    model::ModelInfo before;
                    if (!s.hub->findLocal(previous, before)) throw std::runtime_error(previous + " is not on this machine any more");
                    loadEngine(s, before, previousValues, previousRequest);
                }
            }
            catch (const std::exception& e) {
                restoreError = e.what();
                std::fprintf(stderr, "LocalMind: %s could not be loaded again after the benchmark: %s\n", previous.c_str(), e.what());
            }
        }};

        Json                runtimes = Json::object();   // those that drove a device here, for the record
        const bench::Loader load     = [&](const settings::Values& values) {
            if (mock) return bench::Loaded{engine::loadMock(s.mockTokenizer), Json::object()};
            const auto options = loadOptions(s, info, values, {});
            auto       loaded  = engine::load(info, options);
            auto       running = engine::inUse(options, *loaded);
            if (const auto api = running["deviceApi"].asString(); !runtimeVersion(api).empty()) runtimes.set(api, runtimeVersion(api));
            return bench::Loaded{std::move(loaded), std::move(running)};
        };
        const auto measuredIn = [&] {
            auto context = records::context(s.inventory, info, version(), bench::promptSet);
            return runtimes.members().empty() ? context : context.set("runtimes", runtimes);
        };
        const auto stop   = [&] { return s.stopBenchmark.load() || s.shuttingDown.load() || (cancelled && cancelled()); };
        Json       result;
        if (comparison != nullptr) {
            const auto first  = asked.empty() ? what.front() : asked.front();
            auto       second = first;
            for (const auto& assignment : comparison->against) second.parse(assignment);
            if (workload) {
                if (answers.empty()) result = quality::compare(first, second, *workload, load, {tell, stop, {}}, comparison->gates);
                else {
                    result = quality::judge(first, *workload, answers, load, {tell, stop, {}});
                    result.set("arms", answered["arms"]).set("answersTo", answered["workloadSha256"]);   // who answered, and to what, as the file says it
                }
                result.set("repository", repository).set("date", records::timestamp()).set("context", measuredIn());
                restore.now();
                if (!restoreError.empty()) result.set("restoreError", restoreError);
                return result;
            }
            const auto evict = [&] {
                bool dropped = !mock && !info.shards.empty();
                for (const auto& shard : info.shards) dropped = io::dropCached((std::filesystem::path(info.directory) / shard).string()) && dropped;
                return dropped;
            };
            result = bench::compare(first, second, comparison->protocol, level, load, {tell, stop, evict});
            result.set("repository", repository);
            if (!mock && result["measuredPairs"].asInt() > 0) {
                const auto date = records::timestamp();
                const auto kept = records::append(pairedPath(repository),
                                                  Json::object().set("date", date).set("context", measuredIn()).set("result", result));
                result.set("date", date).set("saved", kept);
            }
            restore.now();
            if (!restoreError.empty()) result.set("restoreError", restoreError);
            return result;
        }
        if (optimising) {
            bench::Session session(level, load, {tell, stop, {}, speeds}, configurations.size() + searched);
            Json           measured = Json::array();
            for (const auto& values : configurations) {   // the reference first, for the divergences
                Json one = session.measure(values);
                if (one.isNull()) break;
                measured.push(std::move(one));
            }
            optimise::Followed followed;
            const auto         observe = [&](const Json& step) {
                followed(step);
                const std::scoped_lock lock(s.mutex);
                const auto  score = [&](const char* which) { return score::of(followed.document()[which]["prompt"].asNumber(), followed.document()[which]["generation"].asNumber()); };
                Json        search = followed.document();
                search.set("scores", Json::object().set("first", score("first")).set("best", score("best")));
                s.benchmarkState.set("search", std::move(search)).set("live", Json::object());   // the speeds that come next are those of another value
            };
            Json choice = session.cancelled() ? Json() : optimise::search(session, context, asked.empty() ? settings::Values{} : asked.front(), measured, observe, altering);
            result      = session.report(std::move(measured));
            if (!choice.isNull()) result.set("choice", std::move(choice));
        }
        else
            result = bench::measure(configurations, level, load, {tell, stop, {}, speeds});
        result.set("repository", repository).set("expectedSeconds", expected).set("reference", reference);
        // Kept when something was measured; the scripted model is not this machine's business.
        const auto& measured = result["configurations"].items();
        if (!mock && std::ranges::any_of(measured, [](const Json& c) { return !c.contains("error"); })) {
            const auto date = records::timestamp();
            const auto kept = records::append(records::pathOf(util::dataDirectory(), repository),
                                              Json::object().set("date", date).set("context", measuredIn()).set("result", result));
            result.set("date", date).set("saved", kept);
        }
        result.set("summary", score::summary(result));

        restore.now();
        if (!restoreError.empty()) result.set("restoreError", restoreError);
        return result;
    }

    Json dispatch(Services& s, const std::string& method, const Json& arguments) {
        if (method == "load" || method == "unload" || method == "bench" || method == "setSetting") refuseWhileBenchmarking(s);
        if (method == "hardware") {
            return Json::object()
                .set("version", version())
                .set("inventory", hw::toJson(s.inventory))
                .set("benchmarks", benchmarksJson(s))
                .set("machine", plan::toJson(s.machine()))
                .set("modelsDirectory", s.hub->modelsDirectory())
                .set("opensOn", s.opensOnBenchmark ? "benchmark" : "full");
        }
        if (method == "hip") return hip::report(hip::runtime(), s.inventory);
        if (method == "cuda") return cuda::report(cuda::runtime(), s.inventory);
        if (method == "d3d12") return d3d12::report(d3d12::runtime(), s.inventory);
        if (method == "metal") return metal::report(metal::runtime());
        if (method == "bench") {
            {
                const std::scoped_lock lock(s.mutex);
                if (s.benchFraction >= 0) throw std::runtime_error("the probes are already running");
                refuseWhileBenchmarking(s);   // checked under the lock a benchmark reserves its slot with
                s.benchFraction = 0;
            }
            try {
                return Json::object().set("benchmarks", runBenchmarks(s)).set("machine", plan::toJson(s.machine()));
            }
            catch (...) {
                const std::scoped_lock lock(s.mutex);
                s.benchFraction = -1;
                throw;
            }
        }
        if (method == "settings") return settingsJson(s, arguments);
        if (method == "setSetting") return chooseSetting(s, arguments);
        if (method == "search") return s.hub->search(arguments["query"].asString(), arguments["author"].asString("mistralai"));
        if (method == "local") {
            Json out = Json::array();
            for (const auto& info : s.hub->localModels()) out.push(describeModel(s, info, requestFrom(arguments), false));
            return out;
        }
        if (method == "inspect") {
            const auto       repository = arguments["repository"].asString();
            model::ModelInfo local;
            const bool       present = s.hub->findLocal(repository, local);
            // A complete local copy is the truth; otherwise the hub tells what the download would bring.
            const auto info = present && local.complete ? local : s.hub->remoteInfo(repository);
            Json       out  = describeModel(s, info, requestFrom(arguments), true);
            out.set("local", present).set("localComplete", present && local.complete).set("localDirectory", present ? local.directory : std::string{});
            return out;
        }
        if (method == "suggest") return suggestModels(s, requestFrom(arguments));
        if (method == "download") {
            s.hub->startDownload(arguments["repository"].asString());
            return Json::object().set("started", true);
        }
        if (method == "cancel") {
            s.hub->cancelDownload(arguments["repository"].asString());
            return Json::object().set("cancelled", true);
        }
        if (method == "load") {
            const auto       repository = arguments["repository"].asString();
            model::ModelInfo info;
            if (!s.hub->findLocal(repository, info)) throw std::runtime_error(repository + " is not on this machine");
            const auto             values  = valuesFrom(arguments);
            const auto             request = requestFrom(arguments);
            const Wanted           wanted(s);
            const EngineAlone engineLock(s);
            refuseWhileBenchmarking(s);   // one may have started while this request waited
            putAway(s);
            loadEngine(s, info, values, request);
            const std::scoped_lock lock(s.mutex);
            return Json::object().set("loaded", repository).set("engine", s.engineDescription);
        }
        if (method == "unload") {
            const Wanted           wanted(s);
            const EngineAlone engineLock(s, true);
            refuseWhileBenchmarking(s);
            putAway(s);
            return Json::object().set("unloaded", true);
        }
        if (method == "benchmark" || method == "benchmarkEstimate") {
            std::vector<std::string> assignments;
            for (const auto& a : arguments["assignments"].items()) assignments.push_back(a.asString());
            std::vector<settings::Values> configurations;
            for (const auto& object : arguments["configurations"].items()) configurations.emplace_back().merge(object);
            if (!assignments.empty()) {
                auto& values = configurations.emplace_back();
                for (const auto& assignment : assignments) values.parse(assignment);
            }
            std::vector<std::string> altering;
            for (const auto& id : arguments["altering"].items()) altering.push_back(id.asString());
            return runBenchmark(s, arguments["repository"].asString(), arguments["level"].asString("quick"), configurations, arguments["reference"].asBool(true),
                                arguments["optimise"].asBool(false), method == "benchmarkEstimate", {}, {}, nullptr, altering);
        }
        if (method == "benchmarkResults") {
            const auto       repository = arguments["repository"].asString();
            model::ModelInfo info;
            // A model that is gone keeps its results, all of them out of date.
            if (!s.hub->findLocal(repository, info)) info.repository = repository;
            auto       now    = records::context(s.inventory, info, version(), bench::promptSet);
            const auto kept   = records::load(records::pathOf(util::dataDirectory(), repository));
            const auto paired = records::load(pairedPath(repository));
            auto       all    = kept;
            all.insert(all.end(), paired.begin(), paired.end());
            now.set("runtimes", records::runtimesOf(all, runtimeVersion));
            Json told = Json::array();
            for (const auto& record : records::withStaleness(kept, now).items()) told.push(Json(record).set("summary", score::summary(record["result"])));
            return Json::object().set("repository", repository).set("records", std::move(told)).set("paired", records::withStaleness(paired, now));
        }
        if (method == "cancelBenchmark") {
            s.stopBenchmark = true;
            return Json::object().set("cancelling", s.benchmarking.load());
        }
        if (method == "timeline") {   // {enabled}: the generations that follow say where their time went
            s.tracing = arguments["enabled"].asBool(false);
            return Json::object().set("enabled", s.tracing.load());
        }
        if (method == "modelReading") {   // {opened, position}
            const auto number  = [&](const char* name) { return static_cast<std::uint64_t>(std::max(arguments[name].asNumber(), 0.0)); };
            auto       reading = std::make_shared<Reading>();
            reading->opened = number("opened"), reading->position = number("position");
            const double until = util::seconds() + 3;   // a prompt being read answers nobody: the view asks again
            while (util::seconds() < until && !s.shuttingDown) {
                if (std::unique_lock engineLock(s.engineMutex, std::try_to_lock); engineLock) {
                    {   // the engine became free while the reading was in the queue: no later generation is to answer it
                        const std::scoped_lock lock(s.mutex);
                        std::erase(s.readings, reading);
                        if (reading->done) return reading->answer;
                    }
                    return readToken(s, reading->opened, reading->position);
                }
                std::unique_lock lock(s.mutex);
                if (std::ranges::find(s.readings, reading) == s.readings.end()) s.readings.push_back(reading);
                s.readingWanted = true;
                s.readingDone.wait_for(lock, std::chrono::milliseconds(50), [&] { return reading->done; });
                if (reading->done) return reading->answer;
            }
            const std::scoped_lock lock(s.mutex);
            std::erase(s.readings, reading);
            return reading->done ? reading->answer : Json::object().set("busy", true);
        }
        if (method == "history") {   // {includeText}: the last requests, oldest first
            return Json::object().set("records", s.history.list(arguments["includeText"].asBool(false)));
        }
        if (method == "exportHistory") {   // {includeText}: the same, as JSON lines, to save
            return Json::object().set("jsonl", s.history.jsonl(arguments["includeText"].asBool(false))).set("count", s.history.size());
        }
        if (method == "clearHistory") {
            s.history.clear();
            return Json::object().set("cleared", true);
        }
        if (method == "stop") {   // the requests of the interface; those of the clients of the API only when there is no other
            const std::scoped_lock lock(s.mutex);
            ++(s.interfaceRequests > 0 ? s.stopsOfInterface : s.stops);
            return Json::object().set("stopping", true);
        }
        if (method == "builtinTools") {
            Json out = Json::object();
            out.set("enabled", s.builtins.has_value()).set("directory", s.builtins ? s.builtins->folder() : std::string{});
            out.set("definitions", s.builtins ? s.builtins->definitions() : Json::array());
            return out;
        }
        if (method == "pendingTools") {
            Json calls = Json::array();
            for (const auto& p : s.approvals.list()) calls.push(Json::object().set("requestId", p.requestId).set("callId", p.call.id).set("name", p.call.name).set("arguments", p.call.arguments));
            return Json::object().set("calls", std::move(calls));
        }
        if (method == "runTool" || method == "refuseTool") {
            const auto pending = s.approvals.take(arguments["callId"].asString());
            if (!pending) throw std::runtime_error("no call of this id waits for a decision");
            if (method == "refuseTool") return settle(s, *pending, {false, "The user refused this call."}, "refused", 0);
            notify(s, Json::object().set("type", "tool_state").set("requestId", pending->requestId).set("callId", pending->call.id).set("state", "running"));
            const auto begun   = std::chrono::steady_clock::now();
            const auto outcome = s.builtins->run(pending->call.name, pending->call.arguments);   // a call waits only when there are built-ins
            return settle(s, *pending, outcome, outcome.ok ? "done" : "failed", std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count());
        }
        if (method == "chat") {
            std::vector<ChatMessage> messages;
            std::uint64_t            pixels = 0;
            for (const auto& m : arguments["messages"].items()) {
                ChatMessage message{m["role"].asString(), {}, {}, m["toolCallId"].asString()};
                try {
                    openai::readContent(m["content"], message, pixels);
                }
                catch (const openai::Error& e) {
                    throw std::runtime_error(e.what());
                }
                for (const auto& call : m["toolCalls"].items()) message.toolCalls.push_back({call["id"].asString(), call["name"].asString(), call["arguments"].asString()});
                messages.push_back(std::move(message));
            }
            if (messages.empty()) throw std::runtime_error("no message");
            engine::SamplingOptions sampling;
            Json offered = Json::array();
            for (const auto& tool : arguments["tools"].items()) offered.push(tool);
            const bool builtins = arguments["builtinTools"].asBool(false) && s.builtins;
            if (builtins) {
                for (const auto& tool : offered.items())
                    if (s.builtins->has(tool["function"]["name"].asString())) throw std::runtime_error("tools: '" + tool["function"]["name"].asString() + "' is the name of a built-in tool");
                const Json definitions = s.builtins->definitions();
                for (const auto& tool : definitions.items()) offered.push(tool);
            }
            // The functions the model may call: checked and normalised by the parser of the HTTP API, so that both offer the same.
            if (!offered.items().empty()) {
                Json probe = Json::object().set("tools", offered).set("messages", Json::array().push(Json::object().set("role", "user").set("content", "x")));
                try {
                    sampling.tools = openai::parseChatRequest(probe).sampling.tools;
                }
                catch (const openai::Error& e) {
                    throw std::runtime_error(std::string("tools: ") + e.what());
                }
            }
            sampling.maxTokens       = static_cast<std::uint32_t>(arguments["maxTokens"].asInt(512));
            sampling.temperature     = static_cast<float>(arguments["temperature"].asNumber(1.0));
            sampling.seed            = static_cast<std::uint64_t>(arguments["seed"].asInt(0));
            sampling.reasoningEffort = arguments["reasoningEffort"].asString();
            std::function<void(const std::string&)> sink;
            {
                const std::scoped_lock lock(s.mutex);
                sink = s.generationSink;
            }
            auto requestId = arguments["requestId"].asString();
            if (requestId.empty()) requestId = openai::newCompletionId();   // the panels and the history follow a request by its name
            std::vector<ToolCall> calls;
            const auto stats     = generate(s, messages, sampling, [&](const engine::TokenEvent&, const Tokenizer&) {
                return true;
            }, {}, {}, requestId, "interface", &calls);
            if (builtins) awaitApproval(s, requestId, calls);
            Json result = engine::toJson(stats);
            result.set("requestId", requestId);
            if (sink) sink(Json(result).set("type", "done").dump());
            return result;
        }
        throw std::runtime_error("unknown method: " + method);
    }

    std::string execute(Services& s, const std::string& method, const std::string& arguments) {
        try {
            return dispatch(s, method, arguments.empty() ? Json::object() : Json::parse(arguments)).dump();
        }
        catch (const std::exception& e) {
            return Json::object().set("error", e.what()).dump();
        }
    }

    void telemetryLoop(Services& s) {
        while (true) {
            {
                std::unique_lock lock(s.mutex);
                if (s.wake.wait_for(lock, std::chrono::milliseconds(500), [&] { return s.stopping; })) return;
            }
            {   // nobody looks at them any more; under the lock a view renews with, not to forget what it has just asked for
                const std::scoped_lock lock(s.mutex);
                if (util::seconds() > s.statesUntil) s.probe.keepStates(0);
            }
            const auto sample = s.sampler->sample();
            Json       document = Json::object();
            document.set("sample", hw::toJson(sample));
            Json downloads = Json::array();
            for (const auto& d : s.hub->downloads()) downloads.push(hub::toJson(d));
            document.set("downloads", std::move(downloads));
            std::function<void(const std::string&)> sink;
            {
                const std::scoped_lock lock(s.mutex);
                s.lastSample = sample;
                if (!s.benchmarkState.isNull()) document.set("benchmark", s.benchmarkState);
                if (s.benchFraction >= 0) document.set("bench", Json::object().set("fraction", s.benchFraction).set("stage", s.benchStage));
                Json engineState = Json::object();
                engineState.set("repository", s.engineRepository).set("generating", s.answering > 0);
                if (s.engineFraction >= 0) engineState.set("loading", Json::object().set("fraction", s.engineFraction).set("stage", s.engineStage));
                if (!s.engineRepository.empty()) engineState.set("stats", engine::toJson(s.liveStats)).set("description", s.engineDescription);
                document.set("engine", std::move(engineState));
                sink = s.sink;
            }
            if (sink) sink(document.dump());
        }
    }

}   // namespace

namespace {
    std::string recordingText(const std::string& path) {
        const auto file = util::readFile(path);
        if (!file) throw std::runtime_error("cannot read " + path);
        return std::string(file->begin(), file->end());
    }
}   // namespace

std::string replayRoutes(const std::string& file) {
    try {
        return routes::replay(recordingText(file)).toJson().dump();
    }
    catch (const std::exception& e) {
        return Json::object().set("error", e.what()).dump();
    }
}

namespace {
    /// The weight files a command about reads is given: a file, a model directory, or a model of this machine.
    std::vector<std::string> weightFiles(const std::string& name) {
        namespace fs = std::filesystem;
        const fs::path  target(std::u8string(name.begin(), name.end()));
        std::error_code ignored;
        if (fs::is_regular_file(target, ignored)) return {name};
        model::ModelInfo info;
        if (fs::is_directory(target, ignored)) info = model::inspectDirectory(name);
        else if (!services || !services->hub->findLocal(name, info)) throw std::runtime_error(name + " is no file, no directory and no model of this machine");
        if (info.shards.empty()) throw std::runtime_error("no weight file in " + name);
        return info.shards;
    }
}   // namespace

std::string readCapability(const std::string& target) {
    try {
        const auto shards = weightFiles(target);
        Json       files  = Json::array();
        std::string largest;
        std::uint64_t most = 0;
        for (const auto& path : shards) {
            const auto file = readcaps::probe(path);
            if (file.bytes >= most) most = file.bytes, largest = path;
            files.push(readcaps::toJson(file));
        }
        Json times = Json::array();
        for (const auto& l : readcaps::latencies(largest, {4096, 65536, 1 << 20, 3342336}, {1, 2, 4, 8}, 64)) times.push(readcaps::toJson(l));
        // Where the bytes may go: the memories of this machine and the adapters that allocate from them, each listed once.
        Json out = Json::object().set("files", std::move(files)).set("latencies", std::move(times)).set("hardware", hw::toJson(hw::catalogue(hw::probe())));
        if (const auto limit = readcaps::lockLimit()) {
            out.set("lockedMemoryLimit", limit->unlimited ? Json("unlimited") : Json(limit->bytes));
            if (limit->upperBound) out.set("lockedMemoryLimitIsUpperBound", true);
        }
        if (const auto set = readcaps::workingSet()) out.set("workingSet", Json::object().set("minimumBytes", set->minimum).set("maximumBytes", set->maximum));
        return out.dump();
    }
    catch (const std::exception& e) {
        return Json::object().set("error", e.what()).dump();
    }
}

std::string readBenchmark(const ReadBenchmarkOptions& options) {
    try {
        const auto shards = weightFiles(options.target);
        readbench::Workload workload;
        if (options.recording.empty()) {
            readbench::Synthetic shape;
            shape.bursts = options.bursts;
            if (options.gapSeconds >= 0) shape.gapSeconds = options.gapSeconds;
            workload = readbench::synthetic(shards, shape);
        }
        else
            workload = readbench::recorded(recordingText(options.recording), shards, options.gapSeconds);
        if (options.byPosition) readbench::byPosition(workload);
        readbench::Options how;
        how.only        = options.routes;
        how.passes      = options.passes;
        how.loadThreads = options.loadThreads;
        how.keepAwake   = options.keepAwake;
        how.verify      = options.verify;
        return readbench::run(workload, how).dump();
    }
    catch (const std::exception& e) {
        return Json::object().set("error", e.what()).dump();
    }
}

std::string arenaPaging(const std::string& target, unsigned long long arenaMib, unsigned long long pressureMib) {
    try {
        readbench::Synthetic shape;
        shape.bursts = 1;
        readbench::Paging how;
        how.arenaBytes    = arenaMib << 20;
        how.pressureBytes = pressureMib << 20;
        return readbench::arenaPaging(readbench::synthetic(weightFiles(target), shape), how).dump();
    }
    catch (const std::exception& e) {
        return Json::object().set("error", e.what()).dump();
    }
}

std::string scheduleRoutes(const std::string& file) {
    try {
        return readsched::analyse(recordingText(file)).dump();
    }
    catch (const std::exception& e) {
        return Json::object().set("error", e.what()).dump();
    }
}

std::string cudaCopies(unsigned long long mib) {
    const auto& runtime = cuda::runtime();
    return cuda::copiesReport(runtime, cuda::copies(runtime, mib << 20)).dump();
}

std::string hostImport(unsigned long long arenaMib) {
    Json adapters = Json::array();
    for (const auto& gpu : hw::enumerateVulkan()) {
        Json one = hw::toJson(hw::probeHostImport(gpu.vulkanIndex, arenaMib << 20));
        one.set("name", gpu.name);
        adapters.push(std::move(one));
    }
    if (adapters.size() == 0) return Json::object().set("error", hw::vulkanUnavailable()).dump();
    return Json::object().set("adapters", std::move(adapters)).dump();
}

std::string run(const RunOptions& options, const std::function<void(const std::string&, bool)>& out, const std::function<void(double, const std::string&)>& progress) {
    if (!services) return R"({"error":"services not started"})";
    try {
        model::ModelInfo info;
        if (!services->hub->findLocal(options.repository, info)) throw std::runtime_error(options.repository + " is not on this machine");
        settings::Values values;
        for (const auto& assignment : options.settings) values.parse(assignment);
        const auto effective = withMeasured(*services, info, askedOf(info.repository, values)).first;
        const auto load      = loadOptions(*services, info, effective, {});
        const auto loading   = util::seconds();
        const auto model     = engine::load(info, load, progress);
        // One prompt is all this run has: the caches are filled before it rather than beside it.
        if (progress) progress(1.0, "filling the expert caches");
        while (model->warm(64)) {
        }
        const double             loadSeconds = util::seconds() - loading;
        std::vector<ChatMessage> messages;
        if (!options.system.empty()) messages.push_back({"system", options.system});
        messages.push_back({"user", options.prompt});
        for (const auto& path : options.images) {
            const auto file = util::readFile(path);
            if (!file) throw std::runtime_error("cannot read " + path);
            auto& user = messages.back();
            if (user.parts.empty()) user.parts.push_back({user.content, {}});
            user.parts.push_back({{}, std::make_shared<const image::Picture>(image::decode(*file))});
        }
        engine::SamplingOptions sampling;
        sampling.maxTokens       = options.maxTokens;
        sampling.temperature     = options.temperature;
        sampling.seed            = options.seed;
        sampling.reasoningEffort = options.reasoningEffort;
        engine::apply(effective, sampling);
        std::optional<routes::FixedRoutes> followed;
        if (!options.followRoutes.empty()) {
            followed.emplace(recordingText(options.followRoutes));
            model->setFixedRoutes(&*followed);
        }
        routes::Recorder recorder;
        if (!options.recordRoutes.empty()) model->setRouteRecorder(&recorder);
        bench::CallerMeter caller;
        const auto         stats = model->generate(messages, sampling, [&](const engine::TokenEvent& event) {
            caller.token();
            if (out) out(event.text, event.reasoning);
            return true;
        });
        const Json waited = caller.report();   // before anything that is not the generation
        model->setRouteRecorder(nullptr);
        profile::record(profilePath(info.repository), model->expertUsage());
        Json result = engine::toJson(stats).set("engine", model->description()).set("loadSeconds", loadSeconds).set("caller", waited);
        if (followed) result.set("fixedRoutes", followed->agreement().toJson());
        if (!options.recordRoutes.empty()) {
            std::ofstream file(std::filesystem::path(std::u8string(options.recordRoutes.begin(), options.recordRoutes.end())), std::ios::binary | std::ios::trunc);
            file << recorder.text();
            if (!file) throw std::runtime_error("cannot write " + options.recordRoutes);
            result.set("recordedRoutes", Json::object().set("file", options.recordRoutes).set("events", recorder.lines().size() - 1).set("dropped", recorder.dropped()));
        }
        return result.dump();
    }
    catch (const std::exception& e) {
        return Json::object().set("error", e.what()).dump();
    }
}

/// The model the HTTP API answers with: its name as the clients see it.
namespace {
    std::string loadedModelName(Services& s) {
        const std::scoped_lock lock(s.mutex);
        return s.engineRepository;
    }

    bool isLocalHost(std::string_view host) {
        if (host.starts_with('[')) host = host.substr(0, host.find(']') + 1);   // [::1]:9002
        else host = host.substr(0, host.find(':'));
        return host == "127.0.0.1" || host == "localhost" || host == "[::1]";
    }

    /// A browser page from another site must not drive the model of this machine: it names its origin, which must be this
    /// server's own (what the page was loaded from is what the Host header says).
    bool sameOrigin(const HttpRequest& request) {
        if (request.origin.empty()) return true;   // not a browser
        const auto separator = request.origin.find("://");
        if (separator == std::string::npos || request.host.empty()) return false;
        const auto authority = std::string_view(request.origin).substr(separator + 3);
        return authority.size() == request.host.size() &&
               std::equal(authority.begin(), authority.end(), request.host.begin(), [](char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b)); });
    }

    /// `Authorization: Bearer <token>`, compared in time that does not depend on where the texts differ.
    bool hasToken(const HttpRequest& request, const std::string& token) {
        constexpr std::string_view scheme = "Bearer ";
        const std::string_view     given  = request.authorization;
        if (given.size() < scheme.size() || !std::equal(scheme.begin(), scheme.end(), given.begin(), [](char a, char b) { return a == b || std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b)); })) return false;
        const auto offered = given.substr(scheme.size());
        unsigned   difference = static_cast<unsigned>(offered.size() ^ token.size());
        for (std::size_t i = 0; i < token.size(); ++i) difference |= static_cast<unsigned char>(token[i]) ^ static_cast<unsigned char>(i < offered.size() ? offered[i] : '\0');
        return difference == 0;
    }

    void sendJson(const std::function<void(int, const std::string&)>& begin, const std::function<bool(const std::string&)>& write, int status, const Json& body) {
        begin(status, "application/json");
        write(body.dump());
    }

    /// The name of the loaded model as a client may write it: the repository, or its last part, in any letter case.
    bool sameModel(const std::string& asked, const std::string& loaded) {
        const auto lower = [](std::string text) {
            std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return text;
        };
        const auto name = loaded.substr(loaded.rfind('/') == std::string::npos ? 0 : loaded.rfind('/') + 1);
        return lower(asked) == lower(loaded) || lower(asked) == lower(name);
    }

    void chatCompletions(Services& s, const HttpRequest& request, const std::function<void(int, const std::string&)>& begin, const std::function<bool(const std::string&)>& write) {
        Json body;
        try {
            body = Json::parse(request.body);
        }
        catch (const std::exception& e) {
            throw openai::Error(400, "invalid_request_error", std::string("the body is not valid JSON: ") + e.what());
        }
        const auto chat  = openai::parseChatRequest(body);
        const auto model = loadedModelName(s);
        if (model.empty()) throw openai::Error(503, "server_error", "no model is loaded: load one in the LocalMind interface");
        // One model is loaded at a time: another name is a mistake, not a request for it to answer in its place.
        if (!chat.model.empty() && !sameModel(chat.model, model))
            throw openai::Error(404, "invalid_request_error", "the model '" + chat.model + "' is not loaded; the loaded model is '" + model + "'", "model");
        {   // too long a prompt is refused with its status whether or not the engine is busy
            std::shared_ptr<const Tokenizer> tokenizer;
            std::uint64_t                    window = 0;
            {
                const std::scoped_lock lock(s.mutex);
                tokenizer = s.promptTokenizer;
                window    = s.promptWindow;
            }
            // Without a vision encoder the images are refused once the engine is at hand, not by the tokeniser here.
            if (tokenizer && window > 0 && (!engine::showsImages(chat.messages) || tokenizer->tiling())) {
                const auto prompt = tokenizer->encodeChat(chat.messages, chat.sampling.reasoningEffort, chat.sampling.tools);
                if (prompt.size() > window)
                    throw openai::Error(400, "invalid_request_error", "the prompt has " + std::to_string(prompt.size()) + " tokens, more than the context window of " + std::to_string(window), "messages");
            }
        }
        const auto id      = openai::newCompletionId();
        const auto created = openai::now();
        openai::Assembler assembler(id);   // the calls are named as the panels name them: a client's results find their call
        engine::Stats     stats;
        bool              gone = false;
        // The answer starts when the model is about to work, or as soon as the request has to wait for its turn: a client that goes
        // meanwhile is noticed by the next piece the server writes (it keeps the connection warm). A request that is refused before
        // that, for a prompt too long or a model that left, still gets its status.
        bool started = false;
        const auto start = [&] {
            if (started) return;
            started = true;
            begin(200, chat.stream ? "text/event-stream" : "application/json");
            if (chat.stream) gone = !write(openai::serverSentEvent(openai::chunk(id, created, model, Json::object().set("role", "assistant").set("content", ""), {})));
        };
        auto sampling      = chat.sampling;
        sampling.cancelled = [&gone, outer = request.clientGone] { return gone || (outer && outer()); };
        try {
            stats = generate(s, chat.messages, sampling, [&](const engine::TokenEvent& event, const Tokenizer& tokenizer) {
                const auto deltas = assembler.feed(event, tokenizer);
                if (!chat.stream) return true;
                for (const auto& delta : deltas) {
                    if (gone) break;
                    gone = !write(openai::serverSentEvent(openai::chunk(id, created, model, delta, {})));
                }
                return !gone;   // the client left: stop the generation
            }, model, start, id, "api");
        }
        catch (const std::exception& e) {
            if (!started) throw;   // nothing has left yet: the error has its status
            // The status line is gone: the error travels in the body.
            if (chat.stream) {
                write(openai::serverSentEvent(openai::errorBody(e.what(), "server_error")));
                write(openai::serverSentDone);
            }
            else
                write(openai::errorBody(e.what(), "server_error").dump());
            return;
        }
        const auto closing = assembler.finish();   // a call whose arguments never came
        if (gone || (request.clientGone && request.clientGone())) return;
        if (!chat.stream) {
            write(openai::completion(id, created, model, assembler, stats).dump());
            return;
        }
        for (const auto& delta : closing)
            if (!gone) gone = !write(openai::serverSentEvent(openai::chunk(id, created, model, delta, {})));
        if (gone) return;
        write(openai::serverSentEvent(openai::chunk(id, created, model, Json::object(), assembler.finishReason(stats))));
        if (chat.includeUsage) write(openai::serverSentEvent(openai::usageChunk(id, created, model, stats)));
        write(openai::serverSentDone);
    }
}   // namespace

std::shared_ptr<void> admitHttp() {
    if (!services) return nullptr;
    Services* s = services.get();
    const std::scoped_lock lock(s->mutex);
    if (s->shuttingDown) return nullptr;
    ++s->httpActive;
    return std::shared_ptr<void>(s, [](Services* service) {
        const std::scoped_lock lock(service->mutex);
        if (--service->httpActive == 0) service->httpIdle.notify_all();
    });
}

void quiesce() {
    if (!services) return;
    {
        const std::scoped_lock lock(services->mutex);
        services->shuttingDown   = true;
        services->sink           = nullptr;
        services->generationSink = nullptr;
    }
    ++services->stops;
    services->wake.notify_all();
    services->queued.notify_all();
}

void handleHttp(const HttpRequest& request, const std::function<void(int, const std::string&)>& begin, const std::function<bool(const std::string&)>& write) {
    try {
        if (!services) throw openai::Error(503, "server_error", "services not started");
        Services& s = *services;
        // On this machine alone a web page could still reach the server: through another site (Origin) or through a name that
        // points here (DNS rebinding, Host). Beyond this machine the token is what lets a client in.
        if (!s.remote && !request.host.empty() && !isLocalHost(request.host))
            throw openai::Error(403, "invalid_request_error", "the Host header is not this machine: refused");
        if (!sameOrigin(request)) throw openai::Error(403, "invalid_request_error", "cross-origin requests are refused");
        if (!s.apiToken.empty() && !hasToken(request, s.apiToken)) {
            openai::Error error(401, "invalid_request_error", "Incorrect API key provided: send the access token of LocalMind as a bearer token");
            throw error;
        }
        if (request.path == "/v1/models") {
            if (request.method != "GET" && request.method != "HEAD") throw openai::Error(405, "invalid_request_error", "use GET on /v1/models");
            Json data = Json::array();
            if (const auto model = loadedModelName(s); !model.empty())
                data.push(Json::object().set("id", model).set("object", "model").set("created", openai::now()).set("owned_by", "localmind"));
            sendJson(begin, write, 200, Json::object().set("object", "list").set("data", std::move(data)));
        }
        else if (request.path == "/v1/chat/completions") {
            if (request.method != "POST") throw openai::Error(405, "invalid_request_error", "use POST on /v1/chat/completions");
            chatCompletions(s, request, begin, write);
        }
        else
            throw openai::Error(404, "invalid_request_error", "no such endpoint: " + request.path);
    }
    catch (const openai::Error& e) {
        sendJson(begin, write, e.status, openai::errorBody(e));
    }
    catch (const std::exception& e) {
        sendJson(begin, write, 500, openai::errorBody(e.what(), "server_error"));
    }
}

std::string benchmark(const BenchmarkOptions& options, const std::function<void(double, const std::string&)>& progress, const std::function<bool()>& cancelled) {
    if (!services) return R"({"error":"services not started"})";
    try {
        std::vector<settings::Values> configurations;
        if (!options.settings.empty()) {
            auto& values = configurations.emplace_back();
            for (const auto& assignment : options.settings) values.parse(assignment);
        }
        if (!options.answers.empty() && (options.quality.empty() || !options.against.empty() || !options.prompts.empty() || options.noTasks))
            throw std::runtime_error("--judge reads the answers to the workload of --quality with one configuration: it goes with neither --against, --only nor --no-tasks");
        if (!options.quality.empty()) {
            if (options.optimise || options.traceOverhead) throw std::runtime_error("--quality compares the settings with those of --against, and nothing else");
            // The same settings on both sides are allowed: that is how the noise of a configuration against itself is known.
            const Comparison comparison{options.against, {}, options.quality, {options.prompts, !options.noTasks}, options.answers};
            return runBenchmark(*services, options.repository, options.level, configurations, false, false, false, progress, cancelled, &comparison).dump();
        }
        if (!options.against.empty() || options.traceOverhead) {
            if (options.optimise) throw std::runtime_error("a comparison of two configurations does not search: leave out --optimise");
            const Comparison comparison{options.against,
                                        {.pairs = options.pairs, .traceSecond = options.traceOverhead, .withImage = options.withImage, .fixedRoutes = options.fixedRoutes}};
            return runBenchmark(*services, options.repository, options.level, configurations, false, false, false, progress, cancelled, &comparison).dump();
        }
        return runBenchmark(*services, options.repository, options.level, configurations, options.reference, options.optimise, false, progress, cancelled, nullptr, options.altering).dump();
    }
    catch (const std::exception& e) {
        return Json::object().set("error", e.what()).dump();
    }
}

std::vector<SettingFlag> settingFlags() {
    std::vector<SettingFlag> flags;
    for (const auto& setting : settings::all())
        flags.push_back({"--" + std::string(setting.flag), std::string(setting.id),
                         setting.flagValue.isNull() ? std::string{} : setting.flagValue.asBool() ? "on" : "off", std::string(setting.flagHelp)});
    return flags;
}

std::string checkSetting(const std::string& assignment) {
    try {
        settings::Values().parse(assignment);
        return {};
    }
    catch (const std::invalid_argument& e) {
        return e.what();
    }
}

const char* version() {
    return LOCALMIND_VERSION_TEXT;   // the project's, from CMakeLists.txt: measurements of another version are out of date
}

void start(const Options& options) {
    if (services) return;
    if (options.remote && options.apiToken.empty()) throw std::runtime_error("a server that listens beyond this machine needs an API token");
    std::optional<tools::Builtins> builtins;   // made first: a folder that is not one is refused before anything starts
    if (!options.remote) builtins.emplace(std::filesystem::path(std::u8string(options.toolsDirectory.begin(), options.toolsDirectory.end())));
    hw::showHiddenCopyEngines();   // while this is the only thread
    services     = std::make_unique<Services>();
    Services& s  = *services;
    s.builtins   = std::move(builtins);
    s.inventory  = hw::probe();
    s.sampler    = std::make_unique<hw::Sampler>(s.inventory);
    s.lastSample = s.sampler->sample();
    std::string models = options.modelsDirectory;
    if (models.empty()) models = util::env("LOCALMIND_MODELS");
    if (models.empty()) models = (util::dataDirectory() / "models").string();
    s.apiToken = options.apiToken;
    s.remote   = options.remote;
    s.hub = std::make_unique<hub::Hub>(models);
    s.opensOnBenchmark = options.opensOnBenchmark;
    if (!options.mockTokenizer.empty()) {   // a scripted model, loaded from the start
        s.mockTokenizer     = options.mockTokenizer;
        s.engine            = engine::loadMock(options.mockTokenizer);
        s.engineRepository  = mockRepository;
        s.engineDescription = s.engine->description().set("images", s.engine->acceptsImages());
        s.promptTokenizer   = std::make_shared<const Tokenizer>(s.engine->tokenizer());
        s.promptWindow      = s.engine->contextWindow();
    }
    for (const auto& m : s.machines())
        if (!m.vramKnown && m.vulkanIndex >= 0) s.reserved[m.vulkanIndex] = hw::deviceBudget(m.vulkanIndex).bytes;
    if (const auto saved = util::readFile(s.benchFile())) {
        try {
            const Json all = Json::parse(*saved);
            s.memoryBench  = all["memory"];
            s.gpuBench     = all["gpu"];
            s.diskBench    = all["disk"];
            s.expertBench  = all["experts"];
        }
        catch (const std::exception&) {
        }
    }
    for (int i = 0; i < 6; ++i)
        s.workers.emplace_back([&s] {
            while (true) {
                std::function<void()> job;
                {
                    std::unique_lock lock(s.mutex);
                    s.queued.wait(lock, [&] { return s.stopping || !s.queue.empty(); });
                    if (s.stopping) return;
                    job = std::move(s.queue.front());
                    s.queue.pop_front();
                }
                job();
            }
        });
    s.server    = std::thread([&s] { serveLoop(s); });
    s.telemetry = std::thread([&s] { telemetryLoop(s); });
    s.warmer    = std::thread([&s] { warmLoop(s); });
}

void stop() {
    if (!services) return;
    {
        const std::scoped_lock lock(services->mutex);
        services->stopping       = true;
        services->sink           = nullptr;
        services->generationSink = nullptr;
    }
    services->shuttingDown   = true;
    ++services->stops;
    {   // the requests of the API in flight leave (their generations stop at the next token) before anything is destroyed
        std::unique_lock lock(services->mutex);
        services->httpIdle.wait(lock, [&] { return services->httpActive == 0; });
    }
    {
        const Wanted           wanted(*services);
        const EngineAlone      engineLock(*services);   // waits for the generations in progress
        saveProfile(*services);
        services->engine.reset();
    }
    services->wake.notify_all();
    services->queued.notify_all();
    for (auto& worker : services->workers) worker.join();
    services->ordered.notify_all();
    services->server.join();
    services->telemetry.join();
    services->warmer.join();
    services.reset();
}

void onTelemetry(std::function<void(const std::string&)> sink) {
    if (!services) return;
    const std::scoped_lock lock(services->mutex);
    services->sink = std::move(sink);
}

void onGeneration(std::function<void(const std::string&)> sink) {
    if (!services) return;
    const std::scoped_lock lock(services->mutex);
    services->generationSink = std::move(sink);
}

void call(const std::string& method, const std::string& arguments, std::function<void(const std::string&)> done) {
    if (!services) {
        done(R"({"error":"services not started"})");
        return;
    }
    {
        const std::scoped_lock lock(services->mutex);
        services->queue.emplace_back([method, arguments, done = std::move(done)] { done(execute(*services, method, arguments)); });
    }
    services->queued.notify_one();
}

ModelNews modelNews(double opened, double serial) {
    ModelNews out;
    out.state = "none";
    if (!services) return out;
    constexpr double      lease = 10;    // seconds: a page hidden by the system may ask only once per second
    constexpr std::size_t limit = 128;   // tokens per answer, about half a megabyte
    auto&                 s     = *services;
    s.probeUntil                = util::seconds() + lease;
    {
        const std::scoped_lock lock(s.mutex);
        if (!s.engineRepository.empty()) out.state = s.probed ? "following" : s.probeRefused ? "unsupported" : "waiting";
    }
    const auto known = [](double value) { return value > 0 ? static_cast<std::uint64_t>(value) : 0; };   // a page sends any number
    const auto news  = s.probe.since(known(opened), known(serial), limit);
    out.opened       = static_cast<double>(news.opened);
    out.serial       = static_cast<double>(news.serial);
    out.more         = news.more;
    out.first        = static_cast<double>(news.first);
    out.end          = static_cast<double>(news.end);
    out.layers       = static_cast<std::uint32_t>(news.shape.layers);
    out.streams      = static_cast<std::uint32_t>(news.shape.streams);
    out.routedLayers = static_cast<std::uint32_t>(news.shape.routedLayers);
    out.expertsPerToken = static_cast<std::uint32_t>(news.shape.expertsPerToken);
    out.experts         = static_cast<std::uint32_t>(news.shape.experts);
    for (const auto& token : news.tokens) {
        out.positions.push_back(static_cast<double>(token.position));
        out.norms.insert(out.norms.end(), token.norms.begin(), token.norms.end());
        out.chosen.insert(out.chosen.end(), token.experts.begin(), token.experts.end());
        out.weights.insert(out.weights.end(), token.weights.begin(), token.weights.end());
    }
    return out;
}

ModelCloud modelCloud(double layer, double opened, double serial) {
    ModelCloud out;
    out.state = "none";
    if (!services) return out;
    constexpr double        lease = 10;                          // seconds, as modelNews()
    constexpr std::uint64_t bytes = std::uint64_t{128} << 20;    // 273 tokens of Mistral 5 Nano
    auto&                   s     = *services;
    {
        const std::scoped_lock lock(s.mutex);
        s.statesUntil = util::seconds() + lease;
        s.probe.keepStates(bytes);
        if (!s.engineRepository.empty()) out.state = s.probed ? "following" : s.probeRefused ? "unsupported" : "waiting";
    }
    out.capacity = static_cast<std::uint32_t>(s.probe.stateCapacity());
    if (s.probed && out.capacity == 0) out.state = "unsupported";
    const auto whole = [](double value) { return value > 0 && value < 1e15 ? static_cast<std::uint64_t>(value) : 0; };   // a page sends any number
    auto       cloud = s.probe.cloud(static_cast<std::size_t>(whole(layer)), whole(opened), whole(serial));
    out.same         = cloud.same;
    out.opened   = static_cast<double>(cloud.opened);
    out.serial   = static_cast<double>(cloud.serial);
    out.share    = cloud.share;
    out.positions.assign(cloud.positions.begin(), cloud.positions.end());
    out.x        = std::move(cloud.x);
    out.y        = std::move(cloud.y);
    Json words   = Json::array();
    for (const auto& word : cloud.words) words.push(shownText(word));
    out.words    = words.dump();
    return out;
}

std::string load(const std::string& repository, const std::vector<std::string>& assignments) {
    settings::Values values;
    for (const auto& assignment : assignments) values.parse(assignment);
    return Json::parse(callNow("load", Json::object().set("repository", repository).set("settings", values.toJson()).dump()))["error"].asString();
}

std::string callNow(const std::string& method, const std::string& arguments) {
    if (!services) return R"({"error":"services not started"})";
    return execute(*services, method, arguments);
}

}   // namespace lm::api
