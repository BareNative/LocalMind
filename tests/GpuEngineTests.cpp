// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: Scenarios of the engine whose sublayers run as programs on a GPU, against the CPU engine, on the synthetic checkpoint of TinyModel.hpp.
// Thread: main thread | Alloc: heap
// LLM: LOCALMIND_TEST_SOFTWARE_GPU=1 runs them on lavapipe and fails when none is found (the CI does); name a new scenario in .github/scripts/test-lavapipe.sh

// Every standard header TinyModel.hpp uses comes before the first import (GCC rejects them after it).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "TinyModel.hpp"

import lm.compute;
import lm.engine;
import lm.cuda;
import lm.d3d12;
import lm.hip;
import lm.json;
import lm.metal;
import lm.hw;
import lm.insight;
import lm.routes;
import lm.settings;
import lm.tokenizer;

using namespace webfront::bdd;

#include "Adapters.hpp"
#include "EngineOnAdapter.hpp"
#include "ConversationChecks.hpp"

namespace {

using Logits = std::vector<std::vector<float>>;

/// The largest difference between two readings, relative to the largest logit of the reference; infinite when a logit is
/// not finite or the readings have not the same length.
double difference(const Logits& reference, const Logits& other) {
    if (reference.size() != other.size()) return std::numeric_limits<double>::infinity();
    double worst = 0, scale = 0;
    for (std::size_t t = 0; t < reference.size(); ++t)
        for (std::size_t i = 0; i < reference[t].size(); ++i) {
            if (!std::isfinite(reference[t][i]) || !std::isfinite(other[t][i])) return std::numeric_limits<double>::infinity();
            worst = std::max(worst, static_cast<double>(std::fabs(reference[t][i] - other[t][i])));
            scale = std::max(scale, static_cast<double>(std::fabs(reference[t][i])));
        }
    return scale > 0 ? worst / scale : 1;
}

Logits feed(lm::engine::Engine& engine, std::span<const std::int32_t> ids) {
    Logits out;
    for (const auto id : ids) out.push_back(*engine.forward(id, true));
    return out;
}

std::vector<std::int32_t> generate(lm::engine::Engine& engine, const std::string& question) {
    std::vector<std::int32_t>   ids;
    lm::engine::SamplingOptions options;
    options.temperature = 0;
    options.maxTokens   = 12;
    engine.generate({{"system", "You are the assistant of a small library. Answer briefly and plainly."}, {"user", question}}, options, [&](const lm::engine::TokenEvent& event) {
        ids.push_back(event.id);
        return true;
    });
    return ids;
}

/// Runs `check` on every adapter, through each API that drives it (software ones only on request) with the engine of the CPU as the reference.
void onEveryAdapter(void (*check)(const lm::model::ModelInfo&, const Adapter&)) {
    const bool softwareGpu    = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
    int        tested         = 0;
    int        softwareTested = 0;
    if (lm::compute::available()) {
        const tiny::Checkpoint checkpoint;
        const auto             info = checkpoint.info();
        for (const auto& gpu : adapters()) {
            if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
            std::printf("GPU programs on %s\n", gpu.name.c_str());
            check(info, gpu);
            ++tested;
            if (gpu.kind == lm::hw::GpuKind::software) ++softwareTested;
        }
    }
    if (softwareGpu) expect(softwareTested > 0, "a software rasteriser was tested (LOCALMIND_TEST_SOFTWARE_GPU is set)");
    else if (tested == 0) skip("no Vulkan adapter other than a software rasteriser");
}

/// Every way the engine reads tokens, the recurrent state following on the device as it does on the host.
void everyReading(const lm::model::ModelInfo& info, const Adapter& gpu) {
    lm::engine::LoadOptions options;
    const auto              cpu = loadAsAsked(info, options);
    options.gpu                 = gpu.vulkanIndex;
    options.deviceApi           = gpu.api;
    const auto device           = loadAsAsked(info, options);
    expect(device->description()["mixersOnDevice"].asNumber() == 2, "both GDP mixers of the checkpoint run on the adapter");
    expect(device->description()["feedForwardsOnDevice"].asNumber() > 0, "and its feed-forward sublayers");
    expect(device->description()["attentionsOnDevice"].asNumber() > 0, "and its sparse attention layers");
    options.devicePrograms = false;
    const auto onHost      = loadAsAsked(info, options);
    expect(onHost->description()["mixersOnDevice"].asNumber() == 0 && onHost->description()["feedForwardsOnDevice"].asNumber() == 0, "and on the host on request");

    // Longer than the piece a program takes, so that a chunk is split.
    const auto ids = cpu->tokenizer().encode("A library opens at nine and closes at five; a book is lent for three weeks and renewed once.");
    expect(ids.size() > 48, "the sequence is longer than one program");
    const Logits reference = feed(*cpu, ids);
    const Logits one       = feed(*device, ids);
    const double alone     = difference(reference, one);

    device->reset();
    const double together = difference(reference, device->forwardMany(ids));
    // Taking tokens back puts the state on the device as it was after the last one kept: the next logits say so.
    const std::size_t kept = 40;
    device->rollBack(kept);
    const Logits after = feed(*device, std::span(ids).subspan(kept));
    const double back  = difference(Logits(reference.begin() + kept, reference.end()), after);

    std::printf("GPU mixers: logits differ from the CPU's by %.2e (token by token), %.2e (together), %.2e (after taking back)\n", alone, together, back);
    expect(alone < 1e-3, "token by token, the logits are those of the CPU engine");
    expect(together < 1e-3, "read together too");
    expect(back < 1e-3, "and after taking tokens back");

    // Generations: a prompt read in chunks, a second conversation that starts from the kept prefix, the first one again.
    cpu->reset();
    device->reset();
    device->setPromptChunk(7);
    bool same = true;
    for (const char* question : {"When is the library open?", "How long may I keep a book?", "How long may I keep a book?", "When is the library open?"})
        same = generate(*cpu, question) == generate(*device, question) && same;
    expect(same, "conversations that reuse the state, saved and restored, generate what the CPU generates");

    // Beyond the positions the device holds, the attention goes on on the host, from the rows the device wrote.
    lm::engine::LoadOptions small = options;
    small.devicePrograms          = true;
    small.deviceCachePositions    = 24;
    const auto overflowing        = loadAsAsked(info, small);
    const double beyond           = difference(reference, feed(*overflowing, ids));
    overflowing->reset();
    const double beyondTogether = difference(reference, overflowing->forwardMany(ids));
    std::printf("GPU attention beyond the cache of the device: %.2e, %.2e\n", beyond, beyondTogether);
    expect(beyond < 1e-3 && beyondTogether < 1e-3, "a conversation longer than the cache of the device reads the same");

    // After a reset, a chunk read on the host and cut back below the cache: the device must not attend the rows it had of the
    // conversation before.
    overflowing->reset();
    feed(*overflowing, std::vector<std::int32_t>(ids.rbegin(), ids.rend()));
    overflowing->reset();
    overflowing->forwardMany(ids);
    overflowing->rollBack(10);
    const double cut = difference(Logits(reference.begin() + 10, reference.end()), feed(*overflowing, std::span(ids).subspan(10)));
    std::printf("GPU attention after a reset and a cut: %.2e\n", cut);
    expect(cut < 1e-3, "and the device forgets the rows of the conversation before");

    // A budget that holds the matrices and little more: the attention caches shrink or go, the other sublayers stay.
    lm::engine::LoadOptions tight = small;
    tight.deviceCachePositions    = 4096;
    tight.vramBudgetBytes         = static_cast<std::uint64_t>(device->description()["matrixBytes"].asNumber()) + 250000;
    const auto constrained        = loadAsAsked(info, tight);
    expect(constrained->description()["mixersOnDevice"].asNumber() == 2 && constrained->description()["feedForwardsOnDevice"].asNumber() > 0,
           "a tight budget keeps the mixers and the feed-forwards on the device");
    expect(difference(reference, feed(*constrained, ids)) < 1e-3, "and reads the same");

    // With every expert on the device, one program computes a whole token.
    expect(device->description()["wholeTokenOnDevice"].asBool(false), "every block is on the device");
    device->reset();
    feed(*device, ids);
    expect(device->stats().tokenPrograms == ids.size() && device->stats().expertMisses == 0, "one program per token when the device holds every expert");
    // With a few expert slots, the program stops at the routers that ask for another, and the host takes over from there.
    const auto         description = device->description();
    const double       expertBytes = static_cast<double>(tiny::Shape{}.hidden * tiny::Shape{}.latent) * 17 / 16;
    lm::engine::LoadOptions few    = options;
    few.devicePrograms             = true;
    few.vramBudgetBytes            = budgetOfFewExperts(info, few, expertBytes);
    const auto         scarce      = loadAsAsked(info, few);
    expect(scarce->description()["wholeTokenOnDevice"].asBool(false) && scarce->description()["expertSlots"].asNumber() < description["expertSlots"].asNumber(), "a cache of a few experts");
    const auto   routedFirst = feed(*scarce, ids);
    const double missed      = difference(reference, routedFirst);
    std::printf("GPU token programs with %d expert slots: %.2e, %llu programs for %zu tokens\n", static_cast<int>(scarce->description()["expertSlots"].asNumber()), missed,
                static_cast<unsigned long long>(scarce->stats().tokenPrograms), ids.size());
    expect(missed < 1e-3, "reads the same");
    expect(scarce->stats().tokenPrograms > ids.size() && scarce->stats().expertMisses > 0 && scarce->stats().expertHits > 0, "stopping where experts are missing");
    const auto misses = scarce->stats().expertMisses;
    // Read together, longer than one program takes: the experts of the device go in programs, those it lacks are computed beside them.
    scarce->reset();
    const auto   sentBefore = scarce->deviceActivity();
    const double grouped    = difference(reference, scarce->forwardMany(ids));
    const auto   sentAfter  = scarce->deviceActivity();
    expect(grouped < 1e-3, "and so does a chunk whose experts are partly on the device");
    expect(sentAfter.expertBatches == sentBefore.expertBatches && sentAfter.programs > sentBefore.programs, "whose tokens do not submit their experts one after the other");
    // A block routes before its mixer, and the host takes the choice of the card; without the helper the mixer comes first and the
    // host routes again. Only the order of independent steps differs: the same bits, and the same experts asked of the host.
    lm::engine::LoadOptions inOrder   = few;
    inOrder.prefetch                  = false;
    const auto mixerFirst             = loadAsAsked(info, inOrder);
    expect(feed(*mixerFirst, ids) == routedFirst, "routing before the mixer or after it gives the same logits, bit for bit");
    expect(mixerFirst->stats().expertMisses == misses, "and misses the same experts");

    // The rows of a workgroup are a choice of speed; HIP has its own.
    lm::engine::LoadOptions narrow = options;
    narrow.devicePrograms          = true;
    narrow.rowsPerGroup            = 1;
    narrow.pairedExperts           = false;
    const auto split               = loadAsAsked(info, narrow);
    if (gpu.api == lm::compute::Api::vulkan) {
        expect(split->description()["rowsPerGroup"].asNumber() == 1 && lm::engine::inUse(narrow, *split)["rowsPerGroup"].asNumber() == 1, "the engine says how many rows a workgroup computes");
        expect(lm::engine::inUse(narrow, *split)["pairedExperts"].asString() == "off", "and that it does not decode the experts by pairs when told not to");
        expect(difference(reference, feed(*split, ids)) < 1e-3, "and the logits are those of the CPU engine");
    }

    // The drafter has tokens read together and taken back at every step of a generation.
    options.devicePrograms = true;
    options.drafter        = true;
    const auto drafting    = loadAsAsked(info, options);
    cpu->reset();
    expect(generate(*drafting, "When is the library open?") == generate(*cpu, "When is the library open?"), "with multi-token prediction, the same generation");
}

/// LOCALMIND_COURIER as asked, until the end of the scope.
class Courier {
public:
    explicit Courier(const char* wanted) {
        if (const char* const value = std::getenv(name)) given = value;
        set(wanted);
    }
    ~Courier() { set(given.c_str()); }
    Courier(const Courier&)            = delete;
    Courier& operator=(const Courier&) = delete;

private:
    static constexpr const char* name = "LOCALMIND_COURIER";
    std::string                  given;

    static void set(const char* value) {
#if defined(_WIN32)
        ::_putenv_s(name, value);
#else
        ::setenv(name, value, 1);
#endif
    }
};

/// Threads of the processor copy the experts the cache lacks into the memory of the device while it computes (docs/adr/0174). The places they
/// are copied to serve again and again: a program that read one too early would compute the expert that was there before.
void expertsCarried(const lm::model::ModelInfo& info, const Adapter& gpu) {
    lm::engine::LoadOptions options;
    options.gpu            = gpu.vulkanIndex;
    options.deviceApi      = gpu.api;
    const auto   whole     = loadAsAsked(info, options);
    const auto   ids       = whole->tokenizer().encode("A library opens at nine and closes at five; a book is lent for three weeks and renewed once.");
    const Logits reference = feed(*whole, ids);
    whole->reset();
    const auto together    = whole->forwardMany(std::span(ids).first(4));
    options.deviceExperts    = 5;
    options.missingExperts   = lm::engine::MissingExperts::inPlace;
    options.expertArenaBytes = std::uint64_t{1} << 24;
    for (const char* const wanted : {"0", "1"}) {
        const Courier courier(wanted);
        const auto    engine = loadAsAsked(info, options);
        const auto    told   = engine->description();
        if (!told["expertArenaFromDriver"].asBool(false)) return;   // the processor computes them
        const bool carries = told["carriesExperts"].asBool(false);
        expect(!carries || *wanted == '1', "no thread copies them when told not to");
        std::printf("%s: LOCALMIND_COURIER=%s, %s\n", gpu.name.c_str(), wanted, carries ? "threads copy the experts" : "the device reads them");
        for (int again = 0; again < 4; ++again) {
            engine->reset();
            expect(feed(*engine, ids) == reference, "one token at a time, the logits of a cache that holds every expert");
            engine->reset();
            expect(engine->forwardMany(std::span(ids).first(4)) == together, "and four tokens together");
        }
        expect(engine->stats().expertMisses > 0, "experts were missing");
    }
}

/// The device computes the experts its cache lacks, read in the expert arena: the logits are then those of a cache
/// that holds them all, bit for bit, whatever its size and that of the arena.
void missingOnTheDevice(const lm::model::ModelInfo& info, const Adapter& gpu) {
    using lm::engine::MissingExperts;
    lm::engine::LoadOptions options;
    options.gpu            = gpu.vulkanIndex;
    options.deviceApi      = gpu.api;
    const auto   whole     = loadAsAsked(info, options);
    const auto   ids       = whole->tokenizer().encode("A library opens at nine and closes at five; a book is lent for three weeks and renewed once.");
    const Logits reference = feed(*whole, ids);
    expect(whole->description()["missingExperts"].asString() == "processor", "a cache that holds every expert lacks none");
    struct Way {
        MissingExperts missing;
        std::uint64_t  arena;
    };
    constexpr std::uint64_t some = 1, most = 15 * 8192, every = std::uint64_t{1} << 24;   // `some`: no more than a token asks of a layer; `most`: 15 of the 16 experts
    for (const Way way : {Way{MissingExperts::inPlace, some}, Way{MissingExperts::inPlace, most}, Way{MissingExperts::inPlace, every}})
        for (const std::size_t slots : {5U, 9U})
            for (const bool prefetch : {true, false}) {
                options.deviceExperts    = slots;
                options.missingExperts   = way.missing;
                options.expertArenaBytes = way.arena;
                options.prefetch         = prefetch;
                const auto engine        = loadAsAsked(info, options);
                const auto told          = engine->description();
                const auto asked         = lm::engine::missingExpertsNames[static_cast<std::size_t>(way.missing)];
                if (way.missing == MissingExperts::inPlace && !told["expertArenaFromDriver"].asBool(false)) {
                    expect(told["missingExperts"].asString() == "processor", "without an arena the device reads, the processor computes them");
                    continue;
                }
                expect(told["missingExperts"].asString() == asked && lm::engine::inUse(options, *engine)["missingExperts"].asString() == asked, "the engine says where they are computed");
                lm::routes::Recorder recorder;
                engine->setRouteRecorder(&recorder);
                expect(feed(*engine, ids) == reference, "the logits of a cache that holds every expert, bit for bit");
                if (way.missing == MissingExperts::inPlace) expect(told["keepsReadExperts"].asBool(true) == (way.arena != some && gpu.api == lm::compute::Api::vulkan), "an arena that lacks few experts lets the device keep those it reads there");
                const auto stats = engine->stats();
                expect(stats.expertMisses > 0 && stats.expertUploads > 0 && stats.expertHits + stats.expertMisses == stats.expertReads, "experts were missing, and some came into the cache");
                // What a prompt read together leaves in the two memories: the processor computes there what the cache lacks.
                engine->reset();
                engine->forwardMany(ids);
                engine->setRouteRecorder(nullptr);
                expect(lm::routes::replay(recorder.text()).differences == 0, "what the cache and the arena did replays");
                engine->reset();
                const auto before = engine->stats().tokenPrograms;
                expect(feed(*engine, ids) == reference, "and the same again from other caches");
                const auto programs = engine->stats().tokenPrograms - before;
                if (way.missing == MissingExperts::inPlace && way.arena == every) expect(programs == ids.size(), "in one program per token when the arena holds what the cache lacks");
            }
    options.missingExperts   = MissingExperts::automatic;
    options.expertArenaBytes = every;
    const auto chosen        = loadAsAsked(info, options)->description();
    const auto measured      = chosen["missingExpertsMeasured"];
    const bool faster        = measured["linkSeconds"].asNumber() < measured["processorSeconds"].asNumber();
    if (chosen["expertArenaFromDriver"].asBool(false)) {
        std::printf("missing experts on %s: %.3f ms by the processor, %.3f ms over the link\n", gpu.name.c_str(), 1e3 * measured["processorSeconds"].asNumber(), 1e3 * measured["linkSeconds"].asNumber());
        expect(measured["linkSeconds"].asNumber() > 0 && (chosen["missingExperts"].asString() == "link") == faster, "nobody asked: the faster of the two, as measured at load");
        // An arena that lacks experts leaves the choice to the same measurement, as long as the driver gives the whole of it (docs/adr/0205).
        options.expertArenaBytes = 9 * 8192;
        const auto lacking       = loadAsAsked(info, options)->description();
        const auto timed         = lacking["missingExpertsMeasured"];
        if (lacking["expertArenaFromDriver"].asBool(false))
            expect((lacking["missingExperts"].asString() == "link") == (timed["linkSeconds"].asNumber() < timed["processorSeconds"].asNumber()) && lacking["landingExperts"].asInt() == 0, "nor does an arena that lacks experts decide of itself");
        options.expertArenaBytes = every;
        // Without a profile, every expert is brought in before anyone asks for it (docs/adr/0156).
        options.missingExperts = MissingExperts::inPlace;
        const auto fresh       = loadAsAsked(info, options);
        while (fresh->warm(5)) {
        }
        fresh->reset();   // the figures start over: what warm() read is not counted
        expect(feed(*fresh, ids) == reference && fresh->stats().expertReads > 0 && fresh->stats().ssdReads == 0, "a first use reads no expert from the storage");
        // A request that does not wait for that brings them in itself, before its prompt and beside its answer (docs/adr/0169).
        const auto hurried = loadAsAsked(info, options);
        expect(generate(*hurried, "When is the library open?") == generate(*fresh, "When is the library open?"), "asked before the memories are full, the same answer");
        expect(hurried->stats().cacheUsed == hurried->stats().cacheSlots, "and the cache of the device is full after it");
        while (hurried->warm(5)) {
        }
        hurried->reset();
        expect(feed(*hurried, ids) == reference && hurried->stats().ssdReads == 0, "what was left comes in afterwards");
        options.expertArenaBytes = 1;
        expect(!loadAsAsked(info, options)->warm(5), "unless the two memories cannot hold them all");
        options.expertArenaBytes = every;
        options.missingExperts = MissingExperts::automatic;
        // Memory that the driver has to share with the other programs is not taken beyond the room left there (docs/adr/0150).
        options.deviceHostBytes = 1;
        const auto bounded      = loadAsAsked(info, options);
        expect(bounded->description()["expertArenaSlots"].asInt() > 0 && !bounded->description()["expertArenaFromDriver"].asBool(true), "without room in the memory shared with the device, the arena is in that of the process");
        expect(feed(*bounded, ids) == reference, "with the same logits");
        // Meant for the device, it takes what is left when that holds the experts the cache lacks.
        options.deviceHostBytes      = 12 * 8192;
        options.missingExperts       = MissingExperts::inPlace;
        options.expertArenaForDevice = true;
        const auto less              = loadAsAsked(info, options);
        expect(feed(*less, ids) == reference, "with a little less room, the same logits again");
        // The other programs may leave less than that, or nothing on a machine with one memory for all: the arena is then in that of the process.
        const bool shared = less->description()["expertArenaFromDriver"].asBool(false);
        if (!shared && lm::hw::sharedLeft(gpu.vulkanIndex) < options.deviceHostBytes) std::printf("the other programs leave too little memory to share with %s\n", gpu.name.c_str());
        else expect(shared && less->description()["expertArenaSlots"].asInt() < bounded->description()["expertArenaSlots"].asInt(), "and a smaller arena");
        options.drafter = options.drafterIfInPlace = true;
        const auto drafting = [&] { return loadAsAsked(info, options)->description(); };
        // The arena takes what the other programs leave at that moment: with less than a moment ago, the drafter may rightly go.
        if (const auto told = drafting(); shared && told["expertArenaFromDriver"].asBool(false) && told["expertArenaSlots"].asInt() >= less->description()["expertArenaSlots"].asInt())
            expect(told["drafter"].asBool(false), "a drafter nobody asked for stays while the cache holds many more experts than the arena lacks");
        else std::printf("the memory shared with %s shrank meanwhile\n", gpu.name.c_str());
        options.deviceHostBytes = 8 * 8192;
        expect(!drafting()["drafter"].asBool(true), "and goes when the arena lacks nearly as many as the cache holds");
        options.drafter = options.drafterIfInPlace = false;
        options.expertArenaForDevice = false;
        options.deviceHostBytes      = UINT64_MAX;
        // An arena that only the device would read goes back when the processor computes them.
        options.missingExperts       = MissingExperts::processor;
        const auto             beside = loadAsAsked(info, options);
        options.expertArenaForDevice = true;
        const auto             without = loadAsAsked(info, options);
        expect(beside->description()["expertArenaSlots"].asInt() > 0 && without->description()["expertArenaSlots"].asInt() == 0, "an arena asked for the device alone is given back when it does not read there");
        // Nor does a drafter nobody asked for stay there; one that was asked for does (docs/adr/0122).
        options.drafter = options.drafterIfInPlace = true;
        const auto dropped                         = loadAsAsked(info, options);
        expect(!dropped->description()["drafter"].asBool(true), "a drafter meant for a device that reads the arena is dropped when it does not");
        expect(feed(*dropped, ids) == reference, "and the logits are those of an engine without one");
        options.drafterIfInPlace = false;
        expect(loadAsAsked(info, options)->description()["drafter"].asBool(false), "a drafter that was asked for stays");
        options.drafter = false;
        const auto prompt = without->tokenizer().encode("A library opens at nine and closes at five.");
        expect(feed(*without, prompt) == feed(*beside, prompt), "and the logits are those of the mapped files");
    }
}

/// The program of a token recorded while the device computes the one before: it serves when that token is the next one, and is left
/// aside when the conversation went elsewhere in between.
void programsRecordedAhead(const lm::model::ModelInfo& info, const Adapter& gpu) {
    lm::engine::LoadOptions options;
    options.gpu         = gpu.vulkanIndex;
    options.deviceApi   = gpu.api;
    const auto   whole  = loadAsAsked(info, options);
    const auto   ids    = whole->tokenizer().encode("A library opens at nine and closes at five; a book is lent for three weeks and renewed once.");
    const auto   others = whole->tokenizer().encode("Rivers carry stones to the sea, and the winter carries them back.");
    const Logits first = feed(*whole, ids);
    whole->reset();
    const Logits second = feed(*whole, others);
    whole->reset();
    const std::size_t some = 5;
    whole->forwardMany(std::span(others).first(some + 1));
    const Logits third = feed(*whole, std::span(ids).subspan(some + 1));

    options.missingExperts   = lm::engine::MissingExperts::inPlace;
    options.expertArenaBytes = std::uint64_t{1} << 24;
    options.deviceExperts    = 9;
    const auto engine        = loadAsAsked(info, options);
    if (engine->description()["missingExperts"].asString() != "link") return;
    const auto ahead = [&] { return engine->stats().programsAhead; };
    expect(feed(*engine, ids) == first, "the logits of a cache that holds every expert, bit for bit");
    engine->reset();
    (void)feed(*engine, others);   // the arena has every expert from here on: no program stops for one
    engine->reset();
    auto before = ahead();
    expect(feed(*engine, ids) == first, "the same from other caches");
    expect(ahead() - before == ids.size() - 1, "every program but the first was recorded ahead");
    engine->reset();
    before = ahead();
    expect(feed(*engine, others) == second, "another conversation does not take the program of the one before");
    expect(ahead() - before == others.size() - 1, "its first program is its own");
    // As many rows as the program recorded ahead was made for, but of another text and read otherwise.
    engine->reset();
    (void)feed(*engine, std::span(ids).first(some));
    engine->reset();
    engine->forwardMany(std::span(others).first(some + 1));
    expect(feed(*engine, std::span(ids).subspan(some + 1)) == third, "nor does one that is as long by then");
}

/// The tokens of a pass of multi-token prediction go through every block in one program: each gets the logits it gets alone, bit for bit,
/// whether its experts are cached, read in the arena or fetched when the program stops, and any number of them can be taken back.
void passesOfSeveralTokens(const lm::model::ModelInfo& info, const Adapter& gpu) {
    lm::engine::LoadOptions options;
    options.gpu            = gpu.vulkanIndex;
    options.deviceApi      = gpu.api;
    options.devicePrograms = true;
    options.drafter        = true;
    const auto whole       = loadAsAsked(info, options);
    const auto prefix      = whole->tokenizer().encode("The library opens at nine.");
    const auto together    = whole->tokenizer().encode("Shutters");
    const auto afterwards  = whole->tokenizer().encode("on Sunday.");
    expect(together.size() == 8, "eight tokens: the one that is known, and as many as may be copied from an earlier passage");

    struct Kept {
        Logits                    pass, after;
        std::vector<std::int32_t> draft;
        bool                      operator==(const Kept&) const = default;
    };
    std::vector<Kept> references;   // of one token at a time, by how many tokens are kept
    for (std::size_t kept = 1; kept <= together.size(); ++kept) {
        whole->reset();
        feed(*whole, prefix);
        Kept& reference = references.emplace_back();
        reference.pass  = feed(*whole, std::span(together).first(kept));
        reference.draft = whole->draft(afterwards.front());
        reference.after = feed(*whole, afterwards);
    }
    const auto greedy = [](lm::engine::Engine& engine, std::uint32_t draftTokens, bool unlikely) {
        lm::engine::SamplingOptions sampling;
        sampling.temperature   = 0;
        sampling.maxTokens     = 16;
        sampling.draftTokens   = draftTokens;
        sampling.draftUnlikely = unlikely;
        std::vector<std::int32_t> ids;
        engine.reset();
        const auto stats = engine.generate({{"user", "When is the library open?"}}, sampling, [&](const lm::engine::TokenEvent& event) {
            ids.push_back(event.id);
            return true;
        });
        return std::make_pair(ids, stats.draftedTokens);
    };
    const auto          plain    = greedy(*whole, 0, false).first;
    int                 onDevice = 0;   // engines whose drafter is
    const std::uint64_t few = 8 * 8192;   // bytes: the eight experts four tokens may ask of a block, each in pages of its own, of the sixteen of the checkpoint
    struct Way {
        std::size_t   slots;   // of the cache; 0: every expert
        std::uint64_t arena;
        const char*   says;   // that the logits are those of one token at a time, in the pass and after it
    };
    for (const Way way : {Way{0, 0, "with every expert cached, the logits of one token at a time"}, Way{5, std::uint64_t{1} << 24, "with the others read in the arena, the same logits"}, Way{5, few, "with a program that stops for some, the same logits"}}) {
        lm::engine::LoadOptions asked = options;
        if (way.slots > 0) {
            asked.deviceExperts    = way.slots;
            asked.missingExperts   = lm::engine::MissingExperts::inPlace;
            asked.expertArenaBytes = way.arena;
        }
        const auto engine = loadAsAsked(info, asked);
        const auto told   = engine->description();
        if (!told["wholeTokenOnDevice"].asBool(false) || (way.slots > 0 && !told["expertArenaFromDriver"].asBool(false))) continue;
        onDevice += told["drafterOnDevice"].asBool(false) ? 1 : 0;
        const auto all = greedy(*engine, 3, true);
        expect(all.first == plain && all.second > 0, "the generation is the same when every proposal is judged");
        expect(greedy(*engine, 3, false).first == plain, "and when only those likely to be right are");
        // The best scores alone, or all of them: the same tokens, whether few are near the best one or too many for the list.
        std::uint64_t listed = 0;
        for (const float temperature : {0.0F, 0.02F, 1.0F}) {
            const auto drawn = [&](bool wholeScores) {
                lm::engine::SamplingOptions sampling;
                sampling.temperature   = temperature;
                sampling.seed          = 5;
                sampling.maxTokens     = 16;
                sampling.draftTokens   = 3;
                sampling.draftUnlikely = true;
                sampling.wholeScores   = wholeScores;
                std::vector<std::int32_t> ids;
                sampling.chosen = [&](std::int32_t id) { ids.push_back(id); };
                engine->reset();
                const auto stats = engine->generate({{"user", "When is the library open?"}}, sampling, [](const lm::engine::TokenEvent&) { return true; });
                return std::make_pair(ids, stats.listedScores);
            };
            const auto whole = drawn(true), best = drawn(false);
            expect(whole.first == best.first && whole.second == 0, "what is drawn from the best scores is what all of them give");
            listed += best.second;
        }
        expect(listed > 0 || !told["drafterOnDevice"].asBool(false) || engine->description()["backend"].asString() != "vulkan", "and some were drawn that way");
        const auto copying = [&](std::uint32_t most) {
            lm::engine::SamplingOptions sampling;
            sampling.temperature  = 0;
            sampling.maxTokens    = 40;
            sampling.repeatLength = 0;   // this model seldom repeats itself: what followed any token already read is proposed
            sampling.repeatTokens = most;
            std::vector<std::int32_t> ids;
            engine->reset();
            const auto stats = engine->generate({{"user", "one two three four five one two three four five one two three four five"}}, sampling, [&](const lm::engine::TokenEvent& event) {
                ids.push_back(event.id);
                return true;
            });
            return std::make_pair(ids, stats);
        };
        const auto [longIds, longStats]   = copying(7);
        const auto [shortIds, shortStats] = copying(3);
        std::printf("%s: %llu long copies, %llu tokens copied\n", gpu.name.c_str(), static_cast<unsigned long long>(longStats.longRepeats), static_cast<unsigned long long>(longStats.repeatedTokens));
        expect(longIds == shortIds && shortStats.longRepeats == 0, "copies of any length give the same tokens, and none is longer than asked");
        expect(way.arena == few || longStats.longRepeats > 0, "seven tokens are copied at once where a pass takes them");
        // How many depends on the time a recording takes beside that of a pass: none may be worth it on a model this small.
        std::printf("%s: %llu passes recorded ahead of %llu\n", gpu.name.c_str(), static_cast<unsigned long long>(engine->stats().programsAhead), static_cast<unsigned long long>(engine->stats().tokenPrograms));
        lm::routes::Recorder recorder;
        engine->setRouteRecorder(&recorder);
        bool                  stopped = false;
        std::set<std::string> positions;   // of the pass, that admissions into the cache were recorded at
        for (const std::size_t count : {2, 3, 4, 8}) {
            if (count == 8 && way.arena == few) continue;   // it cannot hold what eight tokens may ask of a block: they go one by one
            for (std::size_t kept = 1; kept <= count; ++kept) {
                engine->reset();
                feed(*engine, prefix);
                const auto before   = engine->stats().tokenPrograms;
                const auto recorded = recorder.lines().size();
                auto       pass     = engine->forwardMany(std::span(together).first(count));
                const auto programs = engine->stats().tokenPrograms - before;
                const auto lines    = recorder.lines();
                for (std::size_t l = recorded; l < lines.size(); ++l)
                    if (const auto line = lm::Json::parse(lines[l]); line["e"].asString() == "admit") positions.insert(line["p"].dump());
                stopped = stopped || programs > 1;
                expect(programs >= 1 && (way.arena == few || programs == 1), "one program for the pass, when all its experts are in reach");
                engine->rollBack(kept);
                pass.resize(kept);
                Kept found{.pass = std::move(pass), .after = {}, .draft = engine->draft(afterwards.front())};
                found.after = feed(*engine, afterwards);
                expect(found == references[kept - 1], way.says);
            }
        }
        expect(way.slots == 0 || positions.size() > 1, "what each token brings into the cache is recorded at its position");
        expect(stopped == (way.arena == few), "a small arena stops some passes, and nothing else does");
        engine->setRouteRecorder(nullptr);
        expect(lm::routes::replay(recorder.text()).differences == 0, "what the cache and the arena did replays");
    }
    expect(onDevice > 0 || !whole->description()["wholeTokenOnDevice"].asBool(false), "the drafter proposes on the device where there is room for its experts");
}

/// Conversations held together, each read a little in its turn: every one gets the bits it gets alone.
void conversationsHeld(const lm::model::ModelInfo& info, const Adapter& gpu) {
    lm::engine::LoadOptions options;
    options.gpu                  = gpu.vulkanIndex;
    options.deviceApi            = gpu.api;
    options.drafter              = true;
    options.missingExperts       = lm::engine::MissingExperts::inPlace;
    options.expertArenaBytes     = std::uint64_t{1} << 24;
    options.deviceCachePositions = 240;   // what the two longest texts take: no row to spare at the end, and each outgrows its first part
    const auto engine            = loadAsAsked(info, options);
    std::printf("%s: %d positions for the conversations\n", gpu.name.c_str(), static_cast<int>(engine->description()["cachePositions"].asNumber(0)));
    conversationsInTurns(*engine);
}

/// Passes of several conversations, with a cache of every expert, of few, and with an arena so small that some passes stop half way.
void conversationsShared(const lm::model::ModelInfo& info, const Adapter& gpu) {
    lm::engine::LoadOptions options;
    options.gpu                  = gpu.vulkanIndex;
    options.deviceApi            = gpu.api;
    options.drafter              = true;
    options.missingExperts       = lm::engine::MissingExperts::inPlace;
    options.expertArenaBytes     = std::uint64_t{1} << 24;
    options.deviceCachePositions = 512;
    for (const std::size_t slots : {std::size_t{0}, std::size_t{5}}) {
        if (slots > 0) options.deviceExperts = slots;
        const auto engine = loadAsAsked(info, options);
        const auto shared = conversationsTogether(*engine, 8);
        const auto stats  = engine->stats();
        std::printf("%s: %zu passes of several conversations, %llu recorded ahead, %llu experts missed\n", gpu.name.c_str(), shared, static_cast<unsigned long long>(stats.programsAhead), static_cast<unsigned long long>(stats.expertMisses));
        expect(stats.programsAhead > 5 || shared == 0 || slots == 0, "where experts are missing, the next pass is recorded while one is computed");
        // Metal rounds the norms in its own way: the scores are not computed in the pass, and the conversations go one after the other.
        // Nor does a pass wait for the processor: it has to find on the device, or in an arena the device reads, every expert it may ask for.
        const auto told    = engine->description();
        const bool reaches = slots == 0 || told["missingExperts"].asString() == "link";
        expect(shared > 20 || gpu.api != lm::compute::Api::vulkan || !reaches || !told["drafterOnDevice"].asBool(false), "the device takes them together");
    }
}

/// A desk where each request comes once `after` tokens have been given in all.
class Counter final : public lm::engine::Engine::Desk {
public:
    struct Asked {
        std::string                 question;
        std::size_t                 after = 0;
        lm::engine::SamplingOptions options;
        std::size_t                 leavesAfter = SIZE_MAX;   // tokens, when its client goes
        std::string                 role        = "user";
        std::vector<std::int32_t>   ids;
        lm::engine::Stats           stats;
        bool                        answered = false;
        lm::engine::Engine::Request request;
    };
    explicit Counter(std::vector<Asked>& all) : asked(all) {
        for (auto& one : asked) {
            one.request.messages = {{one.role, one.question}};
            one.request.options  = one.options;
            one.request.onToken  = [this, &one](const lm::engine::TokenEvent& event) {
                one.ids.push_back(event.id);
                order.push_back(static_cast<std::size_t>(&one - asked.data()));
                return one.ids.size() < one.leavesAfter;
            };
        }
    }
    lm::engine::Engine::Request* waiting() override { return next < asked.size() && order.size() >= asked[next].after ? &asked[next].request : nullptr; }
    void                         taken() override { ++next; }
    void                         answered(lm::engine::Engine::Request& request, const lm::engine::Stats& stats, std::exception_ptr failure) override {
        auto& one    = *std::ranges::find(asked, &request, [](Asked& a) { return &a.request; });
        one.stats    = stats;
        one.answered = failure == nullptr;
    }
    std::vector<std::size_t> order;   // whose each token was

private:
    std::vector<Asked>& asked;
    std::size_t         next = 0;
};

/// Requests that come while others are answered get the answers they get alone.
void requestsServed(const lm::model::ModelInfo& info, const Adapter& gpu) {
    lm::engine::LoadOptions options;
    options.gpu                  = gpu.vulkanIndex;
    options.deviceApi            = gpu.api;
    options.drafter              = true;
    options.missingExperts       = lm::engine::MissingExperts::inPlace;
    options.expertArenaBytes     = std::uint64_t{1} << 24;
    options.deviceExperts        = 5;
    options.deviceCachePositions = 16384;
    const auto  engine           = loadAsAsked(info, options);
    std::string text;
    for (int i = 0; i < 24; ++i) text += "Shelf " + std::to_string(i * 7) + " holds the books on rivers, stones and the winter; a reader keeps one for three weeks. ";
    lm::engine::SamplingOptions greedy;
    greedy.temperature = 0;
    greedy.maxTokens   = 60;
    auto seeded        = greedy;
    seeded.temperature = 1;
    seeded.seed        = 7;
    std::vector<Counter::Asked> asked;
    asked.push_back({.question = "When is the library open?", .after = 0, .options = greedy});
    asked.push_back({.question = text, .after = 10, .options = greedy});   // longer than a piece: the first goes on while it is read
    asked.push_back({.question = "Who keeps the key?", .after = 20, .options = greedy, .leavesAfter = 9});
    asked.push_back({.question = "Is it read?", .after = 25, .options = greedy, .role = "nobody"});   // refused, and it alone
    asked.push_back({.question = "How many readers came in May?", .after = 30, .options = greedy});
    asked.push_back({.question = "And in June?", .after = 40, .options = seeded});   // what is drawn from a seed waits for its turn
    asked.push_back({.question = "When is the library open?", .after = 41, .options = greedy});
    std::vector<std::vector<std::int32_t>> alone;
    std::vector<lm::engine::Stats>         figures;
    for (const auto& one : asked) {
        std::vector<std::int32_t> ids;
        engine->reset();
        if (one.role != "user") {
            figures.emplace_back(), alone.emplace_back();
            continue;
        }
        figures.push_back(engine->generate({{"user", one.question}}, one.options, [&](const lm::engine::TokenEvent& event) {
            ids.push_back(event.id);
            return ids.size() < one.leavesAfter;
        }));
        alone.push_back(std::move(ids));
    }
    engine->reset();
    Counter desk(asked);
    engine->serve(desk);
    std::size_t turns = 0;
    for (std::size_t i = 1; i < desk.order.size(); ++i) turns += desk.order[i] != desk.order[i - 1] ? 1 : 0;
    std::printf("%s: %zu requests served, %zu turns between them\n", gpu.name.c_str(), asked.size(), turns);
    for (std::size_t i = 0; i < asked.size(); ++i) {
        expect(asked[i].answered == (asked[i].role == "user") && asked[i].ids == alone[i], "each request gets the tokens it gets alone, and a malformed one an error");
        expect(asked[i].stats.generatedTokens == figures[i].generatedTokens && asked[i].stats.promptTokens == figures[i].promptTokens && asked[i].stats.stopReason == figures[i].stopReason, "and its own figures");
    }
    // One after the other, there are fewer turns than requests. How many more depends on the speed of the machine: the engine shares as long as it gains by it.
    const auto told = engine->description();
    const bool able = gpu.api == lm::compute::Api::vulkan && told["missingExperts"].asString() == "link" && told["drafterOnDevice"].asBool(false);
    expect(turns >= asked.size() || !able, "the answers advance together");
    const auto piece = told["pieceBeside"].asInt();
    std::printf("%s: %lld tokens of a prompt read at once beside other answers\n", gpu.name.c_str(), static_cast<long long>(piece));
    expect((piece >= 512 && piece <= 4096) || std::getenv("LOCALMIND_PIECE_BESIDE") != nullptr, "a long prompt is cut in pieces that suit the speed of the device");
    const auto after = generate(*engine, "When is the library open?");
    engine->reset();
    expect(after == generate(*engine, "When is the library open?"), "and the engine goes on as before");
}

/// The device computes every expert of a prompt, each once for the tokens of a chunk that chose it: what follows depends neither on the
/// chunks, nor on the size of the cache and what an earlier prompt left there, nor on a reading stopped half way.
void promptsByGroups(const lm::model::ModelInfo& info, const Adapter& gpu) {
    lm::engine::LoadOptions options;
    options.gpu              = gpu.vulkanIndex;
    options.deviceApi        = gpu.api;
    options.missingExperts   = lm::engine::MissingExperts::inPlace;
    options.vramBudgetBytes  = std::uint64_t{1} << 28;   // whatever the other programs leave
    options.expertArenaBytes = std::uint64_t{1} << 24;
    std::string text;
    for (int i = 0; i < 6; ++i) text += "Shelf " + std::to_string(i * 7) + " holds the books on rivers, stones and the winter; a reader keeps one for three weeks. ";
    const auto ask = [&](lm::engine::Engine& of, const std::string& question, const std::function<bool()>& cancelled = {}) {
        lm::engine::SamplingOptions sampling;
        sampling.temperature = 0;
        sampling.maxTokens   = 1;
        sampling.cancelled   = cancelled;
        return of.generate({{"user", question}}, sampling, [](const lm::engine::TokenEvent&) { return true; });
    };
    const auto after = [&](lm::engine::Engine& of, std::size_t chunk) {
        of.reset();
        of.setPromptChunk(chunk);
        (void)ask(of, text);
        return Logits{*of.forward(42, true)};
    };
    {   // Whether experts are decoded by pairs is the faster way on this adapter, unless one is asked for.
        const auto paired = [&](std::optional<bool> asked) {
            auto choice          = options;
            choice.deviceExperts = 11;
            choice.pairedExperts = asked;
            return lm::engine::load(info, choice)->description();
        };
        const auto   measured = paired({}), told = paired(false);
        const double pairs = measured["pairedExpertsMeasured"]["pairsSeconds"].asNumber(), oneByOne = measured["pairedExpertsMeasured"]["oneByOneSeconds"].asNumber();
        std::printf("grouped experts: %.3f ms by pairs, %.3f ms one by one\n", pairs * 1e3, oneByOne * 1e3);
        expect(!measured["pairedExperts"].asBool(true) || pairs <= oneByOne, "the experts are decoded by pairs only where that was measured to be no slower");
        expect(pairs == 0 || measured["pairedExperts"].asBool(false) == (pairs <= oneByOne), "and are where it is faster");
        expect(!told["pairedExperts"].asBool(true) && told["pairedExpertsMeasured"]["pairsSeconds"].asNumber() == 0, "a choice that was made is followed, without a measurement");
    }
    Logits        reference;
    std::uint64_t expertBytes = 0;
    for (const std::size_t slots : {5U, 11U}) {
        options.deviceExperts = slots;
        const auto engine     = loadAsAsked(info, options);
        const auto told       = engine->description();
        if (told["groupedTokens"].asInt() == 0) {
            std::printf("prompts by groups: not on %s\n", gpu.name.c_str());
            expect(told["missingExperts"].asString() != "link", "a device that reads the arena has room for the prompts");
            return;
        }
        const std::int64_t together = lm::engine::inUse(options, *engine)["promptChunk"].asInt(), room = told["groupedTokens"].asInt();
        expect(together > 0 && together < room, "nobody asked: as many tokens at once as there is room for, but for a few");
        lm::routes::Recorder recorder;
        engine->setRouteRecorder(&recorder);
        std::uint64_t ahead = 0;
        bool          lent  = false;
        for (const std::size_t chunk : {0U, 1U, 7U, 33U, 100U}) {
            const auto next = after(*engine, chunk);
            if (reference.empty()) reference = next;
            expect(next == reference, "the same bits whatever the chunks and the cache");
            ahead += engine->stats().expertsAhead;
            expect(engine->stats().cacheSlots >= told["expertSlots"].asInt() && engine->stats().cacheSlots <= slots, "between two prompts the cache may use the room of the copies, never more than was asked for");
            lent = lent || engine->stats().cacheSlots > told["expertSlots"].asInt();
        }
        if (gpu.api == lm::compute::Api::vulkan) expect((ahead > 0) == (slots >= 8 && lm::compute::open(gpu.vulkanIndex)->bringsExperts()), "some were copied before their router spoke, where the device has queues for that and the cache is not too small");
        expect(told["expertSlots"].asInt() + (ahead > 0 ? 1 : 0) <= static_cast<std::int64_t>(slots), "the room for them is part of what was asked for");
        expect(lent == (ahead > 0), "and it does wherever there is such a room");
        // Who watches the layers has the streams brought back to the host between them (docs/adr/0123).
        lm::insight::Probe watched(1);
        engine->setProbe(&watched);
        expect(after(*engine, 0) == reference, "the same bits when the streams go through the host");
        engine->setProbe(nullptr);
        engine->setRouteRecorder(nullptr);
        expect(lm::routes::replay(recorder.text()).differences == 0, "what the cache and the arena did replays");
        const auto stats = engine->stats();
        expect(stats.expertHits + stats.expertMisses == stats.expertReads && stats.expertMisses > 0, "experts were missing");
        if (stats.expertHits > 0) expertBytes = stats.expertBytesVram / stats.expertHits;

        // Stopped between two layers of its only chunk: the conversation before it is still there.
        engine->reset();
        engine->setPromptChunk(0);
        while (engine->warm(64)) {   // a request that has caches to fill asks more often whether to stop
        }
        (void)ask(*engine, text);
        int        left    = 3;   // the first is asked before the chunk
        const auto stopped = ask(*engine, text + "And then? " + text, [&left] { return --left <= 0; });
        expect(stopped.stopReason == "cancelled" && stopped.promptTokens == stopped.reusedTokens, "a stop between two layers takes back the chunk");
        const auto resumed = ask(*engine, text);
        expect(resumed.reusedTokens > 0 && Logits{*engine->forward(42, true)} == reference, "and the conversation goes on from what it held");
    }
    // An arena that the driver does not give: the experts land in a few blocks that it does give, on their way to the device (docs/adr/0205).
    expect(expertBytes > 0, "the cache of the device served some");
    for (const std::uint64_t arena : {std::uint64_t{1} << 24, std::uint64_t{9} * 8192, 11 * expertBytes})   // every expert, fewer than a layer has, and fewer than the blocks: the arena reads whole windows
        for (const std::uint64_t blocks : {1U, 5U}) {
            auto landing             = options;
            landing.expertArenaBytes = arena;
            landing.deviceHostBytes  = blocks * expertBytes;
            const auto engine        = loadAsAsked(info, landing);
            const auto told          = engine->description();
            expect(!told["expertArenaFromDriver"].asBool(true) && told["missingExperts"].asString() == "processor", "the arena is in the memory of the process, where the processor computes the experts of a generation");
            if (told["landingExperts"].asInt() == 0) {   // the other programs leave too little memory
                std::printf("no blocks to land experts for %s\n", gpu.name.c_str());
                continue;
            }
            expect(told["landingExperts"].asInt() == static_cast<std::int64_t>(blocks) && told["groupedTokens"].asInt() > 0, "no more blocks than the room left");
            lm::routes::Recorder recorder;
            engine->setRouteRecorder(&recorder);
            std::uint64_t taken = 0;
            for (const std::size_t chunk : {0U, 7U, 100U}) {
                engine->reset();
                engine->setPromptChunk(chunk);
                (void)ask(*engine, text);
                // The token after the prompt has experts computed by the processor, whose last bits are not those of the device.
                expect(difference(reference, Logits{*engine->forward(42, true)}) < 1e-3, "the scores of an arena that the device reads, whatever the chunks");
                taken += engine->stats().expertUploads;
            }
            engine->setRouteRecorder(nullptr);
            expect(lm::routes::replay(recorder.text()).differences == 0, "what the cache and the arena did replays");
            expect(taken > 0, "the cache took in experts of the prompt");
            // Without a recording, the storage reads the probable experts of a block while the device computes the one before (docs/adr/0207).
            expect(engine->stats().readsAhead == 0, "a recording holds what the prompt asked for and nothing else");
            for (const bool prefetch : {true, false}) {
                landing.prefetch = prefetch;
                const auto fresh = loadAsAsked(info, landing);
                (void)ask(*fresh, text);
                expect(difference(reference, Logits{*fresh->forward(42, true)}) < 1e-3, "the same scores, whatever is read ahead");
                if (!prefetch || arena == std::uint64_t{1} << 24) expect((fresh->stats().readsAhead > 0) == prefetch, "some guesses are right where the arena has room for them, and there are none without prefetch");
                int        left    = 3;
                const auto stopped = ask(*fresh, text + "And then? " + text, [&left] { return --left <= 0; });
                expect(stopped.stopReason == "cancelled", "a prompt stopped while the storage reads ahead");
                fresh->reset();
                (void)ask(*fresh, text);
                expect(difference(reference, Logits{*fresh->forward(42, true)}) < 1e-3, "leaves the arena as good as new");
            }
        }
    // Most of the 16 experts in neither memory: a token stops for the storage anyway, and the arena stays with the processor although the driver would give it
    // (docs/adr/0208).
    {
        auto scarce             = options;
        scarce.deviceExperts    = 3;
        scarce.expertArenaBytes = 4 * expertBytes;
        const auto linkFaster = std::pair{2.0, 1.0}, processorFaster = std::pair{1.0, 2.0};
        if (loadAsAsked(info, scarce)->description()["expertArenaFromDriver"].asBool(false)) {   // as asked: the device reads them in its arena
            scarce.missingExperts      = lm::engine::MissingExperts::automatic;
            scarce.missingExpertsTimes = linkFaster;
            const auto engine          = loadAsAsked(info, scarce);
            const auto told            = engine->description();
            expect(told["landingExperts"].asInt() > 0 && !told["expertArenaFromDriver"].asBool(true), "the arena is not the driver's, and a prompt goes through a few blocks");
            expect(told["missingExperts"].asString() == "processor", "the processor computes those the cache lacks");
            (void)ask(*engine, text);
            expect(difference(reference, Logits{*engine->forward(42, true)}) < 1e-3, "with the same scores");
            scarce.missingExpertsTimes = processorFaster;
            const auto without         = loadAsAsked(info, scarce)->description();
            expect(without["landingExperts"].asInt() == 0 && without["expertArenaFromDriver"].asBool(false), "where these blocks would not help, the arena stays with the driver");
            scarce.missingExpertsTimes = linkFaster;
            scarce.deviceExperts       = 11;
            const auto most            = loadAsAsked(info, scarce)->description();
            expect(most["landingExperts"].asInt() == 0 && most["missingExperts"].asString() == "link", "and the faster way is taken where the two memories hold most of them");
        }
        else std::printf("few experts in memory: the driver does not give the arena on %s\n", gpu.name.c_str());
    }
    // The few tokens that would be left after a whole chunk are read with it: the engine asks whether to stop as often as for any prompt of one chunk.
    {
        const auto engine = loadAsAsked(info, options);
        while (engine->warm(64)) {   // likewise
        }
        const std::size_t room   = static_cast<std::size_t>(engine->description()["groupedTokens"].asInt());
        const std::size_t around = ask(*engine, "a").promptTokens - 1, few = 100;   // a token for each letter, and those of the format
        const auto        asked  = [&](std::size_t tokens, std::size_t chunk) {   // `tokens` before the last, which is read alone
            engine->reset();
            engine->setPromptChunk(chunk);
            std::size_t times = 0;
            const auto  stats = ask(*engine, std::string(tokens + 1 - around, 'a'), [&times] { return ++times == 0; });
            expect(stats.promptTokens == tokens + 1, "the prompt has the tokens it was given");
            return std::pair{times, Logits{*engine->forward(42, true)}};
        };
        if (room > few && few > around) {   // a small device takes fewer tokens together than the format has
            const auto most = asked(room, 0);
            expect(most.first == asked(few, 0).first, "a few tokens more take no chunk of their own");
            expect(most.second == asked(room, few).second, "the same bits as in small chunks");
        }
    }
    // What a prompt leaves the drafter is computed where its streams are: it proposes the same whatever the chunks, and when they go through the host.
    options.drafter       = true;
    options.deviceExperts = 11;
    const auto drafting   = loadAsAsked(info, options);
    expect(drafting->description()["drafter"].asBool(false), "a drafter that was asked for");
    if (drafting->description()["groupedTokens"].asInt() == 0) {   // the other programs may have taken that room since: nobody has it then
        options.drafter = false;
        expect(loadAsAsked(info, options)->description()["groupedTokens"].asInt() == 0, "beside the prompts by groups, unless the memory of the device has gone meanwhile");
        std::printf("the memory of %s shrank meanwhile\n", gpu.name.c_str());
        return;
    }
    const auto proposed = [&](std::size_t chunk) {
        expect(after(*drafting, chunk) == reference, "the bits of the trunk do not depend on the drafter");
        std::vector<std::vector<std::int32_t>> all;
        for (const std::int32_t next : {3, 42, 77, 101, 150, 200}) all.push_back(drafting->draft(next));
        return all;
    };
    lm::insight::Probe through(1);
    drafting->setProbe(&through);
    const auto byHost = proposed(0);
    drafting->setProbe(nullptr);
    expect(std::ranges::none_of(byHost, [](const auto& tokens) { return tokens.empty(); }), "it proposes after every token");
    for (const std::size_t chunk : {0U, 1U, 7U, 33U, 100U}) expect(proposed(chunk) == byHost, "the drafter proposes the same whatever the chunks and where its rows were computed");
    options.drafter = false;
    options.expertArenaBytes = 8 * 8192;   // not every expert of the checkpoint: none can be brought ahead, and the cache has all the room
    const auto small = loadAsAsked(info, options);
    expect(small->description()["expertSlots"].asInt() == static_cast<std::int64_t>(options.deviceExperts), "no room is kept for experts that cannot be brought ahead");
}

/// What follows a prompt does not depend on the chunks it was read in, a last one of a single token included: when a device has an
/// arithmetic of its own for prompts, every token of them goes through it.
void promptsInAnyChunk(const lm::model::ModelInfo& info, const Adapter& gpu) {
    lm::engine::LoadOptions options;
    options.gpu            = gpu.vulkanIndex;
    options.deviceApi      = gpu.api;
    options.devicePrograms = true;
    const auto engine      = loadAsAsked(info, options);
    const auto cpu         = loadAsAsked(info, {});
    std::uint64_t made     = 0;   // products in the order of the device, one per matrix and token
    const auto after       = [&made](lm::engine::Engine& of, std::size_t chunk) {
        of.reset();
        const auto before = of.deviceActivity().reordered;
        of.setPromptChunk(chunk);
        lm::engine::SamplingOptions sampling;
        sampling.temperature = 0;
        sampling.maxTokens   = 1;
        of.generate({{"user", "A library opens at nine and closes at six. Readers may keep a book for three weeks, or for four when nobody waits for it. When is it open?"}}, sampling, [](const lm::engine::TokenEvent&) { return true; });
        const Logits next{*of.forward(42, true)};
        made = of.deviceActivity().reordered - before;
        return next;
    };
    const auto reference = after(*cpu, 32);
    const auto whole     = after(*engine, 32);
    expect(difference(reference, whole) < 1e-3, "after a prompt, the logits of the CPU engine");
    // The rounding to BF16 hides most differences of so small a model: the products are counted too, to know that no token of the
    // prompt took another path.
    const auto expected = made;
    if (gpu.api == lm::compute::Api::vulkan) expect((expected > 0) == lm::compute::open(gpu.vulkanIndex)->reorderedProducts(), "the prompt goes through the products the device has for it");
    for (const std::size_t chunk : {1U, 2U, 7U, 31U, 33U, 200U}) {
        expect(after(*engine, chunk) == whole, "the same bits whatever the chunks of the prompt");
        expect(made == expected, "every token goes through the same products, alone in its chunk or not");
    }
}

const Scenario promptChunksOnGpu{"What follows a prompt read on a GPU does not depend on how the prompt was cut", [] {
    given("every Vulkan adapter and a NemoChonk checkpoint of random weights", [&] {
        then("chunks of 1 to 200 tokens leave the same state, bit for bit", [&] { onEveryAdapter(promptsInAnyChunk); });
    });
}};

const Scenario missingExpertsOnGpu{"A GPU that computes the experts its cache lacks gives the same tokens whatever the size of the cache", [] {
    given("every Vulkan adapter and a NemoChonk checkpoint of random weights", [&] {
        then("the logits are those of a cache that holds every expert, bit for bit", [&] { onEveryAdapter(missingOnTheDevice); });
    });
}};

const Scenario carriedExpertsOnGpu{"Experts that threads copy while a GPU computes give the tokens of those it reads itself", [] {
    given("every Vulkan adapter and a NemoChonk checkpoint of random weights", [&] {
        then("the logits are the same bits, one token at a time and several together", [&] { onEveryAdapter(expertsCarried); });
    });
}};

const Scenario programsAheadOnGpu{"A GPU program recorded before its token is known gives the same tokens", [] {
    given("every Vulkan adapter and a NemoChonk checkpoint of random weights", [&] {
        then("it follows the token it was made for, and is left aside when the conversation changes", [&] { onEveryAdapter(programsRecordedAhead); });
    });
}};

const Scenario passesOnGpu{"A GPU gives the tokens it judges together the logits each has alone", [] {
    given("every Vulkan adapter and a NemoChonk checkpoint with its drafter", [&] {
        then("two to eight tokens, all kept or partly taken back, leave the same bits", [&] { onEveryAdapter(passesOfSeveralTokens); });
    });
}};

const Scenario conversationsOnGpu{"A GPU holds several conversations, and each gets the bits it gets alone", [] {
    given("every Vulkan adapter, a NemoChonk checkpoint with its drafter and three texts", [&] {
        then("reading them in turns changes nothing to what each one gives", [&] { onEveryAdapter(conversationsHeld); });
    });
}};

const Scenario sharedPassesOnGpu{"A GPU computes the tokens of several conversations in one pass, with the bits each has alone", [] {
    given("every Vulkan adapter, a NemoChonk checkpoint with its drafter and three texts", [&] {
        then("neither what shares a pass nor what is taken back changes what a conversation gives", [&] { onEveryAdapter(conversationsShared); });
    });
}};

const Scenario servedOnGpu{"A GPU answers several requests together, and each gets the answer it gets alone", [] {
    given("every Vulkan adapter, a NemoChonk checkpoint with its drafter and requests that come while others are answered", [&] {
        then("a long prompt, a client that goes and a seed change nothing to the answers", [&] { onEveryAdapter(requestsServed); });
    });
}};

const Scenario groupedPromptsOnGpu{"A GPU that computes every expert of a prompt gives the same bits whatever the chunks and the cache", [] {
    given("every Vulkan adapter and a NemoChonk checkpoint of random weights", [&] {
        then("the chunks, the size of the cache and a cancelled reading change nothing to what follows", [&] { onEveryAdapter(promptsByGroups); });
    });
}};

const Scenario positionsOnGpu{"A GPU keeps as many positions of the attention as its memory affords", [] {
    given("a model that reads 131,072 positions, on each GPU", [] {
        then("a device with room keeps more than the usual number, unless told otherwise", [] {
            const tiny::Checkpoint checkpoint{tiny::Shape{.maxPositions = 131072}};
            const auto             info = checkpoint.info();
            bool                   some = false;
            for (const auto& gpu : adapters()) {
                if (gpu.kind == lm::hw::GpuKind::software && std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") == nullptr) continue;
                lm::engine::LoadOptions options;
                options.gpu            = gpu.vulkanIndex;
                options.deviceApi      = gpu.api;
                options.devicePrograms = true;
                const auto kept         = [&](const lm::engine::LoadOptions& with) { return loadAsAsked(info, with)->description()["cachePositions"].asInt(); };
                options.vramBudgetBytes = std::uint64_t{1} << 30;   // the same on every machine: what the model takes of it is small
                const auto roomy        = loadAsAsked(info, options)->description();
                if (roomy["attentionsOnDevice"].asInt() == 0) continue;   // a device without these programs
                some = true;
                std::printf("GPU positions on %s: %lld when nobody chose\n", gpu.name.c_str(), static_cast<long long>(roomy["cachePositions"].asInt()));
                expect(roomy["cachePositions"].asInt() == 131072, "with room for all of them, all of them");
                auto tight            = options;
                tight.vramBudgetBytes = static_cast<std::uint64_t>(roomy["matrixBytes"].asNumber()) + (std::uint64_t{48} << 20);
                expect(kept(tight) == 32768, "with little room, no more than usual");
                lm::settings::Values asked;
                asked.set("contextTokens", 65536);
                auto told = options;
                lm::engine::apply(asked, told);
                expect(kept(told) == 65536, "the context that was asked for wins");
                asked.set("contextTokens", 2048);
                lm::engine::apply(asked, told);
                expect(kept(told) == 32768, "but a short one never makes the device forget what it keeps by default");
            }
            if (!some) skip("no device with the programs of the attention");
        });
    });
}};

const Scenario mixersOnGpu{"The mixers on the GPU read tokens as the CPU engine does", [] {
    given("every Vulkan adapter and a NemoChonk checkpoint of random weights", [&] {
        then("with the recurrent state on the adapter, every reading gives the logits of the CPU engine", [&] { onEveryAdapter(everyReading); });
    });
}};

/// Asked for CUDA, HIP, Metal or Direct3D 12, the engine runs on it or says why it does not, and computes the same either way.
const Scenario apiFallback{"An engine asked for an API that cannot run computes with Vulkan and says why", [] {
    given("every Vulkan adapter, and CUDA, HIP, Metal and Direct3D 12 as this machine has them", [] {});
    then("the engine answers as with Vulkan, on the API asked for or with the reason it is not", [] {
        if (!lm::compute::available()) return skip("built without the GPU engine");
        const bool             softwareGpu = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
        const tiny::Checkpoint checkpoint;
        const auto             info = checkpoint.info();
        int                    tested = 0, fellBack = 0;
        for (const auto& gpu : lm::hw::enumerateVulkan()) {
            if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
            lm::engine::LoadOptions options;
            options.gpu       = gpu.vulkanIndex;
            const auto vulkan = lm::engine::load(info, options);
            expect(vulkan->description()["deviceFallback"].asString().empty(), "nothing to say of an engine asked for Vulkan");
            const auto shown    = lm::compute::nativeApis(gpu.vulkanIndex);
            const auto drivenBy = [&](lm::compute::Api api) { return std::ranges::find(shown, api) != shown.end(); };
            const auto expected = drivenBy(lm::compute::Api::metal) ? lm::compute::Api::metal : drivenBy(lm::compute::Api::cuda) ? lm::compute::Api::cuda : lm::compute::Api::vulkan;
            expect(lm::compute::preferredApi(gpu.vulkanIndex) == expected, "without a choice, Metal where it drives the chip, CUDA where it shows the card and Vulkan elsewhere");
            expect(lm::compute::preferredApi(gpu.vulkanIndex, true) == lm::compute::Api::vulkan, "Vulkan where the card is to judge the drafter's tokens");
            const auto ids = vulkan->tokenizer().encode("A library opens at nine.");
            const auto one = feed(*vulkan, ids);
            for (const auto api : {lm::compute::Api::hip, lm::compute::Api::metal, lm::compute::Api::cuda, lm::compute::Api::d3d12}) {
                options.deviceApi  = api;
                const auto asked   = lm::engine::load(info, options);
                const auto told    = asked->description();
                const bool used    = told["backend"].asString() == lm::compute::nameOf(api);
                const auto reason  = told["deviceFallback"].asString();
                std::printf("%s asked for on %s: %s\n", api == lm::compute::Api::hip ? "HIP" : api == lm::compute::Api::cuda ? "CUDA" : api == lm::compute::Api::metal ? "Metal" : "Direct3D 12", gpu.name.c_str(), used ? "used" : reason.c_str());
                expect(used == reason.empty() && (used || told["backend"].asString() == "vulkan"), "the API asked for, or Vulkan with a reason");
                expect(lm::engine::inUse(options, *asked)["deviceApi"].asString() == told["backend"].asString(), "the settings in use are what it runs with");
                const auto other = feed(*asked, ids);
                expect(used ? difference(one, other) < 1e-3 : one == other, "the logits of Vulkan");
                fellBack += used ? 0 : 1;
            }
            ++tested;
        }
        if (tested == 0) return skip("no Vulkan adapter other than a software rasteriser");
        if (softwareGpu) expect(fellBack > 0, "a software adapter is a device of none of them");
    });
}};

}   // namespace
