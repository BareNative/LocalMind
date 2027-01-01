// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of the timeline of a generation: the totals it gives, and the spans the engines record on synthetic checkpoints, without changing what they compute.
// Thread: main thread | Alloc: heap
// LLM: The durations of a tiny model mean nothing: a scenario checks the structure of the spans and which are exposed, never a figure

// Every standard header TinyModel.hpp uses comes before the first import (GCC rejects them after it).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "TinyDense.hpp"
#include "TinyModel.hpp"

import lm.compute;
import lm.steptimes;
import lm.engine;
import lm.cuda;
import lm.d3d12;
import lm.hip;
import lm.metal;
import lm.hw;
import lm.json;
import lm.model;
import lm.timeline;
import lm.tokenizer;
import lm.trace;

using namespace webfront::bdd;

#include "Adapters.hpp"
#include "EngineOnAdapter.hpp"
namespace timeline = lm::timeline;

namespace {

struct Run {
    std::vector<std::int32_t> ids;
    std::vector<float>        logits;   // after one more token, to compare bit for bit
};

Run generate(lm::engine::Engine& engine, std::size_t chunk) {
    Run                         run;
    lm::engine::SamplingOptions sampling;
    sampling.temperature = 0;
    sampling.maxTokens   = 8;
    engine.reset();
    engine.setPromptChunk(chunk);
    engine.generate({{"user", "When is the library open?"}}, sampling, [&](const lm::engine::TokenEvent& event) {
        run.ids.push_back(event.id);
        return true;
    });
    run.logits = *engine.forward(run.ids.back(), true);
    return run;
}

/// Every span has an id of its own, a parent that began before it, and a start only when the host's clock measured it.
bool wellFormed(const std::vector<timeline::Span>& spans) {
    for (std::size_t i = 0; i < spans.size(); ++i) {
        const auto& s = spans[i];
        if (s.id != i + 1 || s.parent >= s.id || s.seconds < 0) return false;
        if (s.clock != timeline::Clock::host && (s.start != 0 || s.exposed)) return false;
        if (s.exposed && s.kind == timeline::Kind::work) return false;
    }
    return true;
}

bool any(const std::vector<timeline::Span>& spans, auto predicate) { return std::ranges::any_of(spans, predicate); }

const Scenario totals{"A timeline adds up what the thread of the engine waited for, and keeps the other clocks apart", [] {
    given("a timeline with a clock that the scenario moves", [] {
        then("only the exposed waits and transfers add up, a device duration has no start and a full timeline counts what it drops", [] {
            double             now = 10;
            timeline::Timeline spans(4, [&] { return now; });
            timeline::Probe    probe;
            expect(!probe.on() && probe.wait(timeline::Queue::storage).id() == 0, "without a timeline nothing is recorded");
            probe.attach(&spans);
            std::uint32_t waited = 0;
            {
                const auto part = probe.part(timeline::Segment::routedExperts, 3, 7);
                now += 1;
                {
                    const auto wait = probe.wait(timeline::Queue::helper);
                    waited          = wait.id();
                    now += 2;
                }
                probe.device(waited, timeline::Segment::routedExperts, 5);
                {
                    const auto aside = probe.aside(probe.here(), timeline::Kind::wait, timeline::Queue::storage);   // a worker: not exposed
                    now += 4;
                }
            }
            { const auto dropped = probe.wait(timeline::Queue::storage); }
            const auto list = spans.spans();
            expect(list.size() == 4 && spans.dropped() == 1 && wellFormed(list), "four spans kept, one counted as dropped");
            expect(list[1].parent == list[0].id && list[1].layer == 3 && list[1].position == 7 && list[1].seconds == 2 && list[0].seconds == 7, "a wait is under its part, with its layer and token");
            const auto summary = timeline::summarise(spans);
            const auto exposed = summary["exposedSeconds"];
            expect(exposed["total"].asNumber() == 2 && exposed["helper"].asNumber() == 2 && exposed["storage"].asNumber() == 0, "what a worker waited for does not stop the engine");
            expect(summary["segments"].items().size() == 4 && summary["dropped"].asInt() == 1, "one total for each segment, kind, queue and clock");
            const auto json = timeline::toJson(list);
            expect(json.items()[2]["clock"].asString() == "device" && !json.items()[2].contains("start") && json.items()[0].contains("start"), "no start for a device duration");
        });
    });
}};

const Scenario engineSpans{"A traced generation records its segments and waits, and computes what an untraced one does", [] {
    given("a NemoChonk checkpoint of random weights, mapped and behind a small arena", [] {
        then("the outputs are the same with a timeline, its spans form a tree and the join with the experts and the reads show", [] {
            const tiny::Checkpoint checkpoint;
            const auto             info = checkpoint.info();
            for (const std::uint64_t arena : {0ULL, 1ULL}) {
                lm::engine::LoadOptions options;
                options.expertArenaBytes = arena;
                const auto engine        = loadAsAsked(info, options);
                for (const std::size_t chunk : {1UZ, 7UZ}) {
                    engine->restartCaches();
                    const auto         plain = generate(*engine, chunk);
                    timeline::Timeline spans;
                    engine->setTimeline(&spans);
                    engine->restartCaches();
                    const auto traced = generate(*engine, chunk);
                    engine->setTimeline(nullptr);
                    const auto list = spans.spans();
                    expect(traced.ids == plain.ids && traced.logits == plain.logits, "bit for bit");
                    expect(wellFormed(list) && spans.dropped() == 0, "a tree of spans");
                    for (const auto segment : {timeline::Segment::token, timeline::Segment::linearAttention, timeline::Segment::sparseAttention, timeline::Segment::routedExperts,
                                               timeline::Segment::sharedExpert, timeline::Segment::head})
                        expect(any(list, [&](const auto& s) { return s.segment == segment; }), "every part of the model has its spans");
                    expect(!any(list, [](const auto& s) { return s.queue == timeline::Queue::storage && s.kind == timeline::Kind::transfer && s.clock != timeline::Clock::total; }),
                           "the time of the reads is a total, not an interval");
                    // A chunk of a prompt computes its experts on the thread of the engine, which waits for them.
                    expect(any(list, [](const auto& s) { return s.queue == timeline::Queue::worker && s.kind == timeline::Kind::wait && s.exposed; }) == (arena != 0 && chunk > 1),
                           "with the arena, the fan-out the engine waits for is exposed");
                    expect(chunk == 1 || any(list, [](const auto& s) { return s.segment == timeline::Segment::chunk; }), "the chunks of the prompt are spans of their own");
                    expect(any(list, [](const auto& s) { return s.kind == timeline::Kind::wait && s.queue == timeline::Queue::helper && s.exposed; }), "the join with the experts started before the mixer");
                    const bool reads = any(list, [](const auto& s) { return s.queue == timeline::Queue::storage && s.from == timeline::Domain::storage && s.bytes > 0; });
                    expect(reads == (arena != 0), "bytes read from the storage appear with the arena only");
                    expect(any(list, [](const auto& s) { return s.kind == timeline::Kind::wait && s.queue == timeline::Queue::storage; }) == (arena != 0), "and so do the waits for them");
                    expect(!any(list, [](const auto& s) { return s.queue == timeline::Queue::deviceCompute || s.queue == timeline::Queue::deviceExperts; }), "no device on the CPU engine");
                }
            }
        });
    });
}};

const Scenario denseSpans{"A traced generation of a dense model records its layers without changing them", [] {
    given("a dense checkpoint of random weights", [] {
        then("its logits are the same and each layer has a span", [] {
            const tiny::DenseCheckpoint checkpoint;
            const auto                  engine = loadAsAsked(lm::model::inspectDirectory((checkpoint.directory / "bf16").string(), "test/tiny-dense"));
            const auto                  plain  = *engine->forward(3, true);
            engine->reset();
            timeline::Timeline spans;
            engine->setTimeline(&spans);
            const auto traced = *engine->forward(3, true);
            const auto list   = spans.spans();
            expect(traced == plain && wellFormed(list), "bit for bit, and a tree of spans");
            std::set<std::int32_t> layers;
            for (const auto& s : list)
                if (s.segment == timeline::Segment::sparseAttention) layers.insert(s.layer);
            expect(!layers.empty() && *layers.begin() == 0, "the layers are numbered");
        });
    });
}};

const Scenario deviceSpans{"On a device, a traced generation shows what the engine waits for it", [] {
    given("every Vulkan adapter of the machine and a NemoChonk checkpoint", [] {
        then("the waits and transfers of the device are recorded and the logits do not change", [] {
            const bool softwareGpu    = std::getenv("LOCALMIND_TEST_SOFTWARE_GPU") != nullptr;
            int        tested         = 0;
            int        softwareTested = 0;
            if (lm::compute::available()) {
                const tiny::Checkpoint checkpoint;
                const auto             info = checkpoint.info();
                for (const auto& gpu : adapters()) {
                    if (gpu.kind == lm::hw::GpuKind::software && !softwareGpu) continue;
                    for (const std::size_t cached : {static_cast<std::size_t>(-1), std::size_t{5}}) {
                        lm::engine::LoadOptions options;
                        options.gpu           = gpu.vulkanIndex;
                        options.deviceApi     = gpu.api;
                        options.deviceExperts = cached;
                        const auto engine     = loadAsAsked(info, options);
                        engine->restartCaches();
                        const auto         plain = generate(*engine, 7);
                        timeline::Timeline spans;
                        engine->setTimeline(&spans);
                        engine->restartCaches();
                        const auto traced = generate(*engine, 7);
                        engine->setTimeline(nullptr);
                        const auto list = spans.spans();
                        // With some experts only on the device, what it computes depends on what its cache held (ADR 0035).
                        if (cached == static_cast<std::size_t>(-1)) expect(traced.logits == plain.logits, "the same logits with every expert on the device");
                        expect(wellFormed(list), "a tree of spans");
                        expect(any(list, [](const auto& s) { return s.kind == timeline::Kind::wait && s.queue == timeline::Queue::deviceCompute && s.exposed; }), "the waits for the programs and products");
                        if (cached != static_cast<std::size_t>(-1))
                            expect(any(list, [](const auto& s) { return s.queue == timeline::Queue::deviceExperts && s.kind == timeline::Kind::transfer && s.to == timeline::Domain::vram && s.bytes > 0; }),
                                   "experts and latents sent to the device");
                        const auto summary = timeline::summarise(spans);
                        expect(summary["exposedSeconds"]["deviceCompute"].asNumber() > 0, "exposed time on the device");
                    }
                    ++tested;
                    if (gpu.kind == lm::hw::GpuKind::software) ++softwareTested;
                }
            }
            if (softwareGpu) expect(softwareTested > 0, "a software rasteriser was tested (LOCALMIND_TEST_SOFTWARE_GPU is set)");
            else if (tested == 0) skip("no Vulkan adapter other than a software rasteriser");
        });
    });
}};

const Scenario historySpans{"The record of a traced request says where its time went", [] {
    given("a recorder and the spans of a generation", [] {
        then("its record carries their summary, and none without it", [] {
            double              now = 0;
            timeline::Timeline  spans(16, [&] { return now; });
            timeline::Probe     probe;
            probe.attach(&spans);
            {
                const auto wait = probe.wait(timeline::Queue::storage);
                now += 3;
            }
            lm::trace::Recorder recorder("req-1", 16, [&] { return now; });
            (void)recorder.begin();
            (void)recorder.finish({});
            expect(!recorder.record({}, false).contains("criticalPath"), "no spans, no summary");
            recorder.attach(timeline::summarise(spans));
            expect(recorder.record({}, false)["criticalPath"]["exposedSeconds"]["storage"].asNumber() == 3, "the exposed wait for the storage");
        });
    });
}};

const Scenario stepTimes{"The times of the launches of a program tell which overlap and when the device had nothing to do", [] {
    given("a program of four launches of two kinds, on a clock of 36 bits that starts again from zero", [] {
        lm::steptimes::Times          times;
        const auto                    product = times.kernel("product"), copy = times.kernel("copy");
        constexpr std::uint64_t       mask = (std::uint64_t{1} << 36) - 1, t = mask - 14;
        const std::vector<lm::steptimes::Launch> launches{{product, 3000}, {product, 1000}, {copy, 0}, {product, 0, true}};
        // 0 to 10 and 5 to 20 of a kind, 15 to 30 of the other, then nothing until 40.
        std::vector<std::uint64_t> ticks{t, t + 10, t + 5, t + 20, t + 15, t + 30, t + 40, t + 45};
        for (auto& tick : ticks) tick &= mask;
        times.add(lm::steptimes::Times::passes, launches, ticks, mask, 1.0);
        then("only the times alone, shared and empty add up to that of the program", [&] {
            expect(times.kernel("product") == product && product != copy, "a name has one number");
            const auto& total = times.of(lm::steptimes::Times::passes);
            expect(total.programs == 1 && total.seconds == 45 && total.empty == 10 && total.shared == 5 && total.early == 0, "45 ticks, of which 10 of nothing and 5 of both kinds");
            const auto &p = total.kernels[product], &c = total.kernels[copy];
            expect(p.launches == 3 && p.bytes == 4000 && p.busy == 25 && p.alone == 20 && p.empty == 10, "two products at once count once, and the last waited");
            expect(c.launches == 1 && c.busy == 15 && c.alone == 10 && c.empty == 0, "the copy ran beside a product for a third of its time");
            expect(total.empty + total.shared + p.alone + c.alone == total.seconds, "the whole time is told once");
        });
        then("a launch that starts before what it waits for is counted, since it may be the clock of the driver", [&] {
            lm::steptimes::Times early;
            (void)early.kernel("product");
            early.add(lm::steptimes::Times::others, std::vector<lm::steptimes::Launch>{{0, 0}, {0, 0, true}}, std::vector<std::uint64_t>{0, 10, 5, 20}, mask, 1.0);
            expect(early.of(lm::steptimes::Times::others).early == 1 && early.report().contains("1 launches seem to start before"), "and the report says so");
        });
        then("a report names them, and the programs of the other sort are left out", [&] {
            const auto report = times.report();
            expect(report.contains("programs with a milestone: 1,") && !report.contains("other programs") && report.find("  product") < report.find("  copy"), "the kind that took the most comes first");
            times.add(lm::steptimes::Times::others, launches, std::vector<std::uint64_t>(3), mask, 1.0);
            expect(times.of(lm::steptimes::Times::others).programs == 0, "clocks that are not those of the launches are refused");
        });
    });
}};

}   // namespace
