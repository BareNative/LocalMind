// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of the read benchmark: the workloads it builds, what each route reports and the bytes it checks.
// Thread: main thread | Alloc: heap
// LLM: No figure of speed is expected here, only what was read

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.experts;
import lm.io;
import lm.json;
import lm.readbench;
import lm.reads;

using namespace webfront::bdd;
namespace readbench = lm::readbench;

namespace {

struct Weights {
    explicit Weights(std::size_t bytes) {
        std::mt19937 random(std::random_device{}());
        path = std::filesystem::temp_directory_path() / ("localmind-readbench-" + std::to_string(random()));
        std::ofstream out(path, std::ios::binary);
        for (std::size_t i = 0; i < bytes; ++i) out.put(static_cast<char>(i * 31 + i / 251));
        if (!out) throw std::runtime_error("cannot write " + path.string());
    }
    ~Weights() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
    std::filesystem::path path;
};

const Scenario readBenchRoutes{"The read benchmark replays one workload through every route and checks its bytes", [] {
    given("a synthetic workload of two or three experts at a time on a small file", [] {});
    then("each route reads it twice and brings the bytes of the file", [] {
        const Weights        file(64 * 6000 + 1100);
        readbench::Synthetic shape;
        shape.expertBytes = 6000;
        shape.bursts      = 12;
        shape.arenaSlots  = 4;
        shape.gapSeconds  = 0;
        const auto workload = readbench::synthetic({file.path.string()}, shape);
        expect(workload.extents.size() == 64 && workload.bursts.size() == 12, "experts laid end to end, a few at a time");
        const auto result = readbench::run(workload, {});
        const auto& routes = result["routes"].items();
        expect(result["workload"]["keepAwake"].asBool() == lm::experts::keepsDriveAwake, "the report claims to keep the drive awake only where it can");
        expect(routes.size() >= 3, "direct, buffered and mapped at least");
        expect(result["files"].size() == 1 && result["files"].items().at(0)["bytes"].asInt() > 0, "with what the file offers");
        for (const auto& route : routes) {
            expect(route["unavailable"].isNull(), "the route runs");
            expect(route["bytesEqual"].asBool(), "with the bytes of the file");
            const auto& passes = route["passes"].items();
            expect(passes.size() == 2, "a cold pass and a warm one");
            expect(passes.at(0)["usefulBytes"].asInt() > 0 && passes.at(0)["usefulBytes"].asInt() == passes.at(1)["usefulBytes"].asInt(), "both passes ask the same");
            expect(passes.at(0)["waitMs"]["p99"].asNumber() >= passes.at(0)["waitMs"]["p50"].asNumber(), "with the spread of the waits");
        }
        expect(routes.at(0)["passes"].items().at(0)["physicalBytes"].asInt() >= routes.at(0)["passes"].items().at(0)["usefulBytes"].asInt(), "aligned reads bring more than asked");

        readbench::Options one;
        one.only = {"buffered"};
        expect(readbench::run(workload, one)["routes"].size() == 1, "a route can be named");
        one.only = {"nothing"};
        bool refused = false;
        try {
            readbench::run(workload, one);
        }
        catch (const std::runtime_error&) {
            refused = true;
        }
        expect(refused, "an unknown route is refused");

        const std::vector<readbench::Route> broken{{"broken", [](const std::vector<std::string>&, lm::reads::Done) -> std::unique_ptr<lm::reads::Backend> { throw std::runtime_error("no such thing here"); }}};
        const auto                          nothing = readbench::run(workload, {}, broken);
        expect(nothing["routes"].items().at(0)["unavailable"].asString() == "no such thing here", "a route that cannot run says why");
        expect(!nothing["error"].isNull(), "and a benchmark that measured nothing is an error");

        const std::vector<readbench::Route> failing{{"failing", [](const std::vector<std::string>&, lm::reads::Done done) -> std::unique_ptr<lm::reads::Backend> {
            struct Failing final : lm::reads::Backend {
                explicit Failing(lm::reads::Done told) : done(std::move(told)) {}
                void submit(const lm::reads::Request&) override { throw std::runtime_error("refused"); }
                lm::reads::Done done;
            };
            return std::make_unique<Failing>(std::move(done));
        }, false}};
        readbench::Options unchecked;
        unchecked.verify = false;
        expect(!readbench::run(workload, unchecked, failing)["error"].isNull(), "and so is one whose reads failed");
    });
}};

const Scenario readBenchPauses{"The read benchmark rests as long as its workload asks, and says how long", [] {
    given("a synthetic workload that rests 2 ms before each of its bursts", [] {});
    then("no rest is shorter, and on Windows none is rounded up to the tick of the timer", [] {
        const Weights        file(64 * 6000 + 1100);
        readbench::Synthetic shape;
        shape.expertBytes = 6000;
        shape.bursts      = 40;
        shape.gapSeconds  = 0.002;
        readbench::Options one;
        one.only          = {"direct", "mapped"};
        one.verify        = false;
        const auto result = readbench::run(readbench::synthetic({file.path.string()}, shape), one);
        for (const auto& route : result["routes"].items()) {
            const auto& rests = route["passes"].items().at(0)["restMs"];
            expect(rests["p50"].asNumber() >= 1.9, "as long as asked");
#if defined(_WIN32)
            expect(rests["p50"].asNumber() < 8, "not one tick of 15.6 ms");
#endif
        }
    });
}};

const Scenario readBenchPaging{"An arena is used again, pageable and locked, after other memory was walked", [] {
    given("a small file and an arena of four experts of it", [] {});
    then("both arenas report their times and keep their bytes, unless locking is refused", [] {
        const Weights        file(64 * 6000 + 1100);
        readbench::Synthetic shape;
        shape.expertBytes = 6000;
        shape.bursts      = 1;
        readbench::Paging paging;
        paging.arenaBytes    = 4 * 6000;
        paging.pressureBytes = 1 << 20;
        paging.rounds        = 2;
        const auto result = readbench::arenaPaging(readbench::synthetic({file.path.string()}, shape), paging);
        expect(result["experts"].asInt() == 4 && result["readMs"]["p50"].asNumber() > 0, "four experts, and what reading one takes");
        const auto& arenas = result["arenas"].items();
        expect(arenas.size() == 2 && arenas.at(0)["unavailable"].isNull(), "the pageable arena runs");
        for (const auto& arena : arenas) {
            if (!arena["refusal"].isNull()) expect(arena["refusal"]["expertsLocked"].asInt() < 4, "a refusal tells how far it got");
            if (!arena["unavailable"].isNull()) continue;
            expect(arena["unchanged"].asBool(), "with the same bytes after the pressure");
            expect(arena["afterMs"]["max"].asNumber() >= arena["afterMs"]["p50"].asNumber(), "and the spread of the times");
        }
    });
}};

const Scenario lockRoom{"A process makes room to lock more where the system lets it", [] {
    given("8 MiB of memory, more than Windows lets a process lock by default", [] {});
    then("Windows grants the room and takes the lock; the other systems have no such room to give", [] {
        constexpr std::size_t bytes  = std::size_t{8} << 20;
        const auto            memory = lm::io::allocateAligned(bytes);
        expect(memory != nullptr, "allocated");
        const lm::io::LockRoom room(2 * bytes);
#if defined(_WIN32)
        expect(room.granted(), "room");
        expect(lm::io::lockMemory(memory.get(), bytes), "locked");
        lm::io::unlockMemory(memory.get(), bytes);
#else
        expect(!room.granted(), "no such room");
#endif
    });
}};

const Scenario readBenchRecording{
"The read benchmark replays the arena requests of a recording", [] {
    given("a recording with an arena of two slots: a request half held, one held whole, and one that reads two experts", [] {});
    then("the bursts are the reads of the run, apart as they were, and a recording without an arena is refused", [] {
        const Weights     file(4 * 6000);
        const std::string header = R"({"format":"localmind.routes","version":1,"model":{"layers":1,"experts":4,"expertsPerToken":2,"expertBytes":6000},)"
                                   R"("cache":{"slots":0,"used":0,"drawn":0,"owners":[]},"arena":{"slots":2,"used":0,"drawn":0,"experts":[-1,-1]},)"
                                   R"("usage":[0,0,0,0],"prior":[],"extents":[[0,0,6000],[0,6000,6000],[0,12000,6000],[0,18000,6000]]})";
        const std::string events = "\n" R"({"e":"arena","k":[0,1],"r":[[0,1,-1]],"t":1.0})" "\n" R"({"e":"arena","k":[0,1],"r":[],"t":1.02})" "\n" R"({"e":"arena","k":[2,3],"r":[[1,2,0],[0,3,1]],"t":1.05})" "\n";
        const auto        workload = readbench::recorded(header + events, {file.path.string()});
        expect(workload.bursts.size() == 2 && workload.fresh, "one burst per request that read, each read again");
        expect(workload.bursts[0].experts == std::vector<std::uint32_t>{1} && workload.bursts[1].experts == std::vector<std::uint32_t>{2, 3}, "of what the run read, not of what it held");
        expect(workload.bursts[1].gapSeconds > 0.049 && workload.bursts[1].gapSeconds < 0.051, "with the pause of the recording");
        expect(readbench::recorded(header + events, {file.path.string()}, 0.0).bursts[1].gapSeconds == 0, "or the one asked for");
        readbench::Options options;
        options.passes = 1;
        for (const auto& route : readbench::run(workload, options)["routes"].items()) expect(route["bytesEqual"].asBool(), "every route replays it");

        std::string bare = header;
        bare.replace(bare.find("\"slots\":2"), 9, "\"slots\":0");
        bool refused = false;
        try {
            readbench::recorded(bare + events, {file.path.string()});
        }
        catch (const std::runtime_error&) {
            refused = true;
        }
        expect(refused, "no arena, nothing to replay");

        auto outside = workload;
        outside.extents[2].offset = 1 << 20;
        refused = false;
        try {
            readbench::run(outside, options);
        }
        catch (const std::runtime_error&) {
            refused = true;
        }
        expect(refused, "an expert outside its file is refused before any route");
    });
}};

}   // namespace
