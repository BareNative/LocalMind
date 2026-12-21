// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of the paired protocol: its statistics on made-up runs, and a comparison of configurations of a synthetic checkpoint.
// Thread: main thread | Alloc: heap
// LLM: The speeds of a tiny model mean nothing: a scenario checks what is run, in which order and what is reported, never a figure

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
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"
#include "TinyModel.hpp"

import lm.bench;
import lm.engine;
import lm.io;
import lm.json;
import lm.paired;
import lm.settings;

using namespace webfront::bdd;
using lm::Json;
namespace bench    = lm::bench;
namespace paired   = lm::paired;
namespace settings = lm::settings;

namespace {

const Scenario statistics{"Paired runs give the median of their ratios, its interval and a verdict", [] {
    given("made-up times of two arms", [] {
        then("a clear gain is adopted, a degraded guard rejected, noise and too few pairs left undecided", [] {
            const std::vector<double> a{10, 11, 12, 10, 11, 12, 10, 11, 12, 10};
            auto                      faster = a, noisy = a, slower = a;
            for (auto& v : faster) v *= 0.8;
            for (auto& v : slower) v *= 1.2;
            for (std::size_t i = 0; i < noisy.size(); ++i) noisy[i] *= i % 2 == 0 ? 0.7 : 1.3;
            const auto gain = paired::estimate(a, faster);
            expect(gain.pairs == 10 && std::abs(gain.ratio - 0.8) < 1e-12 && std::abs(gain.low - 0.8) < 1e-12 && std::abs(gain.high - 0.8) < 1e-12, "the same ratio everywhere");
            const auto spread = paired::estimate(a, noisy);
            expect(spread.low < spread.ratio + 1e-12 && spread.high > spread.ratio - 1e-12 && spread.low < 1 && spread.high > 1, "an interval around 1");
            const auto again = paired::estimate(a, noisy);
            expect(again.low == spread.low && again.high == spread.high, "the same runs, the same interval");
            const std::vector<paired::Estimate> none, degraded{paired::estimate(a, slower)};
            expect(paired::verdict(gain, none) == "adopt", "a gain past the threshold");
            expect(paired::verdict(gain, degraded) == "reject", "whatever the gain, a guard that degrades rejects");
            expect(paired::verdict(spread, none) == "inconclusive", "noise decides nothing");
            const std::vector<double> few(faster.begin(), faster.begin() + 5);
            expect(paired::verdict(paired::estimate(a, few), none) == "inconclusive", "nor do five pairs");
            const std::vector<double> zeros(10, 0.0);
            expect(paired::estimate(zeros, a).pairs == 0, "no ratio to a time of zero");
            expect(!paired::secondArmFirst(0) && paired::secondArmFirst(1) && !paired::secondArmFirst(2), "A B, B A");
        });
    });
}};

const Scenario comparing{"A comparison measures two configurations in alternating pairs, with cold starts apart", [] {
    given("a synthetic checkpoint read through an arena", [] {
        then("the runs, ratios and verdict are reported, one load serves live settings, and routes can be fixed and spans traced", [] {
            const tiny::Checkpoint checkpoint;
            const auto             info  = checkpoint.info();
            int                    loads = 0, evictions = 0;
            const bench::Loader    load  = [&](const settings::Values& values) {
                lm::engine::LoadOptions options;
                options.expertArenaBytes = 1;
                lm::engine::apply(values, options);
                ++loads;
                return bench::Loaded{lm::engine::load(info, options), lm::engine::inUse(options)};
            };
            const bench::Level level{"tiny", {{"opening", "When is the library open?"}, {"loan", "How long may I keep a book?"}}, 8, 1, 2};
            settings::Values   chunked;
            chunked.parse("promptChunk=3");
            bench::Hooks hooks;
            hooks.evict = [&] { return ++evictions > 0; };

            const auto result = bench::compare({}, chunked, {.pairs = 3, .warmups = 1, .traceSecond = true, .fixedRoutes = true}, level, load, hooks);
            expect(!result["cancelled"].asBool(true) && result["measuredPairs"].asInt() == 3, "every pair");
            expect(loads == 2 && evictions == 2, "a cold start of each arm, then one engine for both");
            const auto& arms = result["arms"].items();
            expect(arms.size() == 2 && arms[0]["runs"].items().size() == 3 && arms[0]["cold"]["loadSeconds"].asNumber() > 0 && arms[0]["cold"]["droppedFromPageCache"].asBool(),
                   "the runs of each arm and its cold start");
            expect(arms[0]["spansRecorded"].asInt() == 0 && arms[1]["spansRecorded"].asInt() > 0, "the spans of the second arm alone");
            expect(arms[1]["criticalPath"]["exposedSeconds"]["total"].isNumber() && !arms[1]["criticalPath"]["segments"].items().empty(), "and where its last run waited");
            expect(arms[0]["stable"].asBool() && arms[1]["stable"].asBool() && result["divergences"].items().empty() && result["sameOutputs"].asBool(), "the same tokens, the same routes");
            expect(!result["incompleteRoutes"].asBool(true) && arms[0]["routes"]["imposed"].asInt() > 0 && arms[1]["routes"]["unrecorded"].asInt() == 0, "every lookup of the measured runs had its route");
            expect(result["comparison"]["tokenGapP50Seconds"]["pairs"].asInt() == 3 && result["comparison"]["tokenGapP50Seconds"]["ratio"].asNumber() > 0, "a ratio per metric");
            expect(result["protocol"]["primary"].asString() == "tokenGapP50Seconds" && result["verdict"].asString() == "inconclusive", "three pairs decide nothing");

            loads = 0;
            settings::Values other;
            other.parse("prefetch=off");
            const auto reloaded = bench::compare({}, other, {.pairs = 2, .warmups = 1}, level, load);
            expect(loads == 6 && reloaded["measuredPairs"].asInt() == 2, "another load setting: a cold start of each arm, then a new load for each measured run");

            int        asked = 0;
            const auto cut   = bench::compare({}, chunked, {.pairs = 3, .warmups = 1}, level, load, {{}, [&] { return ++asked > 20; }, {}});
            expect(cut["cancelled"].asBool() && cut["measuredPairs"].asInt() < 3, "a stopped comparison says so");

            bool refused = false;
            try {
                bench::compare({}, chunked, {.pairs = 1, .warmups = 0, .withImage = true}, level, load);
            }
            catch (const std::exception&) {
                refused = true;
            }
            expect(refused, "a model without vision cannot be shown a picture");
        });
    });
}};

const Scenario evicting{"A file can be asked out of the page cache where the system has such a request", [] {
    given("a file and a path that does not exist", [] {
        then("Linux and macOS drop the one and not the other", [] {
            const auto path = std::filesystem::temp_directory_path() / ("localmind-evict-" + std::to_string(std::random_device{}()));
            std::ofstream(path) << "abc";
#if defined(__linux__) || defined(__APPLE__)
            expect(lm::io::dropCached(path.string()), "asked");
#else
            expect(!lm::io::dropCached(path.string()), "no such request here");
#endif
            expect(!lm::io::dropCached(path.string() + ".missing"), "no file");
            std::filesystem::remove(path);
        });
#if defined(__APPLE__)
        then("on macOS the pages that were cached are gone", [] {
            const auto path = std::filesystem::temp_directory_path() / ("localmind-evict-" + std::to_string(std::random_device{}()));
            constexpr std::size_t size = 1 << 20;
            std::ofstream(path, std::ios::binary) << std::string(size, 'x');
            std::string read(size, '\0');
            std::ifstream(path, std::ios::binary).read(read.data(), static_cast<std::streamsize>(size));
            const auto resident = [&] {
                const int   fd    = ::open(path.c_str(), O_RDONLY);
                void*       base  = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
                const auto  page  = static_cast<std::size_t>(getpagesize());
                std::vector<char> pages((size + page - 1) / page);
                const bool  asked = base != MAP_FAILED && mincore(base, size, pages.data()) == 0;
                if (base != MAP_FAILED) munmap(base, size);
                ::close(fd);
                return asked ? std::ranges::count_if(pages, [](char p) { return (p & MINCORE_INCORE) != 0; }) : std::ptrdiff_t{-1};
            };
            const auto before = resident();
            expect(before > 0, "the file was cached");
            expect(lm::io::dropCached(path.string()), "asked");
            expect(resident() == 0, "and no page of it is cached any more");
            std::filesystem::remove(path);
        });
#endif
    });
}};

}   // namespace
