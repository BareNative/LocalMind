// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Scenarios of what is told of a weight file for expert reads: its size, the alignment asked, refusals and read times.
// Thread: main thread | Alloc: heap
// LLM: What a file system offers differs between machines: only what every one of them must say is expected

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <system_error>

#if defined(__APPLE__)
#include <sys/mount.h>
#include <sys/param.h>
#endif

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.json;
import lm.readcaps;

using namespace webfront::bdd;
namespace readcaps = lm::readcaps;

namespace {

const Scenario alignmentRefusals{"An alignment the engine does not meet refuses direct reads", [] {
    given("what a system asks of offsets and of addresses", [] {});
    then("each is judged on its own, and silence is not a refusal", [] {
        expect(readcaps::misaligned({}, 4096).empty(), "nothing said");
        expect(readcaps::misaligned({512, 4}, 4096).empty(), "less than is used");
        expect(readcaps::misaligned({8192, 4}, 4096).find("offsets") != std::string::npos, "offsets and lengths");
        expect(readcaps::misaligned({512, 8192}, 4096).find("addresses") != std::string::npos, "addresses");
    });
}};

const Scenario fileCapability{"A weight file is described with what reading it costs", [] {
    given("a file of 100 000 bytes and one that is not there", [] {});
    then("the first has its size and read times for the sizes it can hold, the second a refusal", [] {
        std::mt19937 random(std::random_device{}());
        const auto   path = std::filesystem::temp_directory_path() / ("localmind-readcaps-" + std::to_string(random()));
        {
            std::ofstream out(path, std::ios::binary);
            for (std::size_t i = 0; i < 100'000; ++i) out.put(static_cast<char>(i));
        }
        const auto file = readcaps::probe(path.string());
        expect(file.bytes == 100'000, "its size");
        expect(file.direct == file.refusal.empty(), "direct reads, or why not");
#if defined(__APPLE__)
        struct statfs volume {};
        const bool mounted = statfs(path.string().c_str(), &volume) == 0 && std::string_view(volume.f_mntfromname).starts_with("/dev/");
        expect(file.device.empty() != mounted, "the device the volume is mounted from, when there is one");
#endif
#if defined(_WIN32)
        expect(file.device.starts_with("PhysicalDrive") || file.device.empty(), "the disk under the volume, when it is a single one");
#endif
        const auto times = readcaps::latencies(path.string(), {4096, 1 << 20}, {1, 2}, 4);
        expect(times.size() == 2 && times[0].size == 4096 && times[0].depth == 1 && times[1].depth == 2, "each depth of the size that fits");
        expect(times[0].p95Ms >= times[0].p50Ms && times[0].GBps > 0, "with their spread");
        std::ofstream(path, std::ios::binary | std::ios::trunc).close();
        const auto empty = readcaps::probe(path.string());
        expect(!empty.direct && !empty.refusal.empty(), "nothing was read of an empty file");
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        const auto gone = readcaps::probe(path.string());
        expect(!gone.direct && !gone.refusal.empty(), "a missing file says so");
        expect(readcaps::toJson(gone)["refusal"].asString() == gone.refusal, "and reports it");
    });
}};

const Scenario lockedMemory{"The memory a process may lock is told where the system states it", [] {
    given("the limit of this process", [] {});
    then("each system states one, Windows from the working set of the process", [] {
        const auto limit = readcaps::lockLimit();
        const auto set   = readcaps::workingSet();
        expect(limit.has_value(), "a limit, which may be zero, or none at all");
#if defined(_WIN32)
        expect(set.has_value() && set->minimum > 0 && set->minimum <= set->maximum, "the working set");
        expect(!limit->unlimited && limit->bytes == set->minimum, "its minimum bounds what may be locked");
        expect(limit->upperBound, "and is told as a bound, not as what will be locked");
#else
        expect(!set, "no working set to state");
        expect(!limit->upperBound, "the limit is the one the system enforces");
#endif
    });
}};

}   // namespace
