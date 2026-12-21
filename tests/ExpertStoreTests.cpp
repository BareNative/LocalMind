// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: Scenarios of the direct reads of the routed experts: the arena gives the bytes of the file.
// Thread: main thread | Alloc: heap
// LLM: The offsets of the files written here are deliberately unaligned

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.experts;
import lm.io;

using namespace webfront::bdd;

namespace {

/// A file of `bytes` bytes, each telling its position, removed with the object.
struct PatternFile {
    explicit PatternFile(std::size_t bytes) : content(bytes) {
        std::mt19937 random(std::random_device{}());
        path = std::filesystem::temp_directory_path() / ("localmind-experts-" + std::to_string(random()));
        for (std::size_t i = 0; i < bytes; ++i) content[i] = static_cast<std::uint8_t>(i * 31 + i / 251);
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(content.data()), static_cast<std::streamsize>(content.size()));
        if (!out) throw std::runtime_error("cannot write " + path.string());
    }
    ~PatternFile() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
    std::filesystem::path     path;
    std::vector<std::uint8_t> content;
};

const Scenario arenaReads{"The expert arena gives the bytes of the weight file", [] {
    given("experts at unaligned offsets of a file, the last one at its end, and an arena of three", [&] {
        then("every batch holds what the file holds, and only what is not held already is read", [&] {
            constexpr std::size_t bytes = 6000, count = 9, head = 77;
            const PatternFile     file(head + count * bytes);
            std::vector<lm::experts::Extent> extents;
            for (std::size_t e = 0; e < count; ++e) extents.push_back({0, head + e * bytes, bytes});
            lm::experts::Store store({file.path.string()}, extents, 3 * 12288, 4, 1);
            expect(store.capacity() == 3, "three slots of the aligned size of an expert");
            const auto matches = [&](const std::uint8_t* given, std::uint32_t expert) {
                return std::equal(given, given + bytes, file.content.begin() + static_cast<std::ptrdiff_t>(head + expert * bytes));
            };
            const auto heat = [](std::uint32_t expert) -> std::uint64_t { return expert == 0 ? 100 : 1; };
            const auto ask  = [&](const std::vector<std::uint32_t>& experts) {
                const auto batch = store.request(experts, heat);
                bool       same  = true;
                for (std::size_t i = 0; i < experts.size(); ++i) same = same && matches(batch.wait(i), experts[i]);
                return same;
            };
            expect(ask({0, 1, 2}), "a first batch");
            expect(store.traffic().reads == 3 && store.traffic().bytes >= 3 * bytes, "three reads");
            expect(ask({2, 0, 1}), "the same experts again");
            expect(store.traffic().reads == 3, "what is held is not read again");
            expect(ask({3, 4}), "two others");
            expect(ask({0}), "the most worthy expert");
            expect(store.traffic().reads == 5, "which was kept while the others gave up their slots");
            for (std::uint32_t e = 0; e < count; ++e) expect(ask({e}), "every expert, the last one up to the end of the file");

            const auto held = store.request(std::vector<std::uint32_t>{5, 6, 7}, heat);
            bool       refused = false;
            try {
                store.request(std::vector<std::uint32_t>{8}, heat);
            }
            catch (const std::runtime_error&) {
                refused = true;
            }
            expect(refused, "an arena whose slots are all held takes no other expert");
            expect(matches(held.wait(0), 5) && matches(held.wait(2), 7), "and those it holds stay");
        });
    });
}};

const Scenario arenaKeepsTheDriveAwake{"The drive is kept awake while experts are asked for, and left alone after", [] {
    given("an arena on a file system that takes direct reads", [] {});
    then("small reads go on for a while after a request, count in no figure, then stop", [] {
        constexpr std::size_t bytes = 6000, count = 4;
        const PatternFile     file(count * bytes);
        std::vector<lm::experts::Extent> extents;
        for (std::size_t e = 0; e < count; ++e) extents.push_back({0, e * bytes, bytes});
        lm::experts::Store store({file.path.string()}, extents, count * 12288, 2, 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        expect(store.wakeReads() == 0, "nothing is read before an expert is asked for");
        {
            const std::vector<std::uint32_t> experts{0, 1};
            const auto                       batch = store.request(experts, {});
            expect(batch.wait(0) != nullptr && batch.wait(1) != nullptr, "the experts are read");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
#if !defined(__linux__)
        expect(store.wakeReads() == 0, "only Linux keeps its drive awake");
#else
        if (!store.direct()) return skip("this file system refuses direct reads");
        if (store.wakeReads() == 0) return skip("this device is too slow to be kept awake");
        expect(store.traffic().reads == 2, "they are not counted with the experts");
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        const auto after = store.wakeReads();
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        expect(store.wakeReads() == after, "they stop when no expert is asked for any more");
#endif
    });
}};

const Scenario arenaFailedRead{"The expert arena reports a read that fails and reads again", [] {
    given("a weight file cut short after the store opened it", [&] {
        then("the expert that lies beyond its end is given as missing, the others as they are, and it is read again later", [&] {
            constexpr std::size_t bytes = 6000;
            const PatternFile     file(2 * bytes);
            lm::experts::Store    store({file.path.string()}, {{0, 0, bytes}, {0, bytes, bytes}}, 1 << 20, 2, 2);
            std::filesystem::resize_file(file.path, bytes);
            const std::vector<std::uint32_t> both{0, 1};
            {
                const auto batch = store.request(both, {});
                expect(batch.wait(0) != nullptr && batch.wait(1) == nullptr, "only the expert the file still holds");
            }
            std::ofstream(file.path, std::ios::binary).write(reinterpret_cast<const char*>(file.content.data()), static_cast<std::streamsize>(file.content.size()));
            const auto  again = store.request(both, {});
            const auto* given = again.wait(1);
            expect(given != nullptr && std::equal(given, given + bytes, file.content.begin() + static_cast<std::ptrdiff_t>(bytes)), "once the file is whole, the expert is read");
        });
    });
}};

const Scenario arenaExtents{"The expert arena reads experts at any offset and refuses those the file does not hold", [] {
    given("experts at the offsets 0, 1, 4, A-1 and A of a file, A being what a direct read is aligned on", [] {
        then("each gives its bytes, and a range past the end, empty or wrapping is refused when the store opens", [] {
            constexpr std::size_t a = 4096, bytes = 6000;
            const PatternFile     file(a + bytes);
            for (const std::size_t offset : {std::size_t{0}, std::size_t{1}, std::size_t{4}, a - 1, a}) {
                lm::experts::Store store({file.path.string()}, {{0, offset, bytes}}, 1 << 20, 1, 1);
                const auto         batch = store.request(std::vector<std::uint32_t>{0}, {});
                const auto*        given = batch.wait(0);
                expect(given != nullptr && std::equal(given, given + bytes, file.content.begin() + static_cast<std::ptrdiff_t>(offset)), "the bytes of the file");
            }
            const auto refused = [&](std::uint64_t offset, std::uint64_t length) {
                try {
                    lm::experts::Store store({file.path.string()}, {{0, offset, length}}, 1 << 20, 1, 1);
                    return false;
                }
                catch (const std::runtime_error&) {
                    return true;
                }
            };
            expect(refused(a + 1, bytes), "one byte past the end");
            expect(refused(0, 0), "an empty expert");
            expect(refused(UINT64_MAX - 16, 32), "a range that wraps around");
        });
    });
}};


// A system read may give fewer bytes than it was asked: the direct reader goes on until it has them or the file ends.
const Scenario shortReads{"A read that comes back short is finished", [] {
    given("a source that serves a few bytes at a time", [] {
        constexpr std::size_t block = lm::io::directAlignment;
        // What each successive read gives, and where each one was asked.
        const auto gather = [](std::vector<std::int64_t> gives, std::size_t size, bool direct, std::vector<std::size_t>& asked) {
            std::size_t next = 0;
            return lm::io::readAll(size, direct, [&](std::size_t done, std::size_t) -> std::int64_t {
                asked.push_back(done);
                return next < gives.size() ? gives[next++] : 0;
            });
        };
        then("aligned parts are added up, and an unaligned one ends a direct read only", [gather] {
            std::vector<std::size_t> asked;
            const auto one = static_cast<std::int64_t>(block);
            expect(gather({one, one, one}, 3 * block, true, asked) == 3 * one && asked == std::vector<std::size_t>{0, block, 2 * block}, "three parts make the whole");
            asked.clear();
            expect(gather({one, 100, one}, 3 * block, true, asked) == one + 100 && asked.size() == 2, "a direct read does not resume after the end of the file");
            asked.clear();
            expect(gather({100, one}, block + 100, false, asked) == one + 100 && asked == std::vector<std::size_t>{0, 100}, "a cached read goes on from any byte");
        });
        then("the end of the file and a failure are told apart", [gather] {
            std::vector<std::size_t> asked;
            expect(gather({static_cast<std::int64_t>(block), 0}, 2 * block, true, asked) == static_cast<std::int64_t>(block), "what arrived before the end is given");
            expect(gather({static_cast<std::int64_t>(block), -1}, 2 * block, true, asked) == -1, "a failed part fails the read");
        });
    });
}};

}   // namespace
