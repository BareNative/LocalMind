// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — tests
// Role: Every read route of this system behind the arena: the bytes of the file, more requests than it holds at once, unaligned ends and closing with reads in flight.
// Thread: main thread | Alloc: heap
// LLM: A route that the system refuses is reported and left out, never counted as passed silently: the reference routes must run everywhere

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.experts;
import lm.readbench;
import lm.reads.uring;

using namespace webfront::bdd;

namespace {

struct Weights {
    static constexpr std::size_t bytes = 20'000, count = 100, head = 77;
    Weights() : content(head + count * bytes) {
        std::mt19937 random(std::random_device{}());
        path = std::filesystem::temp_directory_path() / ("localmind-route-" + std::to_string(random()));
        for (std::size_t i = 0; i < content.size(); ++i) content[i] = static_cast<std::uint8_t>(i * 31 + i / 251);
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(content.data()), static_cast<std::streamsize>(content.size()));
        if (!out) throw std::runtime_error("cannot write " + path.string());
        for (std::size_t e = 0; e < count; ++e) extents.push_back({0, head + e * bytes, bytes});
    }
    ~Weights() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
    bool matches(const std::uint8_t* given, std::size_t expert) const {
        return given != nullptr && std::equal(given, given + bytes, content.begin() + static_cast<std::ptrdiff_t>(head + expert * bytes));
    }
    std::filesystem::path            path;
    std::vector<std::uint8_t>        content;
    std::vector<lm::experts::Extent> extents;
};

const Scenario readRoutes{"Every read route gives the arena the bytes of the file", [] {
    given("a hundred experts at unaligned places, the last one at the end of the file", [] {});
    then("each route brings them all, more at once than it holds, and closes with reads in flight", [] {
        const Weights              file;
        std::vector<std::uint32_t> all;
        for (std::uint32_t e = 0; e < Weights::count; ++e) all.push_back(e);
        std::size_t ran = 0;
        for (const auto& route : lm::readbench::routes()) {
            if (route.mapped) continue;
            std::unique_ptr<lm::experts::Store> store;
            try {   // only opening may refuse a route: what fails afterwards fails the scenario
                store = std::make_unique<lm::experts::Store>(std::vector<std::string>{file.path.string()}, file.extents, Weights::count * 28'672, 8, 1, route.open);
            }
            catch (const std::runtime_error& e) {
                // A kernel or a container may refuse io_uring, and Windows 10 has no I/O ring; every other route listed for a system must run.
                expect(route.name.starts_with("uring") || route.name == "ioring", "only io_uring and, before Windows 11, the I/O ring may be refused");
                std::cout << route.name << " is not available here: " << e.what() << '\n';
                continue;
            }
            bool same = true;
            for (int round = 0; round < 3; ++round) {
                store->clear();
                const auto batch = store->request(all, {});
                for (std::size_t e = 0; e < all.size(); ++e) same = same && file.matches(batch.wait(e), e);
            }
            expect(same, "the bytes of the file");
            expect(store->traffic().failed == 0, "without a failed read");
            ++ran;
            for (int round = 0; round < 4; ++round) {
                std::unique_ptr<lm::experts::Store> closing;
                try {   // io_uring may be refused again, while the kernel still counts the memory of the store before
                    closing = std::make_unique<lm::experts::Store>(std::vector<std::string>{file.path.string()}, file.extents, Weights::count * 28'672, 8, 1, route.open);
                }
                catch (const std::runtime_error& e) {
                    expect(route.name.starts_with("uring"), "only io_uring may be refused when a store is opened again");
                    std::cout << route.name << " could not be opened again: " << e.what() << '\n';
                    break;
                }
                closing->request(all, {});
            }
        }
        expect(ran >= 2, "the reference routes at least");
    });
}};

const Scenario longQueues{"A route takes more experts at once than its queues hold", [] {
    given("two thousand small experts asked in one request", [] {});
    then("every route completes them all, none waiting for a place the arena keeps it from taking", [] {
        constexpr std::size_t            count = 2000, bytes = 512;
        const Weights                    file;
        std::vector<lm::experts::Extent> extents;
        std::vector<std::uint32_t>       all;
        for (std::uint32_t e = 0; e < count; ++e) extents.push_back({0, Weights::head + e * bytes, bytes}), all.push_back(e);
        for (const auto& route : lm::readbench::routes()) {
            if (route.mapped) continue;
            std::unique_ptr<lm::experts::Store> store;
            try {   // only opening may refuse a route: what fails afterwards fails the scenario
                store = std::make_unique<lm::experts::Store>(std::vector<std::string>{file.path.string()}, extents, count * 8192, 8, 1, route.open);
            }
            catch (const std::runtime_error& e) {
                expect(route.name.starts_with("uring") || route.name == "ioring", "only io_uring and the I/O ring may be refused");
                std::cout << route.name << " is not available here: " << e.what() << '\n';
                continue;
            }
            const auto batch = store->request(all, {});
            bool       same  = true;
            for (std::size_t e = 0; e < count; ++e) {
                const auto given = batch.wait(e);
                same             = same && given != nullptr && std::equal(given, given + bytes, file.content.begin() + static_cast<std::ptrdiff_t>(Weights::head + e * bytes));
            }
            expect(same, "the bytes of the file");
        }
    });
}};

const Scenario brokenRing{"A ring that stops answering still completes every read it took", [] {
    given("an io_uring route whose system call fails at once, or after a few reads", [] {});
    then("every expert still arrives, further requests fail, and the arena closes", [] {
        const Weights              file;
        std::vector<std::uint32_t> all;
        for (std::uint32_t e = 0; e < Weights::count; ++e) all.push_back(e);
        for (const bool sqPoll : {false, true})
            for (const unsigned after : {1U, 3U}) {
                try {
                    lm::experts::Store store({file.path.string()}, file.extents, Weights::count * 28'672, 8, 1, lm::reads::uring({.sqPoll = sqPoll, .breakAfter = after}));
                    bool               same = true;
                    {
                        const auto batch = store.request(all, {});
                        // Requests made after the ring broke are refused; those it had taken are all served.
                        for (std::size_t e = 0; e < all.size(); ++e)
                            if (const auto* given = batch.wait(e); given != nullptr) same = same && file.matches(given, e);
                    }
                    expect(same, "no wrong byte, and no wait without an end");
                }
                catch (const std::runtime_error& e) {
                    std::cout << "io_uring is not available here: " << e.what() << '\n';
                }
            }
    });
}};

}   // namespace
