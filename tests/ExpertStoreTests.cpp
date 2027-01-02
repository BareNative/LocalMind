// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — tests
// Role: Scenarios of the reads of the routed experts: the arena gives the bytes of the file, and the lifetime of its slots on a simulated device.
// Thread: main thread | Alloc: heap
// LLM: The offsets of the files written here are deliberately unaligned

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <webfront/testing/bdd/Core.hpp>

#include "Support.hpp"

import lm.expertcache;
import lm.experts;
import lm.io;
import lm.reads;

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

const Scenario arenaInGivenMemory{"An expert arena in the memory it is given holds the bytes of the weight file", [] {
    given("experts at unaligned offsets, and memory that is not aligned for direct reads", [&] {
        then("the slots are in that memory when there is enough for all, else in memory of the store", [&] {
            constexpr std::size_t bytes = 6000, count = 5, head = 77;
            const PatternFile     file(head + count * bytes);
            std::vector<lm::experts::Extent> extents;
            for (std::size_t e = 0; e < count; ++e) extents.push_back({0, head + e * bytes, bytes});
            for (const std::size_t lacking : {0U, 1U}) {
                std::vector<std::vector<std::uint8_t>> memory;
                const auto give = [&](std::size_t slot, std::size_t slots) {
                    std::vector<std::uint8_t*> at;
                    for (std::size_t s = 0; s + lacking < slots; ++s) at.push_back(memory.emplace_back(slot + 1).data() + 1);
                    return at;
                };
                lm::experts::Store store({file.path.string()}, extents, 2 * 12288, 2, 1, {}, true, give);
                expect(store.capacity() == 2 && memory.size() == 2 - lacking && store.inGivenMemory() == (lacking == 0), "all the slots, or none");
                for (std::uint32_t e = 0; e < count; ++e) {
                    const auto          batch = store.request(std::vector<std::uint32_t>{e}, {});
                    const std::uint8_t* at    = batch.wait(0);
                    expect(at != nullptr && std::equal(at, at + bytes, file.content.begin() + static_cast<std::ptrdiff_t>(head + e * bytes)), "the bytes of the file");
                    const bool inside = std::ranges::any_of(memory, [&](const auto& m) { return at >= m.data() && at < m.data() + m.size(); });
                    expect(inside == (lacking == 0), "where the store says they are");
                    expect(lacking != 0 || std::ranges::any_of(memory, [&](const auto& m) { return at == m.data() + 1 && m.size() == bytes + 1; }), "an expert starts its slot, which is no larger");
                }
                // Two experts asked for together fill the arena. The owner of the memory writes another in the place of one.
                {
                    const auto batch = store.request(std::vector<std::uint32_t>{3, 4}, {});
                    expect(batch.wait(0) != nullptr && batch.wait(1) != nullptr, "both are read");
                }
                constexpr auto             nowhere = lm::expertcache::noKey;
                std::vector<std::uint32_t> at(count);
                store.locate(0, at);
                expect(at[0] == nowhere && at[3] < 2 && at[4] < 2 && at[3] != at[4], "the arena says which experts it holds, and where");
                const auto exchanged = [&](std::uint32_t held, std::uint32_t instead) {
                    try {
                        store.exchange(held, instead);
                    }
                    catch (const std::exception&) {
                        return false;
                    }
                    return true;
                };
                {
                    const auto batch = store.request(std::vector<std::uint32_t>{3}, {});
                    expect(batch.wait(0) != nullptr && !exchanged(3, 0), "a slot somebody waits for is left alone");
                }
                const auto place = at[3];
                expect(exchanged(3, 0) == (lacking == 0) && !exchanged(2, 1), "only an expert the arena holds, in memory it was given");
                if (lacking != 0) continue;
                store.locate(0, at);
                expect(at[0] == place && at[3] == nowhere, "the slot is that of the other expert");
                expect(exchanged(0, 4), "an expert held twice");
                store.locate(0, at);
                expect(at[4] == place && at[0] == nowhere, "keeps the place it was given last");
                expect(exchanged(4, nowhere), "a slot that holds nothing any more");
                store.locate(0, at);
                expect(std::ranges::all_of(at, [&](std::uint32_t slot) { return slot == nowhere; }), "is that of no expert");
                expect(store.request(std::vector<std::uint32_t>{4}, {}).wait(0) != nullptr, "and takes one again");
            }
        });
    });
}};

const Scenario copiesPastTheCache{"A copy that goes past the caches gives the bytes of an ordinary one", [] {
    given("two hundred bytes copied from and to every place of a line of cache", [] {
        std::vector<std::uint8_t> from(600), to(600);
        for (std::size_t i = 0; i < from.size(); ++i) from[i] = static_cast<std::uint8_t>(i * 7 + 1);
        then("they arrive whole, and nothing is written around them", [&] {
            bool same = true, around = true;
            for (std::size_t source = 0; source < 64; source += 5)
                for (std::size_t place = 0; place < 64; ++place)
                    for (const std::size_t bytes : {0, 1, 63, 64, 65, 200}) {
                        std::ranges::fill(to, std::uint8_t{0xEE});
                        lm::reads::copyPastCache(to.data() + 64 + place, from.data() + source, bytes);
                        same   = same && std::equal(to.begin() + static_cast<std::ptrdiff_t>(64 + place), to.begin() + static_cast<std::ptrdiff_t>(64 + place + bytes), from.begin() + static_cast<std::ptrdiff_t>(source));
                        around = around && to[63 + place] == 0xEE && to[64 + place + bytes] == 0xEE;
                    }
            expect(same, "the bytes are those of the source");
            expect(around, "those before and after are untouched");
        });
    });
}};

const Scenario arenaRoom{"An arena that cannot be paged out leaves the machine an eighth of its memory, and 4 GiB at least", [] {
    given("machines of 16 and of 96 GiB", [] {});
    then("the arena is refused when less would stay", [] {
        constexpr std::uint64_t gib = std::uint64_t{1} << 30;
        expect(lm::experts::leavesRoom(8 * gib, 12 * gib, 16 * gib) && !lm::experts::leavesRoom(8 * gib + 1, 12 * gib, 16 * gib), "4 GiB of 16");
        expect(lm::experts::leavesRoom(23 * gib, 35 * gib, 96 * gib) && !lm::experts::leavesRoom(24 * gib, 35 * gib, 96 * gib), "12 GiB of 96");
        expect(!lm::experts::leavesRoom(1, 3 * gib, 16 * gib) && !lm::experts::leavesRoom(1, 0, 0), "nothing of a machine already short, or that does not say");
    });
}};

const Scenario arenaMostlyOnStorage{"A token waits mostly for the storage when the two memories hold less than half of the experts", [] {
    given("a model of 16 experts", [] {});
    then("the device and the arena count together", [] {
        expect(lm::experts::mostlyOnStorage(3, 4, 16) && !lm::experts::mostlyOnStorage(3, 5, 16), "half of the experts in the two memories is enough not to wait mostly for the storage");
        expect(!lm::experts::mostlyOnStorage(16, 0, 16) && !lm::experts::mostlyOnStorage(0, UINT64_MAX, 16), "nor does anyone wait for it when one of them holds all");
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

/// A route that does nothing until the test says how each read ends.
struct Device {
    std::vector<std::uint8_t>      file;
    std::vector<lm::reads::Request> requests;   // as submitted
    std::vector<std::uint64_t>      hastened;   // the tickets somebody has come to wait for
    lm::reads::Done                done;
    bool                           refuses = false;   // submit() throws

    lm::reads::Factory factory() {
        struct Route final : lm::reads::Backend {
            explicit Route(Device& d) : device(d) {}
            void submit(const lm::reads::Request& request) override {
                if (device.refuses) throw std::runtime_error("the device refuses the request");
                device.requests.push_back(request);
            }
            void hasten(std::uint64_t ticket) override { device.hastened.push_back(ticket); }
            Device& device;
        };
        return [this](const std::vector<std::string>&, lm::reads::Done told) -> std::unique_ptr<lm::reads::Backend> {
            done = std::move(told);
            return std::make_unique<Route>(*this);
        };
    }
    /// Ends the i-th read: the bytes it needs arrive, or `short_` fewer of them.
    void complete(std::size_t i, std::size_t short_ = 0) {
        const auto& r    = requests.at(i);
        const auto  left = std::min<std::size_t>(r.length, file.size() - static_cast<std::size_t>(r.offset));
        const auto  n    = short_ > 0 ? r.needed - short_ : left;
        std::copy_n(file.begin() + static_cast<std::ptrdiff_t>(r.offset), n, r.destination);
        done({r.ticket, static_cast<std::int64_t>(n), false});
    }
    void fail(std::size_t i) { done({requests.at(i).ticket, -1, false}); }
};

/// Experts of 6000 bytes at unaligned offsets, on a simulated device.
struct Simulated {
    static constexpr std::size_t bytes = 6000, count = 4, head = 77;
    PatternFile                  file{head + count * bytes};
    Device                       device;
    std::vector<lm::experts::Extent> extents;
    Simulated() {
        device.file = file.content;
        for (std::size_t e = 0; e < count; ++e) extents.push_back({0, head + e * bytes, bytes});
    }
    lm::experts::Store store(std::size_t slots) { return {{file.path.string()}, extents, slots * 12288, 1, 1, device.factory()}; }
    bool matches(const std::uint8_t* given, std::size_t expert) const {
        return given != nullptr && std::equal(given, given + bytes, file.content.begin() + static_cast<std::ptrdiff_t>(head + expert * bytes));
    }
};

const std::vector<std::uint32_t> zero{0}, one{1};

const Scenario arenaJoinsReads{"Two consumers of an expert share one read, and one giving up does not cancel it", [] {
    given("a device that has not answered yet", [] {});
    then("the expert is asked once, and the batch that stays gets its bytes", [] {
        Simulated sim;
        auto      store = sim.store(2);
        auto      gone  = std::make_unique<lm::experts::Store::Batch>(store.request(zero, {}));
        const auto kept = store.request(zero, {});
        expect(sim.device.requests.size() == 1, "one read for two consumers");
        expect(store.traffic().joined == 1, "counted as joined");
        gone.reset();
        sim.device.complete(0);
        expect(sim.matches(kept.wait(0), 0), "the other consumer has the bytes");
    });
}};

const Scenario readsGoFirst{"The reads that somebody waits for go before those asked ahead", [] {
    given("one reader, held at the end of a first read while others are asked", [] {
        const PatternFile                                 file(8 * 4096);
        const auto                                        memory = lm::io::allocateAligned(8 * 4096);
        std::mutex                                        access;
        std::condition_variable                           told;
        bool                                              asked = false;
        std::vector<std::uint64_t>                        order;
        lm::reads::Pool                                   route({file.path.string()}, [&](const lm::reads::Completion& completion) {
            std::unique_lock lock(access);
            told.wait(lock, [&] { return asked; });
            order.push_back(completion.ticket);
            told.notify_all();
        }, 1, true);
        const auto submit = [&](std::uint64_t ticket, bool ahead) { route.submit({ticket, 0, ticket * 4096, 4096, 4096, memory.get() + ticket * 4096, 0, ahead}); };
        submit(0, false);
        while (route.waiting() != 0) std::this_thread::yield();   // begun
        submit(1, true), submit(2, true), submit(3, true), submit(4, false);
        route.hasten(2);
        route.hasten(0);   // begun already
        std::unique_lock lock(access);
        asked = true;
        told.notify_all();
        told.wait(lock, [&] { return order.size() == 5; });
        then("those of the others follow, but for the one hastened", [&] { expect(order == std::vector<std::uint64_t>{0, 4, 2, 1, 3}, "the order of the ends"); });
    });
    given("an arena asked ahead for two experts", [] {
        Simulated  sim;
        auto       store = sim.store(3);
        const auto ahead = store.request(std::vector<std::uint32_t>{0, 1}, {}, true);
        then("the route knows it, and is told once when a batch comes to wait for one of them", [&] {
            expect(sim.device.requests.size() == 2 && sim.device.requests[0].ahead && sim.device.requests[1].ahead, "both reads are asked ahead");
            const auto again = store.request(zero, {}, true);
            expect(sim.device.hastened.empty(), "asking ahead once more hastens nothing");
            const auto now = store.request(one, {}), too = store.request(one, {});
            expect(sim.device.hastened == std::vector<std::uint64_t>{sim.device.requests[1].ticket}, "the expert a batch waits for is hastened once");
            const auto other = store.request(std::vector<std::uint32_t>{2}, {});
            expect(sim.device.requests.size() == 3 && !sim.device.requests[2].ahead, "an expert asked for at once is no read ahead");
            for (std::size_t i = 0; i < 3; ++i) sim.device.complete(i);
            expect(sim.matches(now.wait(0), 1) && sim.matches(ahead.wait(0), 0), "and all of them get their bytes");
        });
    });
}};

const Scenario arenaKeepsSlotsInFlight{"A slot being read is not given away, even when nobody waits for it", [] {
    given("an arena of one expert whose read is in flight", [] {});
    then("another expert is refused while a batch holds it, and waits for the end of the read once the batch has gone", [] {
        Simulated sim;
        auto      store   = sim.store(1);
        bool      refused = false;
        {
            const auto held = store.request(zero, {});
            try {
                store.request(one, {});
            }
            catch (const std::runtime_error&) {
                refused = true;
            }
        }
        expect(refused, "nothing will free the slot");
        store.clear();
        expect(store.contents().experts.at(0) == 0, "clearing does not give up a slot being written");
        lm::experts::Store::Batch next;
        std::atomic<bool>     asked{false};
        std::thread           other([&] {
            next  = store.request(one, {});
            asked = true;
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        expect(!asked, "the destination is still being written");
        sim.device.complete(0);
        other.join();
        sim.device.complete(1);
        expect(sim.matches(next.wait(0), 1), "then the slot takes the other expert");
    });
}};

const Scenario arenaRetriesFailedReads{"A truncated or failed read publishes nothing and is read again", [] {
    given("reads that stop short or fail, with and without a consumer left", [] {});
    then("no partial expert is given, and the next request reads it again", [] {
        Simulated sim;
        auto      store = sim.store(2);
        {
            const auto batch = store.request(zero, {});
            sim.device.complete(0, 1);   // one byte short of the expert
            expect(batch.wait(0) == nullptr, "a truncated expert is not published");
            const auto other = store.request(zero, {});   // still held by the first batch
            expect(sim.device.requests.size() == 2, "read again while another batch holds the failed slot");
            sim.device.complete(1);
            expect(sim.matches(other.wait(0), 0), "with the bytes of the file");
        }
        store.clear();
        store.request(one, {});   // nobody is left when the read fails
        sim.device.fail(2);
        const auto again = store.request(one, {});
        expect(sim.device.requests.size() == 4, "the failure left nothing behind");
        sim.device.complete(3);
        expect(sim.matches(again.wait(0), 1), "and the next consumer gets the expert");
        expect(store.traffic().failed == 2, "both failures are counted");

        sim.device.refuses = true;
        const auto rejected = store.request(std::vector<std::uint32_t>{2}, {});
        expect(rejected.wait(0) == nullptr, "a submission that throws is a failed read");
        const auto held = store.contents().experts;
        expect(std::count(held.begin(), held.end(), 2U) == 1, "whose slot stays with the batch that holds it");
        sim.device.refuses = false;
        bool full = false;
        try {
            store.request(std::vector<std::uint32_t>{0, 3}, {});
        }
        catch (const std::runtime_error&) {
            full = true;
        }
        expect(full, "and is not given to another expert meanwhile");
    });
}};

const Scenario arenaIgnoresStaleCompletions{"Completions publish their own read only, whatever their order", [] {
    given("two reads answered backwards, then a completion repeated after its slot was reused", [] {});
    then("each expert gets its own bytes and the late one changes nothing", [] {
        Simulated sim;
        auto      store = sim.store(2);
        {
            const auto both = store.request(std::vector<std::uint32_t>{0, 1}, {});
            sim.device.complete(1);
            expect(sim.matches(both.wait(1), 1), "the second expert, before the first");
            sim.device.complete(0);
            expect(sim.matches(both.wait(0), 0), "then the first");
        }
        const auto next = store.request(std::vector<std::uint32_t>{2, 3}, {});
        const auto reads = store.traffic().reads;
        sim.device.done({sim.device.requests.at(0).ticket, 1 << 20, false});   // the slot reads another expert now
        expect(store.traffic().reads == reads, "a stale completion is not counted");
        sim.device.complete(2);
        sim.device.complete(3);
        expect(sim.matches(next.wait(0), 2) && sim.matches(next.wait(1), 3), "and publishes nothing");
    });
}};

const Scenario arenaDrainsOnClose{"Closing the arena waits for the reads in flight", [] {
    given("an arena closed just after reads were asked of the reader pool", [] {});
    then("it closes without writing into memory it has given back", [] {
        constexpr std::size_t bytes = 6000, count = 64;
        const PatternFile     file(count * bytes);
        std::vector<lm::experts::Extent> extents;
        for (std::size_t e = 0; e < count; ++e) extents.push_back({0, e * bytes, bytes});
        std::vector<std::uint32_t> all;
        for (std::uint32_t e = 0; e < count; ++e) all.push_back(e);
        for (int round = 0; round < 8; ++round) {
            lm::experts::Store store({file.path.string()}, extents, count * 12288, 4, 1);
            store.request(all, {});
        }
        expect(true, "closed eight times with reads queued and in flight");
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
