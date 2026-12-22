// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: Replays the expert reads of the engine (a few at a time, apart from each other) through each read route, and reports what each route took and whether it brought the bytes of the file; and what an arena left alone under memory pressure costs to use again, pageable or locked.
// Thread: one call at a time; it starts its own load and reader threads | Alloc: heap
// LLM: Every route replays the same bursts in the same order on the same extents; figures of routes whose bytes differ from the file must not be compared (ADR 0004)

module;
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
export module lm.readbench;
import lm.bench;
import lm.experts;
import lm.io;
import lm.json;
import lm.kernels;
import lm.readcaps;
import lm.reads;
import lm.reads.system;
import lm.reads.uring;
import lm.routes;
import lm.util;

export namespace lm::readbench {

/// Experts asked together, after the reader has been left alone for `gapSeconds`.
struct Burst {
    std::vector<std::uint32_t> experts;   // distinct
    double                     gapSeconds = 0;
};

struct Workload {
    std::string                  source;   // "synthetic" or "recorded"
    std::vector<std::string>     paths;
    std::vector<experts::Extent> extents;
    std::vector<Burst>           bursts;
    std::size_t                  arenaSlots = 0;
    bool                         fresh      = false;   // the arena is emptied before each burst: every expert asked is read
};

struct Synthetic {
    std::uint64_t expertBytes = 3342336;   // one expert of Mistral 5 Nano
    std::size_t   bursts = 256, fewest = 2, most = 3, arenaSlots = 16;
    double        gapSeconds = 0.01;
    std::uint32_t seed = 1;
};

/// Experts laid end to end in the given files, asked a few at a time at random: what a layer of the engine misses.
Workload synthetic(const std::vector<std::string>& paths, const Synthetic& shape);
/// The reads of a recording (lm.routes) against the weight files of its model, in shard order, each request read again
/// whole. The pauses are those of the recording, at most `longestGap`; a negative `gapSeconds` keeps them, another value replaces them all.
Workload recorded(std::string_view recording, const std::vector<std::string>& shards, double gapSeconds = -1, double longestGap = 0.1);

/// Asks the experts of each burst in the order they lie in the files.
void byPosition(Workload& workload);

/// A way of reading experts: a route of the arena, or the mapped files, which have no arena.
struct Route {
    std::string    name;
    reads::Factory open;   // empty: mapped
    bool           mapped = false;
};
/// The routes of this build and system, the reference first.
std::vector<Route> routes();

struct Options {
    std::vector<std::string> only;   // names of routes; empty: all of them
    unsigned                 loadThreads = 0;   // threads that keep the processor busy meanwhile
    unsigned                 passes      = 2;   // the first from a cold page cache where the system allows it
    double                   slowSeconds = 0.1;
    bool                     keepAwake = true, verify = true;
};

/// Each route plays the workload `passes` times: {"workload": {...}, "routes": [{"route", "passes": [...], "bytesEqual"}]}.
/// A route that cannot run says why in "unavailable"; when it was named, or no route ran, so does a top-level "error".
Json run(const Workload& workload, const Options& options, const std::vector<Route>& among = routes());

struct Paging {
    std::uint64_t arenaBytes    = std::uint64_t{1} << 30;
    std::uint64_t pressureBytes = std::uint64_t{1} << 30;   // other memory, written and walked while the arena is left alone
    unsigned      rounds        = 3;
};

/// Fills an arena with the first experts of the workload's files, then, `rounds` times, walks `pressureBytes` of other
/// memory and reads every expert of the arena again. Once pageable, once locked:
/// {"experts", "arenaBytes", "pressureBytes", "readMs": {...}, "arenas": [{"arena", "beforeMs", "afterMs", "unchanged"}]}.
/// A lock refused at the default limit of the process is timed in "refusal": {"expertsLocked", "ms"}, the cost of falling
/// back to the pageable arena; it is asked again with more room where the process may make some ("raisedLimit"). An arena
/// that cannot be locked at all says why in "unavailable".
Json arenaPaging(const Workload& workload, const Paging& options);

}   // namespace lm::readbench

namespace lm::readbench {
namespace {

    constexpr unsigned readers = 8;   // as many as the engine

    std::uint64_t sizeOf(const std::string& path) {
        std::error_code failed;
        const auto      size = std::filesystem::file_size(std::filesystem::path(std::u8string(path.begin(), path.end())), failed);
        if (failed) throw std::runtime_error("cannot read " + path);
        return size;
    }

    /// Every extent asked for lies in its file: the mapped route has nothing else to stop it.
    void check(const Workload& workload) {
        std::vector<std::uint64_t> sizes;
        for (const auto& path : workload.paths) sizes.push_back(sizeOf(path));
        for (const auto& burst : workload.bursts)
            for (const auto e : burst.experts) {
                if (e >= workload.extents.size()) throw std::runtime_error("a burst asks for an expert that is not there");
                const auto& at = workload.extents[e];
                if (at.shard >= sizes.size() || at.bytes == 0 || at.offset > sizes[at.shard] || at.bytes > sizes[at.shard] - at.offset)
                    throw std::runtime_error("an expert lies outside its weight file");
            }
        if (workload.bursts.empty()) throw std::runtime_error("nothing to read");
    }

    /// When each read was asked and ended.
    struct Log {
        struct Entry {
            double        asked = 0, ended = 0;
            std::uint32_t shard = 0;
            std::uint64_t offset = 0;
        };
        std::mutex                                     mutex;
        std::vector<Entry>                             entries;
        std::unordered_map<std::uint64_t, std::size_t> pending;   // ticket -> entry
        std::size_t                                    deepest = 0, depths = 0;
    };

    class Timed final : public reads::Backend {
    public:
        Timed(Log& into, std::unique_ptr<reads::Backend> route) : log(into), inner(std::move(route)) {}
        void reserve(std::span<std::uint8_t* const> destinations, std::size_t bytes) override { inner->reserve(destinations, bytes); }
        void submit(const reads::Request& request) override {
            {
                const std::scoped_lock lock(log.mutex);
                log.pending[request.ticket] = log.entries.size();
                log.entries.push_back({util::seconds(), 0, request.shard, request.offset});
                log.deepest = std::max(log.deepest, log.pending.size());
                log.depths += log.pending.size();
            }
            inner->submit(request);
        }

    private:
        Log&                            log;
        std::unique_ptr<reads::Backend> inner;
    };

    reads::Factory timed(Log& log, const reads::Factory& open) {
        return [&log, open](const std::vector<std::string>& paths, reads::Done done) -> std::unique_ptr<reads::Backend> {
            auto told = [&log, done = std::move(done)](const reads::Completion& completion) {
                {
                    const std::scoped_lock lock(log.mutex);
                    if (const auto found = log.pending.find(completion.ticket); found != log.pending.end()) {
                        log.entries[found->second].ended = util::seconds();
                        log.pending.erase(found);
                    }
                }
                done(completion);
            };
            return std::make_unique<Timed>(log, open(paths, std::move(told)));
        };
    }

    /// Threads that compute nothing useful, for a processor that is not free while the drive is read. They stop and are
    /// joined with the object, or with what was started when one cannot be.
    class Load {
    public:
        explicit Load(unsigned count) {
            for (unsigned t = 0; t < count; ++t)
                threads.emplace_back([this](const std::stop_token& stop) {
                    float value = 1;
                    while (!stop.stop_requested()) {
                        for (int i = 0; i < 4096; ++i) value = value * 1.0000001F + 1e-7F;
                        sink.store(value, std::memory_order_relaxed);
                    }
                });
        }

    private:
        std::atomic<float>        sink{0};
        std::vector<std::jthread> threads;   // after sink: joined before it goes
    };

    Json spread(const std::vector<double>& seconds) {
        return Json::object()
            .set("p50", 1000 * bench::percentile(seconds, 0.5))
            .set("p95", 1000 * bench::percentile(seconds, 0.95))
            .set("p99", 1000 * bench::percentile(seconds, 0.99))
            .set("max", 1000 * bench::percentile(seconds, 1.0));
    }

    /// Rests between two bursts and tells how long it took, which the figures of a pause are those of.
    double rest(double seconds) {
        const double since = util::seconds();
        util::sleepFor(seconds);
        return util::seconds() - since;
    }

    /// The bytes of an expert read the ordinary way: what every route is compared with.
    std::vector<std::uint8_t> reference(const Workload& workload, std::uint32_t expert) {
        const auto&   at   = workload.extents[expert];
        const auto&   path = workload.paths[at.shard];
        std::ifstream file(std::filesystem::path(std::u8string(path.begin(), path.end())), std::ios::binary);
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(at.bytes));
        file.seekg(static_cast<std::streamoff>(at.offset));
        file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!file) throw std::runtime_error("cannot read " + path);
        return bytes;
    }

    std::vector<std::uint32_t> distinct(const Workload& workload) {
        std::vector<std::uint32_t> all;
        for (const auto& burst : workload.bursts) all.insert(all.end(), burst.experts.begin(), burst.experts.end());
        std::ranges::sort(all);
        all.erase(std::ranges::unique(all).begin(), all.end());
        return all;
    }

    bool dropAll(const Workload& workload) {
        bool all = true;
        for (const auto& path : workload.paths) all = io::dropCached(path) && all;
        return all;
    }

    std::size_t arenaSlots(const Workload& workload) {
        std::size_t slots = workload.arenaSlots;
        for (const auto& burst : workload.bursts) slots = std::max(slots, burst.experts.size());
        return slots;
    }

    void arenaRoute(const Workload& workload, const Options& options, const Route& route, Json& out) {
        Log log;
        // One byte of arena: the number of slots is the one asked for.
        experts::Store store(workload.paths, workload.extents, 1, readers, arenaSlots(workload), timed(log, route.open), options.keepAwake);
        std::uint64_t  useful = 0;
        store.observe([&](std::span<const std::uint32_t>, std::span<const experts::Read> read) {
            for (const auto& r : read) useful += workload.extents[r.expert].bytes;
        });
        Json passes = Json::array();
        for (unsigned pass = 0; pass < std::max(1U, options.passes); ++pass) {
            store.clear();
            const bool dropped = pass == 0 && dropAll(workload);
            {
                const std::scoped_lock lock(log.mutex);
                log.entries.clear();
                log.deepest = log.depths = 0;
            }
            useful = 0;
            const auto          before = store.traffic();
            const auto          wakes  = store.wakeReads();
            std::vector<double> waits, rests;
            std::uint64_t       unread = 0;
            const Load          load(options.loadThreads);
            const double        cpu = util::processCpuSeconds(), start = util::seconds();
            for (const auto& burst : workload.bursts) {
                if (workload.fresh) store.clear();
                rests.push_back(rest(burst.gapSeconds));
                const double asked = util::seconds();
                const auto   batch = store.request(burst.experts, {});
                for (std::size_t i = 0; i < burst.experts.size(); ++i)
                    if (batch.wait(i) == nullptr) ++unread;
                waits.push_back(util::seconds() - asked);
            }
            const double seconds = util::seconds() - start, used = util::processCpuSeconds() - cpu;
            const auto   traffic = store.traffic();

            std::vector<double> service;
            Json                slow = Json::array();
            std::size_t         deepest = 0, depths = 0;
            {
                const std::scoped_lock lock(log.mutex);
                deepest = log.deepest, depths = log.depths;
                for (const auto& e : log.entries) {
                    const double taken = e.ended - e.asked;
                    service.push_back(taken);
                    if (taken >= options.slowSeconds && slow.size() < 50)
                        slow.push(Json::object().set("atSeconds", e.asked - start).set("shard", e.shard).set("offset", e.offset).set("ms", 1000 * taken));
                }
            }
            const auto reads = traffic.reads - before.reads;
            Json       one   = Json::object();
            one.set("droppedFromPageCache", dropped)
                .set("seconds", seconds)
                .set("reads", reads)
                .set("usefulBytes", useful)
                .set("physicalBytes", traffic.bytes - before.bytes)
                .set("usefulGBps", traffic.seconds > before.seconds ? static_cast<double>(useful) / (traffic.seconds - before.seconds) / 1.0e9 : 0.0)
                .set("busySeconds", traffic.seconds - before.seconds)
                .set("failed", unread)
                .set("waitMs", spread(waits))
                .set("restMs", spread(rests))
                .set("serviceMs", spread(service))
                .set("queueDepth", Json::object().set("mean", service.empty() ? 0.0 : static_cast<double>(depths) / static_cast<double>(service.size())).set("max", deepest))
                .set("wakeReads", store.wakeReads() - wakes)
                .set("slow", std::move(slow));
            // The load threads would be counted with the reads.
            if (options.loadThreads == 0) one.set("cpuSeconds", used);
            passes.push(std::move(one));
        }
        out.set("direct", store.direct()).set("passes", std::move(passes));
        if (!options.verify) return;
        // One more pass, asked as the measured ones are, pauses and load included, with every expert it gives compared:
        // comparing inside the measured passes would change what they measure.
        store.clear();
        bool       equal = true;
        const Load load(options.loadThreads);
        for (const auto& burst : workload.bursts) {
            if (workload.fresh) store.clear();
            rest(burst.gapSeconds);
            const auto batch = store.request(burst.experts, {});
            std::vector<const std::uint8_t*> given;
            for (std::size_t i = 0; i < burst.experts.size(); ++i) given.push_back(batch.wait(i));   // all in flight before any is compared
            for (std::size_t i = 0; i < burst.experts.size(); ++i) {
                const auto wanted = reference(workload, burst.experts[i]);
                equal = equal && given[i] != nullptr && std::memcmp(given[i], wanted.data(), wanted.size()) == 0;
            }
        }
        out.set("bytesEqual", equal);
    }

    std::uint64_t sumOf(const std::uint8_t* bytes, std::size_t size) {
        std::uint64_t sum = 0, word = 0;
        std::size_t   i = 0;
        for (; i + sizeof word <= size; i += sizeof word) {
            std::memcpy(&word, bytes + i, sizeof word);
            sum += word;
        }
        for (; i < size; ++i) sum += bytes[i];
        return sum;
    }

    /// Other memory in use: random, so that a system that compresses pages gains nothing on it.
    class Pressure {
    public:
        explicit Pressure(std::uint64_t bytes) : words(static_cast<std::size_t>(bytes / sizeof(std::uint64_t))) {
            std::uint64_t state = 0x9E3779B97F4A7C15ULL;
            for (auto& w : words) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                w = state;
            }
        }
        void walk() {
            for (std::size_t i = 0; i < words.size(); i += 512) ++words[i];   // one write a page of 4 KiB
        }

    private:
        std::vector<std::uint64_t> words;
    };

    /// The pages of the experts of a batch, locked until the object goes.
    class Locked {
    public:
        bool add(const std::uint8_t* bytes, std::size_t size) {
            if (!io::lockMemory(bytes, size)) return false;
            held.emplace_back(bytes, size);
            return true;
        }
        ~Locked() {
            for (const auto& [bytes, size] : held) io::unlockMemory(bytes, size);
        }
        Locked()                         = default;
        Locked(const Locked&)            = delete;
        Locked& operator=(const Locked&) = delete;

    private:
        std::vector<std::pair<const std::uint8_t*, std::size_t>> held;
    };

    void copyOut(const experts::Extent& at, const io::MappedFile& file, std::vector<std::uint8_t>& into) {
        std::memcpy(into.data(), file.data + at.offset, static_cast<std::size_t>(at.bytes));
    }

    /// The mapped files: the page cache is the only store, and an expert that is in it costs no read. The bytes are copied
    /// out by the threads of the kernels, which faults in the pages as computing from them would.
    void mappedRoute(const Workload& workload, const Options& options, Json& out) {
        std::uint64_t largest = 0;
        for (const auto& e : workload.extents) largest = std::max(largest, e.bytes);
        Json passes = Json::array();
        for (unsigned pass = 0; pass < std::max(1U, options.passes); ++pass) {
            const bool dropped = pass == 0 && dropAll(workload);   // before mapping: mapped pages stay
            std::vector<std::unique_ptr<io::MappedFile>> files;
            for (const auto& path : workload.paths) files.push_back(std::make_unique<io::MappedFile>(path));
            std::size_t widest = 1;
            for (const auto& burst : workload.bursts) widest = std::max(widest, burst.experts.size());
            std::vector<std::vector<std::uint8_t>> copies(widest, std::vector<std::uint8_t>(static_cast<std::size_t>(largest)));
            std::vector<double>                    waits, rests;
            std::uint64_t                          useful = 0;
            const Load                             load(options.loadThreads);
            const double                           cpu = util::processCpuSeconds(), start = util::seconds();
            for (const auto& burst : workload.bursts) {
                rests.push_back(rest(burst.gapSeconds));
                const double asked = util::seconds();
                kernels::parallelFor(burst.experts.size(), 1, [&](std::size_t begin, std::size_t end) {
                    for (std::size_t i = begin; i < end; ++i) {
                        const auto& at = workload.extents[burst.experts[i]];
                        copyOut(at, *files[at.shard], copies[i]);
                    }
                });
                waits.push_back(util::seconds() - asked);
                for (const auto e : burst.experts) useful += workload.extents[e].bytes;
            }
            const double seconds = util::seconds() - start, used = util::processCpuSeconds() - cpu;
            Json         one     = Json::object();
            one.set("droppedFromPageCache", dropped).set("seconds", seconds).set("usefulBytes", useful).set("waitMs", spread(waits)).set("restMs", spread(rests));
            if (options.loadThreads == 0) one.set("cpuSeconds", used);
            passes.push(std::move(one));
        }
        out.set("passes", std::move(passes));
        if (!options.verify) return;
        // After every measured pass, so that reading the files to compare warms no cache before a measurement.
        std::vector<std::unique_ptr<io::MappedFile>> files;
        for (const auto& path : workload.paths) files.push_back(std::make_unique<io::MappedFile>(path));
        std::vector<std::uint8_t> copy(static_cast<std::size_t>(largest));
        bool                      equal = true;
        for (const auto e : distinct(workload)) {
            const auto wanted = reference(workload, e);
            copyOut(workload.extents[e], *files[workload.extents[e].shard], copy);
            equal = equal && std::memcmp(copy.data(), wanted.data(), wanted.size()) == 0;
        }
        out.set("bytesEqual", equal);
    }

}   // namespace

Workload synthetic(const std::vector<std::string>& paths, const Synthetic& shape) {
    if (shape.expertBytes == 0 || shape.bursts == 0 || shape.fewest == 0 || shape.most < shape.fewest) throw std::runtime_error("a synthetic workload needs experts and bursts");
    Workload out;
    out.source     = "synthetic";
    out.paths      = paths;
    out.arenaSlots = shape.arenaSlots;
    for (std::size_t shard = 0; shard < paths.size(); ++shard)
        // Off the alignment, as the experts of a checkpoint are behind its header.
        for (std::uint64_t at = 1000, size = sizeOf(paths[shard]); size > at && size - at >= shape.expertBytes; at += shape.expertBytes)
            out.extents.push_back({static_cast<std::uint32_t>(shard), at, shape.expertBytes});
    if (out.extents.size() < shape.most) throw std::runtime_error("the files are too small for this many experts at once");
    std::mt19937 random(shape.seed);
    for (std::size_t b = 0; b < shape.bursts; ++b) {
        Burst      burst{{}, shape.gapSeconds};
        const auto wanted = shape.fewest + random() % (shape.most - shape.fewest + 1);
        while (burst.experts.size() < wanted) {
            const auto e = static_cast<std::uint32_t>(random() % out.extents.size());
            if (std::ranges::find(burst.experts, e) == burst.experts.end()) burst.experts.push_back(e);
        }
        out.bursts.push_back(std::move(burst));
    }
    return out;
}

Workload recorded(std::string_view recording, const std::vector<std::string>& shards, double gapSeconds, double longestGap) {
    const auto read = lm::routes::arenaRequests(recording);
    Workload   out;
    out.source = "recorded";
    out.paths  = shards;
    out.fresh  = true;   // arenaSlots stays 0: the largest request decides, nothing is kept from one to the next
    for (const auto& e : read.extents) out.extents.push_back({e.shard, e.offset, e.bytes});
    double last = read.requests.front().seconds;
    for (const auto& request : read.requests) {
        Burst burst{{}, gapSeconds >= 0 ? gapSeconds : std::clamp(request.seconds - last, 0.0, longestGap)};
        for (const auto key : request.keys)
            if (std::ranges::find(burst.experts, key) == burst.experts.end()) burst.experts.push_back(key);
        last = request.seconds;
        out.bursts.push_back(std::move(burst));
    }
    return out;
}

void byPosition(Workload& workload) {
    for (auto& burst : workload.bursts)
        std::ranges::sort(burst.experts, [&](std::uint32_t a, std::uint32_t b) {
            const auto &x = workload.extents.at(a), &y = workload.extents.at(b);
            return x.shard != y.shard ? x.shard < y.shard : x.offset < y.offset;
        });
}

std::vector<Route> routes() {
    std::vector<Route> out{{"direct", reads::pool(readers), false}, {"buffered", reads::pool(readers, false), false}, {"mapped", {}, true}};
#if defined(__linux__)
    out.push_back({"uring", reads::uring(), false});
    out.push_back({"uring-fixed", reads::uring({.fixedBuffers = true}), false});
    out.push_back({"uring-sqpoll", reads::uring({.sqPoll = true}), false});
#elif defined(_WIN32)
    out.push_back({"iocp", reads::completionPorts(), false});
    out.push_back({"ioring", reads::ioRing(), false});
#elif defined(__APPLE__)
    out.push_back({"dispatch", reads::dispatchChannels(), false});
    out.push_back({"rdadvise", reads::advised(readers), false});
#endif
    return out;
}

Json run(const Workload& workload, const Options& options, const std::vector<Route>& among) {
    check(workload);
    for (const auto& name : options.only)
        if (std::ranges::find(among, name, &Route::name) == among.end()) throw std::runtime_error("no read route is named " + name);
    double      gaps = 0;
    std::size_t asked = 0;
    for (const auto& b : workload.bursts) gaps += b.gapSeconds, asked += b.experts.size();
    Json described = Json::object();
    described.set("source", workload.source)
        .set("bursts", workload.bursts.size())
        .set("expertsAsked", asked)
        .set("distinctExperts", distinct(workload).size())
        .set("arenaSlots", arenaSlots(workload))
        .set("meanGapMs", 1000 * gaps / static_cast<double>(workload.bursts.size()))
        .set("loadThreads", options.loadThreads)
        .set("keepAwake", options.keepAwake && experts::keepsDriveAwake);
    Json        results = Json::array();
    std::size_t ran     = 0;
    std::string broken, failed;
    for (const auto& route : among) {
        if (!options.only.empty() && std::ranges::find(options.only, route.name) == options.only.end()) continue;
        Json one = Json::object().set("route", route.name);
        try {
            if (route.mapped) mappedRoute(workload, options, one);
            else arenaRoute(workload, options, route, one);
            ++ran;
            for (const auto& pass : one["passes"].items())
                if (pass["failed"].asInt() > 0) failed = route.name + ": " + std::to_string(pass["failed"].asInt()) + " reads failed, its figures are not those of the workload";
        }
        catch (const std::exception& e) {
            one.set("unavailable", e.what());
            broken = route.name + ": " + e.what();
        }
        results.push(std::move(one));
    }
    Json out   = Json::object().set("workload", std::move(described));
    Json files = Json::array();
    for (const auto& path : workload.paths) files.push(readcaps::toJson(readcaps::probe(path)));
    out.set("files", std::move(files)).set("routes", std::move(results));
    if (!broken.empty() && (!options.only.empty() || ran == 0)) out.set("error", broken);
    if (!failed.empty()) out.set("error", failed);
    return out;
}

Json arenaPaging(const Workload& workload, const Paging& options) {
    check(workload);
    const auto largest = std::ranges::max(workload.extents, {}, &experts::Extent::bytes).bytes;
    const auto count   = static_cast<std::uint32_t>(std::min<std::uint64_t>(std::max<std::uint64_t>(options.arenaBytes / largest, 1), workload.extents.size()));
    std::vector<std::uint32_t> asked(count);
    std::iota(asked.begin(), asked.end(), 0U);
    std::uint64_t useful = 0;
    for (const auto e : asked) useful += workload.extents[e].bytes;

    Json                arenas = Json::array();
    std::vector<double> reads;
    for (const bool locking : {false, true}) {
        Json           one = Json::object().set("arena", locking ? "locked" : "pageable");
        experts::Store store(workload.paths, workload.extents, 1, readers, count, {}, false);
        // One at a time, from the drive: what reading an expert again costs, against which the arena is judged.
        if (!locking) {
            dropAll(workload);
            for (const auto e : asked) {
                const std::uint32_t lone[1] = {e};
                const double        since   = util::seconds();
                if (store.request(lone, {}).wait(0) == nullptr) throw std::runtime_error("an expert could not be read");
                reads.push_back(util::seconds() - since);
            }
        }
        const auto                       batch = store.request(asked, {});
        std::vector<const std::uint8_t*> given;
        std::vector<std::uint64_t>       sums;
        for (std::size_t i = 0; i < asked.size(); ++i) {
            const auto bytes = batch.wait(i);
            if (bytes == nullptr) throw std::runtime_error("an expert could not be read");
            given.push_back(bytes);
        }
        std::optional<io::LockRoom> room;   // before what it lets be locked, so that it goes after it
        std::optional<Locked>       locked;
        bool                        held    = true;
        std::size_t                 reached = 0;
        const auto                  lockAll = [&] {
            locked.emplace();
            reached = 0;
            while (reached < asked.size() && locked->add(given[reached], static_cast<std::size_t>(workload.extents[asked[reached]].bytes))) ++reached;
            return reached == asked.size();
        };
        if (locking) {
            const double since = util::seconds();
            held               = lockAll();
            if (!held) {
                locked.reset();   // what the engine would do: give the locked part back and go on pageable
                one.set("refusal", Json::object().set("expertsLocked", reached).set("ms", 1000 * (util::seconds() - since)));
                // The locked pages, those of the two ends of each expert included, and what the process needs besides.
                room.emplace(static_cast<std::size_t>(useful) + asked.size() * 2 * io::directAlignment + (std::size_t{64} << 20));
                if (room->granted()) {
                    one.set("raisedLimit", true);
                    held = lockAll();
                }
            }
        }
        if (!held) {
            one.set("unavailable", "the system refused to lock the arena (locked memory limit)");
            arenas.push(std::move(one));
            continue;
        }
        const auto use = [&](std::vector<double>& taken) {
            bool same = true;
            for (std::size_t i = 0; i < asked.size(); ++i) {
                const double since = util::seconds();
                const auto   sum   = sumOf(given[i], static_cast<std::size_t>(workload.extents[asked[i]].bytes));
                taken.push_back(util::seconds() - since);
                if (sums.size() == i) sums.push_back(sum);
                same = same && sums[i] == sum;
            }
            return same;
        };
        std::vector<double> first, before, after;
        use(first);   // the sums the later rounds are held to
        bool     unchanged = use(before);
        Pressure pressure(options.pressureBytes);
        for (unsigned round = 0; round < std::max(1U, options.rounds); ++round) {
            pressure.walk();
            unchanged = use(after) && unchanged;
        }
        one.set("beforeMs", spread(before)).set("afterMs", spread(after)).set("unchanged", unchanged);
        arenas.push(std::move(one));
    }
    return Json::object()
        .set("experts", count)
        .set("arenaBytes", useful)
        .set("pressureBytes", options.pressureBytes)
        .set("readMs", spread(reads))
        .set("arenas", std::move(arenas));
}

}   // namespace lm::readbench
