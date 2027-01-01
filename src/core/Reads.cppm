// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: The reader of the expert arena, apart from the arena: the contract of a read route (submit, complete) and the portable one, a pool of threads doing direct reads.
// Thread: submit() from the owner of the arena, under its lock; completions on the threads of the route, never from inside submit() | Alloc: heap
// LLM: A route never writes a destination after its completion, and none at all once it is destroyed; the bytes of every route are those of the file (ADR 0048)

module;
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#define LM_STREAMS 1
#endif
export module lm.reads;
import lm.io;

export namespace lm::reads {

/// One read of an aligned range of a weight file into aligned memory.
struct Request {
    std::uint64_t ticket      = 0;         // given back by the completion
    std::uint32_t shard       = 0;         // rank of the file among those the route was opened on
    std::uint64_t offset      = 0;         // multiple of io::directAlignment
    std::size_t   length      = 0;         // multiple of io::directAlignment
    std::size_t   needed      = 0;         // bytes that must arrive; a read may stop short at the end of the file
    std::uint8_t* destination = nullptr;   // `length` bytes, aligned
    std::size_t   skipped     = 0;         // leading bytes a route that reads through a buffer of its own leaves out of the destination, which holds the rest of `needed`
    bool          ahead       = false;     // nobody waits for it yet: a route may do the others first (docs/adr/0184)
};

/// The end of a read: the destination is visible to the thread that receives it and is not written any more.
struct Completion {
    std::uint64_t ticket = 0;
    std::int64_t  bytes  = -1;      // read, -1 when the read failed
    bool          cached = false;   // the bytes went through the page cache
};

using Done = std::function<void(const Completion&)>;

/// A read route. Every request submitted gets exactly one completion, unless the route is destroyed first: it then returns
/// only when no destination is being written any more, and may drop what it had not started.
class Backend {
public:
    virtual ~Backend() = default;
    /// Told once, before the first request, the buffers of `bytes` each that the requests will read into: a route may
    /// register them with the system. It may throw: the route cannot be used.
    virtual void reserve(std::span<std::uint8_t* const> /*destinations*/, std::size_t /*bytes*/) {}
    /// Takes a request; the completion comes later, from another thread. It may throw: the request is then not taken.
    virtual void submit(const Request& request) = 0;
    /// Somebody now waits for a request submitted `ahead`: a route that has not begun it may put it with the others.
    virtual void hasten(std::uint64_t /*ticket*/) {}
};

/// Copies `bytes` without bringing the destination into the caches, where the processor can: std::memcpy() reads every line it is about to write,
/// and a reader that fills gigabytes is held back by the memory, not by the drive (docs/adr/0180). What it wrote is visible to who hears of it next.
void copyPastCache(std::uint8_t* to, const std::uint8_t* from, std::size_t bytes) {
#if defined(LM_STREAMS)
    constexpr std::size_t each = sizeof(__m128i), line = 4 * each;
    const std::size_t     head = std::min(bytes, (line - reinterpret_cast<std::uintptr_t>(to) % line) % line);
    std::memcpy(to, from, head);
    std::size_t at = head;
    for (; at + line <= bytes; at += line)
        for (std::size_t i = 0; i < line; i += each) _mm_stream_si128(reinterpret_cast<__m128i*>(to + at + i), _mm_loadu_si128(reinterpret_cast<const __m128i*>(from + at + i)));
    _mm_sfence();
    std::memcpy(to + at, from + at, bytes - at);
#else
    std::memcpy(to, from, bytes);
#endif
}

/// Opens a route on the weight files of a model.
using Factory = std::function<std::unique_ptr<Backend>(const std::vector<std::string>& paths, Done done)>;

/// The reference route (ADR 0013): threads that read one request at a time, directly unless `bypass` is false, and through
/// the page cache where the file system refuses a direct read.
class Pool final : public Backend {
public:
    /// `through`: the destinations are memory a direct read may refuse (that of a driver): the bytes come through a buffer of the thread.
    Pool(std::vector<std::string> shardPaths, Done told, unsigned readers, bool bypass = true, bool through = false)
        : paths(std::move(shardPaths)), done(std::move(told)), direct(bypass), bounced(through) {
        try {
            for (unsigned r = 0; r < (readers > 0 ? readers : 1U); ++r) threads.emplace_back([this] { readLoop(); });
        }
        catch (...) {
            stop();
            throw;
        }
    }
    ~Pool() override { stop(); }
    Pool(const Pool&)            = delete;
    Pool& operator=(const Pool&) = delete;

    void submit(const Request& request) override {
        {
            const std::scoped_lock lock(mutex);
            (request.ahead ? later : queue).push_back(request);
        }
        work.notify_one();
    }

    void hasten(std::uint64_t ticket) override {
        const std::scoped_lock lock(mutex);
        const auto             found = std::ranges::find(later, ticket, &Request::ticket);
        if (found == later.end()) return;   // begun, or over
        queue.push_back(*found);
        later.erase(found);
    }

    /// The requests no reader has begun.
    std::size_t waiting() {
        const std::scoped_lock lock(mutex);
        return queue.size() + later.size();
    }

private:
    void stop() {
        {
            const std::scoped_lock lock(mutex);
            stopping = true;
        }
        work.notify_all();
        for (auto& t : threads) t.join();
        threads.clear();
    }

    /// One reader, with its own handles of the weight files.
    void readLoop() {
        std::vector<std::unique_ptr<io::DirectFile>> files(paths.size()), cached(paths.size());
        io::AlignedBuffer own;   // when `bounced`
        std::size_t       room = 0;
        while (true) {
            Request request;
            {
                std::unique_lock lock(mutex);
                work.wait(lock, [&] { return stopping || !queue.empty() || !later.empty(); });
                if (stopping) return;
                auto& from = queue.empty() ? later : queue;
                request    = from.front();
                from.pop_front();
            }
            const auto needed = static_cast<std::int64_t>(request.needed);
            if (bounced && room < request.length) {
                own  = io::allocateAligned(request.length);
                room = own ? request.length : 0;
                if (!own) {
                    done({request.ticket, -1, false});
                    continue;
                }
            }
            std::uint8_t* const to = bounced ? own.get() : request.destination;
            auto&      file   = files[request.shard];
            if (!file) file = std::make_unique<io::DirectFile>(paths[request.shard], direct);
            std::int64_t n            = file->valid() ? file->read(to, request.length, request.offset) : -1;
            bool         throughCache = !file->direct;
            if (n < needed) {   // some file systems accept the flag and refuse the read
                auto& fallback = cached[request.shard];
                if (!fallback) fallback = std::make_unique<io::DirectFile>(paths[request.shard], false);
                n            = fallback->valid() ? fallback->read(to, request.length, request.offset) : -1;
                throughCache = true;
            }
            // No more than what is asked for: the destination may end there.
            const auto kept = static_cast<std::size_t>(std::clamp<std::int64_t>(n, 0, needed));
            if (bounced && kept > request.skipped) (pastCache ? copyPastCache(request.destination, to + request.skipped, kept - request.skipped)
                                                              : static_cast<void>(std::memcpy(request.destination, to + request.skipped, kept - request.skipped)));
            done({request.ticket, n, throughCache});
        }
    }

    std::vector<std::string> paths;
    Done                     done;
    bool                     direct, bounced;
    const bool               pastCache = [] {   // LOCALMIND_COPY_PAST_CACHE=0: to compare speeds
        const char* const asked = std::getenv("LOCALMIND_COPY_PAST_CACHE");
        return asked == nullptr || std::strcmp(asked, "0") != 0;
    }();
    std::mutex               mutex;   // guards the queues and stopping
    std::condition_variable  work;
    std::deque<Request>      queue, later;   // the second for what was asked ahead: read when the first is empty
    bool                     stopping = false;
    std::vector<std::thread> threads;
};

/// The reference route with `readers` threads; `through` as in Pool.
Factory pool(unsigned readers, bool bypass = true, bool through = false) {
    return [readers, bypass, through](const std::vector<std::string>& paths, Done done) -> std::unique_ptr<Backend> {
        return std::make_unique<Pool>(paths, std::move(done), readers, bypass, through);
    };
}

}   // namespace lm::reads
