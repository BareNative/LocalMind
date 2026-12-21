// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: A read route on io_uring with O_DIRECT, written against the system calls: one thread fills the ring and reaps it; registered files, and on request registered buffers and a kernel submission thread.
// Thread: submit() from the owner of the arena; completions on the thread of the ring | Alloc: heap
// LLM: The kernel writes a destination until its completion is reaped: the ring thread leaves only once none is in flight (ADR 0049)

module;
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__) && __has_include(<linux/io_uring.h>)
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#define LM_URING 1
#endif
export module lm.reads.uring;
import lm.io;
import lm.reads;

export namespace lm::reads {

struct UringOptions {
    unsigned entries      = 64;      // reads the ring holds at once
    bool     fixedBuffers = false;   // register the arena with the kernel (counts against the locked memory limit)
    bool     sqPoll       = false;   // a kernel thread takes the submissions
    unsigned breakAfter   = 0;       // tests only: the system call fails from this call on (0: never)
};

/// Opening fails, with the reason, where io_uring is not there or refuses what is asked.
Factory uring(UringOptions options = {});

}   // namespace lm::reads

namespace lm::reads {

#if defined(LM_URING)
namespace {

    std::string reason(const char* what, int error) { return std::string(what) + ": " + std::strerror(error); }

    /// A mapping of the ring, gone with the object.
    struct Mapping {
        void*       at    = nullptr;
        std::size_t bytes = 0;
        void        map(int ring, std::size_t size, std::uint64_t offset) {
            void* where = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring, static_cast<off_t>(offset));
            if (where == MAP_FAILED) throw std::runtime_error(reason("cannot map the ring", errno));
            at = where, bytes = size;
        }
        ~Mapping() {
            if (at != nullptr) munmap(at, bytes);
        }
        std::uint32_t* word(std::uint32_t offset) const { return reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(at) + offset); }
    };

    struct Descriptor {
        int fd = -1;
        ~Descriptor() {
            if (fd >= 0) ::close(fd);
        }
    };

    std::uint32_t loaded(std::uint32_t* word) { return std::atomic_ref<std::uint32_t>(*word).load(std::memory_order_acquire); }
    void          stored(std::uint32_t* word, std::uint32_t value) { std::atomic_ref<std::uint32_t>(*word).store(value, std::memory_order_release); }

    class Uring final : public Backend {
    public:
        Uring(std::vector<std::string> shardPaths, Done told, const UringOptions& asked) : paths(std::move(shardPaths)), done(std::move(told)), options(asked) {
            io_uring_params params{};
            if (options.sqPoll) params.flags = IORING_SETUP_SQPOLL, params.sq_thread_idle = 50;
            // One entry more: the read of the wake counter is always in the ring.
            ring.fd = static_cast<int>(syscall(__NR_io_uring_setup, std::max(1U, options.entries) + 1, &params));
            if (ring.fd < 0) throw std::runtime_error(reason("io_uring is not available", errno));
            if ((params.features & IORING_FEAT_SINGLE_MMAP) == 0 || (params.features & IORING_FEAT_NODROP) == 0) throw std::runtime_error("this kernel's io_uring is too old");
            const std::size_t sqBytes = params.sq_off.array + params.sq_entries * sizeof(std::uint32_t);
            const std::size_t cqBytes = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
            rings.map(ring.fd, std::max(sqBytes, cqBytes), IORING_OFF_SQ_RING);
            entries.map(ring.fd, params.sq_entries * sizeof(io_uring_sqe), IORING_OFF_SQES);
            sqHead = rings.word(params.sq_off.head), sqTail = rings.word(params.sq_off.tail), sqFlags = rings.word(params.sq_off.flags);
            sqMask = *rings.word(params.sq_off.ring_mask), sqArray = rings.word(params.sq_off.array);
            cqHead = rings.word(params.cq_off.head), cqTail = rings.word(params.cq_off.tail), cqMask = *rings.word(params.cq_off.ring_mask);
            cqes   = reinterpret_cast<io_uring_cqe*>(static_cast<std::uint8_t*>(rings.at) + params.cq_off.cqes);
            depth  = std::max(1U, options.entries);
            flights.resize(depth);
            for (unsigned f = 0; f < depth; ++f) idle.push_back(depth - 1 - f);

            wake.fd = eventfd(0, EFD_CLOEXEC);
            if (wake.fd < 0) throw std::runtime_error(reason("cannot make an event counter", errno));
            std::vector<int> descriptors;
            for (const auto& path : paths) {
                auto& file = files.emplace_back();
                file.fd    = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
                if (file.fd < 0) throw std::runtime_error(reason(("cannot open " + path + " for direct reads").c_str(), errno));
                descriptors.push_back(file.fd);
            }
            if (syscall(__NR_io_uring_register, ring.fd, IORING_REGISTER_FILES, descriptors.data(), static_cast<unsigned>(descriptors.size())) < 0)
                throw std::runtime_error(reason("cannot register the weight files", errno));
        }

        ~Uring() override {
            {
                const std::scoped_lock lock(mutex);
                stopping = true;
            }
            signal();
            if (thread.joinable()) thread.join();
        }
        Uring(const Uring&)            = delete;
        Uring& operator=(const Uring&) = delete;

        void reserve(std::span<std::uint8_t* const> destinations, std::size_t bytes) override {
            if (!options.fixedBuffers) return;
            std::vector<iovec> vectors;
            for (auto* at : destinations) vectors.push_back({at, bytes});
            if (syscall(__NR_io_uring_register, ring.fd, IORING_REGISTER_BUFFERS, vectors.data(), static_cast<unsigned>(vectors.size())) < 0)
                throw std::runtime_error(reason("cannot register the arena (see ulimit -l)", errno));
            for (std::size_t i = 0; i < destinations.size(); ++i) registered.emplace_back(destinations[i], static_cast<std::uint16_t>(i));
            std::ranges::sort(registered);
            registeredBytes = bytes;
        }

        void submit(const Request& request) override {
            {
                const std::scoped_lock lock(mutex);
                if (broken) throw std::runtime_error("the ring stopped answering");
                if (!thread.joinable()) thread = std::thread([this] { run(); });
                queue.push_back(request);
            }
            signal();
        }

    private:
        static constexpr std::uint64_t counterRead = UINT64_MAX;

        struct Flight {
            Request     request;
            std::size_t got = 0;
        };

        void signal() {
            const std::uint64_t one = 1;
            while (::write(wake.fd, &one, sizeof one) < 0 && errno == EINTR) {}
        }

        /// The next free entry, zeroed; the kernel does not see it before publish().
        io_uring_sqe& next() {
            const std::uint32_t index = *sqTail & sqMask;
            auto&               entry = static_cast<io_uring_sqe*>(entries.at)[index];
            std::memset(&entry, 0, sizeof entry);
            sqArray[index] = index;
            return entry;
        }
        /// Hands the entry next() gave to the kernel, whole: a submission thread reads the tail at any time.
        void publish() { stored(sqTail, *sqTail + 1); }

        void prepareRead(unsigned flight) {
            const Flight& f     = flights[flight];
            auto&         entry = next();
            std::uint8_t* at    = f.request.destination + f.got;
            entry.opcode        = IORING_OP_READ;
            entry.flags         = IOSQE_FIXED_FILE;
            entry.fd            = static_cast<int>(f.request.shard);
            entry.off           = f.request.offset + f.got;
            entry.addr          = reinterpret_cast<std::uint64_t>(at);
            entry.len           = static_cast<std::uint32_t>(f.request.length - f.got);
            entry.user_data     = flight;
            const auto found    = std::ranges::upper_bound(registered, at, {}, &std::pair<std::uint8_t*, std::uint16_t>::first);
            if (found != registered.begin() && at + entry.len <= std::prev(found)->first + registeredBytes) {
                entry.opcode    = IORING_OP_READ_FIXED;
                entry.buf_index = std::prev(found)->second;
            }
            publish();
        }

        /// The request the ring could not serve, through the page cache as the pool does.
        void readOrdinarily(const Request& request) {
            const io::DirectFile file(paths[request.shard], false);
            const auto           n = file.valid() ? file.read(request.destination, request.length, request.offset) : -1;
            done({request.ticket, n, true});
        }

        /// What a completion says of a flight: ask for the rest, or end it.
        void reaped(unsigned flight, std::int32_t result) {
            Flight& f = flights[flight];
            if (result > 0) f.got += static_cast<std::size_t>(result);
            const bool again = result == -EINTR || result == -EAGAIN || (result > 0 && f.got < f.request.needed && f.got % io::directAlignment == 0);
            if (again && !failing) {
                // A short read goes on where it stopped, as long as that is a place a direct read may start from.
                prepareRead(flight);
                return;
            }
            const Request request = f.request;
            const auto    got     = f.got;
            idle.push_back(flight);
            if (got >= request.needed) done({request.ticket, static_cast<std::int64_t>(got), false});
            else readOrdinarily(request);   // refused, or stopped short of the expert
        }

        /// Submits what is prepared and waits for one completion; false when the ring cannot be used any more.
        bool enter() {
            if (options.breakAfter != 0 && ++calls >= options.breakAfter) return false;
            unsigned flags = IORING_ENTER_GETEVENTS;
            if (options.sqPoll && (loaded(sqFlags) & IORING_SQ_NEED_WAKEUP) != 0) flags |= IORING_ENTER_SQ_WAKEUP;
            const std::uint32_t waiting = *sqTail - loaded(sqHead);
            return syscall(__NR_io_uring_enter, ring.fd, waiting, 1U, flags, nullptr, 0) >= 0 || errno == EINTR || errno == EAGAIN || errno == EBUSY;
        }

        /// Takes back the entries the kernel has not taken, and serves their requests the ordinary way.
        void withdraw(bool& armed) {
            // A submission thread stops looking once it sleeps, after sq_thread_idle without a submission.
            if (options.sqPoll)
                while ((loaded(sqFlags) & IORING_SQ_NEED_WAKEUP) == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const std::uint32_t head = loaded(sqHead), tail = *sqTail;
            stored(sqTail, head);
            for (std::uint32_t at = head; at != tail; ++at) {
                const auto& entry = static_cast<const io_uring_sqe*>(entries.at)[sqArray[at & sqMask]];
                if (entry.user_data == counterRead) {
                    armed = false;
                    continue;
                }
                const auto    flight  = static_cast<unsigned>(entry.user_data);
                const Request request = flights[flight].request;
                idle.push_back(flight);
                readOrdinarily(request);
            }
        }

        void run() {
            bool armed = false;
            while (true) {
                std::vector<Request> taken;
                bool                 closing = false;
                {
                    const std::scoped_lock lock(mutex);
                    closing = stopping;
                    if (closing) queue.clear();   // not started: may be dropped
                    while (!queue.empty() && taken.size() < idle.size()) {
                        taken.push_back(queue.front());
                        queue.pop_front();
                    }
                }
                if (closing && !armed && idle.size() == depth) return;
                if (failing) {   // the ring takes nothing any more: what is left goes through the page cache
                    for (const auto& request : taken) readOrdinarily(request);
                    taken.clear();
                }
                for (const auto& request : taken) {
                    const unsigned flight = idle.back();
                    idle.pop_back();
                    flights[flight] = {request, 0};
                    prepareRead(flight);
                }
                if (!armed && !closing && !failing) {
                    auto& entry     = next();
                    entry.opcode    = IORING_OP_READ;
                    entry.fd        = wake.fd;
                    entry.addr      = reinterpret_cast<std::uint64_t>(&counter);
                    entry.len       = sizeof counter;
                    entry.user_data = counterRead;
                    publish();
                    armed = true;
                }
                if (failing) {
                    // What the kernel had taken still completes into the ring, which is read without a call.
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                else if (!enter()) {
                    {
                        const std::scoped_lock lock(mutex);
                        broken = true;
                    }
                    failing = true;
                    withdraw(armed);
                }
                std::uint32_t head = *cqHead;
                while (head != loaded(cqTail)) {
                    const io_uring_cqe completion = cqes[head & cqMask];
                    stored(cqHead, ++head);
                    if (completion.user_data == counterRead) armed = false;
                    else reaped(static_cast<unsigned>(completion.user_data), completion.res);
                }
            }
        }

        std::vector<std::string> paths;
        Done                     done;
        UringOptions             options;

        std::deque<Descriptor> files;   // closed after the ring
        Descriptor             wake;
        Descriptor             ring;
        Mapping                rings, entries;

        std::uint32_t *sqHead = nullptr, *sqTail = nullptr, *sqFlags = nullptr, *sqArray = nullptr, *cqHead = nullptr, *cqTail = nullptr;
        std::uint32_t  sqMask = 0, cqMask = 0;
        io_uring_cqe*  cqes = nullptr;
        unsigned       depth = 0;

        std::vector<std::pair<std::uint8_t*, std::uint16_t>> registered;   // sorted by address
        std::size_t                                          registeredBytes = 0;

        // Of the ring thread.
        std::vector<Flight>   flights;
        std::vector<unsigned> idle;
        std::uint64_t         counter = 0;
        unsigned              calls   = 0;
        bool                  failing = false;

        std::mutex          mutex;   // guards the queue, stopping and broken
        std::deque<Request> queue;
        bool                stopping = false, broken = false;
        std::thread         thread;
    };

}   // namespace

Factory uring(UringOptions options) {
    return [options](const std::vector<std::string>& paths, Done done) -> std::unique_ptr<Backend> { return std::make_unique<Uring>(paths, std::move(done), options); };
}
#else
Factory uring(UringOptions) {
    return [](const std::vector<std::string>&, Done) -> std::unique_ptr<Backend> { throw std::runtime_error("io_uring is a Linux interface"); };
}
#endif

}   // namespace lm::reads
