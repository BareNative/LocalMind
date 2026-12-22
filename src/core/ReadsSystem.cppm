// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: The read routes of one system, for the read benchmark: I/O completion ports and I/O rings on Windows; dispatch_io, and the pool with F_RDADVISE, on macOS.
// Thread: submit() from the owner of the arena; completions on the thread or the queue of the route | Alloc: heap
// LLM: A destructor returns only once the system writes no destination any more. None of these routes carries a measurement on real hardware: nothing but the benchmark uses them

module;
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#if __has_include(<ioringapi.h>)
#include <ioringapi.h>
#define LM_IORING
#endif
#elif defined(__APPLE__)
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>
#endif
export module lm.reads.system;
import lm.io;
import lm.reads;

export namespace lm::reads {

/// Windows: overlapped reads without buffering, their completions taken from a port by one thread.
Factory completionPorts();
/// Windows 11: the same reads queued in an I/O ring, their completions taken by one thread.
Factory ioRing();
/// macOS: dispatch_io channels over files opened with F_NOCACHE; the bytes are copied from the buffers of the system.
Factory dispatchChannels();
/// macOS: the reader pool through the page cache, the system told of each range (F_RDADVISE) as soon as it is asked.
Factory advised(unsigned readers);

}   // namespace lm::reads

namespace lm::reads {

#if defined(_WIN32)
namespace {

    class Ports final : public Backend {
    public:
        Ports(std::vector<std::string> shardPaths, Done told) : paths(std::move(shardPaths)), done(std::move(told)) {
            try {
                port = CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
                if (port == nullptr) throw std::runtime_error("cannot create a completion port");
                for (const auto& path : paths) {
                    const std::u8string name(path.begin(), path.end());
                    const HANDLE        file = CreateFileW(std::filesystem::path(name).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                                                           FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
                    if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path + " for overlapped reads");
                    files.push_back(file);
                    if (CreateIoCompletionPort(file, port, 0, 0) == nullptr) throw std::runtime_error("cannot follow " + path + " on the completion port");
                }
                thread = std::thread([this] { run(); });
            }
            catch (...) {
                close();
                throw;
            }
        }
        ~Ports() override {
            {
                const std::scoped_lock lock(mutex);
                stopping = true;
                for (const HANDLE file : files) CancelIoEx(file, nullptr);
            }
            PostQueuedCompletionStatus(port, 0, stopKey, nullptr);
            thread.join();   // once every read has given its packet
            close();
        }
        Ports(const Ports&)            = delete;
        Ports& operator=(const Ports&) = delete;

        void submit(const Request& request) override {
            auto operation                  = std::make_unique<Operation>();
            operation->request              = request;
            operation->overlapped.Offset     = static_cast<DWORD>(request.offset);
            operation->overlapped.OffsetHigh = static_cast<DWORD>(request.offset >> 32);
            const std::scoped_lock lock(mutex);
            pending.insert(operation.get());
            Operation* asked = operation.release();
            if (ReadFile(files[request.shard], request.destination, static_cast<DWORD>(request.length), nullptr, &asked->overlapped) || GetLastError() == ERROR_IO_PENDING) return;
            // Refused at once: no packet will come, so one is posted, and the thread of the port ends the request.
            PostQueuedCompletionStatus(port, 0, refusedKey, &asked->overlapped);
        }

    private:
        static constexpr ULONG_PTR stopKey = 1, refusedKey = 2;

        struct Operation {
            OVERLAPPED overlapped{};   // first: the port gives its address back
            Request    request;
        };

        void run() {
            bool closing = false;
            while (true) {
                {
                    const std::scoped_lock lock(mutex);
                    if (closing && pending.empty()) return;
                }
                DWORD       bytes = 0;
                ULONG_PTR   key   = 0;
                OVERLAPPED* at    = nullptr;
                const BOOL  ok    = GetQueuedCompletionStatus(port, &bytes, &key, &at, INFINITE);
                if (at == nullptr) {
                    closing = closing || key == stopKey;
                    continue;
                }
                std::unique_ptr<Operation> operation(reinterpret_cast<Operation*>(at));
                {
                    const std::scoped_lock lock(mutex);
                    pending.erase(operation.get());
                }
                if (closing) continue;   // nobody waits any more
                const Request& request = operation->request;
                if (ok && key != refusedKey && bytes >= request.needed) done({request.ticket, static_cast<std::int64_t>(bytes), false});
                else {
                    const io::DirectFile file(paths[request.shard], false);
                    done({request.ticket, file.valid() ? file.read(request.destination, request.length, request.offset) : -1, true});
                }
            }
        }

        void close() {
            for (const HANDLE file : files) CloseHandle(file);
            files.clear();
            if (port != nullptr) CloseHandle(port);
            port = nullptr;
        }

        std::vector<std::string> paths;
        Done                     done;
        HANDLE                   port = nullptr;
        std::vector<HANDLE>      files;
        std::mutex               mutex;   // guards pending and stopping
        std::set<Operation*>     pending;
        bool                     stopping = false;
        std::thread              thread;
    };

}   // namespace

Factory completionPorts() {
    return [](const std::vector<std::string>& paths, Done done) -> std::unique_ptr<Backend> { return std::make_unique<Ports>(paths, std::move(done)); };
}
#else
Factory completionPorts() {
    return [](const std::vector<std::string>&, Done) -> std::unique_ptr<Backend> { throw std::runtime_error("completion ports are a Windows interface"); };
}
#endif

#if defined(_WIN32) && defined(LM_IORING)
namespace {

    /// The ring of the system, looked up when a route opens: an import of these would keep the program from starting on a
    /// Windows that has none.
    struct RingCalls {
        template <class Function> static Function find(const char* name) {
            const HMODULE module = GetModuleHandleW(L"KernelBase.dll");
            return module != nullptr ? reinterpret_cast<Function>(reinterpret_cast<void*>(GetProcAddress(module, name))) : nullptr;
        }
        decltype(&CreateIoRing)             create = find<decltype(&CreateIoRing)>("CreateIoRing");
        decltype(&CloseIoRing)              close  = find<decltype(&CloseIoRing)>("CloseIoRing");
        decltype(&BuildIoRingReadFile)      read   = find<decltype(&BuildIoRingReadFile)>("BuildIoRingReadFile");
        decltype(&SubmitIoRing)             submit = find<decltype(&SubmitIoRing)>("SubmitIoRing");
        decltype(&PopIoRingCompletion)      pop    = find<decltype(&PopIoRingCompletion)>("PopIoRingCompletion");
        decltype(&SetIoRingCompletionEvent) follow = find<decltype(&SetIoRingCompletionEvent)>("SetIoRingCompletionEvent");
        bool present() const { return create != nullptr && close != nullptr && read != nullptr && submit != nullptr && pop != nullptr && follow != nullptr; }
    };

    class Ring final : public Backend {
    public:
        Ring(std::vector<std::string> shardPaths, Done told) : paths(std::move(shardPaths)), done(std::move(told)) {
            try {
                const IORING_CREATE_FLAGS flags{IORING_CREATE_REQUIRED_FLAGS_NONE, IORING_CREATE_ADVISORY_FLAGS_NONE};
                // Version 3 where the system has it, else the first one, which already has the reads used here.
                if (!calls.present() || (FAILED(calls.create(IORING_VERSION_3, flags, entries, 2 * entries, &ring)) &&
                                         FAILED(calls.create(IORING_VERSION_1, flags, entries, 2 * entries, &ring))))
                    throw std::runtime_error("this system gives no I/O ring");
                event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
                if (event == nullptr || FAILED(calls.follow(ring, event))) throw std::runtime_error("cannot follow the completions of the ring");
                for (const auto& path : paths) {
                    const std::u8string name(path.begin(), path.end());
                    const HANDLE        file = CreateFileW(std::filesystem::path(name).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                                                           FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
                    if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path + " for overlapped reads");
                    files.push_back(file);
                }
                thread = std::thread([this] { run(); });
            }
            catch (...) {
                close();
                throw;
            }
        }
        ~Ring() override {
            {
                const std::scoped_lock lock(mutex);
                stopping = true;
                for (const HANDLE file : files) CancelIoEx(file, nullptr);
            }
            SetEvent(event);
            thread.join();   // once every read has given its completion
            close();
        }
        Ring(const Ring&)            = delete;
        Ring& operator=(const Ring&) = delete;

        /// Never waits: the arena calls it under its lock, which the callback of a completion takes too. What the queues do
        /// not hold yet waits its turn here, and the thread of the ring queues it.
        void submit(const Request& request) override {
            auto                   operation = std::make_unique<Request>(request);
            const std::scoped_lock lock(mutex);
            if (pending.size() < entries && waiting.empty()) queue(std::move(operation));
            else waiting.push_back(std::move(operation));
        }

    private:
        static constexpr UINT32   entries  = 1024;
        static constexpr unsigned attempts = 100;   // waits of a tick at most: a second or two

        /// Puts one read in the submission queue. `mutex` held.
        void queue(std::unique_ptr<Request> operation) {
            Request* asked = operation.get();
            pending.insert(asked);
            operation.release();
            if (broken || FAILED(calls.read(ring, IoRingHandleRefFromHandle(files[asked->shard]), IoRingBufferRefFromPointer(asked->destination),
                                            static_cast<UINT32>(asked->length), asked->offset, reinterpret_cast<UINT_PTR>(asked), IOSQE_FLAGS_NONE)))
                refused.push_back(asked);
            else {
                unsent.push_back(asked);
                flush();
            }
            if (!refused.empty() || !unsent.empty()) SetEvent(event);   // the thread of the ring ends the one, sends the other
        }

        /// Hands the queued reads to the system, which takes all of them or none. `mutex` held.
        void flush() {
            if (broken || unsent.empty() || FAILED(calls.submit(ring, 0, 0, nullptr))) return;
            unsent.clear();
            failures = 0;
        }

        void run() {
            while (true) {
                std::vector<Request*> failed;
                DWORD                 wait = INFINITE;
                {
                    const std::scoped_lock lock(mutex);
                    if (stopping && pending.empty()) return;
                    flush();
                    // A ring that keeps refusing is broken. What it was never given is read the ordinary way, and nothing
                    // is submitted any more, so that no read of it can start later.
                    if (!unsent.empty() && ++failures >= attempts) {
                        broken = true;
                        refused.insert(refused.end(), unsent.begin(), unsent.end());
                        unsent.clear();
                    }
                    failed.swap(refused);
                    if (!unsent.empty()) wait = 1;
                }
                for (Request* request : failed) end(request, false, 0);
                IORING_CQE completion{};
                while (calls.pop(ring, &completion) == S_OK)
                    end(reinterpret_cast<Request*>(completion.UserData), SUCCEEDED(completion.ResultCode), completion.Information);
                {
                    const std::scoped_lock lock(mutex);
                    if (stopping && pending.empty()) return;
                }
                WaitForSingleObject(event, wait);
            }
        }

        /// The end of one read: what the ring did not bring is read again the ordinary way.
        void end(Request* asked, bool ok, ULONG_PTR bytes) {
            const std::unique_ptr<Request> request(asked);
            bool                           closing = false;
            {
                const std::scoped_lock lock(mutex);
                closing = stopping;
                pending.erase(asked);
                while (!closing && !waiting.empty() && pending.size() < entries) {
                    queue(std::move(waiting.front()));
                    waiting.pop_front();
                }
            }
            if (!closing) {   // otherwise nobody waits any more
                if (ok && bytes >= request->needed) done({request->ticket, static_cast<std::int64_t>(bytes), false});
                else {
                    const io::DirectFile file(paths[request->shard], false);
                    done({request->ticket, file.valid() ? file.read(request->destination, request->length, request->offset) : -1, true});
                }
            }
        }

        void close() {
            if (ring != nullptr) calls.close(ring);   // before the files it may still name
            ring = nullptr;
            for (const HANDLE file : files) CloseHandle(file);
            files.clear();
            if (event != nullptr) CloseHandle(event);
            event = nullptr;
        }

        const RingCalls          calls;
        std::vector<std::string> paths;
        Done                     done;
        HIORING                  ring  = nullptr;
        HANDLE                   event = nullptr;
        std::vector<HANDLE>      files;
        std::mutex               mutex;   // guards the submission queue and what follows
        std::set<Request*>       pending;   // in the ring
        std::deque<std::unique_ptr<Request>> waiting;   // not queued yet
        std::vector<Request*>    refused, unsent;
        unsigned                 failures = 0;
        bool                     broken = false, stopping = false;
        std::thread              thread;
    };

}   // namespace

Factory ioRing() {
    return [](const std::vector<std::string>& paths, Done done) -> std::unique_ptr<Backend> { return std::make_unique<Ring>(paths, std::move(done)); };
}
#else
Factory ioRing() {
    return [](const std::vector<std::string>&, Done) -> std::unique_ptr<Backend> { throw std::runtime_error("I/O rings are a Windows 11 interface"); };
}
#endif

#if defined(__APPLE__)
namespace {

    class Channels final : public Backend {
    public:
        Channels(std::vector<std::string> shardPaths, Done told) : paths(std::move(shardPaths)), done(std::move(told)) {
            // Serial: the pieces of a read arrive in order, one handler at a time.
            queue = dispatch_queue_create("localmind.reads", DISPATCH_QUEUE_SERIAL);
            group = dispatch_group_create();
            try {
                for (const auto& path : paths) {
                    const int fd = ::open(path.c_str(), O_RDONLY);
                    if (fd < 0 || fcntl(fd, F_NOCACHE, 1) != 0) {
                        if (fd >= 0) ::close(fd);
                        throw std::runtime_error("cannot open " + path + " for uncached reads");
                    }
                    const dispatch_io_t channel = dispatch_io_create(DISPATCH_IO_RANDOM, fd, queue, ^(int) { ::close(fd); });
                    if (channel == nullptr) {
                        ::close(fd);
                        throw std::runtime_error("cannot make a channel of " + path);
                    }
                    channels.push_back(channel);
                }
            }
            catch (...) {
                release();
                throw;
            }
        }
        ~Channels() override { release(); }
        Channels(const Channels&)            = delete;
        Channels& operator=(const Channels&) = delete;

        void submit(const Request& request) override {
            struct Flight {
                Request     request;
                std::size_t got = 0;
            };
            Flight* flight = new Flight{request, 0};
            dispatch_group_enter(group);
            dispatch_io_read(channels[request.shard], static_cast<off_t>(request.offset), request.length, queue, ^(bool finished, dispatch_data_t data, int) {
                if (data != nullptr)
                    dispatch_data_apply(data, ^bool(dispatch_data_t, std::size_t, const void* bytes, std::size_t size) {
                        if (flight->got + size > flight->request.length) return false;
                        std::memcpy(flight->request.destination + flight->got, bytes, size);
                        flight->got += size;
                        return true;
                    });
                if (!finished) return;
                const Request asked = flight->request;
                const auto    got   = flight->got;
                delete flight;
                if (got >= asked.needed) done({asked.ticket, static_cast<std::int64_t>(got), false});
                else {
                    const io::DirectFile file(paths[asked.shard], false);
                    done({asked.ticket, file.valid() ? file.read(asked.destination, asked.length, asked.offset) : -1, true});
                }
                dispatch_group_leave(group);
            });
        }

    private:
        void release() {
            for (const auto channel : channels) dispatch_io_close(channel, 0);
            dispatch_group_wait(group, DISPATCH_TIME_FOREVER);   // the reads in flight end first
            for (const auto channel : channels) dispatch_release(channel);
            channels.clear();
            dispatch_release(group);
            dispatch_release(queue);
        }

        std::vector<std::string>   paths;
        Done                       done;
        dispatch_queue_t           queue = nullptr;
        dispatch_group_t           group = nullptr;
        std::vector<dispatch_io_t> channels;
    };

    class Advised final : public Backend {
    public:
        // The advice goes to descriptors of its own: the pool may still read while they close.
        Advised(const std::vector<std::string>& paths, Done done, unsigned readers) : pool(paths, std::move(done), readers, false) {
            for (const auto& path : paths) {
                const int fd = ::open(path.c_str(), O_RDONLY);
                if (fd < 0) {
                    release();
                    throw std::runtime_error("cannot open " + path);
                }
                files.push_back(fd);
            }
        }
        ~Advised() override { release(); }
        Advised(const Advised&)            = delete;
        Advised& operator=(const Advised&) = delete;

        void submit(const Request& request) override {
            radvisory advice{};
            advice.ra_offset = static_cast<off_t>(request.offset);
            advice.ra_count  = static_cast<int>(request.length);
            fcntl(files[request.shard], F_RDADVISE, &advice);   // a hint: the read below is what counts
            pool.submit(request);
        }

    private:
        void release() {
            for (const int fd : files) ::close(fd);   // only advice went through them
            files.clear();
        }
        std::vector<int> files;
        Pool             pool;
    };

}   // namespace

Factory dispatchChannels() {
    return [](const std::vector<std::string>& paths, Done done) -> std::unique_ptr<Backend> { return std::make_unique<Channels>(paths, std::move(done)); };
}
Factory advised(unsigned readers) {
    return [readers](const std::vector<std::string>& paths, Done done) -> std::unique_ptr<Backend> { return std::make_unique<Advised>(paths, std::move(done), readers); };
}
#else
Factory dispatchChannels() {
    return [](const std::vector<std::string>&, Done) -> std::unique_ptr<Backend> { throw std::runtime_error("dispatch_io is a macOS interface"); };
}
Factory advised(unsigned) {
    return [](const std::vector<std::string>&, Done) -> std::unique_ptr<Backend> { throw std::runtime_error("F_RDADVISE is a macOS request"); };
}
#endif

}   // namespace lm::reads
