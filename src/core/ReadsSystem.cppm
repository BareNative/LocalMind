// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: The read routes of one system, for the read benchmark: I/O completion ports on Windows; dispatch_io, and the pool with F_RDADVISE, on macOS.
// Thread: submit() from the owner of the arena; completions on the thread or the queue of the route | Alloc: heap
// LLM: A destructor returns only once the system writes no destination any more. None of these routes carries a measurement on real hardware: nothing but the benchmark uses them

module;
#include <cstddef>
#include <cstdint>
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
