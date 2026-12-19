// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Throughput probes of the memory and of the storage; each keeps the best of several runs.
// Thread: call from one thread; it starts its own probe workers | Alloc: heap (large buffers)
// LLM: A disturbance can only slow a copy down, so keep the best pass, never the mean; the SSD probe reads with direct I/O, and on macOS drops the file from the page cache first (F_NOCACHE alone reads cached pages from memory)

module;
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <sys/mman.h>
#endif
module lm.hw;
import lm.util;

namespace fs = std::filesystem;

namespace lm::hw {

namespace {
    constexpr std::size_t alignment = 2 << 20;   // huge-page and direct I/O friendly

    struct AlignedFree {
        void operator()(void* p) const {
#if defined(_WIN32)
            _aligned_free(p);
#else
            std::free(p);
#endif
        }
    };
    using AlignedBuffer = std::unique_ptr<std::uint8_t, AlignedFree>;

    AlignedBuffer allocate(std::size_t bytes) {
        bytes = (bytes + alignment - 1) / alignment * alignment;
#if defined(_WIN32)
        void* p = _aligned_malloc(bytes, alignment);
#else
        void* p = std::aligned_alloc(alignment, bytes);
#endif
        return AlignedBuffer(static_cast<std::uint8_t*>(p));
    }

#if defined(__APPLE__)
    /// F_NOCACHE only keeps new data out of the page cache: a read still comes from memory when the pages are already there
    /// (the scratch file just written, a weight file read before). Invalidating a mapping of the file drops them.
    bool dropFromCache(const std::string& path, std::size_t size) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        void* mapped = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (mapped == MAP_FAILED) return false;
        const bool dropped = ::msync(mapped, size, MS_INVALIDATE) == 0;
        ::munmap(mapped, size);
        return dropped;
    }
#endif

    /// File opened for reads that bypass the page cache when the platform allows it.
    class DirectFile {
    public:
        explicit DirectFile(const std::string& path) {
#if defined(_WIN32)
            handle = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
            direct = handle != INVALID_HANDLE_VALUE;
            if (!direct) handle = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
#elif defined(__APPLE__)
            fd = ::open(path.c_str(), O_RDONLY);
            if (fd >= 0) direct = fcntl(fd, F_NOCACHE, 1) == 0;
#else
            fd     = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            direct = fd >= 0;
            if (fd < 0) fd = ::open(path.c_str(), O_RDONLY);
#endif
        }
        ~DirectFile() {
#if defined(_WIN32)
            if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
#else
            if (fd >= 0) ::close(fd);
#endif
        }
        DirectFile(const DirectFile&)            = delete;
        DirectFile& operator=(const DirectFile&) = delete;

        bool valid() const {
#if defined(_WIN32)
            return handle != INVALID_HANDLE_VALUE;
#else
            return fd >= 0;
#endif
        }
        /// Reads `size` bytes at `offset` (both multiples of 4096); the number of bytes read, or -1.
        std::int64_t read(std::uint8_t* destination, std::size_t size, std::uint64_t offset) const {
#if defined(_WIN32)
            OVERLAPPED overlapped{};
            overlapped.Offset     = static_cast<DWORD>(offset);
            overlapped.OffsetHigh = static_cast<DWORD>(offset >> 32);
            DWORD done            = 0;
            if (!ReadFile(handle, destination, static_cast<DWORD>(size), &done, &overlapped)) return -1;
            return done;
#else
            std::size_t total = 0;
            while (total < size) {
                const auto n = ::pread(fd, destination + total, size - total, static_cast<off_t>(offset + total));
                if (n < 0) return -1;
                if (n == 0) break;
                total += static_cast<std::size_t>(n);
            }
            return static_cast<std::int64_t>(total);
#endif
        }
        bool direct = false;

    private:
#if defined(_WIN32)
        HANDLE handle = INVALID_HANDLE_VALUE;
#else
        int fd = -1;
#endif
    };
}   // namespace

MemoryBench benchMemory(const Inventory& inventory, const Progress& progress) {
    MemoryBench       bench;
    const std::size_t block = std::size_t{256} << 20;
    const auto        copyRate = [&](unsigned threads, std::size_t bytesPerThread, int rounds) {
        std::vector<AlignedBuffer> sources, destinations;
        for (unsigned t = 0; t < threads; ++t) {
            sources.push_back(allocate(bytesPerThread));
            destinations.push_back(allocate(bytesPerThread));
            if (!sources.back() || !destinations.back()) return 0.0;
            std::memset(sources.back().get(), static_cast<int>(t + 1), bytesPerThread);
            std::memset(destinations.back().get(), 0, bytesPerThread);
        }
        double best = 0;
        for (int round = 0; round < rounds; ++round) {
            std::atomic<bool>        go{false};
            std::vector<std::thread> workers;
            for (unsigned t = 0; t < threads; ++t)
                workers.emplace_back([&, t] {
                    while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                    std::memcpy(destinations[t].get(), sources[t].get(), bytesPerThread);
                });
            const double start = util::seconds();
            go.store(true, std::memory_order_release);
            for (auto& w : workers) w.join();
            const double elapsed = util::seconds() - start;
            if (elapsed > 0) best = std::max(best, static_cast<double>(bytesPerThread) * threads / elapsed / 1.0e9);
        }
        return best;
    };
    if (progress) progress(0.1, "memory: one thread");
    bench.copyGBps1Thread = copyRate(1, block, 4);
    bench.threads         = std::max(1U, inventory.cpu.physicalCores);
    if (progress) progress(0.5, "memory: all cores");
    bench.copyGBpsAllThreads = copyRate(bench.threads, block / 4, 4);
    if (progress) progress(1.0, "memory: done");
    return bench;
}

DiskBench benchDisk(const std::string& path, std::uint64_t bytes, const Progress& progress) {
    DiskBench bench;
    bench.path = path;
    std::error_code ec;
    std::string     file    = path;
    bool            scratch = false;
    if (fs::is_directory(path, ec)) {
        // No model file to read yet: write a scratch file. Its content is not constant, so that a compressing
        // drive or file system cannot cheat.
        file    = (fs::path(path) / ".localmind-bench.tmp").string();
        scratch = true;
        if (progress) progress(0.0, "disk: writing a scratch file");
        const std::size_t chunk  = 8 << 20;
        auto              buffer = allocate(chunk);
        std::mt19937_64   random(42);
        for (std::size_t i = 0; i < chunk / 8; ++i) reinterpret_cast<std::uint64_t*>(buffer.get())[i] = random();
        std::FILE* out = std::fopen(file.c_str(), "wb");
        if (out == nullptr) {
            bench.error = "cannot write in " + path;
            return bench;
        }
        for (std::uint64_t written = 0; written < bytes; written += chunk) {
            buffer.get()[0] = static_cast<std::uint8_t>(written >> 23);
            if (std::fwrite(buffer.get(), 1, chunk, out) != chunk) {
                bench.error = "disk full while writing the scratch file";
                break;
            }
        }
        std::fflush(out);
#if !defined(_WIN32)
        fsync(fileno(out));
#endif
        std::fclose(out);
    }
    const auto cleanup = [&] {
        if (scratch) fs::remove(file, ec);
    };
    if (!bench.error.empty()) {
        cleanup();
        return bench;
    }
    const std::uint64_t fileSize = fs::file_size(file, ec);
    if (ec || fileSize < (std::uint64_t{64} << 20)) {
        bench.error = "file too small for a measurement";
        cleanup();
        return bench;
    }
    bytes = std::min(bytes, fileSize);
#if defined(__APPLE__)
    const bool dropped = dropFromCache(file, fileSize);
#endif
    {
        DirectFile input(file);
        if (!input.valid()) {
            bench.error = "cannot open " + file;
            cleanup();
            return bench;
        }
        bench.direct            = input.direct;
#if defined(__APPLE__)
        bench.direct = bench.direct && dropped;
#endif
        const std::size_t chunk = 8 << 20;
        auto              buffer = allocate(chunk);
        if (progress) progress(0.2, "disk: sequential read");
        const double  start = util::seconds();
        std::uint64_t done  = 0;
        while (done + chunk <= bytes) {
            if (input.read(buffer.get(), chunk, done) != static_cast<std::int64_t>(chunk)) break;
            done += chunk;
            if (progress && (done / chunk) % 32 == 0) progress(0.2 + 0.4 * static_cast<double>(done) / static_cast<double>(bytes), "disk: sequential read");
        }
        const double elapsed = util::seconds() - start;
        if (elapsed > 0) bench.sequentialGBps = static_cast<double>(done) / elapsed / 1.0e9;
    }
    {
        // The workload of the SSD tier: several readers, each fetching one expert-sized block at a random offset.
        const unsigned      threads   = 8;
        const std::size_t   blockSize = 3 << 20;
        const std::uint64_t blocks    = fileSize / blockSize;
        const std::uint64_t perThread = std::max<std::uint64_t>(8, bytes / 2 / blockSize / threads);
        std::atomic<std::uint64_t> totalBytes{0};
        std::atomic<bool>          failed{false};
        if (progress) progress(0.6, "disk: parallel expert-sized reads");
        std::vector<std::thread> workers;
        const double             start = util::seconds();
        for (unsigned t = 0; t < threads; ++t)
            workers.emplace_back([&, t] {
                DirectFile input(file);
                auto       buffer = allocate(blockSize);
                if (!input.valid() || !buffer) {
                    failed = true;
                    return;
                }
                std::mt19937_64 random(1234 + t);
                for (std::uint64_t i = 0; i < perThread; ++i) {
                    const std::uint64_t offset = (random() % blocks) * blockSize;
                    const auto          n      = input.read(buffer.get(), blockSize, offset);
                    if (n < 0) {
                        failed = true;
                        return;
                    }
                    totalBytes += static_cast<std::uint64_t>(n);
                }
            });
        for (auto& w : workers) w.join();
        const double elapsed = util::seconds() - start;
        if (!failed && elapsed > 0) {
            bench.parallelGBps         = static_cast<double>(totalBytes.load()) / elapsed / 1.0e9;
            bench.randomBlockLatencyMs = elapsed * 1000.0 * threads / static_cast<double>(perThread * threads);
        }
    }
    cleanup();
    if (progress) progress(1.0, "disk: done");
    return bench;
}

}   // namespace lm::hw
