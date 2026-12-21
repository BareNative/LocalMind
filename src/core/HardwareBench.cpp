// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Throughput probes of the memory, of the storage and of the expert products of the processor; each keeps the best of several runs.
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
#include <cstdio>
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#endif
module lm.hw;
import lm.io;
import lm.kernels;
import lm.util;

namespace fs = std::filesystem;

namespace lm::hw {

namespace {
    constexpr std::size_t alignment = 2 << 20;   // huge-page and direct I/O friendly

    io::AlignedBuffer allocate(std::size_t bytes) {
        return io::allocateAligned(bytes, alignment);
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
}   // namespace

MemoryBench benchMemory(const Inventory& inventory, const Progress& progress) {
    MemoryBench       bench;
    const std::size_t block = std::size_t{256} << 20;
    const auto        copyRate = [&](unsigned threads, std::size_t bytesPerThread, int rounds) {
        std::vector<io::AlignedBuffer> sources, destinations;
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

ExpertBench benchExperts(const Progress& progress) {
    // An expert of Mistral 5 Nano: 768 -> 4096 -> 768 in MXFP4. Misses come a few per layer, so they are computed in groups
    // of that size, which is what leaves threads waiting; and there are more experts than a cache of the processor holds.
    constexpr std::size_t latent = 768, hidden = 4096, experts = 32, group = 4;
    constexpr std::size_t codes = latent * hidden / 2, scales = latent * hidden / 32;   // of one of the two matrices
    std::vector<std::uint8_t> weights(experts * 2 * (codes + scales));
    std::mt19937              random(17);
    for (std::size_t e = 0; e < experts; ++e) {
        std::uint8_t* at = weights.data() + e * 2 * (codes + scales);
        for (std::size_t i = 0; i < 2 * codes; ++i) at[i] = static_cast<std::uint8_t>(random());
        for (std::size_t i = 0; i < 2 * scales; ++i) at[2 * codes + i] = static_cast<std::uint8_t>(120 + random() % 4);
    }
    std::vector<float> input(latent, 0.5F), outputs(group * latent);
    ExpertBench        bench;
    bench.threads = kernels::threads();
    for (int round = 0; round < 3; ++round) {
        if (progress) progress(round / 3.0, "processor: expert products");
        const double start = util::seconds();
        for (std::size_t first = 0; first < experts; first += group)
            kernels::parallelFor(group, 1, [&](std::size_t begin, std::size_t end) {
                std::vector<float> between(hidden);
                for (std::size_t m = begin; m < end; ++m) {
                    const std::uint8_t* at = weights.data() + (first + m) * 2 * (codes + scales);
                    kernels::matvecMxfp4(at, at + 2 * codes, hidden, latent, input.data(), between.data());
                    kernels::fakeQuantFp8(between.data(), hidden, 32);
                    kernels::matvecMxfp4(at + codes, at + 2 * codes + scales, latent, hidden, between.data(), outputs.data() + m * latent);
                }
            });
        const double elapsed = util::seconds() - start;
        if (elapsed > 0) bench.GBps = std::max(bench.GBps, static_cast<double>(weights.size()) / elapsed / 1.0e9);
    }
    if (progress) progress(1.0, "processor: done");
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
        // On the disk before the reads are timed: what is left in the cache would be written back under them.
#if defined(_WIN32)
        _commit(_fileno(out));
#else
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
        io::DirectFile input(file);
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
                io::DirectFile input(file);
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

std::vector<BackgroundLoad> backgroundLoads(const Inventory& inventory, const std::string& file) {
    std::vector<BackgroundLoad> loads;
    // All the cores but the one that submits the transfers, each streaming through more than the caches hold.
    const unsigned threads = std::max(1U, inventory.cpu.physicalCores > 1 ? inventory.cpu.physicalCores - 1 : 1);
    // Past the caches for each, within half a gigabyte of copied data for all: a gigabyte at most with the destinations.
    const std::size_t half = std::clamp<std::size_t>((std::size_t{512} << 20) / threads, 4 << 20, 32 << 20);
    loads.push_back({LinkLoad::compute, [threads, half](const std::atomic<bool>& stop, std::atomic<bool>& ready) {
        std::atomic<bool>        failed{false};
        std::atomic<unsigned>    working{0};
        std::vector<std::thread> workers;
        for (unsigned t = 0; t < threads; ++t)
            workers.emplace_back([&, half] {
                auto buffer = allocate(2 * half);
                if (!buffer) {
                    failed = true;
                    return;
                }
                std::memset(buffer.get(), 1, 2 * half);
                // Nothing reads what is copied: called through a volatile pointer, the copy cannot be left out.
                void* (*volatile copy)(void*, const void*, std::size_t) = std::memcpy;
                copy(buffer.get() + half, buffer.get(), half);
                if (++working == threads) ready = true;
                while (!stop && !failed) copy(buffer.get() + half, buffer.get(), half);   // one without memory ends them all
            });
        for (auto& w : workers) w.join();
        return !failed;
    }});
    std::error_code     ec;
    const std::uint64_t size = fs::is_regular_file(file, ec) ? fs::file_size(file, ec) : 0;
    if (!ec && size >= (std::uint64_t{64} << 20))
        loads.push_back({LinkLoad::storage, [file, size](const std::atomic<bool>& stop, std::atomic<bool>& ready) {
            const std::size_t    block = 3 << 20;
            const io::DirectFile input(file);
            auto                 buffer = allocate(block);
            if (!input.valid() || !input.direct || !buffer) return false;   // cached reads are no traffic of the storage
            std::mt19937_64 random(7);
            do {
                if (input.read(buffer.get(), block, (random() % (size / block)) * block) < 0) return false;
                ready = true;
            } while (!stop);
            return true;
        }});
    return loads;
}

}   // namespace lm::hw
