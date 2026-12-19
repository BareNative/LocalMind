// SPDX-License-Identifier: Apache-2.0 OR CECILL-B
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — core
// Role: Reads that bypass the page cache (O_DIRECT, F_NOCACHE, FILE_FLAG_NO_BUFFERING) and the aligned memory they need.
// Thread: one DirectFile per reading thread (a synchronous Windows handle serialises its reads) | Alloc: heap
// LLM: Offset, length and destination of a read are multiples of directAlignment; past an unaligned end nothing more is asked

module;
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#if defined(_WIN32)
#include <malloc.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif
export module lm.io;

export namespace lm::io {

/// What offsets, lengths and addresses of direct reads are multiples of: the largest logical block in common use.
inline constexpr std::size_t directAlignment = 4096;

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

/// `bytes` rounded up to a multiple of `alignment` (a power of two), or nothing when memory is short.
inline AlignedBuffer allocateAligned(std::size_t bytes, std::size_t alignment = directAlignment) {
    bytes = (bytes + alignment - 1) / alignment * alignment;
#if defined(_WIN32)
    void* p = _aligned_malloc(bytes, alignment);
#else
    void* p = std::aligned_alloc(alignment, bytes);
#endif
    return AlignedBuffer(static_cast<std::uint8_t*>(p));
}

/// File opened for reads that bypass the page cache when the platform and the file system allow it; `direct` says whether
/// they do.
class DirectFile {
public:
    /// With `bypass` false the file is opened for ordinary, cached reads.
    explicit DirectFile(const std::string& path, bool bypass = true) {
#if defined(_WIN32)
        if (bypass) {
            handle = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
            direct = handle != INVALID_HANDLE_VALUE;
        }
        if (!direct) handle = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
#elif defined(__APPLE__)
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd >= 0 && bypass) direct = fcntl(fd, F_NOCACHE, 1) == 0;
#else
        if (bypass) {
            fd     = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            direct = fd >= 0;
        }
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

    /// Reads `size` bytes at `offset` (both multiples of directAlignment) into an aligned destination; the number of bytes
    /// read, short at the end of the file, or -1.
    std::int64_t read(std::uint8_t* destination, std::size_t size, std::uint64_t offset) const {
#if defined(_WIN32)
        OVERLAPPED overlapped{};
        overlapped.Offset     = static_cast<DWORD>(offset);
        overlapped.OffsetHigh = static_cast<DWORD>(offset >> 32);
        DWORD done            = 0;
        if (!ReadFile(handle, destination, static_cast<DWORD>(size), &done, &overlapped)) return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1;
        return done;
#else
        std::size_t total = 0;
        while (total < size) {
            const auto n = ::pread(fd, destination + total, size - total, static_cast<off_t>(offset + total));
            if (n < 0) return -1;
            total += static_cast<std::size_t>(n);
            // An unaligned count is the end of the file: a direct read may not resume there.
            if (n == 0 || (direct && total % directAlignment != 0)) break;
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

}   // namespace lm::io
