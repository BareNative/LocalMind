// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-19
//
// LocalMind — core
// Role: Reads that bypass the page cache (O_DIRECT, F_NOCACHE, FILE_FLAG_NO_BUFFERING), the aligned memory they need, keeping memory out of the swap, and mapped files.
// Thread: one DirectFile per reading thread (a synchronous Windows handle serialises its reads) | Alloc: heap
// LLM: Offset, length and destination of a read are multiples of directAlignment; past an unaligned end nothing more is asked (readAll)

module;
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#if defined(_WIN32)
#include <malloc.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
export module lm.io;
import lm.layout;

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

/// `bytes` rounded up to a multiple of `alignment` (a power of two), or nothing when memory is short or the size does not fit.
inline AlignedBuffer allocateAligned(std::size_t bytes, std::size_t alignment = directAlignment) {
    const auto rounded = layout::alignUp(bytes, alignment);
    if (!rounded || !layout::narrow<std::size_t>(*rounded)) return {};
    bytes = static_cast<std::size_t>(*rounded);
#if defined(_WIN32)
    void* p = _aligned_malloc(bytes, alignment);
#else
    void* p = std::aligned_alloc(alignment, bytes);
#endif
    return AlignedBuffer(static_cast<std::uint8_t*>(p));
}

/// Asks the system to keep these bytes in physical memory (mlock, VirtualLock): the pages they touch, until
/// unlockMemory. False when it refuses, as past the lockable limit of the process.
bool lockMemory(const void* bytes, std::size_t size) {
#if defined(_WIN32)
    return VirtualLock(const_cast<void*>(bytes), size) != 0;
#else
    return mlock(bytes, size) == 0;
#endif
}

void unlockMemory(const void* bytes, std::size_t size) {
#if defined(_WIN32)
    VirtualUnlock(const_cast<void*>(bytes), size);
#else
    munlock(bytes, size);
#endif
}

/// Gathers `size` bytes with as many reads as it takes, for a system read may give only a part of them. `some(done, left)`
/// makes one read `done` bytes further and gives what it got, 0 at the end of the file, -1 on failure. A direct read goes on
/// from aligned counts only: an unaligned one is the end of the file.
template <class Some>
std::int64_t readAll(std::size_t size, bool direct, Some some) {
    std::size_t total = 0;
    while (total < size) {
        const std::int64_t n = some(total, size - total);
        if (n < 0) return -1;
        total += static_cast<std::size_t>(n);
        if (n == 0 || (direct && total % directAlignment != 0)) break;
    }
    return static_cast<std::int64_t>(total);
}

/// Room for this process to lock `bytes` more than it may by default, given back when the object goes. Windows bounds
/// VirtualLock by the minimum working set of the process, which the process may raise itself. Not granted when the system
/// refuses, or has no such bound to raise (Linux and macOS, where the limit is the administrator's).
class LockRoom {
public:
    explicit LockRoom(std::size_t bytes) {
#if defined(_WIN32)
        DWORD flags = 0;
        if (!GetProcessWorkingSetSizeEx(GetCurrentProcess(), &minimum, &maximum, &flags)) return;
        held = SetProcessWorkingSetSize(GetCurrentProcess(), minimum + bytes, maximum + bytes) != 0;
#else
        (void)bytes;
#endif
    }
    ~LockRoom() {
#if defined(_WIN32)
        if (held) SetProcessWorkingSetSize(GetCurrentProcess(), minimum, maximum);
#endif
    }
    LockRoom(const LockRoom&)            = delete;
    LockRoom& operator=(const LockRoom&) = delete;
    bool granted() const { return held; }

private:
    bool held = false;
#if defined(_WIN32)
    SIZE_T minimum = 0, maximum = 0;
#endif
};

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
        return readAll(size, direct, [&](std::size_t done, std::size_t left) -> std::int64_t {
#if defined(_WIN32)
            if (!layout::narrow<DWORD>(left)) return -1;
            const std::uint64_t at = offset + done;
            OVERLAPPED          overlapped{};
            overlapped.Offset     = static_cast<DWORD>(at);
            overlapped.OffsetHigh = static_cast<DWORD>(at >> 32);
            DWORD got             = 0;
            if (!ReadFile(handle, destination + done, static_cast<DWORD>(left), &got, &overlapped)) return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1;
            return got;
#else
            return ::pread(fd, destination + done, left, static_cast<off_t>(offset + done));
#endif
        });
    }

    bool direct = false;

private:
#if defined(_WIN32)
    HANDLE handle = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
};

/// Asks the system to drop the pages of a file from its cache, so that a next load reads the storage again: posix_fadvise
/// on Linux, msync(MS_INVALIDATE) over a mapping of the file on macOS, and an unbuffered open of the file on Windows, which
/// the cache manager answers by giving up what it cached of it (observed, not documented: docs/inference/lectures-bilan.md).
/// False when it fails; pages a process still maps may stay.
bool dropCached(const std::string& path) {
#if defined(_WIN32)
    const HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    CloseHandle(file);
    return true;
#elif defined(__linux__)
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    const bool dropped = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0;
    ::close(fd);
    return dropped;
#elif defined(__APPLE__)
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st {};
    bool        dropped = fstat(fd, &st) == 0;
    if (dropped && st.st_size > 0) {
        const auto size = static_cast<std::size_t>(st.st_size);
        void*      base = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        dropped         = base != MAP_FAILED && msync(base, size, MS_INVALIDATE) == 0;
        if (base != MAP_FAILED) munmap(base, size);
    }
    ::close(fd);
    return dropped;
#endif
}

/// A weight file mapped read-only. Pages come from the page cache: the system memory is the RAM tier, the
/// file the SSD tier, with no copy between the two.
class MappedFile {
public:
    explicit MappedFile(const std::string& path) {
#if defined(_WIN32)
        file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
        LARGE_INTEGER length{};
        GetFileSizeEx(file, &length);
        bytes   = static_cast<std::size_t>(length.QuadPart);
        mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        data    = mapping != nullptr ? static_cast<const std::uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0)) : nullptr;
        if (data == nullptr) throw std::runtime_error("cannot map " + path);
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st {};
        fstat(fd, &st);
        bytes      = static_cast<std::size_t>(st.st_size);
        void* base = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (base == MAP_FAILED) throw std::runtime_error("cannot map " + path);
        data = static_cast<const std::uint8_t*>(base);
#endif
    }
    ~MappedFile() {
#if defined(_WIN32)
        if (data != nullptr) UnmapViewOfFile(data);
        if (mapping != nullptr) CloseHandle(mapping);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
#else
        if (data != nullptr) munmap(const_cast<std::uint8_t*>(data), bytes);
#endif
    }
    /// Gives the pages read so far back to the system, which keeps them as long as nothing else wants them: reading them again costs little.
    /// Windows counts them as taken while they are in the working set of the process; elsewhere they already are for whoever asks.
    void rest() const {
#if defined(_WIN32)
        if (data != nullptr) VirtualUnlock(const_cast<std::uint8_t*>(data), bytes);   // false, since nothing is locked: that is what takes them out
#endif
    }
    MappedFile(const MappedFile&)            = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const std::uint8_t* data  = nullptr;
    std::size_t         bytes = 0;

private:
#if defined(_WIN32)
    HANDLE file = INVALID_HANDLE_VALUE, mapping = nullptr;
#endif
};

}   // namespace lm::io
