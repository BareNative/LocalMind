// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: What a weight file and its volume can do for expert reads: whether direct reads are taken, the alignment asked, where the file lies, and how long reads take by size and number in flight.
// Thread: one call at a time; the latency probe starts its own readers | Alloc: heap
// LLM: What the system does not tell is reported unknown (0 or empty), never guessed

module;
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <vector>
#if defined(_WIN32)
#include <windows.h>
#include <winioctl.h>
#elif defined(__APPLE__)
#include <sys/mount.h>
#include <sys/param.h>
#include <sys/resource.h>
#else
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#endif
export module lm.readcaps;
import lm.bench;
import lm.io;
import lm.json;
import lm.util;

export namespace lm::readcaps {

struct Alignment {
    std::uint64_t offset = 0, memory = 0;   // what offsets and lengths, and addresses, must be multiples of; 0: unknown
};

struct File {
    std::string   path;
    std::uint64_t bytes = 0;
    bool          direct = false;   // a direct read of one block was served
    std::string   refusal;          // why not
    Alignment     alignment;
    std::string   filesystem;       // empty: unknown
    std::string   device;           // the block device (Linux), what the volume is mounted from (macOS) or the disk under it (Windows); empty: unknown
    std::string   bus;              // Windows: how that disk is attached ("nvme", "sata"...); empty: unknown
    std::string   raid;             // Linux: the level of a software array
    int           rotational = -1;  // Linux and Windows; -1: unknown
};

/// Why reads aligned on `used` bytes cannot be direct where the system asks `asked`; empty when they can, or when it does not say.
std::string misaligned(const Alignment& asked, std::uint64_t used);

/// The most memory this process may lock, and so register for reads: a limit, or none at all.
struct LockLimit {
    bool          unlimited = false;
    std::uint64_t bytes     = 0;   // when not unlimited
    bool          upperBound = false;   // less than `bytes` can be locked, by an amount the system does not state
};
/// Nothing where the system states no such limit. On Windows, an upper bound: the minimum working set of the process.
/// VirtualLock keeps part of it for itself, and the process may raise it.
std::optional<LockLimit> lockLimit();

/// The least and most memory of the process Windows keeps resident, in bytes. Nothing on the other systems.
struct WorkingSet {
    std::uint64_t minimum = 0, maximum = 0;
};
std::optional<WorkingSet> workingSet();

/// What can be told of a file. A file that cannot be opened has no size and says so in `refusal`.
File probe(const std::string& path);

struct Latency {
    std::uint64_t size = 0;    // bytes of each read
    unsigned      depth = 0;   // reads in flight
    double        p50Ms = 0, p95Ms = 0, GBps = 0;
    bool          direct = false;
};
/// Reads at random aligned places of a file, `samples` times by each of `depth` readers, for each size and depth that the
/// file is long enough for. Each combination starts from a drive that has just served the previous one. A combination
/// one of whose reads failed is left out: its figures would be those of another depth.
std::vector<Latency> latencies(const std::string& path, const std::vector<std::uint64_t>& sizes, const std::vector<unsigned>& depths, unsigned samples);

Json toJson(const File& file);
Json toJson(const Latency& latency);

}   // namespace lm::readcaps

namespace lm::readcaps {
namespace {

    std::filesystem::path of(const std::string& path) { return std::filesystem::path(std::u8string(path.begin(), path.end())); }

#if defined(__linux__)
    std::string filesystemName(unsigned long long magic) {
        switch (magic) {
            case 0xEF53: return "ext4";   // ext2 and ext3 share the number
            case 0x58465342: return "xfs";
            case 0x9123683E: return "btrfs";
            case 0x01021994: return "tmpfs";
            case 0x6969: return "nfs";
            case 0x794c7630: return "overlayfs";
            case 0x2FC12FC1: return "zfs";
            case 0x65735546: return "fuse";
            case 0xF2F52010: return "f2fs";
            case 0x5346544e: return "ntfs";
            case 0x7366746e: return "ntfs3";
            default: return {};
        }
    }

    void describeSystem(const std::string& path, File& out) {
        struct statfs volume {};
        if (statfs(path.c_str(), &volume) == 0) out.filesystem = filesystemName(static_cast<unsigned long long>(volume.f_type) & 0xFFFFFFFFULL);
        struct stat st {};
        if (stat(path.c_str(), &st) != 0) return;
        std::error_code failed;
        const auto      link = std::filesystem::path("/sys/dev/block") / (std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev)));
        auto            node = std::filesystem::canonical(link, failed);
        if (failed) return;   // btrfs, overlayfs and network file systems have no block device of their own
        if (std::filesystem::exists(node / "partition", failed)) node = node.parent_path();
        out.device = node.filename().string();
        if (const auto level = util::readLine(node / "md" / "level")) out.raid = *level;
        if (const auto spins = util::readNumber(node / "queue" / "rotational")) out.rotational = *spins != 0 ? 1 : 0;
    }

    Alignment askedAlignment(const std::string& path) {
        Alignment out;
#if defined(STATX_DIOALIGN)
        struct statx st {};
        if (statx(AT_FDCWD, path.c_str(), 0, STATX_DIOALIGN, &st) == 0 && (st.stx_mask & STATX_DIOALIGN) != 0) {
            out.offset = st.stx_dio_offset_align;
            out.memory = st.stx_dio_mem_align;
        }
#endif
        return out;
    }
#elif defined(__APPLE__)
    void describeSystem(const std::string& path, File& out) {
        struct statfs volume {};
        if (statfs(path.c_str(), &volume) != 0) return;
        out.filesystem = volume.f_fstypename;
        const std::string from = volume.f_mntfromname;   // "/dev/disk3s5"; a network volume names a server, not a device
        if (from.starts_with("/dev/")) out.device = from.substr(5);
    }
    Alignment askedAlignment(const std::string&) { return {}; }   // F_NOCACHE asks none
#else
    std::wstring wide(const std::string& path) { return of(path).wstring(); }

    const char* busName(STORAGE_BUS_TYPE bus) {
        switch (bus) {
            case BusTypeNvme: return "nvme";
            case BusTypeSata: return "sata";
            case BusTypeAta: return "ata";
            case BusTypeUsb: return "usb";
            case BusTypeSas: return "sas";
            case BusTypeScsi: return "scsi";
            case BusTypeSd: return "sd";
            case BusTypeMmc: return "mmc";
            case BusTypeRAID: return "raid";
            case BusTypeSpaces: return "spaces";
            default: return "";
        }
    }

    /// The disk under the volume of a file. The volume answers the storage queries of the disk it lies on, and asking needs
    /// no access right; a volume that spans several disks does not answer the number of one.
    void describeDisk(HANDLE file, File& out) {
        // The volume of the file that was opened, which a symbolic link may have put on another disk than its own path: a
        // network share has no such name.
        wchar_t     path[1024] = {};
        const DWORD length     = GetFinalPathNameByHandleW(file, path, 1024, FILE_NAME_NORMALIZED | VOLUME_NAME_GUID);
        if (length == 0 || length >= 1024) return;
        std::wstring name = path;   // "\\?\Volume{...}\folder\file": without the backslash, the volume and not its root directory
        const auto   end  = name.find(L'\\', 4);
        if (end == std::wstring::npos) return;
        name.resize(end);
        const HANDLE disk = CreateFileW(name.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (disk == INVALID_HANDLE_VALUE) return;
        DWORD                 returned = 0;
        STORAGE_DEVICE_NUMBER number{};
        if (DeviceIoControl(disk, IOCTL_STORAGE_GET_DEVICE_NUMBER, nullptr, 0, &number, sizeof number, &returned, nullptr))
            out.device = "PhysicalDrive" + std::to_string(number.DeviceNumber);
        STORAGE_PROPERTY_QUERY query{};
        query.PropertyId = StorageDeviceProperty;
        query.QueryType  = PropertyStandardQuery;
        alignas(STORAGE_DEVICE_DESCRIPTOR) unsigned char buffer[1024] = {};
        if (DeviceIoControl(disk, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof query, buffer, sizeof buffer, &returned, nullptr) && returned >= sizeof(STORAGE_DEVICE_DESCRIPTOR))
            out.bus = busName(reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR*>(buffer)->BusType);
        // Windows states no rotation as such: the seek penalty the driver declares is read as one, as in the system report.
        query.PropertyId = StorageDeviceSeekPenaltyProperty;
        DEVICE_SEEK_PENALTY_DESCRIPTOR seek{};
        if (DeviceIoControl(disk, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof query, &seek, sizeof seek, &returned, nullptr) && returned >= sizeof seek)
            out.rotational = seek.IncursSeekPenalty ? 1 : 0;
        CloseHandle(disk);
    }

    void describeSystem(const std::string& path, File& out) {
        const HANDLE file = CreateFileW(wide(path).c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return;
        wchar_t name[MAX_PATH + 1] = {};
        if (GetVolumeInformationByHandleW(file, nullptr, 0, nullptr, nullptr, nullptr, name, MAX_PATH))
            for (const wchar_t* c = name; *c != 0; ++c) out.filesystem.push_back(static_cast<char>(*c));
        describeDisk(file, out);
        CloseHandle(file);
    }
    Alignment askedAlignment(const std::string& path) {
        Alignment    out;
        const HANDLE file = CreateFileW(wide(path).c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return out;
        FILE_STORAGE_INFO info{};
        if (GetFileInformationByHandleEx(file, FileStorageInfo, &info, sizeof info)) out.offset = out.memory = info.LogicalBytesPerSector;
        CloseHandle(file);
        return out;
    }
#endif

}   // namespace

std::string misaligned(const Alignment& asked, std::uint64_t used) {
    if (asked.offset != 0 && used % asked.offset != 0) return "offsets and lengths must be multiples of " + std::to_string(asked.offset) + " bytes";
    if (asked.memory != 0 && used % asked.memory != 0) return "addresses must be multiples of " + std::to_string(asked.memory) + " bytes";
    return {};
}

std::optional<WorkingSet> workingSet() {
#if defined(_WIN32)
    SIZE_T minimum = 0, maximum = 0;
    DWORD  flags   = 0;
    if (!GetProcessWorkingSetSizeEx(GetCurrentProcess(), &minimum, &maximum, &flags)) return std::nullopt;
    return WorkingSet{minimum, maximum};
#else
    return std::nullopt;
#endif
}

std::optional<LockLimit> lockLimit() {
#if defined(_WIN32)
    if (const auto set = workingSet()) return LockLimit{false, set->minimum, true};
    return std::nullopt;
#else
    rlimit limit{};
    if (getrlimit(RLIMIT_MEMLOCK, &limit) != 0) return std::nullopt;
    if (limit.rlim_cur == RLIM_INFINITY) return LockLimit{true, 0};
    return LockLimit{false, static_cast<std::uint64_t>(limit.rlim_cur)};
#endif
}

File probe(const std::string& path) {
    File out;
    out.path = path;
    std::error_code failed;
    const auto      size = std::filesystem::file_size(of(path), failed);
    if (failed) {
        out.refusal = "cannot read the file";
        return out;
    }
    out.bytes = size;
    describeSystem(path, out);
    out.alignment = askedAlignment(path);
    out.refusal   = misaligned(out.alignment, io::directAlignment);
    if (!out.refusal.empty()) return out;
    const io::DirectFile file(path);
    const auto           block = io::allocateAligned(io::directAlignment);
    if (!file.valid() || !block) out.refusal = "cannot open the file";
    else if (!file.direct) out.refusal = "the file system takes no direct read";
    else if (size == 0) out.refusal = "the file is empty: nothing to read";
    else if (file.read(block.get(), io::directAlignment, 0) <= 0) out.refusal = "a direct read was refused";
    else out.direct = true;
    return out;
}

std::vector<Latency> latencies(const std::string& path, const std::vector<std::uint64_t>& sizes, const std::vector<unsigned>& depths, unsigned samples) {
    std::vector<Latency> out;
    std::error_code      failed;
    const auto           bytes  = std::filesystem::file_size(of(path), failed);
    const bool           direct = probe(path).direct;
    if (failed || samples == 0) return out;
    for (const auto wanted : sizes) {
        const std::uint64_t size = (wanted + io::directAlignment - 1) / io::directAlignment * io::directAlignment;
        if (size == 0 || size > bytes) continue;
        for (const auto depth : depths) {
            if (depth == 0) continue;
            std::vector<std::vector<double>> taken(depth);
            std::vector<std::uint64_t>       read(depth, 0);
            std::atomic<bool>                incomplete{false};
            std::vector<std::jthread>        readers;
            const double                     start = util::seconds();
            for (unsigned r = 0; r < depth; ++r)
                readers.emplace_back([&, r] {
                    const io::DirectFile file(path, direct);
                    const auto           memory = io::allocateAligned(static_cast<std::size_t>(size));
                    if (!file.valid() || !memory) {
                        incomplete = true;
                        return;
                    }
                    std::mt19937_64 random(977 + r);
                    for (unsigned s = 0; s < samples; ++s) {
                        const std::uint64_t at    = random() % ((bytes - size) / io::directAlignment + 1) * io::directAlignment;
                        const double        asked = util::seconds();
                        const auto          n     = file.read(memory.get(), static_cast<std::size_t>(size), at);
                        if (n < static_cast<std::int64_t>(size)) {
                            incomplete = true;
                            return;
                        }
                        taken[r].push_back(util::seconds() - asked);
                        read[r] += static_cast<std::uint64_t>(n);
                    }
                });
            readers.clear();   // joins them
            const double        seconds = util::seconds() - start;
            std::vector<double> all;
            std::uint64_t       total = 0;
            for (unsigned r = 0; r < depth; ++r) all.insert(all.end(), taken[r].begin(), taken[r].end()), total += read[r];
            if (incomplete || all.empty()) continue;
            out.push_back({size, depth, 1000 * bench::percentile(all, 0.5), 1000 * bench::percentile(all, 0.95), seconds > 0 ? static_cast<double>(total) / seconds / 1.0e9 : 0, direct});
        }
    }
    return out;
}

Json toJson(const File& file) {
    Json out = Json::object();
    out.set("path", file.path).set("bytes", file.bytes).set("direct", file.direct);
    if (!file.refusal.empty()) out.set("refusal", file.refusal);
    if (file.alignment.offset != 0) out.set("offsetAlignment", file.alignment.offset);
    if (file.alignment.memory != 0) out.set("memoryAlignment", file.alignment.memory);
    if (!file.filesystem.empty()) out.set("filesystem", file.filesystem);
    if (!file.device.empty()) out.set("device", file.device);
    if (!file.bus.empty()) out.set("bus", file.bus);
    if (!file.raid.empty()) out.set("raid", file.raid);
    if (file.rotational >= 0) out.set("rotational", file.rotational == 1);
    return out;
}

Json toJson(const Latency& latency) {
    return Json::object().set("bytes", latency.size).set("depth", latency.depth).set("p50Ms", latency.p50Ms).set("p95Ms", latency.p95Ms).set("GBps", latency.GBps).set("direct", latency.direct);
}

}   // namespace lm::readcaps
