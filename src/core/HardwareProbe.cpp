// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Hardware inventory and live sampling: procfs/sysfs on Linux, system calls (and the device tree for PCIe links) on Windows, system calls on macOS, Vulkan for the adapters.
// Thread: single (live sampling keeps state between calls) | Alloc: heap
// LLM: Three platform branches; the macOS one compiles in CI but is not yet measured on a real machine (#15). A link speed kept is a capability, never the idle speed

module;
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define LM_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(_WIN32)
#include <windows.h>
#include <initguid.h>   // before the headers below: the GUID and property keys they declare are defined here
#include <cfgmgr32.h>
#include <devpkey.h>
#include <pciprop.h>
#include <psapi.h>
#include <winioctl.h>
#include <winternl.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/mount.h>
#include <sys/sysctl.h>
#include <sys/utsname.h>
#include <unistd.h>
#else
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif
module lm.hw;
import lm.json;
import lm.util;

namespace fs = std::filesystem;

namespace lm::hw {

namespace {

#if defined(LM_X86)
    struct CpuidRegisters {
        std::uint32_t eax, ebx, ecx, edx;
    };
    CpuidRegisters cpuid(std::uint32_t leaf, std::uint32_t subleaf = 0) {
        CpuidRegisters r{};
#if defined(_MSC_VER)
        int regs[4];
        __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
        r = {static_cast<std::uint32_t>(regs[0]), static_cast<std::uint32_t>(regs[1]), static_cast<std::uint32_t>(regs[2]),
             static_cast<std::uint32_t>(regs[3])};
#else
        __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
#endif
        return r;
    }

    void probeX86(Cpu& cpu) {
        cpu.architecture = sizeof(void*) == 8 ? "x86_64" : "x86";
        const auto leaf0 = cpuid(0);
        char       vendor[13]{};
        std::memcpy(vendor, &leaf0.ebx, 4);
        std::memcpy(vendor + 4, &leaf0.edx, 4);
        std::memcpy(vendor + 8, &leaf0.ecx, 4);
        const std::string_view v{vendor};
        cpu.vendor = v == "AuthenticAMD" ? "AMD" : v == "GenuineIntel" ? "Intel" : std::string(v);
        if (cpuid(0x80000000U).eax >= 0x80000004U) {
            char brand[49]{};
            for (std::uint32_t i = 0; i < 3; ++i) {
                const auto r = cpuid(0x80000002U + i);
                std::memcpy(brand + i * 16, &r, 16);
            }
            cpu.name = util::trim(brand);
        }
        const auto leaf1 = cpuid(1);
        const auto leaf7 = leaf0.eax >= 7 ? cpuid(7, 0) : CpuidRegisters{};
        const auto leaf71 = leaf0.eax >= 7 ? cpuid(7, 1) : CpuidRegisters{};
        const auto add   = [&](bool present, const char* name) {
            if (present) cpu.features.emplace_back(name);
        };
        add(leaf1.ecx & (1U << 20), "sse4.2");
        add(leaf1.ecx & (1U << 28), "avx");
        add(leaf1.ecx & (1U << 12), "fma");
        add(leaf1.ecx & (1U << 29), "f16c");
        add(leaf7.ebx & (1U << 5), "avx2");
        add(leaf7.ebx & (1U << 8), "bmi2");
        add(leaf71.eax & (1U << 4), "avx_vnni");
        add(leaf7.ebx & (1U << 16), "avx512f");
        add(leaf7.ebx & (1U << 30), "avx512bw");
        add(leaf7.ecx & (1U << 11), "avx512_vnni");
        add(leaf71.eax & (1U << 5), "avx512_bf16");
        add(leaf7.edx & (1U << 23), "avx512_fp16");
    }
#endif

    double theoreticalGBps(double gts, unsigned width) {
        if (gts <= 0 || width == 0) return 0;
        const double encoding = gts < 7.9 ? 0.8 : 128.0 / 130.0;   // 8b/10b up to PCIe 2.0
        return gts * encoding / 8.0 * width;
    }

#if defined(__linux__) || defined(_WIN32)
    struct Link {
        double   speed = 0, maxSpeed = 0;
        unsigned width = 0, maxWidth = 0;
    };

    /// The link between a PCI function and the root complex is its narrowest hop. A discrete GPU sits behind the switch of
    /// its own board, whose internal hops advertise speeds that never limit anything: the hop that matters is the slot. The
    /// speed kept is the capability (the lowest maximum along the path): an idle GPU trains its link down to 2.5 GT/s to
    /// save power and back up under load, so the current speed says nothing of a transfer. A hop that reports no current
    /// speed or width is left out.
    void addHop(Link& link, const Link& hop) {
        const auto narrowest = [](auto& kept, auto value) {
            if (value > 0) kept = kept > 0 ? std::min(kept, value) : value;
        };
        if (hop.speed <= 0 || hop.width == 0) return;
        narrowest(link.speed, hop.speed);
        narrowest(link.width, hop.width);
        narrowest(link.maxSpeed, hop.maxSpeed);
        narrowest(link.maxWidth, hop.maxWidth);
    }

    Link completed(Link link) {
        if (link.maxSpeed == 0) link.maxSpeed = link.speed;
        if (link.maxWidth == 0) link.maxWidth = link.width;
        return link;
    }

    void setLink(Gpu& gpu, const Link& link) {
        gpu.linkSpeedGTs        = link.speed;
        gpu.linkWidth           = link.width;
        gpu.linkMaxSpeedGTs     = link.maxSpeed;
        gpu.linkMaxWidth        = link.maxWidth;
        gpu.linkTheoreticalGBps = theoreticalGBps(link.maxSpeed, link.width);
    }
#endif

#if defined(__linux__)
    std::optional<double> linkSpeed(const fs::path& attribute) {
        const auto line = util::readLine(attribute);   // "16.0 GT/s PCIe"
        if (!line) return std::nullopt;
        char*        end   = nullptr;
        const double value = std::strtod(line->c_str(), &end);
        if (end == line->c_str() || value <= 0) return std::nullopt;
        return value;
    }

    /// The narrowest hop (addHop) between the PCI function of that sysfs folder and the root complex.
    Link slowestLink(const fs::path& deviceDirectory) {
        Link            link;
        std::error_code ec;
        fs::path        current = fs::canonical(deviceDirectory, ec);
        if (ec) return link;
        while (current.has_parent_path() && current.filename().string().find(':') != std::string::npos) {
            const auto speed    = linkSpeed(current / "current_link_speed");
            const auto maxSpeed = linkSpeed(current / "max_link_speed");
            const auto width    = util::readNumber(current / "current_link_width");
            const auto maxWidth = util::readNumber(current / "max_link_width");
            addHop(link, {speed.value_or(0), maxSpeed.value_or(0), static_cast<unsigned>(width.value_or(0)), static_cast<unsigned>(maxWidth.value_or(0))});
            current = current.parent_path();
        }
        return completed(link);
    }

    std::optional<fs::path> hwmonOf(const fs::path& deviceDirectory) {
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(deviceDirectory / "hwmon", ec))
            if (entry.is_directory()) return entry.path();
        return std::nullopt;
    }

    std::string vendorName(std::uint32_t id) {
        switch (id) {
        case 0x1002:
        case 0x1022: return "AMD";
        case 0x10de: return "NVIDIA";
        case 0x8086: return "Intel";
        case 0x106b: return "Apple";
        default: return "unknown";
        }
    }

    void probeLinuxCpu(Cpu& cpu) {
        const auto                    info = util::readFile("/proc/cpuinfo").value_or("");
        std::set<std::pair<int, int>> cores;
        int                           physicalId = 0;
        std::istringstream            lines(info);
        std::string                   line;
        while (std::getline(lines, line)) {
            const auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            const auto key   = util::trim(std::string_view(line).substr(0, colon));
            const auto value = util::trim(std::string_view(line).substr(colon + 1));
            if (key == "model name" && cpu.name.empty()) cpu.name = value;
            else if (key == "physical id") physicalId = std::atoi(value.c_str());
            else if (key == "core id") cores.emplace(physicalId, std::atoi(value.c_str()));
#if !defined(LM_X86)
            else if (key == "Features" && cpu.features.empty()) {
                for (const auto& flag : util::split(value, ' '))
                    if (flag == "asimd" || flag == "sve" || flag == "sve2" || flag == "asimddp" || flag == "i8mm" || flag == "bf16")
                        cpu.features.push_back(flag == "asimd" ? "neon" : flag);
            }
#endif
        }
        cpu.logicalCores  = std::max(1U, std::thread::hardware_concurrency());
        cpu.physicalCores = cores.empty() ? cpu.logicalCores : static_cast<unsigned>(cores.size());
        if (const auto l3 = util::readLine("/sys/devices/system/cpu/cpu0/cache/index3/size")) {
            std::uint64_t size = std::strtoull(l3->c_str(), nullptr, 10);
            if (l3->ends_with('K')) size <<= 10;
            else if (l3->ends_with('M')) size <<= 20;
            // One L3 domain may serve only a part of the cores (AMD CCX): count the domains.
            std::set<std::string> domains;
            std::error_code       ec;
            for (const auto& entry : fs::directory_iterator("/sys/devices/system/cpu", ec)) {
                const auto shared = util::readLine(entry.path() / "cache/index3/shared_cpu_list");
                if (shared) domains.insert(*shared);
            }
            cpu.l3CacheBytes = size * std::max<std::size_t>(1, domains.size());
        }
#if !defined(LM_X86)
        cpu.architecture = "arm64";
#endif
    }

    std::map<std::string, std::uint64_t> memInfo() {
        std::map<std::string, std::uint64_t> values;
        std::istringstream                   lines(util::readFile("/proc/meminfo").value_or(""));
        std::string                          line;
        while (std::getline(lines, line)) {
            const auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            values[line.substr(0, colon)] = std::strtoull(line.c_str() + colon + 1, nullptr, 10) * 1024;
        }
        return values;
    }

    std::vector<Gpu> probeLinuxGpus() {
        std::vector<Gpu> gpus;
        std::error_code  ec;
        std::vector<fs::path> cards;
        for (const auto& entry : fs::directory_iterator("/sys/class/drm", ec)) {
            const auto name = entry.path().filename().string();
            if (name.starts_with("card") && name.find('-') == std::string::npos) cards.push_back(entry.path());
        }
        std::sort(cards.begin(), cards.end());
        for (const auto& card : cards) {
            const auto device = card / "device";
            const auto vendor = util::readNumber(device / "vendor");
            if (!vendor) continue;
            Gpu gpu;
            gpu.vendorId  = static_cast<std::uint32_t>(*vendor);
            gpu.deviceId  = static_cast<std::uint32_t>(util::readNumber(device / "device").value_or(0));
            gpu.vendor    = vendorName(gpu.vendorId);
            gpu.sysfsPath = device.string();
            gpu.pciAddress = fs::canonical(device, ec).filename().string();
            if (const auto driver = fs::read_symlink(device / "driver", ec); !ec) gpu.driver = driver.filename().string();
            gpu.vramTotalBytes   = util::readNumber(device / "mem_info_vram_total").value_or(0);
            gpu.vramUsedBytes    = util::readNumber(device / "mem_info_vram_used").value_or(0);
            gpu.sharedTotalBytes = util::readNumber(device / "mem_info_gtt_total").value_or(0);
            gpu.sharedUsedBytes  = util::readNumber(device / "mem_info_gtt_used").value_or(0);
            setLink(gpu, slowestLink(device));
            gpu.name             = gpu.vendor + " GPU " + gpu.pciAddress;
            gpus.push_back(std::move(gpu));
        }
        return gpus;
    }

    /// Whole-disk device of a partition: nvme2n1p4 -> nvme2n1, sda3 -> sda, dm-0 -> itself.
    std::string wholeDisk(const std::string& partition) {
        std::error_code ec;
        const auto      real = fs::canonical(fs::path("/sys/class/block") / partition, ec);
        if (ec) return partition;
        if (fs::exists(real / "partition", ec)) return real.parent_path().filename().string();
        return partition;
    }

    std::vector<Disk> probeLinuxDisks() {
        std::vector<Disk>     disks;
        std::set<std::string> seenDevices;
        std::istringstream    mounts(util::readFile("/proc/mounts").value_or(""));
        std::string           line;
        static const std::set<std::string> realFileSystems{"ext4", "ext3", "xfs", "btrfs", "f2fs", "zfs", "ntfs", "ntfs3",
                                                             "fuseblk", "exfat", "bcachefs"};
        while (std::getline(mounts, line)) {
            const auto fields = util::split(line, ' ');
            if (fields.size() < 3 || !realFileSystems.contains(fields[2]) || !fields[0].starts_with("/dev/")) continue;
            if (!seenDevices.insert(fields[0]).second) continue;   // bind mounts and btrfs subvolumes
            Disk disk;
            disk.mountPoint = fields[1];
            for (std::size_t at; (at = disk.mountPoint.find("\\040")) != std::string::npos;) disk.mountPoint.replace(at, 4, " ");
            disk.fileSystem = fields[2];
            struct statvfs st {};
            if (statvfs(disk.mountPoint.c_str(), &st) != 0) continue;
            disk.totalBytes = static_cast<std::uint64_t>(st.f_blocks) * st.f_frsize;
            disk.freeBytes  = static_cast<std::uint64_t>(st.f_bavail) * st.f_frsize;
            std::error_code ec;
            const auto      partition = fs::canonical(fields[0], ec).filename().string();
            disk.device               = wholeDisk(partition);
            const fs::path block      = fs::path("/sys/class/block") / disk.device;
            disk.model                = util::readLine(block / "device/model").value_or("");
            disk.rotational           = util::readNumber(block / "queue/rotational").value_or(0) != 0;
            const auto real           = fs::canonical(block, ec).string();
            if (disk.device.starts_with("nvme")) {
                disk.transport = "nvme";
                const auto link = slowestLink(block / "device/device");
                disk.linkSpeedGTs = link.maxSpeed;
                disk.linkWidth    = link.width;
            }
            else if (real.find("/usb") != std::string::npos) disk.transport = "usb";
            else if (real.find("/ata") != std::string::npos) disk.transport = "sata";
            else disk.transport = "other";
            disks.push_back(std::move(disk));
        }
        // The volume of the hub cache (or of the closest folder that exists, for a cache not created yet) is where a download
        // goes. A mount is matched by the device number of its files; a subvolume or bind mount that is not listed is not found,
        // and the planner then looks for the roomiest volume, as it did before.
        std::error_code ec;
        fs::path        existing = util::hubCacheDirectory();
        while (!existing.empty() && !fs::exists(existing, ec) && existing.has_parent_path() && existing != existing.parent_path()) existing = existing.parent_path();
        struct stat cache {};
        struct statvfs cacheSpace {};
        if (!existing.empty() && stat(existing.c_str(), &cache) == 0 && statvfs(existing.c_str(), &cacheSpace) == 0) {
            for (auto& disk : disks) {
                struct stat mount {};
                if (stat(disk.mountPoint.c_str(), &mount) != 0 || mount.st_dev != cache.st_dev) continue;
                disk.holdsModelCache = true;
                disk.freeBytes       = static_cast<std::uint64_t>(cacheSpace.f_bavail) * cacheSpace.f_frsize;
                break;
            }
        }
        return disks;
    }
#endif   // __linux__

#if defined(__APPLE__)
    template <typename T>
    T sysctlValue(const char* name, T fallback = {}) {
        T           value{};
        std::size_t size = sizeof value;
        return sysctlbyname(name, &value, &size, nullptr, 0) == 0 ? value : fallback;
    }
    std::string sysctlString(const char* name) {
        std::size_t size = 0;
        if (sysctlbyname(name, nullptr, &size, nullptr, 0) != 0 || size == 0) return {};
        std::string value(size, '\0');
        sysctlbyname(name, value.data(), &size, nullptr, 0);
        value.resize(std::strlen(value.c_str()));
        return value;
    }
#endif

    /// Free and total space of the volumes that hold the home directory and the model cache (non-Linux platforms).
    [[maybe_unused]] std::vector<Disk> probeGenericDisks() {
        std::vector<Disk>     disks;
        std::set<std::string> seen;
        const auto cacheDirectory = util::hubCacheDirectory();
        for (const auto& candidate : {cacheDirectory, util::homeDirectory()}) {
            std::error_code ec;
            fs::path        existing = candidate;
            while (!existing.empty() && !fs::exists(existing, ec) && existing.has_parent_path() && existing != existing.parent_path())
                existing = existing.parent_path();
            const auto space = fs::space(existing, ec);
            if (ec) continue;
            const auto root = existing.root_path().string();
            if (!seen.insert(root).second) continue;
            Disk disk;
            disk.mountPoint = root;
            disk.totalBytes = space.capacity;
            disk.freeBytes  = space.available;
            disk.transport  = "unknown";
            disk.holdsModelCache = candidate == cacheDirectory;
            disks.push_back(std::move(disk));
        }
        return disks;
    }

#if defined(_WIN32)
    /// A 32-bit property of a device of the tree; nothing when the device does not have it.
    std::optional<std::uint32_t> deviceNumberProperty(DEVINST node, const DEVPROPKEY& key) {
        DEVPROPTYPE   type  = 0;
        std::uint32_t value = 0;
        ULONG         size  = sizeof value;
        if (CM_Get_DevNode_PropertyW(node, &key, &type, reinterpret_cast<PBYTE>(&value), &size, 0) != CR_SUCCESS || type != DEVPROP_TYPE_UINT32) return std::nullopt;
        return value;
    }

    bool isPci(DEVINST node) {
        wchar_t id[MAX_DEVICE_ID_LEN + 1]{};
        return CM_Get_Device_IDW(node, id, MAX_DEVICE_ID_LEN, 0) == CR_SUCCESS && std::wcsncmp(id, L"PCI\\", 4) == 0;
    }

    /// The speed of a PCIe generation, which is also the code the link registers give it; 0 for any other number.
    double pcieSpeed(std::uint32_t generation) {
        constexpr double gts[] = {0, 2.5, 5, 8, 16, 32, 64};
        return generation < std::size(gts) ? gts[generation] : 0.0;
    }

    /// The narrowest hop (addHop) from a device up to the root complex: its first PCI ancestor (or itself) and the bridges above.
    Link windowsLink(DEVINST node) {
        const auto speed = [](std::optional<std::uint32_t> code) { return pcieSpeed(code.value_or(0)); };
        Link link;
        bool inPci = false;
        for (;;) {
            if (isPci(node)) {
                inPci = true;
                addHop(link, {speed(deviceNumberProperty(node, DEVPKEY_PciDevice_CurrentLinkSpeed)), speed(deviceNumberProperty(node, DEVPKEY_PciDevice_MaxLinkSpeed)),
                              deviceNumberProperty(node, DEVPKEY_PciDevice_CurrentLinkWidth).value_or(0), deviceNumberProperty(node, DEVPKEY_PciDevice_MaxLinkWidth).value_or(0)});
            }
            else if (inPci)
                break;
            DEVINST parent = 0;
            if (CM_Get_Parent(&parent, node, 0) != CR_SUCCESS) break;
            node = parent;
        }
        return completed(link);
    }

    /// Domain, bus, device and function of an address written domain:bus:device.function, by Vulkan or by nvidia-smi.
    std::optional<std::array<unsigned, 4>> pciAddressParts(const std::string& address) {
        std::array<unsigned, 4> parts{};
        if (std::sscanf(address.c_str(), "%x:%x:%x.%x", &parts[0], &parts[1], &parts[2], &parts[3]) != 4) return std::nullopt;
        return parts;
    }

    /// Windows gives no link properties for a root port: what the device declares says nothing of a slot slower than the
    /// card. For an NVIDIA adapter its tool knows: the best link of this card in this machine.
    void limitToNvidiaSlot(Link& link, const std::string& address) {
        const auto wanted = pciAddressParts(address);
        const auto result = util::run("nvidia-smi --query-gpu=pci.bus_id,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader,nounits 2>NUL");
        if (!wanted || result.exitCode != 0) return;
        std::istringstream lines(result.output);
        std::string        line;
        while (std::getline(lines, line)) {
            const auto fields = util::split(line, ',');
            if (fields.size() < 3 || pciAddressParts(util::trim(fields[0])) != wanted) continue;
            const double speed = pcieSpeed(static_cast<std::uint32_t>(std::strtoul(fields[1].c_str(), nullptr, 10)));
            const auto   width = static_cast<unsigned>(std::strtoul(fields[2].c_str(), nullptr, 10));
            if (speed > 0) link.maxSpeed = std::min(link.maxSpeed, speed);
            if (width > 0) {   // the throughput is worked out from the width in use: never more lanes than the slot has
                link.maxWidth = std::min(link.maxWidth, width);
                link.width    = std::min(link.width, width);
            }
        }
    }

    /// The PCI function at an address written as Vulkan gives it.
    std::optional<DEVINST> pciDevice(const std::string& address) {
        const auto parts = pciAddressParts(address);
        if (!parts) return std::nullopt;
        const auto [domain, bus, device, function] = *parts;
        ULONG length = 0;
        if (CM_Get_Device_ID_List_SizeW(&length, L"PCI", CM_GETIDLIST_FILTER_ENUMERATOR | CM_GETIDLIST_FILTER_PRESENT) != CR_SUCCESS || length == 0) return std::nullopt;
        std::vector<wchar_t> ids(length);
        if (CM_Get_Device_ID_ListW(L"PCI", ids.data(), length, CM_GETIDLIST_FILTER_ENUMERATOR | CM_GETIDLIST_FILTER_PRESENT) != CR_SUCCESS) return std::nullopt;
        for (wchar_t* id = ids.data(); *id != L'\0'; id += std::wcslen(id) + 1) {
            DEVINST node = 0;
            if (CM_Locate_DevNodeW(&node, id, CM_LOCATE_DEVNODE_NORMAL) != CR_SUCCESS) continue;
            // The bus number of Windows carries the segment (the domain) above the bus; the address is device and function.
            if (deviceNumberProperty(node, DEVPKEY_Device_BusNumber) == (domain << 8 | bus) && deviceNumberProperty(node, DEVPKEY_Device_Address) == (device << 16 | function))
                return node;
        }
        return std::nullopt;
    }

    /// The address of the topmost PCI device above an adapter: the root port it hangs from.
    std::string rootPortOf(DEVINST node) {
        std::optional<DEVINST> top;
        for (DEVINST parent = 0; CM_Get_Parent(&parent, node, 0) == CR_SUCCESS && isPci(parent); node = parent) top = parent;
        if (!top) return {};
        const auto bus     = deviceNumberProperty(*top, DEVPKEY_Device_BusNumber);
        const auto address = deviceNumberProperty(*top, DEVPKEY_Device_Address);
        if (!bus || !address) return {};
        char text[32];
        std::snprintf(text, sizeof text, "%04x:%02x:%02x.%x", *bus >> 8, *bus & 0xFF, *address >> 16, *address & 0xFFFF);
        return text;
    }

    /// The disk of the tree that is PhysicalDrive<number>.
    std::optional<DEVINST> diskDevice(DWORD number) {
        GUID  disks  = GUID_DEVINTERFACE_DISK;
        ULONG length = 0;
        if (CM_Get_Device_Interface_List_SizeW(&length, &disks, nullptr, CM_GET_DEVICE_INTERFACE_LIST_PRESENT) != CR_SUCCESS || length == 0) return std::nullopt;
        std::vector<wchar_t> paths(length);
        if (CM_Get_Device_Interface_ListW(&disks, nullptr, paths.data(), length, CM_GET_DEVICE_INTERFACE_LIST_PRESENT) != CR_SUCCESS) return std::nullopt;
        for (wchar_t* path = paths.data(); *path != L'\0'; path += std::wcslen(path) + 1) {
            const HANDLE handle = CreateFileW(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
            if (handle == INVALID_HANDLE_VALUE) continue;
            STORAGE_DEVICE_NUMBER found{};
            DWORD                 returned = 0;
            const bool            is = DeviceIoControl(handle, IOCTL_STORAGE_GET_DEVICE_NUMBER, nullptr, 0, &found, sizeof found, &returned, nullptr) && found.DeviceNumber == number;
            CloseHandle(handle);
            if (!is) continue;
            DEVPROPTYPE type = 0;
            wchar_t     id[MAX_DEVICE_ID_LEN + 1]{};
            ULONG       size = sizeof id;
            DEVINST     node = 0;
            if (CM_Get_Device_Interface_PropertyW(path, &DEVPKEY_Device_InstanceId, &type, reinterpret_cast<PBYTE>(id), &size, 0) == CR_SUCCESS &&
                CM_Locate_DevNodeW(&node, id, CM_LOCATE_DEVNODE_NORMAL) == CR_SUCCESS)
                return node;
        }
        return std::nullopt;
    }

    /// Every fixed volume with a drive letter, with the bus, the model and the seek penalty of the disk under it.
    std::vector<Disk> probeWindowsDisks() {
        std::vector<Disk> disks;
        char              letters[512]{};
        const DWORD       length = GetLogicalDriveStringsA(sizeof letters - 1, letters);
        if (length == 0 || length >= sizeof letters) return probeGenericDisks();
        for (const char* root = letters; *root != '\0'; root += std::strlen(root) + 1) {
            if (GetDriveTypeA(root) != DRIVE_FIXED) continue;
            ULARGE_INTEGER available{}, total{};
            if (!GetDiskFreeSpaceExA(root, &available, &total, nullptr)) continue;
            Disk disk;
            disk.mountPoint = root;
            disk.totalBytes = total.QuadPart;
            disk.freeBytes  = available.QuadPart;
            disk.transport  = "unknown";
            char fileSystem[MAX_PATH + 1]{};
            if (GetVolumeInformationA(root, nullptr, 0, nullptr, nullptr, nullptr, fileSystem, sizeof fileSystem)) disk.fileSystem = fileSystem;
            // The volume answers the storage queries of the disk it lies on; no access right is needed to ask.
            const std::string volume = std::string("\\\\.\\") + root[0] + ":";
            const HANDLE      handle = CreateFileA(volume.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
            if (handle != INVALID_HANDLE_VALUE) {
                DWORD                 returned = 0;
                STORAGE_DEVICE_NUMBER number{};
                const bool numbered = DeviceIoControl(handle, IOCTL_STORAGE_GET_DEVICE_NUMBER, nullptr, 0, &number, sizeof number, &returned, nullptr) != FALSE;
                if (numbered) disk.device = "PhysicalDrive" + std::to_string(number.DeviceNumber);
                STORAGE_PROPERTY_QUERY query{};
                query.PropertyId = StorageDeviceProperty;
                query.QueryType  = PropertyStandardQuery;
                std::vector<char> buffer(1024);
                if (DeviceIoControl(handle, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof query, buffer.data(), static_cast<DWORD>(buffer.size()), &returned, nullptr) &&
                    returned >= sizeof(STORAGE_DEVICE_DESCRIPTOR)) {
                    const auto* descriptor = reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR*>(buffer.data());
                    switch (descriptor->BusType) {
                        case BusTypeNvme: disk.transport = "nvme"; break;
                        case BusTypeSata:
                        case BusTypeAta: disk.transport = "sata"; break;
                        case BusTypeUsb: disk.transport = "usb"; break;
                        case BusTypeSas:
                        case BusTypeScsi: disk.transport = "scsi"; break;
                        case BusTypeSd:
                        case BusTypeMmc: disk.transport = "sd"; break;
                        default: break;
                    }
                    if (descriptor->ProductIdOffset != 0 && descriptor->ProductIdOffset < returned)
                        disk.model = util::trim(std::string(buffer.data() + descriptor->ProductIdOffset, strnlen(buffer.data() + descriptor->ProductIdOffset, returned - descriptor->ProductIdOffset)));
                }
                query.PropertyId = StorageDeviceSeekPenaltyProperty;
                DEVICE_SEEK_PENALTY_DESCRIPTOR seek{};
                if (DeviceIoControl(handle, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof query, &seek, sizeof seek, &returned, nullptr) && returned >= sizeof seek)
                    disk.rotational = seek.IncursSeekPenalty != FALSE;
                CloseHandle(handle);
                if (numbered && disk.transport == "nvme")
                    if (const auto node = diskDevice(number.DeviceNumber)) {
                        const Link link   = windowsLink(*node);
                        disk.linkSpeedGTs = link.maxSpeed;
                        disk.linkWidth    = link.width;
                    }
            }
            disks.push_back(std::move(disk));
        }
        // The folders of the hub cache and of the home may be on a network or removable drive: the volumes the generic probe finds
        // for them stay, whatever the fixed drives are.
        const auto sameRoot = [](const std::string& a, const std::string& b) {
            return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) { return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y)); });
        };
        for (auto& disk : probeGenericDisks()) {
            const auto known = std::find_if(disks.begin(), disks.end(), [&](const Disk& other) { return sameRoot(other.mountPoint, disk.mountPoint); });
            if (known == disks.end()) disks.push_back(std::move(disk));
            else if (disk.holdsModelCache) {   // measured on the path of the cache itself: right even for a junction or a mounted folder
                known->holdsModelCache = true;
                known->totalBytes      = disk.totalBytes;
                known->freeBytes       = disk.freeBytes;
            }
        }
        return disks;
    }
#endif

    View viewOf(const Gpu& gpu, const char* api) {
        View view;
        view.api         = api;
        view.index       = gpu.vulkanIndex;
        view.name        = gpu.name;
        view.driver      = gpu.driver;
        view.kind        = gpu.kind;
        view.identity    = {gpu.uuid, gpu.luid, gpu.nodeMask, gpu.pciAddress, {}, gpu.vendorId, gpu.deviceId};
        view.localBytes  = gpu.vramTotalBytes;
        view.sharedBytes = gpu.sharedTotalBytes;
        return view;
    }

    /// Merges the adapters seen by Vulkan (names, memory heaps, features) into the ones found by the system probe. `views`
    /// keeps each of them as it was told.
    void mergeVulkan(std::vector<Gpu>& gpus, std::vector<View>& views) {
        auto vulkan = enumerateVulkan();
        for (const auto& g : gpus) views.push_back(viewOf(g, "system"));
        for (const auto& v : vulkan) views.push_back(viewOf(v, "vulkan"));
        for (auto& v : vulkan) {
            if (v.kind == GpuKind::software) continue;
            auto match = std::find_if(gpus.begin(), gpus.end(), [&](const Gpu& g) {
                return g.vulkanIndex < 0 && g.vendorId == v.vendorId && g.deviceId == v.deviceId && (v.pciAddress.empty() || g.pciAddress == v.pciAddress);
            });
            if (match == gpus.end()) {
                gpus.push_back(v);
                continue;
            }
            match->name               = v.name;
            match->kind               = v.kind;
            match->apiVersion         = v.apiVersion;
            match->vulkanIndex        = v.vulkanIndex;
            match->uuid               = v.uuid;
            match->luid               = v.luid;
            match->nodeMask           = v.nodeMask;
            match->fp16               = v.fp16;
            match->int8               = v.int8;
            match->int16              = v.int16;
            match->maxAllocationBytes = v.maxAllocationBytes;
            match->maxBufferBytes     = v.maxBufferBytes;
            if (!v.driver.empty()) match->driver = match->driver.empty() ? v.driver : match->driver + " / " + v.driver;
            if (match->vramTotalBytes == 0) match->vramTotalBytes = v.vramTotalBytes;
            if (match->sharedTotalBytes == 0) match->sharedTotalBytes = v.sharedTotalBytes;
        }
        // Adapters no Vulkan driver exposes keep their sysfs identity; drop the ones that are not GPUs at all (BMC).
        std::erase_if(gpus, [](const Gpu& g) { return g.vulkanIndex < 0 && g.vramTotalBytes == 0 && g.vendor == "unknown"; });
    }

}   // namespace

Inventory probe() {
    Inventory inventory;
    Cpu&      cpu = inventory.cpu;
#if defined(LM_X86)
    probeX86(cpu);
#endif
    cpu.logicalCores = std::max(1U, std::thread::hardware_concurrency());

#if defined(__linux__)
    probeLinuxCpu(cpu);
    struct utsname names {};
    if (uname(&names) == 0) {
        inventory.hostName = names.nodename;
        inventory.kernel   = std::string(names.sysname) + " " + names.release;
    }
    inventory.os = "Linux";
    if (const auto release = util::readFile("/etc/os-release")) {
        const auto at = release->find("PRETTY_NAME=\"");
        if (at != std::string::npos) inventory.os = release->substr(at + 13, release->find('"', at + 13) - at - 13);
    }
    const auto mem                  = memInfo();
    const auto get                  = [&](const char* key) { return mem.contains(key) ? mem.at(key) : 0; };
    inventory.memory.totalBytes     = get("MemTotal");
    inventory.memory.availableBytes = get("MemAvailable");
    inventory.memory.swapTotalBytes = get("SwapTotal");
    inventory.memory.swapFreeBytes  = get("SwapFree");
    inventory.gpus                  = probeLinuxGpus();
    inventory.disks                 = probeLinuxDisks();
#elif defined(_WIN32)
    inventory.os = "Windows";
    char        host[256]{};
    DWORD       hostSize = sizeof host;
    if (GetComputerNameA(host, &hostSize)) inventory.hostName = host;
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    if (GlobalMemoryStatusEx(&status)) {
        inventory.memory.totalBytes     = status.ullTotalPhys;
        inventory.memory.availableBytes = status.ullAvailPhys;
        inventory.memory.swapTotalBytes = status.ullTotalPageFile > status.ullTotalPhys ? status.ullTotalPageFile - status.ullTotalPhys : 0;
    }
    // GetVersionEx reports the version the manifest asks for: ntdll tells the real one.
    if (const HMODULE ntdll = GetModuleHandleA("ntdll.dll")) {
        using RtlGetVersion = LONG(WINAPI*)(OSVERSIONINFOW*);
        if (const auto get = reinterpret_cast<RtlGetVersion>(reinterpret_cast<void*>(GetProcAddress(ntdll, "RtlGetVersion")))) {
            OSVERSIONINFOW version{};
            version.dwOSVersionInfoSize = sizeof version;
            if (get(&version) == 0) {
                inventory.kernel = "Windows NT " + std::to_string(version.dwMajorVersion) + "." + std::to_string(version.dwMinorVersion) + "." + std::to_string(version.dwBuildNumber);
                if (version.dwMajorVersion == 10) inventory.os = version.dwBuildNumber >= 22000 ? "Windows 11" : "Windows 10";
            }
        }
    }
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &length);
    std::vector<char> buffer(length);
    if (length > 0 && GetLogicalProcessorInformationEx(RelationAll, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &length)) {
        unsigned      cores = 0;
        std::uint64_t l3    = 0;
        std::map<BYTE, unsigned> classes;   // cores per efficiency class: the highest class holds the performance cores
        for (DWORD offset = 0; offset < length;) {
            const auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data() + offset);
            if (info->Relationship == RelationProcessorCore) {
                ++cores;
                ++classes[info->Processor.EfficiencyClass];
            }
            else if (info->Relationship == RelationCache && info->Cache.Level == 3 && info->Cache.Type != CacheInstruction)
                l3 += info->Cache.CacheSize;   // one entry per complex: the sum, as on Linux
            offset += info->Size;
        }
        cpu.physicalCores = cores;
        cpu.l3CacheBytes  = l3;
        if (classes.size() > 1) cpu.performanceCores = classes.rbegin()->second;
    }
    inventory.disks = probeWindowsDisks();
#elif defined(__APPLE__)
    inventory.os = "macOS " + sysctlString("kern.osproductversion");
    struct utsname names {};
    if (uname(&names) == 0) {
        inventory.hostName = names.nodename;
        inventory.kernel   = std::string(names.sysname) + " " + names.release;
    }
    cpu.name          = sysctlString("machdep.cpu.brand_string");
    cpu.physicalCores = static_cast<unsigned>(sysctlValue<std::int32_t>("hw.physicalcpu"));
    cpu.performanceCores = static_cast<unsigned>(sysctlValue<std::int32_t>("hw.perflevel0.physicalcpu"));
    cpu.l3CacheBytes  = static_cast<std::uint64_t>(sysctlValue<std::int64_t>("hw.l2cachesize"));
#if !defined(LM_X86)
    cpu.architecture = "arm64";
    cpu.vendor       = "Apple";
    cpu.features     = {"neon"};
    if (sysctlValue<std::int32_t>("hw.optional.arm.FEAT_DotProd")) cpu.features.emplace_back("asimddp");
    if (sysctlValue<std::int32_t>("hw.optional.arm.FEAT_I8MM")) cpu.features.emplace_back("i8mm");
    if (sysctlValue<std::int32_t>("hw.optional.arm.FEAT_BF16")) cpu.features.emplace_back("bf16");
    inventory.memory.unified = true;
#endif
    inventory.memory.totalBytes = static_cast<std::uint64_t>(sysctlValue<std::int64_t>("hw.memsize"));
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS)
        inventory.memory.availableBytes = static_cast<std::uint64_t>(vm.free_count + vm.inactive_count + vm.purgeable_count) * static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
    inventory.disks = probeGenericDisks();
#endif
    if (cpu.physicalCores == 0) cpu.physicalCores = cpu.logicalCores;
    if (cpu.name.empty()) cpu.name = cpu.architecture + " processor";

    mergeVulkan(inventory.gpus, inventory.views);
    inventory.vulkanUnavailable = vulkanUnavailable();
#if defined(_WIN32)
    for (auto& gpu : inventory.gpus)   // the adapters come from Vulkan here: their link is found by their PCI address
        if (const auto node = pciDevice(gpu.pciAddress)) {
            Link link = windowsLink(*node);
            if (gpu.vendorId == 0x10de) limitToNvidiaSlot(link, gpu.pciAddress);
            setLink(gpu, link);
            gpu.rootPort = rootPortOf(*node);
            if (const auto numa = deviceNumberProperty(*node, DEVPKEY_Device_Numa_Node)) gpu.numaNode = static_cast<int>(*numa);
        }
#elif defined(__linux__)
    for (auto& gpu : inventory.gpus) {
        if (gpu.pciAddress.empty()) continue;
        std::error_code ec;
        const fs::path  device = fs::canonical(fs::path("/sys/bus/pci/devices") / gpu.pciAddress, ec);
        if (ec) continue;
        if (const auto numa = util::readNumber(device / "numa_node")) gpu.numaNode = static_cast<int>(*numa);
        // .../pci0000:00/<root port>/.../<device>: the component under the host bridge, unless it is the device itself.
        for (auto step = device.begin(); step != device.end(); ++step)
            if (step->string().starts_with("pci") && std::next(step) != device.end() && *std::next(step) != device.filename()) {
                gpu.rootPort = std::next(step)->string();
                break;
            }
    }
#endif
    for (auto& gpu : inventory.gpus) {
        // An integrated adapter computes out of the system memory: what it can use is the shared pool.
        if (gpu.kind == GpuKind::integrated && gpu.sharedTotalBytes > gpu.vramTotalBytes * 2) inventory.memory.unified = true;
        if (gpu.kind == GpuKind::other && gpu.vulkanIndex < 0) gpu.kind = gpu.vramTotalBytes > (std::uint64_t{1} << 30) ? GpuKind::discrete : GpuKind::integrated;
    }
    return inventory;
}

// --- Sampler -----------------------------------------------------------------------------------------------------------

struct Sampler::State {
    Inventory inventory;
    double    lastTime = 0;
#if defined(__linux__)
    struct CpuTimes {
        std::uint64_t busy = 0, total = 0;
    };
    std::vector<CpuTimes> cpuTimes;   // [0] is the aggregate line
    struct DiskTimes {
        std::uint64_t sectorsRead = 0, sectorsWritten = 0, ioMs = 0;
    };
    std::map<std::string, DiskTimes> diskTimes;
    std::vector<std::optional<fs::path>> gpuHwmon;
    std::optional<fs::path>              cpuTemperature;
#elif defined(_WIN32)
    struct CpuTimes {
        std::uint64_t idle = 0, total = 0;
    };
    std::vector<CpuTimes> cpuTimes;   // [0] is the whole machine, then one per logical processor
    struct DiskTimes {
        std::uint64_t read = 0, written = 0, idle = 0, query = 0;   // bytes, and times in the unit of QueryTime
    };
    std::map<std::string, DiskTimes> diskTimes;
#endif
    double        nvidiaLastQuery = 0;
    std::vector<GpuSample> nvidiaCache;
};

Sampler::Sampler(const Inventory& inventory) : state(new State{}) {
    state->inventory = inventory;
#if defined(__linux__)
    for (const auto& gpu : inventory.gpus) state->gpuHwmon.push_back(gpu.sysfsPath.empty() ? std::nullopt : hwmonOf(gpu.sysfsPath));
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator("/sys/class/hwmon", ec)) {
        const auto name = util::readLine(entry.path() / "name").value_or("");
        if (name == "k10temp" || name == "coretemp" || name == "zenpower" || name == "cpu_thermal") {
            state->cpuTemperature = entry.path() / "temp1_input";
            break;
        }
    }
#endif
    sample();   // primes the rate counters
}

Sampler::~Sampler() {
    delete state;
}

namespace {
    /// NVIDIA exposes neither load nor temperature in sysfs: ask its tool, at most once per second.
    std::vector<GpuSample> queryNvidia() {
        std::vector<GpuSample> samples;
        const auto result = util::run("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,fan.speed "
                                      "--format=csv,noheader,nounits"
#if defined(_WIN32)
                                      " 2>NUL"
#else
                                      " 2>/dev/null"
#endif
        );
        if (result.exitCode != 0) return samples;
        std::istringstream lines(result.output);
        std::string        line;
        while (std::getline(lines, line)) {
            const auto fields = util::split(line, ',');
            if (fields.size() < 6) continue;
            const auto number = [&](std::size_t i) {
                char*        end = nullptr;
                const auto   text = util::trim(fields[i]);
                const double v   = std::strtod(text.c_str(), &end);
                return end == text.c_str() ? -1.0 : v;
            };
            GpuSample s;
            s.busyPercent    = number(0);
            s.vramUsedBytes  = static_cast<std::uint64_t>(std::max(0.0, number(1))) << 20;
            s.vramUsedKnown  = number(1) >= 0;   // "[N/A]" and the like: the tool does not say
            s.vramTotalBytes = static_cast<std::uint64_t>(std::max(0.0, number(2))) << 20;
            s.temperatureC   = number(3);
            s.powerWatts     = number(4);
            s.fanPercent     = number(5);
            samples.push_back(s);
        }
        return samples;
    }
}   // namespace

MemoryNow memoryNow() {
    MemoryNow now;
#if defined(__linux__)
    const auto mem = memInfo();
    const auto get = [&](const char* key) { return mem.contains(key) ? mem.at(key) : 0; };
    now            = {get("MemAvailable"), get("MemTotal")};
#elif defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    if (GlobalMemoryStatusEx(&status)) now = {status.ullAvailPhys, status.ullTotalPhys};
#elif defined(__APPLE__)
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS)
        now = {static_cast<std::uint64_t>(vm.free_count + vm.inactive_count + vm.purgeable_count) * static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE)),
               static_cast<std::uint64_t>(sysconf(_SC_PHYS_PAGES)) * static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE))};
#endif
    return now;
}

Sample Sampler::sample() {
    Sample       out;
    const double now     = util::seconds();
    [[maybe_unused]] const double elapsed = state->lastTime > 0 ? now - state->lastTime : 0;   // the disk counters use it
    out.timestamp        = now;

#if defined(__linux__)
    {   // CPU load
        std::istringstream lines(util::readFile("/proc/stat").value_or(""));
        std::string        line;
        std::size_t        index = 0;
        while (std::getline(lines, line) && line.starts_with("cpu")) {
            std::istringstream fields(line);
            std::string        label;
            fields >> label;
            std::uint64_t v[8]{};
            for (auto& x : v) fields >> x;
            const std::uint64_t idle  = v[3] + v[4];
            const std::uint64_t total = v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];
            if (state->cpuTimes.size() <= index) state->cpuTimes.resize(index + 1);
            auto&        previous = state->cpuTimes[index];
            const double dTotal   = static_cast<double>(total - previous.total);
            const double percent  = previous.total > 0 && dTotal > 0 ? 100.0 * static_cast<double>((total - idle) - previous.busy) / dTotal : 0;
            previous              = {total - idle, total};
            if (index == 0) out.cpuPercent = percent;
            else out.corePercent.push_back(percent);
            ++index;
        }
    }
    {
        const auto mem           = memInfo();
        const auto get           = [&](const char* key) { return mem.contains(key) ? mem.at(key) : 0; };
        out.memoryAvailableBytes = get("MemAvailable");
        out.memoryUsedBytes      = get("MemTotal") - out.memoryAvailableBytes;
        out.memoryCachedBytes    = get("Cached") + get("Buffers");
        out.swapUsedBytes        = get("SwapTotal") - get("SwapFree");
        if (const auto statm = util::readLine("/proc/self/statm")) {
            const auto fields = util::split(*statm, ' ');
            if (fields.size() > 1) out.processResidentBytes = std::strtoull(fields[1].c_str(), nullptr, 10) * static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
        }
        if (state->cpuTemperature)
            if (const auto t = util::readNumber(*state->cpuTemperature)) out.cpuTemperatureC = static_cast<double>(*t) / 1000.0;
    }
    {   // Disks
        std::istringstream lines(util::readFile("/proc/diskstats").value_or(""));
        std::string        line;
        std::set<std::string> wanted;
        for (const auto& disk : state->inventory.disks) wanted.insert(disk.device);
        while (std::getline(lines, line)) {
            std::istringstream fields(line);
            unsigned           major = 0, minor = 0;
            std::string        name;
            std::uint64_t      v[11]{};
            fields >> major >> minor >> name;
            for (auto& x : v) fields >> x;
            if (!wanted.contains(name)) continue;
            auto&      previous = state->diskTimes[name];
            DiskSample s;
            s.device = name;
            if (elapsed > 0) {
                s.readBytesPerSecond  = static_cast<double>(v[2] - previous.sectorsRead) * 512.0 / elapsed;
                s.writeBytesPerSecond = static_cast<double>(v[6] - previous.sectorsWritten) * 512.0 / elapsed;
                s.busyPercent         = std::min(100.0, static_cast<double>(v[9] - previous.ioMs) / (elapsed * 10.0));
            }
            previous = {v[2], v[6], v[9]};
            out.disks.push_back(s);
        }
    }
#elif defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    if (GlobalMemoryStatusEx(&status)) {
        out.memoryAvailableBytes = status.ullAvailPhys;
        out.memoryUsedBytes      = status.ullTotalPhys - status.ullAvailPhys;
    }
    PERFORMANCE_INFORMATION performance{};
    if (GetPerformanceInfo(&performance, sizeof performance)) out.memoryCachedBytes = std::uint64_t{performance.SystemCache} * performance.PageSize;
    {   // CPU load: the whole machine, then each processor of the group this thread runs in (up to 64)
        const auto load = [&](std::size_t index, std::uint64_t idle, std::uint64_t total) {   // kernel time includes idle time
            if (state->cpuTimes.size() <= index) state->cpuTimes.resize(index + 1);
            auto&        previous = state->cpuTimes[index];
            const double dTotal   = static_cast<double>(total - previous.total);
            const double percent  = previous.total > 0 && dTotal > 0 ? std::clamp(100.0 * (dTotal - static_cast<double>(idle - previous.idle)) / dTotal, 0.0, 100.0) : 0.0;
            previous              = {idle, total};
            return percent;
        };
        const auto toInt = [](FILETIME f) { return (std::uint64_t{f.dwHighDateTime} << 32) | f.dwLowDateTime; };
        FILETIME   idleTime, kernelTime, userTime;
        if (GetSystemTimes(&idleTime, &kernelTime, &userTime)) out.cpuPercent = load(0, toInt(idleTime), toInt(kernelTime) + toInt(userTime));
        std::array<SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION, 64> processors{};
        ULONG                                                    length = 0;
        if (NtQuerySystemInformation(SystemProcessorPerformanceInformation, processors.data(), sizeof processors, &length) >= 0)
            for (std::size_t i = 0; i < length / sizeof processors[0]; ++i)
                out.corePercent.push_back(load(i + 1, static_cast<std::uint64_t>(processors[i].IdleTime.QuadPart),
                                               static_cast<std::uint64_t>(processors[i].KernelTime.QuadPart + processors[i].UserTime.QuadPart)));
    }
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof counters)) out.processResidentBytes = counters.WorkingSetSize;
    std::set<std::string> drives;   // several volumes may share a drive
    for (const auto& disk : state->inventory.disks)
        if (disk.device.starts_with("PhysicalDrive")) drives.insert(disk.device);
    for (const auto& name : drives) {   // no access right is asked for: the counters need none
        const HANDLE drive = CreateFileA(("\\\\.\\" + name).c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (drive == INVALID_HANDLE_VALUE) continue;
        DISK_PERFORMANCE disk{};
        DWORD            returned = 0;
        if (DeviceIoControl(drive, IOCTL_DISK_PERFORMANCE, nullptr, 0, &disk, sizeof disk, &returned, nullptr)) {
            const State::DiskTimes now_{static_cast<std::uint64_t>(disk.BytesRead.QuadPart), static_cast<std::uint64_t>(disk.BytesWritten.QuadPart),
                                        static_cast<std::uint64_t>(disk.IdleTime.QuadPart), static_cast<std::uint64_t>(disk.QueryTime.QuadPart)};
            auto&      previous = state->diskTimes[name];
            DiskSample s;
            s.device = name;
            if (elapsed > 0 && now_.query > previous.query && previous.query > 0) {
                s.readBytesPerSecond  = static_cast<double>(now_.read - previous.read) / elapsed;
                s.writeBytesPerSecond = static_cast<double>(now_.written - previous.written) / elapsed;
                s.busyPercent         = std::clamp(100.0 * (1.0 - static_cast<double>(now_.idle - previous.idle) / static_cast<double>(now_.query - previous.query)), 0.0, 100.0);
            }
            previous = now_;
            out.disks.push_back(s);
        }
        CloseHandle(drive);
    }
#elif defined(__APPLE__)
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) == KERN_SUCCESS) {
        const auto page          = static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
        out.memoryAvailableBytes = static_cast<std::uint64_t>(vm.free_count + vm.inactive_count + vm.purgeable_count) * page;
        out.memoryUsedBytes      = state->inventory.memory.totalBytes - out.memoryAvailableBytes;
    }
    host_cpu_load_info_data_t load{};
    mach_msg_type_number_t    loadCount = HOST_CPU_LOAD_INFO_COUNT;
    static std::uint64_t      lastBusy = 0, lastTotal = 0;
    if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, reinterpret_cast<host_info_t>(&load), &loadCount) == KERN_SUCCESS) {
        const std::uint64_t busy  = static_cast<std::uint64_t>(load.cpu_ticks[CPU_STATE_USER]) + load.cpu_ticks[CPU_STATE_SYSTEM] + load.cpu_ticks[CPU_STATE_NICE];
        const std::uint64_t total = busy + load.cpu_ticks[CPU_STATE_IDLE];
        if (lastTotal != 0 && total > lastTotal) out.cpuPercent = 100.0 * static_cast<double>(busy - lastBusy) / static_cast<double>(total - lastTotal);
        lastBusy = busy, lastTotal = total;
    }
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t      infoCount = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &infoCount) == KERN_SUCCESS) out.processResidentBytes = info.resident_size;
#endif

    // GPUs
    const bool anyNvidia = std::any_of(state->inventory.gpus.begin(), state->inventory.gpus.end(), [](const Gpu& g) { return g.vendor == "NVIDIA"; });
    if (anyNvidia && now - state->nvidiaLastQuery >= 1.0) {
        state->nvidiaCache     = queryNvidia();
        state->nvidiaLastQuery = now;
    }
    std::size_t nvidiaIndex = 0;
    for (std::size_t i = 0; i < state->inventory.gpus.size(); ++i) {
        const Gpu& gpu = state->inventory.gpus[i];
        GpuSample  s;
        s.vramTotalBytes = gpu.vramTotalBytes;
        if (gpu.vendor == "NVIDIA" && nvidiaIndex < state->nvidiaCache.size()) {
            s = state->nvidiaCache[nvidiaIndex++];
            if (s.vramTotalBytes == 0) s.vramTotalBytes = gpu.vramTotalBytes;
        }
#if defined(__linux__)
        else if (!gpu.sysfsPath.empty()) {
            const fs::path device = gpu.sysfsPath;
            if (const auto busy = util::readNumber(device / "gpu_busy_percent")) s.busyPercent = static_cast<double>(*busy);
            const auto used   = util::readNumber(device / "mem_info_vram_used");
            s.vramUsedKnown   = used.has_value();
            s.vramUsedBytes   = used.value_or(0);
            s.sharedUsedBytes = util::readNumber(device / "mem_info_gtt_used").value_or(0);
            if (i < state->gpuHwmon.size() && state->gpuHwmon[i]) {
                const auto& hwmon = *state->gpuHwmon[i];
                if (const auto t = util::readNumber(hwmon / "temp1_input")) s.temperatureC = static_cast<double>(*t) / 1000.0;
                if (const auto p = util::readNumber(hwmon / "power1_average")) s.powerWatts = static_cast<double>(*p) / 1.0e6;
                else if (const auto p2 = util::readNumber(hwmon / "power1_input")) s.powerWatts = static_cast<double>(*p2) / 1.0e6;
                const auto pwm = util::readNumber(hwmon / "pwm1");
                if (pwm) s.fanPercent = static_cast<double>(*pwm) * 100.0 / 255.0;
                if (const auto f = util::readNumber(hwmon / "freq1_input")) s.clockMHz = static_cast<double>(*f) / 1.0e6;
            }
        }
#endif
        // Asked even when the usage is known: what the driver offers this process may be less than what nothing has taken.
        if (gpu.vulkanIndex >= 0) {
            std::uint64_t used = 0, budget = 0, shared = 0;
            if (vulkanMemoryBudget(gpu.vulkanIndex, used, budget, shared)) {
                s.vramBudgetLeftBytes = budget > used ? budget - used : 0;   // may be far below the size of the heap
                if (!s.vramUsedKnown) {
                    s.vramUsedBytes   = used;
                    s.vramUsedKnown   = true;
                    s.sharedUsedBytes = shared;
                }
            }
        }
        out.gpus.push_back(s);
    }

    state->lastTime = now;
    return out;
}

// --- JSON ------------------------------------------------------------------------------------------------------------

namespace {
    Json strings(const std::vector<std::string>& values) {
        Json array = Json::array();
        for (const auto& v : values) array.push(v);
        return array;
    }
    const char* kindName(GpuKind kind) {
        switch (kind) {
        case GpuKind::discrete: return "discrete";
        case GpuKind::integrated: return "integrated";
        case GpuKind::software: return "software";
        default: return "other";
        }
    }
}   // namespace

Json toJson(const Inventory& inventory) {
    Json cpu = Json::object();
    cpu.set("name", inventory.cpu.name).set("vendor", inventory.cpu.vendor).set("architecture", inventory.cpu.architecture);
    cpu.set("physicalCores", inventory.cpu.physicalCores).set("logicalCores", inventory.cpu.logicalCores);
    cpu.set("performanceCores", inventory.cpu.performanceCores).set("l3CacheBytes", inventory.cpu.l3CacheBytes);
    cpu.set("features", strings(inventory.cpu.features));

    Json memory = Json::object();
    memory.set("totalBytes", inventory.memory.totalBytes).set("availableBytes", inventory.memory.availableBytes);
    memory.set("swapTotalBytes", inventory.memory.swapTotalBytes).set("unified", inventory.memory.unified);

    Json gpus = Json::array();
    for (const auto& g : inventory.gpus) {
        Json gpu = Json::object();
        gpu.set("name", g.name).set("vendor", g.vendor).set("kind", kindName(g.kind)).set("driver", g.driver).set("apiVersion", g.apiVersion);
        gpu.set("vramTotalBytes", g.vramTotalBytes).set("sharedTotalBytes", g.sharedTotalBytes);
        gpu.set("linkSpeedGTs", g.linkSpeedGTs).set("linkWidth", g.linkWidth).set("linkMaxSpeedGTs", g.linkMaxSpeedGTs).set("linkMaxWidth", g.linkMaxWidth);
        gpu.set("linkTheoreticalGBps", g.linkTheoreticalGBps).set("pciAddress", g.pciAddress).set("vulkanIndex", g.vulkanIndex);
        gpu.set("rootPort", g.rootPort).set("numaNode", g.numaNode);
        gpu.set("fp16", g.fp16).set("int8", g.int8).set("maxAllocationBytes", g.maxAllocationBytes);
        gpus.push(std::move(gpu));
    }
    Json disks = Json::array();
    for (const auto& d : inventory.disks) {
        Json disk = Json::object();
        disk.set("mountPoint", d.mountPoint).set("device", d.device).set("model", d.model).set("transport", d.transport).set("fileSystem", d.fileSystem);
        disk.set("rotational", d.rotational).set("totalBytes", d.totalBytes).set("freeBytes", d.freeBytes).set("holdsModelCache", d.holdsModelCache);
        disk.set("linkSpeedGTs", d.linkSpeedGTs).set("linkWidth", d.linkWidth).set("linkTheoreticalGBps", theoreticalGBps(d.linkSpeedGTs, d.linkWidth));
        disks.push(std::move(disk));
    }
    Json out = toJson(catalogue(inventory));
    out.set("hostName", inventory.hostName).set("os", inventory.os).set("kernel", inventory.kernel);
    out.set("cpu", std::move(cpu)).set("memory", std::move(memory)).set("gpus", std::move(gpus)).set("disks", std::move(disks));
    return out;
}

Json toJson(const Sample& sample) {
    Json out = Json::object();
    out.set("t", sample.timestamp).set("cpuPercent", sample.cpuPercent).set("cpuTemperatureC", sample.cpuTemperatureC);
    Json cores = Json::array();
    for (const double c : sample.corePercent) cores.push(std::round(c));
    out.set("corePercent", std::move(cores));
    out.set("memoryUsedBytes", sample.memoryUsedBytes).set("memoryAvailableBytes", sample.memoryAvailableBytes);
    out.set("memoryCachedBytes", sample.memoryCachedBytes).set("swapUsedBytes", sample.swapUsedBytes).set("processResidentBytes", sample.processResidentBytes);
    Json gpus = Json::array();
    for (const auto& g : sample.gpus) {
        Json gpu = Json::object();
        gpu.set("busyPercent", g.busyPercent).set("vramUsedBytes", g.vramUsedBytes).set("vramTotalBytes", g.vramTotalBytes);
        gpu.set("sharedUsedBytes", g.sharedUsedBytes).set("temperatureC", g.temperatureC).set("powerWatts", g.powerWatts);
        gpu.set("fanPercent", g.fanPercent).set("clockMHz", g.clockMHz);
        gpus.push(std::move(gpu));
    }
    out.set("gpus", std::move(gpus));
    Json disks = Json::array();
    for (const auto& d : sample.disks) {
        Json disk = Json::object();
        disk.set("device", d.device).set("readBytesPerSecond", d.readBytesPerSecond).set("writeBytesPerSecond", d.writeBytesPerSecond).set("busyPercent", d.busyPercent);
        disks.push(std::move(disk));
    }
    out.set("disks", std::move(disks));
    return out;
}

Json toJson(const MemoryBench& bench) {
    return Json::object().set("copyGBps1Thread", bench.copyGBps1Thread).set("copyGBpsAllThreads", bench.copyGBpsAllThreads).set("threads", bench.threads);
}

Json toJson(const DiskBench& bench) {
    return Json::object()
        .set("path", bench.path)
        .set("direct", bench.direct)
        .set("sequentialGBps", bench.sequentialGBps)
        .set("parallelGBps", bench.parallelGBps)
        .set("randomBlockLatencyMs", bench.randomBlockLatencyMs)
        .set("error", bench.error);
}

Json toJson(const ExpertBench& bench) {
    return Json::object().set("GBps", bench.GBps).set("threads", bench.threads);
}

Json toJson(const GpuBench& bench) {
    return Json::object().set("vulkanIndex", bench.vulkanIndex).set("uploadGBps", bench.uploadGBps).set("downloadGBps", bench.downloadGBps).set("links", toJson(bench.links)).set("error", bench.error);
}

std::uint64_t sharedLeft(int vulkanIndex) {
    if (vulkanIndex < 0) return UINT64_MAX;
#if defined(__linux__)
    for (const Gpu& gpu : enumerateVulkan()) {
        if (gpu.vulkanIndex != vulkanIndex || gpu.pciAddress.empty()) continue;
        const fs::path device = fs::path("/sys/bus/pci/devices") / gpu.pciAddress;   // counts every program, whatever the API
        const auto     total = util::readNumber(device / "mem_info_gtt_total"), used = util::readNumber(device / "mem_info_gtt_used");
        if (total && used) return sharedRoom(*total, *used);
    }
#endif
    std::uint64_t deviceUsed = 0, deviceTotal = 0, used = 0, budget = 0;
    if (!vulkanMemoryBudget(vulkanIndex, deviceUsed, deviceTotal, used, &budget) || budget == UINT64_MAX) return UINT64_MAX;
    return budget == 0 ? 0 : sharedRoom(budget, used);   // a budget of nothing is known: sharedRoom() would take it for no answer
}

}   // namespace lm::hw
