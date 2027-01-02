// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Hardware inventory, identities of the accelerators, live telemetry and throughput probes (RAM, VRAM, PCIe, SSD).
// Thread: any (values; sampling keeps its state in HardwareProbe.cpp) | Alloc: heap
// LLM: The planner places weights from what this module measures, not from datasheets (docs/adr/0003)

// The placement of the weights of a model between VRAM, RAM and SSD is decided from what this module measures, not
// from what the hardware advertises: a PCIe 4.0 x16 slot wired x4, a QLC drive or single-channel memory change the
// plan more than the name of the GPU does.
module;
#include <atomic>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>
export module lm.hw;
import lm.json;

export namespace lm::hw {

struct Cpu {
    std::string              name;
    std::string              vendor;
    std::string              architecture;   // x86_64, arm64
    unsigned                 physicalCores = 0;
    unsigned                 logicalCores  = 0;
    unsigned                 performanceCores = 0;   // Apple silicon / hybrid x86; 0 when unknown
    std::uint64_t            l3CacheBytes  = 0;
    std::vector<std::string> features;   // avx2, avx512f, avx512_vnni, fma, f16c, neon, ...
};

struct Memory {
    std::uint64_t totalBytes     = 0;
    std::uint64_t availableBytes = 0;
    std::uint64_t swapTotalBytes = 0;
    std::uint64_t swapFreeBytes  = 0;
    bool          unified        = false;   // CPU and GPU share the same memory (Apple silicon, Strix Halo)
    std::string   description;              // "4x 32 GiB DDR4 3200" when the platform tells
};

enum class GpuKind { discrete, integrated, software, other };

struct Gpu {
    std::string   name;
    std::string   vendor;          // AMD, NVIDIA, Intel, Apple
    GpuKind       kind = GpuKind::other;
    std::string   driver;
    std::string   apiVersion;      // Vulkan version of the driver
    std::uint32_t vendorId = 0, deviceId = 0;
    std::uint64_t vramTotalBytes   = 0;   // device-local memory
    std::uint64_t vramUsedBytes    = 0;
    std::uint64_t sharedTotalBytes = 0;   // host-visible memory the GPU may map (GTT, unified memory)
    std::uint64_t sharedUsedBytes  = 0;
    // PCIe link of the device as negotiated now, and the best both ends are capable of.
    double        linkSpeedGTs = 0, linkMaxSpeedGTs = 0;
    unsigned      linkWidth = 0, linkMaxWidth = 0;
    double        linkTheoreticalGBps = 0;   // after 128b/130b (or 8b/10b) encoding
    std::string   pciAddress;
    std::string   rootPort;                // PCI address of the root port it hangs from; empty when unknown
    int           numaNode = -1;           // of the memory and processors nearest to it; -1 when unknown
    std::string   sysfsPath;               // Linux: /sys/class/drm/cardN/device
    int           vulkanIndex = -1;        // index among the Vulkan physical devices, -1 when Vulkan does not see it
    std::string   uuid, luid;              // as Vulkan gives them (Identity)
    std::uint32_t nodeMask = 0;
    bool          fp16 = false, int8 = false, int16 = false;
    std::uint64_t maxAllocationBytes = 0;
    std::uint64_t maxBufferBytes     = 0;
};

/// What names an adapter, as one API tells it. Empty or zero: that API does not tell.
struct Identity {
    std::string   uuid;         // 32 hexadecimal digits, chosen by the driver
    std::string   luid;         // Windows: the locally unique identifier of the adapter, 16 hexadecimal digits
    std::uint32_t nodeMask = 0;   // the nodes of that LUID the adapter is made of
    std::string   pciAddress;   // domain:bus:device.function
    std::string   partition;    // a slice of a card with its own compute and memory; empty: the whole function
    std::uint32_t vendorId = 0, deviceId = 0;
};

/// An adapter as one API shows it. A card seen by two drivers, or by the system and by Vulkan, gives two views.
struct View {
    std::string   api;          // "vulkan", "system" (the kernel's list), "hip" (lm.hip), "cuda" (lm.cuda) or "d3d12" (lm.d3d12)
    int           index = -1;   // index in that API, which holds for this session only; -1: none
    std::string   name, driver;
    GpuKind       kind = GpuKind::other;
    Identity      identity;
    std::uint64_t localBytes = 0, sharedBytes = 0;   // device-local memory, and host memory the adapter may map
};

/// A piece of physical hardware that may compute, whatever the number of APIs that show it.
struct Accelerator {
    std::string              id;                // the same from one session to the next when `persistent`
    bool                     persistent = false;
    std::string              name;
    GpuKind                  kind = GpuKind::other;
    std::string              partition;
    std::vector<View>        views;
    std::string              domain;            // the id of the memory it computes out of
    std::vector<std::string> mayBe;             // accelerators that may be this same hardware: never used together with it
    std::string              unavailable;       // why it cannot compute; empty: it can

    /// The Vulkan index that reaches it in this session, or -1.
    int vulkanIndex() const;
};

/// A memory that accelerators allocate from. Two views of one memory never add up.
struct MemoryDomain {
    std::string   id;               // "host" for the system memory, else the id of the accelerator that owns it
    std::uint64_t totalBytes = 0;   // 0: unknown
    bool          host = false;
};

struct Catalogue {
    std::vector<Accelerator>  accelerators;
    std::vector<MemoryDomain> domains;
};

struct Disk {
    std::string   mountPoint;
    std::string   device;      // nvme2n1
    std::string   model;
    std::string   transport;   // nvme, sata, usb
    std::string   fileSystem;
    bool          rotational = false;
    bool          holdsModelCache = false;   // the volume of the hub cache: where a download goes
    std::uint64_t totalBytes = 0;
    std::uint64_t freeBytes  = 0;
    double        linkSpeedGTs = 0;   // NVMe: negotiated PCIe link
    unsigned      linkWidth    = 0;
};

struct Inventory {
    std::string       hostName;
    std::string       os;
    std::string       kernel;
    Cpu               cpu;
    Memory            memory;
    std::vector<Gpu>  gpus;
    std::vector<Disk> disks;
    /// Every adapter as each API shows it, unmerged; empty in an inventory made by hand, whose `gpus` stand for them.
    std::vector<View> views;
    std::string       vulkanUnavailable;   // why Vulkan shows no adapter; empty when it does
};

struct GpuSample {
    double        busyPercent = -1;   // -1: not available
    std::uint64_t vramUsedBytes = 0, vramTotalBytes = 0;
    std::uint64_t sharedUsedBytes = 0;
    bool          vramUsedKnown = false;   // something told how much of the device memory is taken: 0 is not "unknown"
    std::uint64_t vramBudgetLeftBytes = UINT64_MAX;   // what the budget of the driver still offers, where it was asked
    double        temperatureC = -1;
    double        powerWatts   = -1;
    double        fanPercent   = -1;
    double        clockMHz     = -1;
};

struct DiskSample {
    std::string device;
    double      readBytesPerSecond  = 0;
    double      writeBytesPerSecond = 0;
    double      busyPercent         = 0;
};

struct Sample {
    double                  timestamp = 0;   // seconds, monotonic
    double                  cpuPercent = 0;
    std::vector<double>     corePercent;
    double                  cpuTemperatureC = -1;
    std::uint64_t           memoryUsedBytes = 0, memoryAvailableBytes = 0, memoryCachedBytes = 0;
    std::uint64_t           swapUsedBytes = 0;
    std::uint64_t           processResidentBytes = 0;
    std::vector<GpuSample>  gpus;
    std::vector<DiskSample> disks;
};

/// Sorts the views of the adapters into pieces of hardware. Two views are one piece only when an identifier says so;
/// when nothing tells them apart either, both are kept and marked as possibly the same (`mayBe`).
Catalogue catalogue(std::span<const View> views, const Memory& memory, std::string_view vulkanUnavailable = {});
Catalogue catalogue(const Inventory& inventory);
/// The accelerator a saved Vulkan index (the setting "device") stands for in this session, or null.
const Accelerator* byVulkanIndex(const Catalogue& catalogue, int vulkanIndex);
const Accelerator* byId(const Catalogue& catalogue, std::string_view id);

/// Static description of the machine. Cheap enough to call at start-up (tens of milliseconds).
Inventory probe();

/// The memory of the machine: what it has, and what a process may take now without paging. Zeros when the system does not say.
struct MemoryNow {
    std::uint64_t available = 0, total = 0;
};
MemoryNow memoryNow();

/// Stateful sampler: rates are computed against the previous call.
class Sampler {
public:
    explicit Sampler(const Inventory& inventory);
    ~Sampler();
    Sampler(const Sampler&)            = delete;
    Sampler& operator=(const Sampler&) = delete;
    Sample sample();

private:
    struct State;
    State* state;
};

// --- Throughput probes ------------------------------------------------------------------------------------------

struct MemoryBench {
    double copyGBps1Thread = 0;     // large memcpy, one thread
    double copyGBpsAllThreads = 0;  // sum over all physical cores: the memory bandwidth weights are read at
    unsigned threads = 0;
};

struct DiskBench {
    std::string path;
    bool        direct = false;         // the page cache was bypassed
    double      sequentialGBps = 0;     // 1 thread, large blocks
    double      parallelGBps = 0;       // several threads, expert-sized (3 MiB) random blocks: the SSD tier workload
    double      randomBlockLatencyMs = 0;
    std::string error;
};

/// What the processor computes of the routed experts of Mistral 5: the float products of the engine (lm.kernels) on
/// weights of the size of its experts, on all the threads of the engine. A missed expert costs this, and it is well below
/// what the memory could deliver.
struct ExpertBench {
    double   GBps = 0;   // weight bytes computed per second
    unsigned threads = 0;
};

// --- Links between memory domains, implemented in Links.cpp -------------------------------------------------------

/// What runs beside a measured transfer: nothing, the threads of the processor moving memory as computing experts does,
/// products on the adapter itself, reads from the model storage, or transfers the other way.
enum class LinkLoad { idle, compute, deviceCompute, storage, reverse };
const char* name(LinkLoad load);

struct LinkPoint {
    std::uint64_t bytes = 0;
    double        p50Us = 0, p95Us = 0;   // microseconds from the submission to the end of the transfer
};
/// The percentiles of the times measured for one size.
LinkPoint linkPoint(std::uint64_t bytes, std::vector<double> microseconds);

/// One direction between two memory domains of the catalogue ("host", or the one of an accelerator).
struct DirectedLink {
    std::string            from, to;
    LinkLoad               load = LinkLoad::idle;
    std::vector<LinkPoint> points;             // by increasing size
    bool                   verified = false;   // a data pattern sent this way was read back as it was
};

struct Route {
    bool        known    = false;
    bool        verified = false;
    std::string via;                 // "host" when the data is staged there, empty for a direct link
    double      p50Us = 0, p95Us = 0;   // of a relayed route, the sums of the two legs
};
/// How `bytes` go from a domain to another under a load: the measured link, else through the host when both legs are
/// measured, else unknown.
Route route(const std::vector<DirectedLink>& links, std::string_view from, std::string_view to, std::uint64_t bytes, LinkLoad load = LinkLoad::idle);

/// Whether two adapters hang from the same root port, and so share what goes to the host; false when either is unknown.
bool shareRootPort(const Gpu& a, const Gpu& b);

/// The form results are saved in, shared with the measurements of expert delivery (#174).
Json toJson(const std::vector<DirectedLink>& links);

struct GpuBench {
    int                       vulkanIndex = -1;
    double                    uploadGBps = 0;     // host -> device: what a missed expert costs on the PCIe link
    double                    downloadGBps = 0;
    std::vector<DirectedLink> links;              // from and to are "host" and "" (the adapter): the caller names its domain
    std::string               error;
};

/// A load to measure the links beside: `run` works until `stop` is set, sets `ready` once all of it is at work, and says
/// whether it then did so all that time. Nothing is measured before it is ready, and what was measured beside a load that
/// gave up is not kept.
struct BackgroundLoad {
    LinkLoad                                           load = LinkLoad::compute;
    std::function<bool(const std::atomic<bool>& stop, std::atomic<bool>& ready)> run;
};

using Progress = std::function<void(double fraction, const std::string& stage)>;

MemoryBench benchMemory(const Inventory& inventory, const Progress& progress = {});
ExpertBench benchExperts(const Progress& progress = {});
/// Reads `bytes` of the file at `path` (a model shard, typically); creates a scratch file there when it is a directory.
DiskBench   benchDisk(const std::string& path, std::uint64_t bytes = std::uint64_t{2} << 30, const Progress& progress = {});
/// The transfers both ways, by size, idle, against reverse traffic where the adapter has a second queue, and beside each
/// load given.
GpuBench    benchGpuTransfer(int vulkanIndex, const Progress& progress = {}, const std::vector<BackgroundLoad>& beside = {});
/// The loads of this machine: the processor's threads at work, and reads of `file` when there is one.
std::vector<BackgroundLoad> backgroundLoads(const Inventory& inventory, const std::string& file);

// --- GPU enumeration (Vulkan), implemented in Gpu.cpp ---------------------------------------------------------------

/// Adapters as Vulkan sees them; empty when LocalMind is built without Vulkan or no loader is installed.
std::vector<Gpu> enumerateVulkan();
/// Why Vulkan shows no adapter (not built in, no loader, no driver); empty when it shows some.
std::string vulkanUnavailable();
/// Fills the memory budget (used / total) of the adapter from VK_EXT_memory_budget; false when not available. `sharedBudget`: UINT64_MAX
/// when all its memory is local to it.
bool vulkanMemoryBudget(int vulkanIndex, std::uint64_t& deviceUsed, std::uint64_t& deviceBudget, std::uint64_t& sharedUsed, std::uint64_t* sharedBudget = nullptr);

/// One of the physical devices of the process-wide Vulkan instance, as an opaque handle (VkPhysicalDevice); null when Vulkan is not available.
void* vulkanPhysicalDevice(int vulkanIndex);
/// The same with the instance it belongs to (VkInstance, VkPhysicalDevice), for the compute backend.
struct VulkanAdapter {
    void* instance = nullptr;
    void* device   = nullptr;
};
/// `copyEngines`: as an instance that shows the engines hidesCopyEngines() tells of, where there are any.
VulkanAdapter vulkanAdapter(int vulkanIndex, bool copyEngines = false);
/// Whether the driver keeps to itself the engines of this card that only copy, and shows them when asked: RADV, for which it is an experiment
/// (docs/adr/0134). Found by asking it, in showHiddenCopyEngines(): false before.
bool hidesCopyEngines(int vulkanIndex);
/// Asks the drivers for what they hide. It changes the environment for the time of the question: only before the program has a second thread.
void showHiddenCopyEngines();

// --- Upload routes (measured, implemented in UploadRoutes.cpp) ----------------------------------------------------

/// How bytes of an arena of the host reach the memory of the device: copied into a staging buffer from pageable pages (the
/// path of the engine), the same from locked pages, or copied by the device from the pages imported as a buffer.
enum class UploadRoute { staged, stagedLocked, imported };
struct UploadTiming {
    UploadRoute route = UploadRoute::staged;
    bool        available = false;
    std::string reason;   // why it is not
    double      setupSeconds = 0;   // to lock or to import the arena, once
    double      p50Seconds = 0, p95Seconds = 0;   // of one transfer, the copy into the staging buffer included
    bool        exact = false;   // the device received the bytes of the arena
};
/// The three routes for transfers of `bytes`; empty when built without Vulkan.
std::vector<UploadTiming> measureUploadRoutes(int vulkanIndex, std::uint64_t bytes, unsigned repeats = 32);

// --- Device memory: what may be taken now -------------------------------------------------------------------------

/// What is taken of a device whose driver gives no budget: never more than this, and only what an allocation confirms.
inline constexpr std::uint64_t unknownBudgetBound = std::uint64_t{8} << 30;

struct Reservation {
    std::uint64_t bytes    = 0;
    unsigned      attempts = 0;
};
/// Takes up to `wanted` bytes in pieces of at most `chunk`: `grow(n)` keeps n more bytes, or refuses. A refused piece is
/// halved, never below `smallest`, so the number of attempts is bounded.
Reservation reserveUpTo(std::uint64_t wanted, std::uint64_t chunk, std::uint64_t smallest, const std::function<bool(std::uint64_t)>& grow);

struct DeviceBudget {
    std::uint64_t bytes    = 0;
    bool          measured = false;   // the driver told; otherwise what a reservation obtained, within unknownBudgetBound
};
/// The device-local memory of the adapter that may be allocated now. Without VK_EXT_memory_budget the figure is unknown:
/// memory is allocated up to `bound` to find out, and given back.
DeviceBudget deviceBudget(int vulkanIndex, std::uint64_t bound = unknownBudgetBound);

/// What LocalMind may hold of the `total` bytes of host memory that the card reaches, `used` of them taken; without limit when the total is
/// unknown. All the programs share them, and the driver moves there what overflows the memory of the card: when nothing is left it refuses the
/// commands of the desktop too, whose session ends (docs/adr/0150). An eighth stays free, and 4 GiB at least.
constexpr std::uint64_t sharedRoom(std::uint64_t total, std::uint64_t used) {
    if (total == 0) return UINT64_MAX;
    const std::uint64_t taken = used + std::max(total / 8, std::uint64_t{4} << 30);
    return total > taken ? total - taken : 0;
}

/// sharedRoom() of the adapter as its driver counts now, what this process took included; without limit when nothing tells.
std::uint64_t sharedLeft(int vulkanIndex);

// --- Host memory the device reads, imported (VK_EXT_external_memory_host) or allocated by the driver, in Gpu.cpp -----

struct HostImportPoint {
    std::uint64_t bytes = 0;
    // Medians: the copy into the staging buffer and the transfer, then the transfer alone from either memory; 0: not measured. The
    // staged copy is timed while the driver holds its region and before anything is imported, which every submission would pay for.
    double        stagedMs = 0, allocatedMs = 0, importedMs = 0;
};
struct HostImport {
    int           vulkanIndex = -1;
    bool          extension   = false;
    std::uint64_t alignment   = 0;       // minImportedHostPointerAlignment: the address and the size of what is imported
    bool          imported    = false;
    bool          verified    = false;   // what the host wrote after the import is what the device copies
    std::uint64_t arenaBytes  = 0;
    double        importMs    = 0;       // of the whole region, paid once
    double        submissionMsBefore = 0, submissionMsImported = 0;   // of a 4 KiB staged copy, without and with the region
    bool          allocated            = false;   // the driver gave as much cached host memory of its own
    bool          allocatedVerified    = false;   // and the device copies what the host wrote there
    double        allocateMs           = 0;       // of the whole region, pages written once
    double        submissionMsAllocated = 0;      // as submissionMsBefore, with that region held
    std::vector<HostImportPoint> points;
    std::string                  error;
};
/// Takes `arenaBytes` of host memory as an expert arena would, allocated by the driver and then imported into the adapter, and
/// compares the copy to device memory from each with the copy through a staging buffer. The two are never held together. The import
/// borrows the memory: the region outlives the buffer and the device memory made of it.
HostImport probeHostImport(int vulkanIndex, std::uint64_t arenaBytes = std::uint64_t{256} << 20);

// --- JSON for the interface ------------------------------------------------------------------------------------------

Json toJson(const Inventory& inventory);
Json toJson(const Catalogue& catalogue);
Json toJson(const Sample& sample);
Json toJson(const MemoryBench& bench);
Json toJson(const DiskBench& bench);
Json toJson(const ExpertBench& bench);
Json toJson(const GpuBench& bench);
Json toJson(const HostImport& probe);

}   // namespace lm::hw
