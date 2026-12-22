// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — core
// Role: AMD devices through HIP: the runtime found at run time, the devices it shows, the instruction sets LocalMind compiles its kernels for, and what it asks of a device.
// Thread: thread-safe (a runtime is opened once and kept), but for a Context, used by one thread at a time | Alloc: heap
// LLM: No type of the HIP SDK appears here, and nothing links to it: a build without its headers and a machine without its runtime both get a reason, never a failure to start (docs/adr/0060)

module;
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
export module lm.hip;
import lm.hw;
import lm.json;

export namespace lm::hip {

/// How the kernels are compiled for a family of AMD processors.
struct Target {
    std::string_view family;            // "RDNA 4"
    unsigned         wavefront = 0;     // invocations of a wavefront: fixed by the family, HIP takes no other
    unsigned         rowsPerGroup = 0;  // of a matrix, that one workgroup computes: its partial sums must fit the shared memory
    bool             integerDot = false;   // packed products of int8 in one instruction (W4A8 experts)
};

/// The target of an instruction set as the runtime names it ("gfx1201", "gfx90a:sramecc+:xnack-"), or why there is none.
std::expected<Target, std::string> targetOf(std::string_view instructionSet);
/// One instruction set of each family that targetOf() knows, to compile the kernels for without the hardware.
std::span<const std::string_view> representatives();

struct DeviceInfo {
    int           index = -1;       // in this runtime and this session
    std::string   name;
    std::string   instructionSet;
    std::string   pciAddress;       // domain:bus:device.function, as lm.hw writes it
    std::uint64_t totalBytes = 0;
    std::uint64_t sharedMemoryBytes = 0;   // of a workgroup
    bool          integrated = false;
    std::string   unsupported;      // why LocalMind does not compute on it; empty: it can
};

/// What the runtime says of one card reaching the memory of another. The other way round is another Peer: the two may differ.
struct Peer {
    int         from = -1, to = -1;   // indices of the runtime: `from` reads and writes the memory of `to`
    bool        direct = false;       // without a copy through the host
    std::string link;                 // "PCIe", "xGMI"...; empty when the runtime does not say
    unsigned    hops = 0;             // 0: not said
    std::string unavailable;          // why it is not direct, in French; empty when it is
};

struct Runtime {
    std::string             unavailable;   // why there is no runtime, in French; empty when there is one
    std::string             version;       // major.minor.patch
    std::vector<DeviceInfo> devices;
    std::vector<Peer>       peers;         // each ordered pair of devices LocalMind can compute on
};

/// True when LocalMind was built with the HIP headers.
bool built();
/// The HIP runtime of this machine and its devices. It is not opened before the first call, which takes up to a second.
const Runtime& runtime();
/// The same with the runtime of a given file, opened again at each call: for the tests of what a machine may lack.
Runtime openRuntime(const std::string& library);

/// Asks `probe` of each ordered pair of the devices LocalMind can compute on; it fills all but the indices.
std::vector<Peer> peersOf(std::span<const DeviceInfo> devices, const std::function<Peer(int from, int to)>& probe);

/// The devices as the catalogue of lm.hw takes them, so that a card also seen by Vulkan stays one accelerator.
std::vector<hw::View> views(const Runtime& runtime);
/// The device at a PCI address, or null.
const DeviceInfo* at(const Runtime& runtime, std::string_view pciAddress);

// --- Computing on a device --------------------------------------------------------------------------------------------

/// What stands for a stream, an event or a kernel of the runtime, whose types stay in HipContext.cpp.
using Stream = void*;
using Event  = void*;
using Kernel = void*;

/// The error a call of the runtime gave. `lost`: the device does not come back.
struct Failure : std::runtime_error {
    Failure(const std::string& what, bool deviceLost) : std::runtime_error(what), lost(deviceLost) {}
    bool lost;
};

/// One device of the runtime and the kernels compiled for it. Every call throws Failure when the runtime refuses it.
class Context {
public:
    virtual ~Context() = default;

    virtual const DeviceInfo& device() const = 0;
    virtual const Target&     target() const = 0;

    /// Device memory, or null when there is not enough left.
    virtual void* allocate(std::uint64_t bytes) = 0;
    /// Locked host memory the device reads and writes at the same address, null when refused.
    virtual void* allocateHost(std::uint64_t bytes) = 0;
    virtual void  release(void* device)   = 0;
    virtual void  releaseHost(void* host) = 0;

    /// Work given to one stream runs in order; that of two streams runs in any order, but for follow().
    virtual Stream openStream() = 0;
    virtual void   closeStream(Stream stream) = 0;
    virtual void   copy(Stream stream, void* to, const void* from, std::uint64_t bytes) = 0;   // host or device, not waited for
    virtual void   zero(Stream stream, void* at, std::uint64_t bytes) = 0;
    /// What the stream is given next starts after the event.
    virtual void   follow(Stream stream, Event event) = 0;

    virtual Event  makeEvent() = 0;
    virtual void   dropEvent(Event event) = 0;
    virtual void   record(Stream stream, Event event) = 0;   // over once what the stream holds is
    virtual bool   over(Event event) = 0;
    virtual void   wait(Event event) = 0;
    virtual double secondsBetween(Event earlier, Event later) = 0;   // both over

    virtual Kernel kernel(const char* name) = 0;
    /// `arguments` points to each argument of the kernel, in order. Workgroups have 64 invocations.
    virtual void   launch(Stream stream, Kernel kernel, std::uint32_t across, std::uint32_t down, std::span<void* const> arguments) = 0;
};

/// The text of the kernels, and what hiprtc makes of it for an instruction set, with or without such a device: the code, or
/// the messages of the compiler. The result is kept for the life of the process.
std::string_view                      kernelSource();
std::expected<std::string, std::string> compile(std::string_view instructionSet);

/// Opens a device of runtime(). Throws std::runtime_error with the reason when it cannot.
std::unique_ptr<Context> openContext(int index);

/// {built, unavailable, version, devices, peers, catalogue}: what `--hip` prints.
Json report(const Runtime& runtime, const hw::Inventory& inventory);

}   // namespace lm::hip
