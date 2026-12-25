// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — core
// Role: Windows adapters through Direct3D 12: what DXGI lists, their memory budgets, what LocalMind needs of them, and one of them as streams.
// Thread: thread-safe (the adapters are listed once and kept; budgets are those of that moment) | Alloc: heap
// LLM: No type of the Windows SDK appears here, and nothing links to its libraries: every other system gets a reason instead of an adapter (docs/adr/0098)

module;
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
export module lm.d3d12;
import lm.hw;
import lm.json;
import lm.streams;

export namespace lm::d3d12 {

/// One memory segment of an adapter, as Windows shares it out between the programs.
struct Budget {
    std::uint64_t budgetBytes = 0;   // what this process may use now without being paged out; 0: not said
    std::uint64_t usedBytes   = 0;   // by this process
};

/// One node of an adapter: an adapter made of linked cards has several, each with its own memory.
struct DeviceInfo {
    int           index   = -1;       // in this list and this session
    int           adapter = -1;       // of DXGI, in this session
    std::string   name;
    std::uint32_t vendorId = 0, deviceId = 0;
    std::string   luid;               // 16 hexadecimal digits, as lm.hw writes it
    std::uint32_t nodeMask = 0;       // the bit of this node
    std::uint64_t dedicatedBytes = 0, sharedBytes = 0;
    Budget        local, host;        // its own memory, and that of the system it may map
    std::string   driverVersion;      // four numbers; empty: not said
    unsigned      shaderModel = 0;    // the highest, 0x66 for 6.6; 0: not said
    unsigned      bindingTier = 0;    // of the resources, 1 to 3
    bool          int16 = false;      // 16-bit types in the shaders
    bool          unified = false;    // the processor and the adapter share one memory
    bool          software = false;   // WARP, which computes on the processor
    std::string   unsupported;        // why LocalMind cannot compute on it, in French; empty: it can
};

struct Runtime {
    std::string             unavailable;   // why there is no adapter, in French; empty when there is one
    std::vector<DeviceInfo> devices;
};

/// The oldest shader model with descriptors taken from the heap by their index, which the expert arenas need (docs/adr/0098).
inline constexpr unsigned oldestShaderModel = 0x66;
/// The binding tier that such descriptors need.
inline constexpr unsigned lowestBindingTier = 3;
/// Why LocalMind cannot compute with these capabilities, in French; empty when it can.
std::string refusalOf(unsigned shaderModel, unsigned bindingTier);

/// Whether an adapter is the software one of Windows (WARP). A machine without a card lists it twice, and flags only one of the two:
/// the other is known by its identifiers.
bool isSoftware(bool flagged, std::uint32_t vendorId, std::uint32_t deviceId);

/// True when LocalMind was built with Direct3D 12.
bool built();
/// The adapters of this machine, listed at the first call.
const Runtime& runtime();
/// The same with libraries of given names, listed again at each call: for the tests of what a machine may lack.
Runtime openRuntime(const std::string& dxgi, const std::string& d3d12);

/// The adapter with that LUID and one of those nodes, as Vulkan gives them; null when there is none. The software one is never it.
const DeviceInfo* at(const Runtime& runtime, const std::string& luid, std::uint32_t nodeMask);

/// Opens an adapter of runtime(), whose kernels were compiled during the build. Throws std::runtime_error with the reason when it cannot.
/// With LOCALMIND_D3D12_DEBUG=1 the debug layer of Windows watches every call, where it is installed: what it calls an error is thrown.
std::unique_ptr<streams::Context> openContext(int index);
/// True when this build has the kernels.
bool hasKernels();

/// The adapters as the catalogue of lm.hw takes them, so that a card also seen by Vulkan stays one accelerator.
std::vector<hw::View> views(const Runtime& runtime);

/// {built, unavailable, devices, catalogue}: what `--d3d12` prints.
Json report(const Runtime& runtime, const hw::Inventory& inventory);

}   // namespace lm::d3d12

namespace lm::d3d12 {

/// What the units of this module share: an ID3D12Device and an IDXGIAdapter3 (null when there is none), each with a reference of the caller.
struct Opened {
    void* device  = nullptr;
    void* adapter = nullptr;
};
/// Opens the adapter by its LUID. `debug`: under the debug layer. Throws std::runtime_error with the reason.
Opened openDevice(const DeviceInfo& info, bool debug);

}   // namespace lm::d3d12
