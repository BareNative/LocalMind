// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — core
// Role: AMD devices through HIP: the runtime found at run time, the devices it shows, and the instruction sets LocalMind compiles its kernels for.
// Thread: thread-safe (a runtime is opened once and kept) | Alloc: heap
// LLM: No type of the HIP SDK appears here, and nothing links to it: a build without its headers and a machine without its runtime both get a reason, never a failure to start (docs/adr/0060)

module;
#include <cstdint>
#include <expected>
#include <span>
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

struct Runtime {
    std::string             unavailable;   // why there is no runtime, in French; empty when there is one
    std::string             version;       // major.minor.patch
    std::vector<DeviceInfo> devices;
};

/// True when LocalMind was built with the HIP headers.
bool built();
/// The HIP runtime of this machine and its devices. It is not opened before the first call, which takes up to a second.
const Runtime& runtime();
/// The same with the runtime of a given file, opened again at each call: for the tests of what a machine may lack.
Runtime openRuntime(const std::string& library);

/// The devices as the catalogue of lm.hw takes them, so that a card also seen by Vulkan stays one accelerator.
std::vector<hw::View> views(const Runtime& runtime);
/// The device at a PCI address, or null.
const DeviceInfo* at(const Runtime& runtime, std::string_view pciAddress);

/// {built, unavailable, version, devices, accelerators}: what `--hip` prints.
Json report(const Runtime& runtime, const hw::Inventory& inventory);

}   // namespace lm::hip
