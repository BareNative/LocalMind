// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — core
// Role: Apple GPUs through Metal: the devices of this machine, what LocalMind needs of them, and a device opened as a context of lm.streams.
// Thread: thread-safe (the devices are listed once and kept) | Alloc: heap
// LLM: No Objective-C type appears here, and every other system gets a reason instead of a device: the units that import this module build everywhere (docs/adr/0072)

module;
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
export module lm.metal;
import lm.hw;
import lm.json;
import lm.streams;

export namespace lm::metal {

struct DeviceInfo {
    int           index = -1;             // in this session
    std::string   name;
    unsigned      family = 0;             // the highest Apple family it belongs to (7: M1, 8: M2, 9: M3 and M4...); 0: none
    bool          metal4 = false;         // the Metal 4 family, which has the tensor operations
    bool          unified = false;        // the processor and the device share one memory
    std::uint64_t workingSetBytes = 0;    // what it can keep resident at once
    std::uint64_t largestBufferBytes = 0;
    std::string   unsupported;            // why LocalMind does not compute on it, in French; empty: it can
};

struct Runtime {
    std::string             unavailable;   // why there is no device, in French; empty when there is one
    std::vector<DeviceInfo> devices;
};

/// True when LocalMind was built with the Metal backend.
bool built();
/// The Metal devices of this machine, listed at the first call.
const Runtime& runtime();
/// The device LocalMind can compute on that has this name, or null: no identifier is shared with Vulkan, whose adapter has the same name.
const DeviceInfo* named(const Runtime& runtime, std::string_view name);

/// The text of the kernels; empty without the backend.
std::string_view kernelSource();
/// Opens a device of runtime() and compiles the kernels for it. Throws std::runtime_error with the reason when it cannot.
std::unique_ptr<streams::Context> openContext(int index);

/// {built, unavailable, devices}: what `--metal` prints.
Json report(const Runtime& runtime);

}   // namespace lm::metal
