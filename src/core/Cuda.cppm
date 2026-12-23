// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — core
// Role: NVIDIA devices through CUDA: the driver found at run time, the devices it shows, what it says of each pair of them, and a device opened as a context of lm.streams.
// Thread: thread-safe (the driver is opened once and kept) | Alloc: heap
// LLM: No type of the CUDA SDK appears here, and nothing links to it: a build without its headers and a machine without the driver both get a reason, never a failure to start (docs/adr/0077)

module;
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>
export module lm.cuda;
import lm.hw;
import lm.json;
import lm.streams;

export namespace lm::cuda {

struct DeviceInfo {
    int           index = -1;       // in this driver and this session
    std::string   name;
    unsigned      architecture = 0;   // ten times the compute capability: 89 for 8.9, which the compiler calls sm_89
    std::string   pciAddress;       // domain:bus:device.function, as lm.hw writes it
    std::uint64_t totalBytes = 0;
    bool          integrated = false;
    std::string   driverModel;      // Windows: "WDDM", or "TCC" for a card without a display; empty elsewhere
    std::string   unsupported;      // why LocalMind does not compute on it, in French; empty: it can
};

/// What the driver says of one card reaching the memory of another. The other way round is another Peer: the two may differ.
struct Peer {
    int         from = -1, to = -1;   // indices of the driver: `from` reads and writes the memory of `to`
    bool        direct = false;       // without a copy through the host
    int         rank = -1;            // of the link among those of the machine, 0 being the fastest; -1: not said
    std::string unavailable;          // why it is not direct, in French; empty when it is
};

struct Runtime {
    std::string             unavailable;   // why there is no driver to compute with, in French; empty when there is one
    std::string             version;       // of CUDA, the latest the driver takes: major.minor
    std::vector<DeviceInfo> devices;
    std::vector<Peer>       peers;         // each ordered pair of devices LocalMind can compute on
};

/// The oldest architecture LocalMind has kernels for (Turing): the first with products of packed bytes, and the oldest CUDA 13 compiles for.
inline constexpr unsigned oldestArchitecture = 75;
/// Why LocalMind has no kernels for an architecture, in French; empty when it has some.
std::string refusalOf(unsigned architecture);

/// True when LocalMind was built with the CUDA headers.
bool built();
/// The CUDA driver of this machine and its devices. It is not opened before the first call.
const Runtime& runtime();
/// The same with the driver of a given file, opened again at each call: for the tests of what a machine may lack.
Runtime openRuntime(const std::string& library);

/// Asks `probe` of each ordered pair of the devices LocalMind can compute on; it fills all but the indices.
std::vector<Peer> peersOf(std::span<const DeviceInfo> devices, const std::function<Peer(int from, int to)>& probe);

/// The devices as the catalogue of lm.hw takes them, so that a card also seen by Vulkan stays one accelerator.
std::vector<hw::View> views(const Runtime& runtime);
/// The device at a PCI address, or null.
const DeviceInfo* at(const Runtime& runtime, std::string_view pciAddress);

// --- Computing on a device --------------------------------------------------------------------------------------------

/// The architectures the kernels were compiled for during the build, oldest first: each serves the later cards of its generation.
std::span<const unsigned> architectures();

/// Opens a device of runtime(). Throws std::runtime_error with the reason when it cannot.
std::unique_ptr<streams::Context> openContext(int index);

// --- Copies between devices --------------------------------------------------------------------------------------------

/// A copy made from the memory of one device to that of another, and timed.
struct Copy {
    int           from = -1, to = -1;   // indices of the driver
    bool          direct = false;       // card to card, or through pinned memory of the host
    std::uint64_t bytes = 0;
    double        seconds = 0;          // median of five
    bool          exact = false;        // the bytes that arrived are those that left
    std::string   unavailable;          // why it was not made, in French
};
/// Makes the copy. `direct` is refused where the driver gives no access from one card to the other: it is never replaced by a relay.
Copy copyBetween(int from, int to, bool direct, std::uint64_t bytes);
/// Both routes in both directions between the cards LocalMind can compute on; with a single one, from its memory to its memory.
std::vector<Copy> copies(const Runtime& runtime, std::uint64_t bytes);
/// {built, unavailable, copies}: what `--cuda-copies` prints.
Json copiesReport(const Runtime& runtime, std::span<const Copy> made);

/// {built, unavailable, version, devices, peers, catalogue}: what `--cuda` prints.
Json report(const Runtime& runtime, const hw::Inventory& inventory);

}   // namespace lm::cuda

namespace lm::cuda {
/// A function of the driver runtime() opened, or null.
void* driverFunction(const char* name);
}   // namespace lm::cuda
