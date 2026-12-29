// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — core
// Role: The HIP runtime opened at run time, its devices, and the table of the AMD targets.
// Thread: thread-safe (runtime() opens it once) | Alloc: heap
// LLM: The library must have the major version of the headers: its structures change with it. A runtime is never closed, its threads outlive a dlclose

module;
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <functional>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#if defined(LOCALMIND_HIP)
#include <dlfcn.h>
#include <hip/hip_runtime_api.h>
#endif
module lm.hip;
import lm.hw;
import lm.json;

namespace lm::hip {

namespace {

    struct Family {
        std::string_view prefix;   // of the instruction sets
        std::string_view representative;
        Target           target;
    };

    // The instruction sets of the families the ROCm runtime supports. The wavefront follows from the family: the runtime takes no
    // other (HIP "hardware features"). One row per workgroup was measured on RDNA 4 alone (docs/inference/hip.md) and is assumed
    // elsewhere. It changes no result: each row is summed in the same order. A longer prefix comes before a shorter one it starts with.
    constexpr std::array families{
        Family{"gfx908", "gfx908", {"CDNA 1", 64, 1, true}},
        Family{"gfx90a", "gfx90a", {"CDNA 2", 64, 1, true}},
        Family{"gfx94", "gfx942", {"CDNA 3", 64, 1, true}},
        Family{"gfx95", "gfx950", {"CDNA 4", 64, 1, true}},
        Family{"gfx103", "gfx1030", {"RDNA 2", 32, 1, true}},
        Family{"gfx11", "gfx1100", {"RDNA 3", 32, 1, true}},
        Family{"gfx12", "gfx1201", {"RDNA 4", 32, 1, true}},
    };
    constexpr auto representativeSets = [] {
        std::array<std::string_view, families.size()> out{};
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = families[i].representative;
        return out;
    }();

}   // namespace

std::expected<Target, std::string> targetOf(std::string_view instructionSet) {
    const std::string_view name = instructionSet.substr(0, instructionSet.find(':'));   // without its features
    for (const auto& family : families)
        if (name.starts_with(family.prefix)) return family.target;
    if (name.empty()) return std::unexpected("le runtime HIP ne donne pas son jeu d'instructions");
    return std::unexpected("LocalMind n'a pas de noyaux HIP pour " + std::string(name));
}

std::span<const std::string_view> representatives() {
    return representativeSets;
}

#if !defined(LOCALMIND_HIP)

bool built() {
    return false;
}
Runtime openRuntime(const std::string&) {
    return {.unavailable = "LocalMind a été construit sans HIP", .version = {}, .devices = {}};
}
const Runtime& runtime() {
    static const Runtime none = openRuntime({});
    return none;
}

#else

namespace {

    // The names of the functions, after the macros by which the headers version some of them.
#define LOCALMIND_TEXT_OF(name) #name
#define LOCALMIND_TEXT(name) LOCALMIND_TEXT_OF(name)

    template <class Function>
    bool resolve(void* library, const char* name, Function& out) {
        out = reinterpret_cast<Function>(dlsym(library, name));
        return out != nullptr;
    }

    /// The names of hsa_amd_link_info_type_t, which the runtime gives as a number.
    std::string linkName(std::uint32_t type) {
        constexpr std::array names{"HyperTransport", "QPI", "PCIe", "InfiniBand", "xGMI"};
        return type < names.size() ? names[type] : "type " + std::to_string(type);
    }

    std::string placeOf(const hipDeviceProp_t& p) {
        char text[32];
        std::snprintf(text, sizeof text, "%04x:%02x:%02x.0", static_cast<unsigned>(p.pciDomainID), static_cast<unsigned>(p.pciBusID), static_cast<unsigned>(p.pciDeviceID));
        return text;
    }

}   // namespace

bool built() {
    return true;
}

Runtime openRuntime(const std::string& library) {
    Runtime out;
    void*   handle = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        out.unavailable = "le runtime HIP (" + library + ") n'est pas installé";
        return out;
    }
    decltype(&hipInit)                getInit       = nullptr;
    decltype(&hipRuntimeGetVersion)   getVersion    = nullptr;
    decltype(&hipGetDeviceCount)      getCount      = nullptr;
    decltype(&hipGetDeviceProperties) getProperties = nullptr;
    decltype(&hipGetErrorString)      getError      = nullptr;
    if (!resolve(handle, "hipInit", getInit) || !resolve(handle, "hipRuntimeGetVersion", getVersion) || !resolve(handle, "hipGetDeviceCount", getCount) ||
        !resolve(handle, LOCALMIND_TEXT(hipGetDeviceProperties), getProperties) || !resolve(handle, "hipGetErrorString", getError)) {
        out.unavailable = "le runtime HIP (" + library + ") n'a pas les fonctions attendues";
        return out;
    }
    if (const auto result = getInit(0); result != hipSuccess) {
        out.unavailable = std::string("le runtime HIP ne trouve pas de carte utilisable : ") + getError(result);
        return out;
    }
    int version = 0;
    if (getVersion(&version) != hipSuccess) version = 0;
    out.version = std::to_string(version / 10'000'000) + "." + std::to_string(version / 100'000 % 100) + "." + std::to_string(version % 100'000);
    if (version / 10'000'000 != HIP_VERSION_MAJOR) {
        out.unavailable = "le runtime HIP est en version " + out.version + ", LocalMind attend la version " + std::to_string(HIP_VERSION_MAJOR);
        return out;
    }
    int count = 0;
    if (const auto result = getCount(&count); result != hipSuccess || count == 0) {
        out.unavailable = "le runtime HIP ne montre aucune carte";
        return out;
    }
    for (int i = 0; i < count; ++i) {
        DeviceInfo device;
        device.index = i;
        hipDeviceProp_t properties{};
        if (const auto result = getProperties(&properties, i); result != hipSuccess) {
            device.unsupported = std::string("le runtime HIP ne décrit pas la carte : ") + getError(result);
            out.devices.push_back(std::move(device));
            continue;
        }
        device.name              = properties.name;
        device.instructionSet    = properties.gcnArchName;
        device.pciAddress        = placeOf(properties);
        device.totalBytes        = properties.totalGlobalMem;
        device.sharedMemoryBytes = properties.sharedMemPerBlock;
        device.integrated        = properties.integrated != 0;
        if (const auto target = targetOf(device.instructionSet); !target) device.unsupported = target.error();
        else if (device.sharedMemoryBytes < std::uint64_t{target->rowsPerGroup} * 64 * sizeof(float)) device.unsupported = "sa mémoire partagée est trop petite pour les noyaux";
        out.devices.push_back(std::move(device));
    }
    // A runtime without these two still computes: it only has nothing to say of the pairs.
    decltype(&hipDeviceCanAccessPeer)       canAccess = nullptr;
    decltype(&hipExtGetLinkTypeAndHopCount) getLink   = nullptr;
    (void)resolve(handle, "hipDeviceCanAccessPeer", canAccess);
    (void)resolve(handle, "hipExtGetLinkTypeAndHopCount", getLink);
    out.peers = peersOf(out.devices, [&](int from, int to) {
        Peer          peer;
        std::uint32_t type = 0, hops = 0;
        if (getLink != nullptr && getLink(from, to, &type, &hops) == hipSuccess) peer.link = linkName(type), peer.hops = hops;
        int can = 0;
        if (canAccess == nullptr) peer.unavailable = "le runtime HIP n'a pas hipDeviceCanAccessPeer";
        else if (const auto result = canAccess(&can, from, to); result != hipSuccess) peer.unavailable = std::string("hipDeviceCanAccessPeer : ") + getError(result);
        else if (can == 0) peer.unavailable = "le runtime HIP refuse l'accès direct dans ce sens";
        peer.direct = peer.unavailable.empty();
        return peer;
    });
    return out;
}

const Runtime& runtime() {
    static const Runtime found = openRuntime("libamdhip64.so." + std::to_string(HIP_VERSION_MAJOR));
    return found;
}

#endif

std::vector<Peer> peersOf(std::span<const DeviceInfo> devices, const std::function<Peer(int from, int to)>& probe) {
    std::vector<Peer> out;
    for (const auto& from : devices)
        for (const auto& to : devices) {
            if (from.index == to.index || !from.unsupported.empty() || !to.unsupported.empty()) continue;
            Peer peer = probe(from.index, to.index);
            peer.from = from.index, peer.to = to.index;
            out.push_back(std::move(peer));
        }
    return out;
}

std::vector<hw::View> views(const Runtime& runtime) {
    std::vector<hw::View> out;
    for (const auto& d : runtime.devices) {
        hw::View view;
        view.api                 = "hip";
        view.index               = d.index;
        view.name                = d.name;
        view.driver              = "rocm";
        view.kind                = d.integrated ? hw::GpuKind::integrated : hw::GpuKind::discrete;
        view.identity.pciAddress = d.pciAddress;
        view.localBytes          = d.totalBytes;
        out.push_back(std::move(view));
    }
    return out;
}

const DeviceInfo* at(const Runtime& runtime, std::string_view pciAddress) {
    if (pciAddress.empty()) return nullptr;
    const auto found = std::ranges::find(runtime.devices, pciAddress, &DeviceInfo::pciAddress);
    return found == runtime.devices.end() ? nullptr : &*found;
}

Json report(const Runtime& runtime, const hw::Inventory& inventory) {
    Json devices = Json::array();
    for (const auto& d : runtime.devices) {
        Json device = Json::object();
        device.set("index", d.index).set("name", d.name).set("instructionSet", d.instructionSet).set("pciAddress", d.pciAddress).set("totalBytes", d.totalBytes).set("integrated", d.integrated).set("unsupported", d.unsupported);
        if (const auto target = targetOf(d.instructionSet))
            device.set("target", Json::object()
                                     .set("family", std::string(target->family))
                                     .set("wavefront", target->wavefront)
                                     .set("rowsPerGroup", target->rowsPerGroup)
                                     .set("integerDot", target->integerDot));
        devices.push(std::move(device));
    }
    Json peers = Json::array();
    for (const auto& p : runtime.peers)
        peers.push(Json::object().set("from", p.from).set("to", p.to).set("direct", p.direct).set("link", p.link).set("hops", p.hops).set("unavailable", p.unavailable));
    auto       all  = inventory.views;
    const auto seen = views(runtime);
    all.insert(all.end(), seen.begin(), seen.end());
    Json out = Json::object();
    out.set("built", built()).set("unavailable", runtime.unavailable).set("version", runtime.version).set("devices", std::move(devices)).set("peers", std::move(peers));
    out.set("catalogue", hw::toJson(hw::catalogue(all, inventory.memory, inventory.vulkanUnavailable)));
    return out;
}

}   // namespace lm::hip
