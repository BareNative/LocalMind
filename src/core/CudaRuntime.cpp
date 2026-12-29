// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — core
// Role: The CUDA driver opened at run time, its devices and their pairs.
// Thread: thread-safe (runtime() opens it once) | Alloc: heap
// LLM: The headers rename some functions by macros (cuMemAlloc is cuMemAlloc_v2): a name is looked up after that, by LOCALMIND_TEXT. The driver is never closed, its threads outlive that

module;
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#if defined(LOCALMIND_CUDA)
#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <cuda.h>
#endif
module lm.cuda;
import lm.hw;
import lm.json;

namespace lm::cuda {

std::string refusalOf(unsigned architecture) {
    const std::string capability = std::to_string(architecture / 10) + "." + std::to_string(architecture % 10);
    if (architecture < oldestArchitecture) return "LocalMind n'a pas de noyaux CUDA pour les cartes de capacité " + capability + " (il faut au moins 7.5)";
    const auto compiled = architectures();
    if (built() && std::ranges::none_of(compiled, [&](unsigned each) { return each / 10 == architecture / 10 && each <= architecture; }))
        return "LocalMind a été construit avec un kit CUDA qui ne compile pas pour les cartes de capacité " + capability;
    return {};
}

#if !defined(LOCALMIND_CUDA)

bool built() {
    return false;
}
Runtime openRuntime(const std::string&) {
    return {.unavailable = "LocalMind a été construit sans CUDA", .version = {}, .devices = {}, .peers = {}};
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

    /// Windows: a library of the system alone, where the driver installs itself. A copy left beside the executable is not taken for it.
    void* openLibrary(const std::string& name) {
#if defined(_WIN32)
        return reinterpret_cast<void*>(LoadLibraryExA(name.c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
#else
        return dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
    }
    template <class Function>
    bool resolve(void* library, const char* name, Function& out) {
#if defined(_WIN32)
        out = reinterpret_cast<Function>(reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name)));
#else
        out = reinterpret_cast<Function>(dlsym(library, name));
#endif
        return out != nullptr;
    }

#if defined(_WIN32)
    constexpr const char* driverLibrary = "nvcuda.dll";
#else
    constexpr const char* driverLibrary = "libcuda.so.1";
#endif

    struct Queries {
        decltype(&::cuInit)                  init         = nullptr;
        decltype(&::cuDriverGetVersion)      version      = nullptr;
        decltype(&::cuDeviceGetCount)        count        = nullptr;
        decltype(&::cuDeviceGet)             device       = nullptr;
        decltype(&::cuDeviceGetName)         name         = nullptr;
        decltype(&::cuDeviceTotalMem)        totalMemory  = nullptr;
        decltype(&::cuDeviceGetAttribute)    attribute    = nullptr;
        decltype(&::cuGetErrorString)        errorString  = nullptr;
        // Without these two a driver still computes: it only has nothing to say of the pairs.
        decltype(&::cuDeviceCanAccessPeer)   canAccess    = nullptr;
        decltype(&::cuDeviceGetP2PAttribute) peerAttribute = nullptr;

        bool find(void* library) {
            (void)resolve(library, LOCALMIND_TEXT(cuDeviceCanAccessPeer), canAccess);
            (void)resolve(library, LOCALMIND_TEXT(cuDeviceGetP2PAttribute), peerAttribute);
            return resolve(library, LOCALMIND_TEXT(cuInit), init) && resolve(library, LOCALMIND_TEXT(cuDriverGetVersion), version) && resolve(library, LOCALMIND_TEXT(cuDeviceGetCount), count) &&
                   resolve(library, LOCALMIND_TEXT(cuDeviceGet), device) && resolve(library, LOCALMIND_TEXT(cuDeviceGetName), name) && resolve(library, LOCALMIND_TEXT(cuDeviceTotalMem), totalMemory) &&
                   resolve(library, LOCALMIND_TEXT(cuDeviceGetAttribute), attribute) && resolve(library, LOCALMIND_TEXT(cuGetErrorString), errorString);
        }
        std::string error(CUresult result) const {
            const char* text = nullptr;
            return errorString(result, &text) == CUDA_SUCCESS && text != nullptr ? text : "erreur " + std::to_string(static_cast<int>(result));
        }
    };

    DeviceInfo describe(const Queries& cuda, int index) {
        DeviceInfo out;
        out.index       = index;
        CUdevice device = 0;
        char     name[256]{};
        std::size_t bytes = 0;
        CUresult first    = cuda.device(&device, index);
        const auto also   = [&](CUresult result) { first = first == CUDA_SUCCESS ? result : first; };
        const auto ask    = [&](CUdevice_attribute what) {
            int value = 0;
            also(cuda.attribute(&value, what, device));
            return value;
        };
        if (first == CUDA_SUCCESS) {
            also(cuda.name(name, static_cast<int>(sizeof name) - 1, device));
            also(cuda.totalMemory(&bytes, device));
            out.architecture = static_cast<unsigned>(ask(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) * 10 + ask(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR));
            out.integrated   = ask(CU_DEVICE_ATTRIBUTE_INTEGRATED) != 0;
            char place[32];
            std::snprintf(place, sizeof place, "%04x:%02x:%02x.0", static_cast<unsigned>(ask(CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID)), static_cast<unsigned>(ask(CU_DEVICE_ATTRIBUTE_PCI_BUS_ID)),
                          static_cast<unsigned>(ask(CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)));
            out.pciAddress = place;
#if defined(_WIN32)
            out.driverModel = ask(CU_DEVICE_ATTRIBUTE_TCC_DRIVER) != 0 ? "TCC" : "WDDM";
#endif
        }
        out.name       = name;
        out.totalBytes = bytes;
        if (first != CUDA_SUCCESS) out.unsupported = "le pilote NVIDIA ne décrit pas la carte : " + cuda.error(first);
        else out.unsupported = refusalOf(out.architecture);
        return out;
    }

    Peer ask(const Queries& cuda, int from, int to) {
        Peer     out;
        CUdevice reader = 0, owner = 0;
        if (cuda.canAccess == nullptr) out.unavailable = "le pilote NVIDIA n'a pas cuDeviceCanAccessPeer";
        else if (cuda.device(&reader, from) != CUDA_SUCCESS || cuda.device(&owner, to) != CUDA_SUCCESS) out.unavailable = "le pilote NVIDIA ne montre plus la carte";
        else {
            int can = 0, rank = 0;
            if (const auto result = cuda.canAccess(&can, reader, owner); result != CUDA_SUCCESS) out.unavailable = "cuDeviceCanAccessPeer : " + cuda.error(result);
            else if (can == 0) out.unavailable = "le pilote NVIDIA refuse l'accès direct dans ce sens";
            if (cuda.peerAttribute != nullptr && cuda.peerAttribute(&rank, CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK, reader, owner) == CUDA_SUCCESS) out.rank = rank;
        }
        out.direct = out.unavailable.empty();
        return out;
    }

}   // namespace

bool built() {
    return true;
}

Runtime openRuntime(const std::string& library) {
    Runtime out;
    void*   handle = openLibrary(library);
    if (handle == nullptr) {
        out.unavailable = "le pilote NVIDIA (" + library + ") n'est pas installé";
        return out;
    }
    Queries cuda;
    if (!cuda.find(handle)) {
        out.unavailable = "le pilote NVIDIA (" + library + ") n'a pas les fonctions attendues";
        return out;
    }
    if (const auto result = cuda.init(0); result != CUDA_SUCCESS) {
        out.unavailable = "le pilote NVIDIA ne trouve pas de carte utilisable : " + cuda.error(result);
        return out;
    }
    int version = 0;
    if (cuda.version(&version) != CUDA_SUCCESS) version = 0;
    out.version = std::to_string(version / 1000) + "." + std::to_string(version % 1000 / 10);
    // The code of a kernel runs with any driver of the major version it was compiled with, and with those after.
    if (version / 1000 < CUDA_VERSION / 1000) {
        out.unavailable = "le pilote NVIDIA prend en charge CUDA " + out.version + ", LocalMind attend au moins la version " + std::to_string(CUDA_VERSION / 1000) + ".0 : le pilote est à mettre à jour";
        return out;
    }
    int count = 0;
    if (const auto result = cuda.count(&count); result != CUDA_SUCCESS || count == 0) {
        out.unavailable = "le pilote NVIDIA ne montre aucune carte";
        return out;
    }
    for (int i = 0; i < count; ++i) out.devices.push_back(describe(cuda, i));
    out.peers = peersOf(out.devices, [&](int from, int to) { return ask(cuda, from, to); });
    return out;
}

const Runtime& runtime() {
    static const Runtime found = openRuntime(driverLibrary);
    return found;
}

void* driverFunction(const char* name) {
    static void* const library = openLibrary(driverLibrary);
    void*              out     = nullptr;
    return library != nullptr && resolve(library, name, out) ? out : nullptr;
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
        view.api                 = "cuda";
        view.index               = d.index;
        view.name                = d.name;
        view.driver              = "nvidia";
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
    for (const auto& d : runtime.devices)
        devices.push(Json::object()
                         .set("index", d.index)
                         .set("name", d.name)
                         .set("architecture", "sm_" + std::to_string(d.architecture))
                         .set("pciAddress", d.pciAddress)
                         .set("totalBytes", d.totalBytes)
                         .set("integrated", d.integrated)
                         .set("driverModel", d.driverModel)
                         .set("unsupported", d.unsupported));
    Json peers = Json::array();
    for (const auto& p : runtime.peers) peers.push(Json::object().set("from", p.from).set("to", p.to).set("direct", p.direct).set("rank", p.rank).set("unavailable", p.unavailable));
    auto       all  = inventory.views;
    const auto seen = views(runtime);
    all.insert(all.end(), seen.begin(), seen.end());
    Json out = Json::object();
    out.set("built", built()).set("unavailable", runtime.unavailable).set("version", runtime.version).set("devices", std::move(devices)).set("peers", std::move(peers));
    out.set("catalogue", hw::toJson(hw::catalogue(all, inventory.memory, inventory.vulkanUnavailable)));
    return out;
}

}   // namespace lm::cuda
