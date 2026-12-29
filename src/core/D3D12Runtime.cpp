// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — core
// Role: DXGI and Direct3D 12 opened at run time, and the adapters they show.
// Thread: thread-safe (runtime() lists them once) | Alloc: heap
// LLM: The device made to ask an adapter what it can do is released at once; openDevice() gives the one that computes. The bytes of a LUID are written in the order Vulkan gives them, or one card becomes two

module;
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#if defined(LOCALMIND_D3D12)
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#endif
module lm.d3d12;
import lm.hw;
import lm.json;

namespace lm::d3d12 {

namespace {

    std::string modelName(unsigned shaderModel) {
        return std::to_string(shaderModel >> 4) + "." + std::to_string(shaderModel & 0x0f);
    }

}   // namespace

std::string refusalOf(unsigned shaderModel, unsigned bindingTier) {
    if (shaderModel == 0) return "le pilote ne dit pas quel modèle de shader il prend en charge";
    if (shaderModel < oldestShaderModel) return "le pilote s'arrête au modèle de shader " + modelName(shaderModel) + " (il faut au moins " + modelName(oldestShaderModel) + ")";
    if (bindingTier < lowestBindingTier) return "la carte a les liaisons de ressources de niveau " + std::to_string(bindingTier) + " (il faut le niveau " + std::to_string(lowestBindingTier) + ")";
    return {};
}

bool isSoftware(bool flagged, std::uint32_t vendorId, std::uint32_t deviceId) {
    return flagged || (vendorId == 0x1414 && deviceId == 0x8c);   // Microsoft Basic Render Driver
}

#if !defined(LOCALMIND_D3D12)

bool built() {
    return false;
}
Runtime openRuntime(const std::string&, const std::string&) {
    return {.unavailable = "LocalMind a été construit sans Direct3D 12", .devices = {}};
}
const Runtime& runtime() {
    static const Runtime none = openRuntime({}, {});
    return none;
}

#else

namespace {

    using Microsoft::WRL::ComPtr;

    /// A library of the system alone: a copy left beside the executable is not taken for it. Never closed, as drivers keep threads in it.
    HMODULE openLibrary(const std::string& name) {
        return LoadLibraryExA(name.c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    template <class Function>
    Function resolve(HMODULE library, const char* name) {
        return reinterpret_cast<Function>(reinterpret_cast<void*>(GetProcAddress(library, name)));
    }

    std::string errorText(HRESULT result) {
        char text[16];
        std::snprintf(text, sizeof text, "0x%08lx", static_cast<unsigned long>(result));
        return text;
    }

    std::string utf8(const wchar_t* text) {
        const int size = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
        if (size <= 1) return {};
        std::string out(static_cast<std::size_t>(size), '\0');
        WideCharToMultiByte(CP_UTF8, 0, text, -1, out.data(), size, nullptr, nullptr);
        out.pop_back();   // the terminator
        return out;
    }

    std::string hexadecimal(const LUID& luid) {
        unsigned char bytes[sizeof luid];
        std::memcpy(bytes, &luid, sizeof bytes);
        std::string out;
        for (const unsigned char b : bytes) {
            constexpr char digits[] = "0123456789abcdef";
            out += digits[b >> 4];
            out += digits[b & 0x0f];
        }
        return out;
    }

    std::string driverVersion(IDXGIAdapter1& adapter) {
        LARGE_INTEGER version{};
        if (FAILED(adapter.CheckInterfaceSupport(__uuidof(IDXGIDevice), &version))) return {};
        const auto low = static_cast<unsigned long>(version.LowPart), high = static_cast<unsigned long>(version.HighPart);
        char       text[32];
        std::snprintf(text, sizeof text, "%lu.%lu.%lu.%lu", high >> 16, high & 0xffff, low >> 16, low & 0xffff);
        return text;
    }

    /// The highest shader model: a runtime refuses a value it does not know, so they are tried from the latest.
    unsigned highestShaderModel(ID3D12Device& device) {
        for (const unsigned candidate : {0x69U, 0x68U, 0x67U, 0x66U, 0x65U, 0x64U, 0x63U, 0x62U, 0x61U, 0x60U, 0x51U}) {
            D3D12_FEATURE_DATA_SHADER_MODEL model{static_cast<D3D_SHADER_MODEL>(candidate)};
            if (SUCCEEDED(device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof model))) return static_cast<unsigned>(model.HighestShaderModel);
        }
        return 0;
    }

    Budget budgetOf(IDXGIAdapter3* adapter, UINT node, DXGI_MEMORY_SEGMENT_GROUP segment) {
        DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
        if (adapter == nullptr || FAILED(adapter->QueryVideoMemoryInfo(node, segment, &memory))) return {};
        return {memory.Budget, memory.CurrentUsage};
    }

    void describe(IDXGIAdapter1& adapter, int position, PFN_D3D12_CREATE_DEVICE createDevice, std::vector<DeviceInfo>& devices) {
        DeviceInfo         common;
        DXGI_ADAPTER_DESC1 description{};
        common.adapter = position;
        if (const auto result = adapter.GetDesc1(&description); FAILED(result)) {
            common.index       = static_cast<int>(devices.size());
            common.unsupported = "DXGI ne décrit pas la carte : " + errorText(result);
            devices.push_back(std::move(common));
            return;
        }
        common.name           = utf8(description.Description);
        common.vendorId       = description.VendorId;
        common.deviceId       = description.DeviceId;
        common.luid           = hexadecimal(description.AdapterLuid);
        common.dedicatedBytes = description.DedicatedVideoMemory;
        common.sharedBytes    = description.SharedSystemMemory;
        common.software       = isSoftware((description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0, description.VendorId, description.DeviceId);
        common.driverVersion  = driverVersion(adapter);

        ComPtr<ID3D12Device> device;
        const auto           made = createDevice(&adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
        if (SUCCEEDED(made)) {
            common.shaderModel = highestShaderModel(*device.Get());
            D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
            if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof options))) common.bindingTier = static_cast<unsigned>(options.ResourceBindingTier);
            D3D12_FEATURE_DATA_D3D12_OPTIONS4 types{};
            common.int16       = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &types, sizeof types)) && types.Native16BitShaderOpsSupported != FALSE;
            common.unsupported = refusalOf(common.shaderModel, common.bindingTier);
        }
        else common.unsupported = "Direct3D 12 n'ouvre pas la carte : " + errorText(made);

        ComPtr<IDXGIAdapter3> budgets;
        (void)adapter.QueryInterface(IID_PPV_ARGS(&budgets));
        const UINT nodes = device ? device->GetNodeCount() : 1;
        for (UINT node = 0; node < nodes; ++node) {
            DeviceInfo out = common;
            out.index      = static_cast<int>(devices.size());
            out.nodeMask   = std::uint32_t{1} << node;
            out.local      = budgetOf(budgets.Get(), node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL);
            out.host       = budgetOf(budgets.Get(), node, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL);
            D3D12_FEATURE_DATA_ARCHITECTURE architecture{};
            architecture.NodeIndex = node;
            out.unified = device && SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &architecture, sizeof architecture)) && architecture.UMA != FALSE;
            devices.push_back(std::move(out));
        }
    }

}   // namespace

bool built() {
    return true;
}

Runtime openRuntime(const std::string& dxgi, const std::string& d3d12) {
    Runtime       out;
    const HMODULE lister = openLibrary(dxgi), computer = openLibrary(d3d12);
    if (lister == nullptr || computer == nullptr) {
        out.unavailable = "Windows n'a pas " + (lister == nullptr ? dxgi : d3d12);
        return out;
    }
    using CreateFactory      = HRESULT(WINAPI*)(REFIID, void**);
    const auto createFactory = resolve<CreateFactory>(lister, "CreateDXGIFactory1");
    const auto createDevice  = resolve<PFN_D3D12_CREATE_DEVICE>(computer, "D3D12CreateDevice");
    if (createFactory == nullptr || createDevice == nullptr) {
        out.unavailable = (createFactory == nullptr ? dxgi : d3d12) + " n'a pas les fonctions attendues";
        return out;
    }
    ComPtr<IDXGIFactory1> factory;
    if (const auto result = createFactory(IID_PPV_ARGS(&factory)); FAILED(result)) {
        out.unavailable = "DXGI ne démarre pas : " + errorText(result);
        return out;
    }
    HRESULT listed = S_OK;
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> adapter;
        listed = factory->EnumAdapters1(i, &adapter);
        if (FAILED(listed)) break;
        describe(*adapter.Get(), static_cast<int>(i), createDevice, out.devices);
    }
    if (out.devices.empty()) out.unavailable = listed == DXGI_ERROR_NOT_FOUND ? "DXGI ne montre aucune carte" : "DXGI ne liste pas les cartes : " + errorText(listed);
    return out;
}

const Runtime& runtime() {
    static const Runtime found = openRuntime("dxgi.dll", "d3d12.dll");
    return found;
}

Opened openDevice(const DeviceInfo& info, bool debug) {
    const HMODULE lister = openLibrary("dxgi.dll"), computer = openLibrary("d3d12.dll");
    using CreateFactory      = HRESULT(WINAPI*)(REFIID, void**);
    const auto createFactory = lister == nullptr ? nullptr : resolve<CreateFactory>(lister, "CreateDXGIFactory1");
    const auto createDevice  = computer == nullptr ? nullptr : resolve<PFN_D3D12_CREATE_DEVICE>(computer, "D3D12CreateDevice");
    if (createFactory == nullptr || createDevice == nullptr) throw std::runtime_error("Windows n'a plus Direct3D 12");
    if (debug) {
        const auto                getDebug = resolve<PFN_D3D12_GET_DEBUG_INTERFACE>(computer, "D3D12GetDebugInterface");
        ComPtr<ID3D12Debug1>      layer;
        if (getDebug == nullptr || FAILED(getDebug(IID_PPV_ARGS(&layer)))) throw std::runtime_error("the debug layer of Direct3D 12 is not installed (Graphics Tools, an optional feature of Windows)");
        layer->EnableDebugLayer();
        layer->SetEnableGPUBasedValidation(TRUE);
    }
    ComPtr<IDXGIFactory1> factory;
    if (const auto result = createFactory(IID_PPV_ARGS(&factory)); FAILED(result)) throw std::runtime_error("DXGI ne démarre pas : " + errorText(result));
    ComPtr<IDXGIAdapter1> adapter;
    for (UINT i = 0; SUCCEEDED(factory->EnumAdapters1(i, &adapter)); ++i) {
        DXGI_ADAPTER_DESC1 description{};
        if (FAILED(adapter->GetDesc1(&description)) || hexadecimal(description.AdapterLuid) != info.luid) continue;
        ComPtr<ID3D12Device> device;
        if (const auto result = createDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)); FAILED(result)) throw std::runtime_error("Direct3D 12 n'ouvre pas la carte : " + errorText(result));
        ComPtr<IDXGIAdapter3> budgets;
        (void)adapter.As(&budgets);
        return {device.Detach(), budgets.Detach()};
    }
    throw std::runtime_error("Windows ne montre plus cette carte");
}

#endif

const DeviceInfo* at(const Runtime& runtime, const std::string& luid, std::uint32_t nodeMask) {
    if (luid.empty()) return nullptr;
    for (const auto& d : runtime.devices)
        if (!d.software && d.luid == luid && (d.nodeMask & nodeMask) != 0) return &d;
    return nullptr;
}

std::vector<hw::View> views(const Runtime& runtime) {
    std::vector<hw::View> out;
    for (const auto& d : runtime.devices) {
        hw::View view;
        view.api         = "d3d12";
        view.index       = d.index;
        view.name        = d.name;
        view.driver      = d.driverVersion;
        view.kind        = d.software ? hw::GpuKind::software : d.unified ? hw::GpuKind::integrated : hw::GpuKind::discrete;
        view.identity    = {{}, d.luid, d.nodeMask, {}, {}, d.vendorId, d.deviceId};
        view.localBytes  = d.dedicatedBytes;
        view.sharedBytes = d.sharedBytes;
        out.push_back(std::move(view));
    }
    return out;
}

Json report(const Runtime& runtime, const hw::Inventory& inventory) {
    const auto told    = [](const Budget& b) { return Json::object().set("budgetBytes", b.budgetBytes).set("usedBytes", b.usedBytes); };
    Json       devices = Json::array();
    for (const auto& d : runtime.devices)
        devices.push(Json::object()
                         .set("index", d.index)
                         .set("adapter", d.adapter)
                         .set("name", d.name)
                         .set("luid", d.luid)
                         .set("nodeMask", d.nodeMask)
                         .set("dedicatedBytes", d.dedicatedBytes)
                         .set("sharedBytes", d.sharedBytes)
                         .set("local", told(d.local))
                         .set("host", told(d.host))
                         .set("driverVersion", d.driverVersion)
                         .set("shaderModel", d.shaderModel == 0 ? std::string() : modelName(d.shaderModel))
                         .set("bindingTier", d.bindingTier)
                         .set("int16", d.int16)
                         .set("unified", d.unified)
                         .set("software", d.software)
                         .set("unsupported", d.unsupported));
    auto       all  = inventory.views;
    const auto seen = views(runtime);
    all.insert(all.end(), seen.begin(), seen.end());
    Json out = Json::object();
    out.set("built", built()).set("unavailable", runtime.unavailable).set("devices", std::move(devices));
    out.set("catalogue", hw::toJson(hw::catalogue(all, inventory.memory, inventory.vulkanUnavailable)));
    return out;
}

}   // namespace lm::d3d12
