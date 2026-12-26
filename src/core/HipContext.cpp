// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — core
// Role: One device of the HIP runtime: its memory, streams, events, and the kernels hiprtc compiles for it.
// Thread: one thread at a time per context; compile() is thread-safe | Alloc: heap-init (the code of the kernels is kept)
// LLM: Every function of the runtime is found by name, with the headers' own types: add one to Functions, never call it directly. The device is made current before each use, since another context may have changed it

module;
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#if defined(LOCALMIND_HIP)
#include <dlfcn.h>
#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>
#endif
module lm.hip;
import lm.streams;

namespace lm::hip {

#if !defined(LOCALMIND_HIP)

std::string_view kernelSource() {
    return {};
}
std::expected<std::string, std::string> compile(std::string_view) {
    return std::unexpected("LocalMind was built without HIP");
}
std::unique_ptr<streams::Context> openContext(int) {
    throw std::runtime_error("LocalMind was built without HIP");
}

#else

namespace {

    constexpr std::uint32_t sharedVectors = 8;   // of shared.hip: twice four take less time again on RDNA 4, sixteen no less (docs/adr/0104)

    constexpr char source[] =
#include "hip_kernels.inc"
        ;

    void* opened(const char* stem) {
        const std::string name   = std::string(stem) + ".so." + std::to_string(HIP_VERSION_MAJOR);
        void* const       handle = dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) throw std::runtime_error(name + " is not installed");
        return handle;   // never closed: the runtime has threads of its own
    }
    template <class Function>
    void find(void* library, const char* name, Function& out) {
        out = reinterpret_cast<Function>(dlsym(library, name));
        if (out == nullptr) throw std::runtime_error(std::string("the HIP runtime has no ") + name);
    }

    struct Functions {
#define LOCALMIND_FUNCTION(name) decltype(&::name) name = nullptr;
#define LOCALMIND_HIP_FUNCTIONS(X)                                                                                                                                                              \
    X(hipSetDevice) X(hipFree) X(hipHostFree) X(hipStreamCreate) X(hipStreamDestroy) X(hipMemcpyAsync) X(hipMemsetAsync) X(hipStreamWaitEvent)                     \
    X(hipEventCreate) X(hipEventDestroy) X(hipEventRecord) X(hipEventQuery) X(hipEventSynchronize) X(hipEventElapsedTime) X(hipModuleLoadData) X(hipModuleUnload) X(hipModuleGetFunction)         \
    X(hipModuleLaunchKernel) X(hipGetErrorString)
        LOCALMIND_HIP_FUNCTIONS(LOCALMIND_FUNCTION)
        // The headers overload these two in C++: their C signatures are written out.
        hipError_t (*hipMalloc)(void**, std::size_t)                   = nullptr;
        hipError_t (*hipHostMalloc)(void**, std::size_t, unsigned int) = nullptr;

        Functions() {
            void* const library = opened("libamdhip64");
            find(library, "hipMalloc", hipMalloc);
            find(library, "hipHostMalloc", hipHostMalloc);
#define LOCALMIND_FIND(name) find(library, #name, name);
            LOCALMIND_HIP_FUNCTIONS(LOCALMIND_FIND)
        }
    };
    const Functions& functions() {
        static const Functions found;
        return found;
    }

    struct Compiler {
#define LOCALMIND_RTC_FUNCTIONS(X)                                                                                                                                                              \
    X(hiprtcCreateProgram) X(hiprtcCompileProgram) X(hiprtcDestroyProgram) X(hiprtcGetProgramLogSize) X(hiprtcGetProgramLog) X(hiprtcGetCodeSize) X(hiprtcGetCode) X(hiprtcGetErrorString)
        LOCALMIND_RTC_FUNCTIONS(LOCALMIND_FUNCTION)

        Compiler() {
            void* const library = opened("libhiprtc");
            LOCALMIND_RTC_FUNCTIONS(LOCALMIND_FIND)
        }
    };

    std::expected<std::string, std::string> compiled(const std::string& instructionSet) {
        const auto target = targetOf(instructionSet);
        if (!target) return std::unexpected(target.error());
        try {
            static const Compiler rtc;
            hiprtcProgram         program = nullptr;
            if (const auto result = rtc.hiprtcCreateProgram(&program, source, "localmind.hip", 0, nullptr, nullptr); result != HIPRTC_SUCCESS)
                return std::unexpected(std::string("hiprtc: ") + rtc.hiprtcGetErrorString(result));
            const std::string options[] = {"--offload-arch=" + instructionSet, "-O3", "-std=c++17", "-ffp-contract=off", "-DWAVEFRONT=" + std::to_string(target->wavefront),
                                           "-DROWS=" + std::to_string(target->rowsPerGroup) + "u", "-DSHARED_VECTORS=" + std::to_string(sharedVectors) + "u",
                                           // GFX11 and later take signed and unsigned bytes in one instruction; those before have the signed one.
                                           std::string("-DMIXED_SIGN_DOT=") + (instructionSet.starts_with("gfx11") || instructionSet.starts_with("gfx12") ? "1" : "0")};
            std::vector<const char*> given;
            for (const auto& option : options) given.push_back(option.c_str());
            const auto  result = rtc.hiprtcCompileProgram(program, static_cast<int>(given.size()), given.data());
            std::string out;
            std::size_t size = 0;
            if (result == HIPRTC_SUCCESS && rtc.hiprtcGetCodeSize(program, &size) == HIPRTC_SUCCESS) {
                out.resize(size);
                if (rtc.hiprtcGetCode(program, out.data()) != HIPRTC_SUCCESS) out.clear();
            }
            std::string log;
            if (out.empty()) {
                if (rtc.hiprtcGetProgramLogSize(program, &size) == HIPRTC_SUCCESS) log.resize(size);
                if (!log.empty() && rtc.hiprtcGetProgramLog(program, log.data()) != HIPRTC_SUCCESS) log.clear();
                log = std::string("hiprtc: ") + rtc.hiprtcGetErrorString(result) + "\n" + log.c_str();
            }
            (void)rtc.hiprtcDestroyProgram(&program);
            if (out.empty()) return std::unexpected(std::move(log));
            return out;
        }
        catch (const std::exception& error) {
            return std::unexpected(error.what());
        }
    }

    class HipContext final : public streams::Context {
    public:
        HipContext(const DeviceInfo& device, const Target& target) : about(device), shape(target), hip(functions()) {
            const auto code = compile(device.instructionSet);
            if (!code) throw std::runtime_error("the HIP kernels do not compile for " + device.instructionSet + ": " + code.error());
            use();
            check(hip.hipModuleLoadData(&module, code->data()), "hipModuleLoadData");
        }
        ~HipContext() override {
            (void)hip.hipSetDevice(about.index);
            if (module != nullptr) (void)hip.hipModuleUnload(module);
        }
        HipContext(const HipContext&)            = delete;
        HipContext& operator=(const HipContext&) = delete;

        std::string     name() const override { return about.name + " (HIP " + about.instructionSet + ")"; }
        streams::Traits traits() const override { 
            return {.rowsPerGroup = shape.rowsPerGroup, .integerDot = shape.integerDot, .sharedVectors = sharedVectors, .sharedRows = std::min(shape.rowsPerGroup, 64 / sharedVectors), .groupedExperts = true};
        }

        void* allocate(std::uint64_t bytes) override {
            use();
            void* out = nullptr;
            return hip.hipMalloc(&out, bytes) == hipSuccess ? out : nullptr;
        }
        void* allocateHost(std::uint64_t bytes) override {
            use();
            void* out = nullptr;
            // Coherent: what a kernel wrote is seen by the host once the event that follows it is over.
            return hip.hipHostMalloc(&out, bytes, hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess ? out : nullptr;
        }
        void release(void* device) override {
            if (device != nullptr) (void)hip.hipFree(device);
        }
        void releaseHost(void* host) override {
            if (host != nullptr) (void)hip.hipHostFree(host);
        }

        streams::Stream openStream() override {
            use();
            hipStream_t out = nullptr;
            check(hip.hipStreamCreate(&out), "hipStreamCreate");
            return out;
        }
        void closeStream(streams::Stream stream) override {
            if (stream != nullptr) (void)hip.hipStreamDestroy(static_cast<hipStream_t>(stream));
        }
        void copy(streams::Stream stream, void* to, const void* from, std::uint64_t bytes) override {
            use();
            check(hip.hipMemcpyAsync(to, from, bytes, hipMemcpyDefault, static_cast<hipStream_t>(stream)), "hipMemcpyAsync");
        }
        void zero(streams::Stream stream, void* at, std::uint64_t bytes) override {
            use();
            check(hip.hipMemsetAsync(at, 0, bytes, static_cast<hipStream_t>(stream)), "hipMemsetAsync");
        }
        void follow(streams::Stream stream, streams::Event event) override {
            use();
            check(hip.hipStreamWaitEvent(static_cast<hipStream_t>(stream), static_cast<hipEvent_t>(event), 0), "hipStreamWaitEvent");
        }

        streams::Event makeEvent() override {
            use();
            hipEvent_t out = nullptr;
            check(hip.hipEventCreate(&out), "hipEventCreate");
            return out;
        }
        void dropEvent(streams::Event event) override {
            if (event != nullptr) (void)hip.hipEventDestroy(static_cast<hipEvent_t>(event));
        }
        void record(streams::Stream stream, streams::Event event) override {
            use();
            check(hip.hipEventRecord(static_cast<hipEvent_t>(event), static_cast<hipStream_t>(stream)), "hipEventRecord");
        }
        bool over(streams::Event event) override {
            const auto result = hip.hipEventQuery(static_cast<hipEvent_t>(event));
            if (result == hipErrorNotReady) return false;
            check(result, "hipEventQuery");
            return true;
        }
        void   wait(streams::Event event) override { check(hip.hipEventSynchronize(static_cast<hipEvent_t>(event)), "hipEventSynchronize"); }
        double secondsBetween(streams::Event earlier, streams::Event later) override {
            float milliseconds = 0;
            check(hip.hipEventElapsedTime(&milliseconds, static_cast<hipEvent_t>(earlier), static_cast<hipEvent_t>(later)), "hipEventElapsedTime");
            return static_cast<double>(milliseconds) * 1e-3;
        }

        streams::Kernel kernel(const char* name) override {
            hipFunction_t out = nullptr;
            check(hip.hipModuleGetFunction(&out, module, name), name);
            return out;
        }
        void launch(streams::Stream stream, streams::Kernel kernel, std::uint32_t across, std::uint32_t down, std::span<const streams::Argument> arguments) override {
            use();
            std::array<void*, 16> at{};
            if (arguments.size() > at.size()) throw std::runtime_error("too many arguments of a kernel");
            std::ranges::transform(arguments, at.begin(), [](const streams::Argument& argument) { return const_cast<void*>(argument.value); });
            check(hip.hipModuleLaunchKernel(static_cast<hipFunction_t>(kernel), across, down, 1, 64, 1, 1, 0, static_cast<hipStream_t>(stream), at.data(), nullptr),
                  "hipModuleLaunchKernel");
        }

    private:
        void use() const { check(hip.hipSetDevice(about.index), "hipSetDevice"); }
        void check(hipError_t result, const char* call) const {
            if (result == hipSuccess) return;
            const bool lost = result == hipErrorNoDevice || result == hipErrorContextIsDestroyed || result == hipErrorLaunchFailure || result == hipErrorIllegalAddress || result == hipErrorUnknown;
            throw streams::Failure(std::string("HIP: ") + call + ": " + hip.hipGetErrorString(result), lost);
        }

        DeviceInfo       about;
        Target           shape;
        const Functions& hip;
        hipModule_t      module = nullptr;
    };

}   // namespace

std::string_view kernelSource() {
    return source;
}

std::expected<std::string, std::string> compile(std::string_view instructionSet) {
    static std::mutex                         guard;
    static std::map<std::string, std::string> kept;
    const std::scoped_lock                    lock(guard);
    const std::string                         name(instructionSet);
    if (const auto known = kept.find(name); known != kept.end()) return known->second;
    auto out = compiled(name);
    if (out) kept.emplace(name, *out);
    return out;
}

std::unique_ptr<streams::Context> openContext(int index) {
    const Runtime& found = runtime();
    if (!found.unavailable.empty()) throw std::runtime_error(found.unavailable);
    if (index < 0 || static_cast<std::size_t>(index) >= found.devices.size()) throw std::runtime_error("no such HIP device");
    const DeviceInfo& device = found.devices[static_cast<std::size_t>(index)];
    if (!device.unsupported.empty()) throw std::runtime_error(device.unsupported);
    return std::make_unique<HipContext>(device, *targetOf(device.instructionSet));
}

#endif

}   // namespace lm::hip
