// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — core
// Role: One device of the CUDA driver: its memory, streams, events, and the kernels compiled for it during the build.
// Thread: one thread at a time per context | Alloc: heap
// LLM: Every function of the driver is found by name, with the headers' own types: add one to Functions, never call it directly. The context is made current before each use, since another may have been

module;
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(LOCALMIND_CUDA)
#include <cuda.h>
#endif
module lm.cuda;
import lm.streams;

namespace lm::cuda {

#if !defined(LOCALMIND_CUDA)

std::span<const unsigned> architectures() {
    return {};
}
std::unique_ptr<streams::Context> openContext(int) {
    throw std::runtime_error("LocalMind was built without CUDA");
}

#else

namespace {

    /// The kernels compiled for a generation of cards. sm_80 runs on 8.0, 8.6 and 8.9, and not on 9.0.
    struct Code {
        unsigned                       architecture;
        std::span<const std::uint64_t> words;
    };
#include "cuda_kernels.inc"

    const Code* codeFor(unsigned architecture) {
        const auto found = std::ranges::find_if(codes, [&](const Code& code) { return code.architecture / 10 == architecture / 10 && code.architecture <= architecture; });
        return found == std::end(codes) ? nullptr : &*found;
    }

    // The names of the functions, after the macros by which the headers version some of them.
#define LOCALMIND_TEXT_OF(name) #name
#define LOCALMIND_TEXT(name) LOCALMIND_TEXT_OF(name)
#define LOCALMIND_FUNCTION(name) decltype(&::name) name = nullptr;
#define LOCALMIND_FIND(name) find(LOCALMIND_TEXT(name), name);
#define LOCALMIND_CUDA_FUNCTIONS(X)                                                                                                                                                             \
    X(cuDeviceGet) X(cuDevicePrimaryCtxRetain) X(cuDevicePrimaryCtxRelease) X(cuCtxSetCurrent) X(cuMemAlloc) X(cuMemFree) X(cuMemHostAlloc) X(cuMemFreeHost) X(cuStreamCreate)                  \
    X(cuStreamDestroy) X(cuStreamWaitEvent) X(cuMemcpyAsync) X(cuMemsetD8Async) X(cuEventCreate) X(cuEventDestroy) X(cuEventRecord) X(cuEventQuery) X(cuEventSynchronize)                       \
    X(cuEventElapsedTime) X(cuModuleLoadData) X(cuModuleUnload) X(cuModuleGetFunction) X(cuLaunchKernel) X(cuGetErrorName)

    struct Functions {
        LOCALMIND_CUDA_FUNCTIONS(LOCALMIND_FUNCTION)

        Functions() { LOCALMIND_CUDA_FUNCTIONS(LOCALMIND_FIND) }

    private:
        template <class Function>
        static void find(const char* name, Function& out) {
            out = reinterpret_cast<Function>(driverFunction(name));
            if (out == nullptr) throw std::runtime_error(std::string("the NVIDIA driver has no ") + name);
        }
    };
    const Functions& functions() {
        static const Functions found;
        return found;
    }

    CUdeviceptr addressOf(const void* memory) {
        return static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(memory));
    }

    class CudaContext final : public streams::Context {
    public:
        CudaContext(const DeviceInfo& device, const Code& code) : about(device), cuda(functions()) {
            check(cuda.cuDeviceGet(&card, about.index), "cuDeviceGet");
            check(cuda.cuDevicePrimaryCtxRetain(&context, card), "cuDevicePrimaryCtxRetain");
            try {
                use();
                check(cuda.cuModuleLoadData(&module, code.words.data()), "cuModuleLoadData");
            }
            catch (...) {
                (void)cuda.cuDevicePrimaryCtxRelease(card);
                throw;
            }
        }
        ~CudaContext() override {
            if (cuda.cuCtxSetCurrent(context) == CUDA_SUCCESS) (void)cuda.cuModuleUnload(module);
            (void)cuda.cuDevicePrimaryCtxRelease(card);
        }
        CudaContext(const CudaContext&)            = delete;
        CudaContext& operator=(const CudaContext&) = delete;

        std::string     name() const override { return about.name + " (CUDA sm_" + std::to_string(about.architecture) + ")"; }
        streams::Traits traits() const override { return {.rowsPerGroup = LOCALMIND_CUDA_ROWS, .integerDot = true, .sharedMemory = false, .manyVectors = true, .mostDown = 65535, .tileRows = 8, .tileVectors = 8}; }

        void* allocate(std::uint64_t bytes) override {
            use();
            CUdeviceptr out = 0;
            return cuda.cuMemAlloc(&out, bytes) == CUDA_SUCCESS ? reinterpret_cast<void*>(static_cast<std::uintptr_t>(out)) : nullptr;
        }
        void* allocateHost(std::uint64_t bytes) override {
            use();
            void* out = nullptr;
            // The kernels take the address of the host: with 64-bit addresses, it is that of the device too.
            return cuda.cuMemHostAlloc(&out, bytes, CU_MEMHOSTALLOC_DEVICEMAP) == CUDA_SUCCESS ? out : nullptr;
        }
        void release(void* device) override {
            if (device != nullptr && cuda.cuCtxSetCurrent(context) == CUDA_SUCCESS) (void)cuda.cuMemFree(addressOf(device));
        }
        void releaseHost(void* host) override {
            if (host != nullptr && cuda.cuCtxSetCurrent(context) == CUDA_SUCCESS) (void)cuda.cuMemFreeHost(host);
        }

        streams::Stream openStream() override {
            use();
            CUstream out = nullptr;
            check(cuda.cuStreamCreate(&out, CU_STREAM_DEFAULT), "cuStreamCreate");
            return out;
        }
        void closeStream(streams::Stream stream) override {
            if (stream != nullptr && cuda.cuCtxSetCurrent(context) == CUDA_SUCCESS) (void)cuda.cuStreamDestroy(static_cast<CUstream>(stream));
        }
        void copy(streams::Stream stream, void* to, const void* from, std::uint64_t bytes) override {
            use();
            check(cuda.cuMemcpyAsync(addressOf(to), addressOf(from), bytes, static_cast<CUstream>(stream)), "cuMemcpyAsync");
        }
        void zero(streams::Stream stream, void* at, std::uint64_t bytes) override {
            use();
            check(cuda.cuMemsetD8Async(addressOf(at), 0, bytes, static_cast<CUstream>(stream)), "cuMemsetD8Async");
        }
        void follow(streams::Stream stream, streams::Event event) override {
            use();
            check(cuda.cuStreamWaitEvent(static_cast<CUstream>(stream), static_cast<CUevent>(event), 0), "cuStreamWaitEvent");
        }

        streams::Event makeEvent() override {
            use();
            CUevent out = nullptr;
            check(cuda.cuEventCreate(&out, CU_EVENT_DEFAULT), "cuEventCreate");
            return out;
        }
        void dropEvent(streams::Event event) override {
            if (event != nullptr && cuda.cuCtxSetCurrent(context) == CUDA_SUCCESS) (void)cuda.cuEventDestroy(static_cast<CUevent>(event));
        }
        void record(streams::Stream stream, streams::Event event) override {
            stamp(stream, event);
            // Windows: WDDM keeps what a stream was given until something asks for it. Asking now lets the card work while the host does.
            if (!about.driverModel.empty()) (void)over(event);
        }
        void stamp(streams::Stream stream, streams::Event event) override {
            use();
            check(cuda.cuEventRecord(static_cast<CUevent>(event), static_cast<CUstream>(stream)), "cuEventRecord");
        }
        bool over(streams::Event event) override {
            use();
            const auto result = cuda.cuEventQuery(static_cast<CUevent>(event));
            if (result == CUDA_ERROR_NOT_READY) return false;
            check(result, "cuEventQuery");
            return true;
        }
        void wait(streams::Event event) override {
            use();
            check(cuda.cuEventSynchronize(static_cast<CUevent>(event)), "cuEventSynchronize");
        }
        double secondsBetween(streams::Event earlier, streams::Event later) override {
            use();
            float milliseconds = 0;
            check(cuda.cuEventElapsedTime(&milliseconds, static_cast<CUevent>(earlier), static_cast<CUevent>(later)), "cuEventElapsedTime");
            return static_cast<double>(milliseconds) * 1e-3;
        }

        streams::Kernel kernel(const char* name) override {
            use();
            CUfunction out = nullptr;
            check(cuda.cuModuleGetFunction(&out, module, name), name);
            return out;
        }
        void launch(streams::Stream stream, streams::Kernel kernel, std::uint32_t across, std::uint32_t down, std::span<const streams::Argument> arguments) override {
            use();
            std::array<void*, 16> at{};
            if (arguments.size() > at.size()) throw std::runtime_error("too many arguments of a kernel");
            std::ranges::transform(arguments, at.begin(), [](const streams::Argument& argument) { return const_cast<void*>(argument.value); });
            check(cuda.cuLaunchKernel(static_cast<CUfunction>(kernel), across, down, 1, 64, 1, 1, 0, static_cast<CUstream>(stream), at.data(), nullptr), "cuLaunchKernel");
        }

    private:
        void use() const { check(cuda.cuCtxSetCurrent(context), "cuCtxSetCurrent"); }
        void check(CUresult result, const char* call) const {
            if (result == CUDA_SUCCESS) return;
            const char* text = nullptr;
            if (cuda.cuGetErrorName(result, &text) != CUDA_SUCCESS || text == nullptr) text = "unknown error";
            throw streams::Failure(std::string("CUDA: ") + call + ": " + text, lost(result));
        }
        /// After these the driver gives the same error to every call of the process, a new context included: only Vulkan or the CPU can go on.
        static bool lost(CUresult result) {
            constexpr std::array all{CUDA_ERROR_NO_DEVICE,          CUDA_ERROR_DEVICE_NOT_LICENSED, CUDA_ERROR_ECC_UNCORRECTABLE,     CUDA_ERROR_ILLEGAL_ADDRESS, CUDA_ERROR_LAUNCH_TIMEOUT,
                                     CUDA_ERROR_LAUNCH_FAILED,      CUDA_ERROR_CONTEXT_IS_DESTROYED, CUDA_ERROR_HARDWARE_STACK_ERROR, CUDA_ERROR_ILLEGAL_INSTRUCTION, CUDA_ERROR_MISALIGNED_ADDRESS,
                                     CUDA_ERROR_INVALID_ADDRESS_SPACE, CUDA_ERROR_INVALID_PC,       CUDA_ERROR_UNKNOWN};
            return std::ranges::find(all, result) != all.end();
        }

        DeviceInfo       about;
        const Functions& cuda;
        CUdevice         card    = 0;
        CUcontext        context = nullptr;   // that of the process for the device, counted by the driver
        CUmodule         module  = nullptr;
    };

}   // namespace

std::span<const unsigned> architectures() {
    static const auto all = [] {
        std::array<unsigned, std::size(codes)> out{};
        std::ranges::transform(codes, out.begin(), &Code::architecture);
        return out;
    }();
    return all;
}

std::unique_ptr<streams::Context> openContext(int index) {
    const Runtime& found = runtime();
    if (!found.unavailable.empty()) throw std::runtime_error(found.unavailable);
    if (index < 0 || static_cast<std::size_t>(index) >= found.devices.size()) throw std::runtime_error("no such CUDA device");
    const DeviceInfo& device = found.devices[static_cast<std::size_t>(index)];
    if (!device.unsupported.empty()) throw std::runtime_error(device.unsupported);
    const Code* const code = codeFor(device.architecture);
    if (code == nullptr) throw std::runtime_error("no CUDA kernels for sm_" + std::to_string(device.architecture));
    return std::make_unique<CudaContext>(device, *code);
}

#endif

}   // namespace lm::cuda
