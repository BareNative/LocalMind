// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — core
// Role: One device of the CUDA driver: its memory, streams, events, and the kernels compiled for it during the build.
// Thread: one thread at a time per context | Alloc: heap
// LLM: Every function of the driver is found by name, with the headers' own types: add one to Functions, never call it directly. The context is made current before each use, since another may have been. Launches are held back and replayed as graphs (docs/adr/0078): whatever looks at a stream, gives it something else or gives memory back must call flush() or settle() first

module;
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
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
    X(cuEventElapsedTime) X(cuModuleLoadData) X(cuModuleUnload) X(cuModuleGetFunction) X(cuLaunchKernel) X(cuGetErrorName)                         \
    X(cuGraphCreate) X(cuGraphDestroy) X(cuGraphAddKernelNode) X(cuGraphInstantiate) X(cuGraphExecDestroy) X(cuGraphExecKernelNodeSetParams) X(cuGraphLaunch)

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
            if (cuda.cuCtxSetCurrent(context) == CUDA_SUCCESS) {
                forgetGraphs();
                (void)cuda.cuModuleUnload(module);
            }
            (void)cuda.cuDevicePrimaryCtxRelease(card);
        }
        CudaContext(const CudaContext&)            = delete;
        CudaContext& operator=(const CudaContext&) = delete;

        std::string     name() const override { return about.name + " (CUDA sm_" + std::to_string(about.architecture) + ")"; }
        streams::Traits traits() const override { return {.rowsPerGroup = LOCALMIND_CUDA_ROWS, .integerDot = true, .wholeNumbers = true, .sixBitsFirst = true, .mostDown = 65535, .sharedVectors = 8, .sharedRows = 8, .sharedEncoder = true, .groupedExperts = true}; }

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
            if (device != nullptr && settle()) forgetGraphs(), (void)cuda.cuMemFree(addressOf(device));
        }
        void releaseHost(void* host) override {
            if (host != nullptr && settle()) forgetGraphs(), (void)cuda.cuMemFreeHost(host);
        }

        streams::Stream openStream() override {
            use();
            CUstream out = nullptr;
            check(cuda.cuStreamCreate(&out, CU_STREAM_DEFAULT), "cuStreamCreate");
            return out;
        }
        void closeStream(streams::Stream stream) override {
            if (stream != nullptr && settle()) forgetGraphs(), (void)cuda.cuStreamDestroy(static_cast<CUstream>(stream));
        }
        void copy(streams::Stream stream, void* to, const void* from, std::uint64_t bytes) override {
            flush();
            check(cuda.cuMemcpyAsync(addressOf(to), addressOf(from), bytes, static_cast<CUstream>(stream)), "cuMemcpyAsync");
        }
        void zero(streams::Stream stream, void* at, std::uint64_t bytes) override {
            flush();
            check(cuda.cuMemsetD8Async(addressOf(at), 0, bytes, static_cast<CUstream>(stream)), "cuMemsetD8Async");
        }
        void follow(streams::Stream stream, streams::Event event) override {
            flush();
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
            flush();
            check(cuda.cuEventRecord(static_cast<CUevent>(event), static_cast<CUstream>(stream)), "cuEventRecord");
        }
        bool over(streams::Event event) override {
            flush();
            const auto result = cuda.cuEventQuery(static_cast<CUevent>(event));
            if (result == CUDA_ERROR_NOT_READY) return false;
            check(result, "cuEventQuery");
            return true;
        }
        void wait(streams::Event event) override {
            flush();
            check(cuda.cuEventSynchronize(static_cast<CUevent>(event)), "cuEventSynchronize");
        }
        double secondsBetween(streams::Event earlier, streams::Event later) override {
            flush();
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
            if (arguments.size() > mostArguments) throw std::runtime_error("too many arguments of a kernel");
            if (held.stream != stream) flush();
            held.stream = stream;
            Launch next{static_cast<CUfunction>(kernel), across, down, static_cast<std::uint32_t>(arguments.size()), {}, {}};
            std::size_t end = 0;
            for (std::size_t i = 0; i < arguments.size(); ++i) {
                const std::size_t at = (end + arguments[i].alignment - 1) / arguments[i].alignment * arguments[i].alignment;
                end                  = at + arguments[i].size;
                if (end > sizeof(next.values)) throw std::runtime_error("too large arguments of a kernel");
                std::memcpy(next.values.data() + at, arguments[i].value, arguments[i].size);
                next.at[i] = static_cast<std::uint16_t>(at);
            }
            held.launches.push_back(next);
        }

    private:
        static constexpr std::size_t mostArguments = 16, mostGraphs = 64, fewestLaunches = 8;

        /// A launch as it was asked for, with a copy of the values of its arguments: `at` says where each is, and the bytes between them are zero.
        struct Launch {
            CUfunction                                            kernel = nullptr;
            std::uint32_t                                         across = 0, down = 0, count = 0;
            std::array<std::uint16_t, mostArguments>              at{};
            alignas(std::max_align_t) std::array<std::byte, 192>  values{};

            bool sameShape(const Launch& other) const { return kernel == other.kernel && across == other.across && down == other.down; }
        };
        struct Held {
            streams::Stream     stream = nullptr;
            std::vector<Launch> launches;
        };
        /// Launches that follow one another on a stream, and the arguments they were last replayed with. `exec` is null the first time they are seen.
        struct Graph {
            streams::Stream          stream = nullptr;
            std::vector<Launch>      launches;
            CUgraph                  graph = nullptr;
            CUgraphExec              exec  = nullptr;
            std::vector<CUgraphNode> nodes;
            std::uint64_t            used = 0;
        };

        static std::array<void*, mostArguments> pointers(Launch& launch) {
            std::array<void*, mostArguments> out{};
            for (std::size_t i = 0; i < launch.count; ++i) out[i] = launch.values.data() + launch.at[i];
            return out;
        }
        static CUDA_KERNEL_NODE_PARAMS nodeOf(const Launch& launch, void** arguments) {
            CUDA_KERNEL_NODE_PARAMS out{};
            out.func = launch.kernel;
            out.gridDimX = launch.across, out.gridDimY = launch.down, out.gridDimZ = 1;
            out.blockDimX = 64, out.blockDimY = 1, out.blockDimZ = 1;
            out.kernelParams = arguments;
            return out;
        }

        /// Gives the driver the launches held back. Everything that looks at a stream, or gives it something else, comes here first.
        void flush() {
            use();
            if (failed) {   // what was asked for since follows work that was not done: it goes with it, before the memory it names does
                held.launches.clear();
                std::rethrow_exception(std::exchange(failed, nullptr));
            }
            if (held.launches.empty()) return;
            const Held now = std::exchange(held, {});
            replayed(now);
        }
        /// The same before something is given back, where nothing may be thrown: a failure is kept for the next flush(). False: no context.
        bool settle() noexcept {
            try {
                flush();
            }
            catch (...) {
                failed = std::current_exception();
                held.launches.clear();
            }
            return cuda.cuCtxSetCurrent(context) == CUDA_SUCCESS;
        }
        void replayed(const Held& now) {
            static const char* const asked = std::getenv("LOCALMIND_CUDA_GRAPHS");   // 0: to measure what they bring
            if ((asked != nullptr && std::string_view(asked) == "0") || now.launches.size() < fewestLaunches) return launchEach(now);
            const auto known = std::ranges::find_if(graphs, [&](const Graph& graph) {
                return graph.stream == now.stream && std::ranges::equal(graph.launches, now.launches, [](const Launch& a, const Launch& b) { return a.sameShape(b); });
            });
            if (known == graphs.end()) {   // it may never come again: it is only remembered
                if (graphs.size() == mostGraphs) {
                    const auto oldest = std::ranges::min_element(graphs, {}, &Graph::used);
                    drop(*oldest);
                    graphs.erase(oldest);
                }
                graphs.push_back({now.stream, now.launches, nullptr, nullptr, {}, ++clock});
                return launchEach(now);
            }
            known->used = ++clock;
            if (known->exec == nullptr) build(*known);
            for (std::size_t i = 0; i < now.launches.size(); ++i) {
                if (known->launches[i].values == now.launches[i].values) continue;
                known->launches[i] = now.launches[i];
                auto       at      = pointers(known->launches[i]);
                const auto node    = nodeOf(known->launches[i], at.data());
                check(cuda.cuGraphExecKernelNodeSetParams(known->exec, known->nodes[i], &node), "cuGraphExecKernelNodeSetParams");
            }
            check(cuda.cuGraphLaunch(known->exec, static_cast<CUstream>(now.stream)), "cuGraphLaunch");
        }
        void launchEach(const Held& now) {
            for (Launch launch : now.launches) {
                auto at = pointers(launch);
                check(cuda.cuLaunchKernel(launch.kernel, launch.across, launch.down, 1, 64, 1, 1, 0, static_cast<CUstream>(now.stream), at.data(), nullptr), "cuLaunchKernel");
            }
        }
        /// Each launch follows the one before it, as in a stream.
        void build(Graph& graph) {
            check(cuda.cuGraphCreate(&graph.graph, 0), "cuGraphCreate");
            graph.nodes.resize(graph.launches.size());
            for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
                auto       at   = pointers(graph.launches[i]);
                const auto node = nodeOf(graph.launches[i], at.data());
                check(cuda.cuGraphAddKernelNode(&graph.nodes[i], graph.graph, i == 0 ? nullptr : &graph.nodes[i - 1], i == 0 ? 0 : 1, &node), "cuGraphAddKernelNode");
            }
            check(cuda.cuGraphInstantiate(&graph.exec, graph.graph, 0), "cuGraphInstantiate");
        }
        void drop(Graph& graph) {   // a replay under way ends first: the driver sees to it
            if (graph.exec != nullptr) (void)cuda.cuGraphExecDestroy(graph.exec);
            if (graph.graph != nullptr) (void)cuda.cuGraphDestroy(graph.graph);
        }
        /// A graph holds addresses: none outlives the memory it may name.
        void forgetGraphs() {
            for (auto& graph : graphs) drop(graph);
            graphs.clear();
        }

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
        Held               held;
        std::exception_ptr failed;   // of launches settle() gave the driver, not told yet
        std::vector<Graph> graphs;
        std::uint64_t      clock = 0;   // of the last use of each graph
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
