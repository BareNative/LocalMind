// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — core
// Role: The Metal devices of this machine, and one of them as streams: its memory, queues, events, and the kernels Metal compiles for it.
// Thread: one thread at a time per context; runtime() is thread-safe | Alloc: heap-init (buffers at load, one command buffer per submission)
// LLM: Metal is spoken to through the Objective-C runtime, from C++: every object got from an alloc, a new or a copy is owned by an Object, every other one lives in the Pool of the call. A device address is a GPU address with its top bit set, so that it is never taken for one of the host; only the kernels see it without that bit (docs/adr/0072)

module;
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#if defined(LOCALMIND_METAL)
#include <objc/message.h>
#include <objc/runtime.h>
#endif
module lm.metal;
import lm.streams;

namespace lm::metal {

const DeviceInfo* named(const Runtime& runtime, std::string_view name) {
    const auto found = std::ranges::find_if(runtime.devices, [&](const DeviceInfo& d) { return d.unsupported.empty() && d.name == name; });
    return found == runtime.devices.end() ? nullptr : &*found;
}

Json report(const Runtime& runtime) {
    Json devices = Json::array();
    for (const auto& d : runtime.devices)
        devices.push(Json::object()
                         .set("index", d.index)
                         .set("name", d.name)
                         .set("family", d.family)
                         .set("metal4", d.metal4)
                         .set("unified", d.unified)
                         .set("workingSetBytes", d.workingSetBytes)
                         .set("largestBufferBytes", d.largestBufferBytes)
                         .set("unsupported", d.unsupported));
    return Json::object().set("built", built()).set("unavailable", runtime.unavailable).set("devices", std::move(devices));
}

#if !defined(LOCALMIND_METAL)

bool built() {
    return false;
}
const Runtime& runtime() {
    static const Runtime none{"LocalMind a été construit sans Metal", {}};
    return none;
}
std::string_view kernelSource() {
    return {};
}
std::unique_ptr<streams::Context> openContext(int) {
    throw std::runtime_error("LocalMind was built without Metal");
}

#else

// Of the frameworks and of the Objective-C runtime, which declare them in Objective-C or not at all.
extern "C" id    MTLCreateSystemDefaultDevice();
extern "C" id    MTLCopyAllDevices();
extern "C" void* objc_autoreleasePoolPush();
extern "C" void  objc_autoreleasePoolPop(void* pool);

namespace {

    constexpr char source[] =
#include "metal_kernels.inc"
        ;

    template <class Result = id, class... Arguments>
    Result send(id object, const char* selector, Arguments... arguments) {
        return reinterpret_cast<Result (*)(id, SEL, Arguments...)>(objc_msgSend)(object, sel_registerName(selector), arguments...);
    }
    id classOf(const char* name) {
        const auto found = reinterpret_cast<id>(objc_getClass(name));
        if (found == nullptr) throw std::runtime_error(std::string("Metal: no class ") + name);
        return found;
    }

    /// Owns one reference.
    class Object {
    public:
        Object() = default;
        explicit Object(id owned) : value(owned) {}
        static Object kept(id borrowed) { return Object(send(borrowed, "retain")); }
        Object(Object&& other) noexcept : value(std::exchange(other.value, nullptr)) {}
        Object& operator=(Object&& other) noexcept {
            std::swap(value, other.value);
            return *this;
        }
        ~Object() {
            if (value != nullptr) send<void>(value, "release");
        }
        id   get() const { return value; }
        explicit operator bool() const { return value != nullptr; }

    private:
        id value = nullptr;
    };

    /// What a call is given without owning it lives until the end of the scope.
    class Pool {
    public:
        Pool() : pool(objc_autoreleasePoolPush()) {}
        ~Pool() { objc_autoreleasePoolPop(pool); }
        Pool(const Pool&)            = delete;
        Pool& operator=(const Pool&) = delete;

    private:
        void* pool;
    };

    id string(const char* text) { return send(classOf("NSString"), "stringWithUTF8String:", text); }
    std::string text(id value) {
        const char* const bytes = value == nullptr ? nullptr : send<const char*>(value, "UTF8String");
        return bytes == nullptr ? "" : bytes;
    }
    std::string messageOf(id error) { return error == nullptr ? "no reason given" : text(send(error, "localizedDescription")); }

    // The constants of the headers of Metal.
    constexpr long          familyApple1 = 1001, familyMetal3 = 5001, familyMetal4 = 5002;
    constexpr unsigned long storageShared = 0, storagePrivate = 32;   // MTLResourceOptions
    constexpr unsigned long usageReadWrite = 3;
    constexpr unsigned long languageVersion = 3UL << 16 | 2;   // 3.2, the first whose pragmas forbid the fusions
    constexpr unsigned long completed = 4, failed = 5;         // MTLCommandBufferStatus
    constexpr long          outOfMemory = 8;                   // MTLCommandBufferErrorOutOfMemory
    constexpr unsigned long atStageBoundary = 0;               // MTLCounterSamplingPointAtStageBoundary
    constexpr unsigned long doNotSample     = ~0UL;
    constexpr unsigned long samplesAtMost   = 4096;            // 32 KiB, what a sample buffer may take

    struct Size {
        unsigned long width, height, depth;
    };
    struct Range {
        unsigned long location, length;
    };

    bool belongs(id device, long family) { return send<BOOL>(device, "supportsFamily:", family); }

    /// The devices, and themselves: runtime() and openContext() number them alike.
    struct Found {
        std::vector<Object> devices;
        Runtime             runtime;

        Found() {
            const Pool pool;
            const Object all(MTLCopyAllDevices());
            const auto   count = all ? send<unsigned long>(all.get(), "count") : 0UL;
            for (unsigned long i = 0; i < count; ++i) {
                const id   device = send(all.get(), "objectAtIndex:", i);
                DeviceInfo info;
                info.index = static_cast<int>(i);
                info.name  = text(send(device, "name"));
                for (unsigned family = 1; family <= 15; ++family)
                    if (belongs(device, familyApple1 - 1 + static_cast<long>(family))) info.family = family;
                info.metal4             = belongs(device, familyMetal4);
                info.unified            = send<BOOL>(device, "hasUnifiedMemory");
                info.workingSetBytes    = send<unsigned long long>(device, "recommendedMaxWorkingSetSize");
                info.largestBufferBytes = send<unsigned long>(device, "maxBufferLength");
                if (info.family < 7) info.unsupported = "ce GPU n'est pas celui d'une puce Apple : LocalMind n'a pas de noyaux Metal pour lui";
                else if (!belongs(device, familyMetal3) || class_getInstanceMethod(object_getClass(device), sel_registerName("newResidencySetWithDescriptor:error:")) == nullptr)
                    info.unsupported = "il faut macOS 15 ou plus récent";
                runtime.devices.push_back(std::move(info));
                devices.push_back(Object::kept(device));
            }
            if (runtime.devices.empty()) runtime.unavailable = "Metal ne montre aucun GPU sur cette machine";
        }
    };
    const Found& found() {
        static const Found once;
        return once;
    }

    class MetalContext final : public streams::Context {
    public:
        MetalContext(id opened, const DeviceInfo& info) : about(info), device(Object::kept(opened)) {
            const Pool   pool;
            const Object options(send(send(classOf("MTLCompileOptions"), "alloc"), "init"));
            send<void>(options.get(), "setLanguageVersion:", languageVersion);
            send<void>(options.get(), "setMathMode:", 0L);   // safe: the order and the roundings are those written
            id        error = nullptr;
            const auto text_ = "#define ROWS " + std::to_string(rowsPerGroup) + "u\n" + source;
            library         = Object(send(device.get(), "newLibraryWithSource:options:error:", string(text_.c_str()), options.get(), &error));
            if (!library) throw std::runtime_error("the Metal kernels do not compile: " + messageOf(error));
            const Object described(send(send(classOf("MTLResidencySetDescriptor"), "alloc"), "init"));
            resident = Object(send(device.get(), "newResidencySetWithDescriptor:error:", described.get(), &error));
            if (!resident) throw std::runtime_error("Metal gives no residency set: " + messageOf(error));
            openClock();
        }
        ~MetalContext() override {
            const Pool pool;
            send<void>(resident.get(), "endResidency");
        }
        MetalContext(const MetalContext&)            = delete;
        MetalContext& operator=(const MetalContext&) = delete;

        std::string     name() const override { return about.name + " (Metal)"; }
        streams::Traits traits() const override {
            // The shapes of products.metal, whose kernels name them too.
            return {.rowsPerGroup = rowsPerGroup, .aloneRows = 8, .integerDot = true, .sharedMemory = about.unified, .wholeNumbers = true, .sharedVectors = 4, .sharedRows = 8,
                    .sharedEncoder = true, .wideVectors = 8, .wideRows = 4};
        }

        void* allocate(std::uint64_t bytes) override { return allocateAs(storagePrivate, bytes); }
        void* allocateShared(std::uint64_t bytes) override { return about.unified ? allocateAs(storageShared, bytes) : nullptr; }
        void* hostView(const void* memory) const override {
            const Pool  pool;
            const Place place = placeOf(memory);
            auto* const at    = send<std::uint8_t*>(place.buffer, "contents");   // null for private memory
            return at == nullptr ? nullptr : at + place.offset;
        }
        void* allocateHost(std::uint64_t bytes) override {
            const Pool pool;
            Buffer     buffer = make(bytes, storageShared, false);
            if (!buffer.object) return nullptr;
            void* const at = send<void*>(buffer.object.get(), "contents");
            onHost.emplace(reinterpret_cast<std::uintptr_t>(at), std::move(buffer));
            return at;
        }
        void release(void* memory) override { drop(onDevice, memory); }
        void releaseHost(void* memory) override { drop(onHost, memory); }

        std::uint64_t kernelAddress(const void* memory) const override {
            const auto at = reinterpret_cast<std::uintptr_t>(memory);
            if (at == 0) return 0;
            if ((at & deviceBit) != 0) return at & ~deviceBit;
            const Place place = placeOf(memory);
            return send<unsigned long long>(place.buffer, "gpuAddress") + place.offset;
        }

        streams::Stream openStream() override {
            const Pool pool;
            auto       lane = std::make_unique<Lane>();
            lane->queue     = Object(send(device.get(), "newCommandQueue"));
            lane->signal    = Object(send(device.get(), "newEvent"));
            if (!lane->queue || !lane->signal) throw streams::Failure("Metal: no command queue", false);
            send<void>(lane->queue.get(), "addResidencySet:", resident.get());
            return lanes.emplace_back(std::move(lane)).get();
        }
        void closeStream(streams::Stream stream) override {
            if (stream == nullptr) return;
            const Pool pool;
            if (Lane& last = lane(stream); last.buffer) {   // what it was given is done, though nobody recorded its end
                endEncoder(last);
                commit(last);
            }
            std::erase_if(lanes, [&](const auto& lane) { return lane.get() == stream; });
        }

        void copy(streams::Stream stream, void* to, const void* from, std::uint64_t bytes) override {
            if (bytes == 0) return;
            const Pool  pool;
            const Place source_ = placeOf(from, bytes), target = placeOf(to, bytes);
            send<void>(blits(lane(stream)), "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", source_.buffer, source_.offset, target.buffer, target.offset, static_cast<unsigned long>(bytes));
        }
        void zero(streams::Stream stream, void* at, std::uint64_t bytes) override {
            if (bytes == 0) return;
            const Pool  pool;
            const Place target = placeOf(at, bytes);
            send<void>(blits(lane(stream)), "fillBuffer:range:value:", target.buffer, Range{target.offset, static_cast<unsigned long>(bytes)}, static_cast<unsigned char>(0));
        }
        void follow(streams::Stream stream, streams::Event event) override {
            const Moment& moment = *static_cast<const Moment*>(event);
            if (!moment.signal) return;   // never recorded: nothing to wait for
            const Pool pool;
            Lane&      on = lane(stream);
            endEncoder(on);
            send<void>(commands(on), "encodeWaitForEvent:value:", moment.signal.get(), moment.value);
        }

        streams::Event makeEvent() override { return new Moment; }
        void           dropEvent(streams::Event event) override { delete static_cast<Moment*>(event); }
        void           record(streams::Stream stream, streams::Event event) override {
            const Pool pool;
            Lane&      on     = lane(stream);
            Moment&    moment = *static_cast<Moment*>(event);
            const id   buffer = commands(on);
            if (on.stamped != doNotSample) {   // the time is taken by a pass that does something: copyWords, of no word
                if (idle == nullptr) idle = kernel("copyWords");
                const std::uint32_t none = 0;
                const void* const   nowhere = nullptr;
                const streams::Argument nothing[] = {{&nowhere, sizeof nowhere, alignof(void*), true}, {&nowhere, sizeof nowhere, alignof(void*), true}, {&none, sizeof none, alignof(std::uint32_t), false}};
                launch(stream, idle, 1, 1, nothing);
            }
            endEncoder(on);
            send<void>(buffer, "encodeSignalEvent:value:", on.signal.get(), static_cast<unsigned long long>(++on.sent));
            moment.over   = Object::kept(buffer);
            moment.signal = Object::kept(on.signal.get());
            moment.value  = on.sent;
            commit(on);
        }
        bool over(streams::Event event) override {
            const Moment& moment = *static_cast<const Moment*>(event);
            if (!moment.over) return true;
            const Pool pool;
            const auto status = send<unsigned long>(moment.over.get(), "status");
            if (status == failed) refuse(moment.over.get());
            return status == completed;
        }
        void wait(streams::Event event) override {
            const Moment& moment = *static_cast<const Moment*>(event);
            if (!moment.over) return;
            const Pool pool;
            send<void>(moment.over.get(), "waitUntilCompleted");
            if (send<unsigned long>(moment.over.get(), "status") == failed) refuse(moment.over.get());
        }
        void stamp(streams::Stream stream, streams::Event event) override {
            Moment& moment = *static_cast<Moment*>(event);
            if (!clock) return;
            Lane& on = lane(stream);
            if (on.stamped == doNotSample) {   // with no work since the last one, both are the same moment
                if (moment.own == doNotSample && samples < samplesAtMost) moment.own = samples++;
                if (moment.own == doNotSample) return;
                const Pool pool;
                endEncoder(on);
                on.stamped = moment.own;
            }
            moment.sample = on.stamped;
        }
        double secondsBetween(streams::Event earlier, streams::Event later) override {
            const auto from = static_cast<const Moment*>(earlier)->sample, to = static_cast<const Moment*>(later)->sample;
            if (from == doNotSample || to == doNotSample) throw std::runtime_error("no time was taken");
            if (!timesRead) readTimes();
            constexpr std::uint64_t none = ~std::uint64_t{0};
            if (times[from] == none || times[to] == none || times[from] == 0 || times[to] < times[from]) throw std::runtime_error("no time was taken");
            return static_cast<double>(times[to] - times[from]) * secondsPerTick;
        }

        streams::Kernel kernel(const char* name) override {
            const Pool   pool;
            const Object function(send(library.get(), "newFunctionWithName:", string(name)));
            if (!function) throw std::runtime_error(std::string("no Metal kernel ") + name);
            id     error = nullptr;
            Object pipeline(send(device.get(), "newComputePipelineStateWithFunction:error:", function.get(), &error));
            if (!pipeline) throw std::runtime_error(std::string("the Metal kernel ") + name + ": " + messageOf(error));
            if (send<unsigned long>(pipeline.get(), "maxTotalThreadsPerThreadgroup") < 64) throw std::runtime_error(std::string("the Metal kernel ") + name + " does not take threadgroups of 64");
            return pipelines.emplace_back(std::move(pipeline)).get();
        }
        void launch(streams::Stream stream, streams::Kernel kernel, std::uint32_t across, std::uint32_t down, std::span<const streams::Argument> arguments) override {
            // The arguments as a structure of the kernel has them: in order, each at its alignment.
            alignas(8) std::array<std::byte, 256> packed{};
            std::size_t                           end = 0;
            for (const auto& argument : arguments) {
                const std::size_t at = (end + argument.alignment - 1) / argument.alignment * argument.alignment;
                end                  = at + argument.size;
                if (end > packed.size()) throw std::runtime_error("too many arguments of a kernel");
                if (argument.address) {
                    const void* pointer = nullptr;
                    std::memcpy(&pointer, argument.value, sizeof pointer);
                    const std::uint64_t address = kernelAddress(pointer);
                    std::memcpy(packed.data() + at, &address, sizeof address);
                }
                else std::memcpy(packed.data() + at, argument.value, argument.size);
            }
            const Pool pool;
            const id   encoder = dispatches(lane(stream));
            send<void>(encoder, "setComputePipelineState:", static_cast<id>(kernel));
            send<void>(encoder, "setBytes:length:atIndex:", static_cast<const void*>(packed.data()), static_cast<unsigned long>((end + 7) / 8 * 8), 0UL);
            send<void>(encoder, "dispatchThreadgroups:threadsPerThreadgroup:", Size{across, down, 1}, Size{64, 1, 1});
        }

    private:
        static constexpr std::uint64_t deviceBit    = std::uint64_t{1} << 63;
        static constexpr std::uint32_t rowsPerGroup = 32;   // 8 KiB of partial sums, of the 32 a threadgroup has

        struct Buffer {
            Object        object;
            std::uint64_t bytes = 0;
        };
        using Buffers = std::map<std::uint64_t, Buffer>;   // by the address of their first byte
        struct Place {
            id            buffer;
            unsigned long offset;
        };
        /// A stream: a queue, and the command buffer that takes work until record() sends it.
        struct Lane {
            Object        queue, signal, buffer, encoder;
            bool          blitting = false;
            std::uint64_t sent     = 0;
            std::uint64_t known    = 0;             // allocations there were when the pass started
            unsigned long stamped  = doNotSample;   // the time the next pass takes when it starts
        };
        struct Moment {
            Object        over;               // the command buffer
            Object        signal;             // that of the stream, which may be closed before the event is followed
            std::uint64_t value  = 0;
            unsigned long own = doNotSample, sample = doNotSample;
        };

        static Lane& lane(streams::Stream stream) { return *static_cast<Lane*>(stream); }

        void commit(Lane& on) {
            if (residencyChanged) {
                send<void>(resident.get(), "commit");
                residencyChanged = false;
            }
            send<void>(on.buffer.get(), "commit");
            on.buffer = Object();
            timesRead = false;
        }

        void* allocateAs(unsigned long options, std::uint64_t bytes) {
            const Pool pool;
            Buffer     buffer = make(bytes, options, true);
            if (!buffer.object) return nullptr;
            const auto at = send<unsigned long long>(buffer.object.get(), "gpuAddress") | deviceBit;
            onDevice.emplace(at, std::move(buffer));
            return reinterpret_cast<void*>(at);
        }
        Buffer make(std::uint64_t bytes, unsigned long options, bool forDevice) {
            if (bytes == 0 || bytes > about.largestBufferBytes) return {};
            // Metal gives memory beyond what the device can keep resident, and fails when it computes: refused here instead.
            if (forDevice && send<unsigned long>(device.get(), "currentAllocatedSize") + bytes > about.workingSetBytes) return {};
            Buffer out{Object(send(device.get(), "newBufferWithLength:options:", static_cast<unsigned long>(bytes), options)), bytes};
            if (out.object) {
                send<void>(resident.get(), "addAllocation:", out.object.get());
                ++allocations;
                residencyChanged = true;
            }
            return out;
        }
        void drop(Buffers& among, void* memory) {
            const auto known = among.find(reinterpret_cast<std::uintptr_t>(memory));
            if (known == among.end()) return;
            const Pool pool;
            send<void>(resident.get(), "removeAllocation:", known->second.object.get());
            residencyChanged = true;
            among.erase(known);
        }
        /// The buffer that holds those bytes; a range that leaves it is refused, which Metal would not do.
        Place placeOf(const void* memory, std::uint64_t bytes = 0) const {
            const auto     at    = reinterpret_cast<std::uintptr_t>(memory);
            const Buffers& among = (at & deviceBit) != 0 ? onDevice : onHost;
            auto           known = among.upper_bound(at);
            if (known == among.begin() || at - (--known)->first > known->second.bytes || bytes > known->second.bytes - (at - known->first)) throw std::runtime_error("an address outside the memory of the device");
            return {known->second.object.get(), static_cast<unsigned long>(at - known->first)};
        }

        id commands(Lane& on) {
            if (!on.buffer) {
                on.buffer = Object::kept(send(on.queue.get(), "commandBuffer"));
                if (!on.buffer) throw streams::Failure("Metal: no command buffer", false);
            }
            return on.buffer.get();
        }
        void endEncoder(Lane& on) {
            if (on.encoder) send<void>(on.encoder.get(), "endEncoding");
            on.encoder = Object();
        }
        /// Asks a pass for the time at which it starts, when a stamp waits for it.
        void sample(Lane& on, id pass, const char* start, const char* end) {
            if (on.stamped == doNotSample) return;
            const id attachment = send(send(pass, "sampleBufferAttachments"), "objectAtIndexedSubscript:", 0UL);
            send<void>(attachment, "setSampleBuffer:", clock.get());
            send<void>(attachment, start, on.stamped);
            send<void>(attachment, end, doNotSample);
            on.stamped = doNotSample;
        }
        /// The pass of the dispatches: each starts once the one before is over and sees what it wrote.
        id dispatches(Lane& on) {
            if (on.encoder && !on.blitting && on.known == allocations) return on.encoder.get();   // a pass is told its buffers when it starts
            endEncoder(on);
            const id pass = send(classOf("MTLComputePassDescriptor"), "computePassDescriptor");
            sample(on, pass, "setStartOfEncoderSampleIndex:", "setEndOfEncoderSampleIndex:");
            return begun(on, send(commands(on), "computeCommandEncoderWithDescriptor:", pass), false);
        }
        id blits(Lane& on) {
            if (on.encoder && on.blitting) return on.encoder.get();
            endEncoder(on);
            const id pass = send(classOf("MTLBlitPassDescriptor"), "blitPassDescriptor");
            sample(on, pass, "setStartOfEncoderSampleIndex:", "setEndOfEncoderSampleIndex:");
            return begun(on, send(commands(on), "blitCommandEncoderWithDescriptor:", pass), true);
        }
        id begun(Lane& on, id encoder, bool blitting) {
            if (encoder == nullptr) throw streams::Failure("Metal: no pass", false);
            on.encoder  = Object::kept(encoder);
            on.blitting = blitting;
            on.known    = allocations;
            // The kernels reach memory by addresses Metal does not see: this is what orders the pass after those that wrote it.
            allBuffers.clear();
            for (const Buffers* among : {&onDevice, &onHost})
                for (const auto& [at, buffer] : *among) allBuffers.push_back(buffer.object.get());
            if (!blitting) send<void>(encoder, "useResources:count:usage:", static_cast<const id*>(allBuffers.data()), static_cast<unsigned long>(allBuffers.size()), usageReadWrite);
            return encoder;
        }

        [[noreturn]] void refuse(id buffer) const {
            const id error = send(buffer, "error");
            throw streams::Failure("Metal: " + messageOf(error), error == nullptr || send<long>(error, "code") != outOfMemory);
        }

        /// The clock of the device, when it can be read between two passes.
        void openClock() {
            if (!send<BOOL>(device.get(), "supportsCounterSampling:", atStageBoundary)) return;
            const id   sets  = send(device.get(), "counterSets");
            const auto count = sets == nullptr ? 0UL : send<unsigned long>(sets, "count");
            for (unsigned long i = 0; i < count; ++i) {
                const id set = send(sets, "objectAtIndex:", i);
                if (text(send(set, "name")) != "timestamp") continue;
                const Object described(send(send(classOf("MTLCounterSampleBufferDescriptor"), "alloc"), "init"));
                send<void>(described.get(), "setCounterSet:", set);
                send<void>(described.get(), "setStorageMode:", 0UL);   // shared
                send<void>(described.get(), "setSampleCount:", samplesAtMost);
                id error = nullptr;
                clock    = Object(send(device.get(), "newCounterSampleBufferWithDescriptor:error:", described.get(), &error));
                break;
            }
        }
        void readTimes() {
            const Pool pool;
            const id   data = samples == 0 ? nullptr : send(clock.get(), "resolveCounterRange:", Range{0, samples});
            if (data == nullptr || send<unsigned long>(data, "length") < samples * sizeof(std::uint64_t)) throw std::runtime_error("no time was taken");
            times.resize(samples);
            std::memcpy(times.data(), send<const void*>(data, "bytes"), samples * sizeof(std::uint64_t));
            timesRead = true;
        }

        static constexpr double secondsPerTick = 1e-9;   // the timestamps of an Apple GPU are in nanoseconds

        DeviceInfo                         about;
        Object                             device, library, resident, clock;
        std::uint64_t                      allocations = 0;
        bool                               residencyChanged = false, timesRead = false;
        unsigned long                      samples = 0;
        std::vector<std::uint64_t>         times;
        Buffers                            onDevice, onHost;
        std::vector<std::unique_ptr<Lane>> lanes;
        std::vector<Object>                pipelines;
        streams::Kernel                    idle = nullptr;
        std::vector<id>                    allBuffers;
    };

}   // namespace

bool built() {
    return true;
}
const Runtime& runtime() {
    return found().runtime;
}
std::string_view kernelSource() {
    return source;
}
std::unique_ptr<streams::Context> openContext(int index) {
    const Runtime& all = runtime();
    if (!all.unavailable.empty()) throw std::runtime_error(all.unavailable);
    if (index < 0 || static_cast<std::size_t>(index) >= all.devices.size()) throw std::runtime_error("no such Metal device");
    const DeviceInfo& info = all.devices[static_cast<std::size_t>(index)];
    if (!info.unsupported.empty()) throw std::runtime_error(info.unsupported);
    return std::make_unique<MetalContext>(found().devices[static_cast<std::size_t>(index)].get(), info);
}

#endif

}   // namespace lm::metal
