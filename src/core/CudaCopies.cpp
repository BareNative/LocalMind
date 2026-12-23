// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-23
//
// LocalMind — core
// Role: Copies between the memories of two CUDA devices, straight and through the host: made, checked and timed.
// Thread: main thread | Alloc: heap
// LLM: cuMemcpyPeer goes through the host by itself where the cards do not reach each other: the straight copy is only made once cuCtxEnablePeerAccess took it, or the figure would be that of a relay

module;
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#if defined(LOCALMIND_CUDA)
#include <cuda.h>
#endif
module lm.cuda;
import lm.json;
import lm.streams;

namespace lm::cuda {

#if !defined(LOCALMIND_CUDA)

Copy copyBetween(int from, int to, bool direct, std::uint64_t) {
    return {.from = from, .to = to, .direct = direct, .unavailable = "LocalMind a été construit sans CUDA"};
}

#else

namespace {
#define LOCALMIND_TEXT_OF(name) #name
#define LOCALMIND_TEXT(name) LOCALMIND_TEXT_OF(name)

    template <class Function>
    Function driver(const char* name) {
        void* const found = driverFunction(name);
        if (found == nullptr) throw std::runtime_error(std::string("le pilote NVIDIA n'a pas ") + name);
        return reinterpret_cast<Function>(found);
    }
#define LOCALMIND_DRIVER(name) driver<decltype(&::name)>(LOCALMIND_TEXT(name))

    void check(CUresult result, const char* call) {
        if (result == CUDA_SUCCESS) return;
        const char* text = nullptr;
        if (LOCALMIND_DRIVER(cuGetErrorName)(result, &text) != CUDA_SUCCESS || text == nullptr) text = "erreur inconnue";
        throw std::runtime_error(std::string(call) + " : " + text);
    }

    /// One end of a copy: a context, a stream, and memory of the device.
    class End {
    public:
        End(int index, std::uint64_t bytes) : context(openContext(index)) {
            const auto get = LOCALMIND_DRIVER(cuCtxGetCurrent);
            stream         = context->openStream();
            check(get(&handle), "cuCtxGetCurrent");   // openStream() left it current
            memory = context->allocate(bytes);
            if (memory == nullptr) {
                context->closeStream(stream);
                throw std::runtime_error("pas assez de mémoire sur la carte");
            }
        }
        ~End() {
            context->closeStream(stream);
            context->release(memory);
        }
        End(const End&)            = delete;
        End& operator=(const End&) = delete;

        std::unique_ptr<streams::Context> context;
        CUcontext                         handle = nullptr;
        streams::Stream                   stream = nullptr;
        void*                             memory = nullptr;
    };

    struct HostMemory {
        HostMemory(streams::Context& of, std::uint64_t bytes) : context(of), at(static_cast<std::uint32_t*>(of.allocateHost(bytes))) {
            if (at == nullptr) throw std::runtime_error("pas assez de mémoire verrouillée");
        }
        ~HostMemory() { context.releaseHost(at); }
        HostMemory(const HostMemory&)            = delete;
        HostMemory& operator=(const HostMemory&) = delete;

        streams::Context& context;
        std::uint32_t*    at;
    };
    struct Event {
        explicit Event(streams::Context& of) : context(of), it(of.makeEvent()) {}
        ~Event() { context.dropEvent(it); }
        Event(const Event&)            = delete;
        Event& operator=(const Event&) = delete;

        streams::Context& context;
        streams::Event    it;
    };

    constexpr std::uint64_t part = std::uint64_t{4} << 20;   // of a relay: half of the pinned memory it takes

    std::uint32_t valueAt(std::uint64_t word) { return static_cast<std::uint32_t>(word * 2654435761U + 1U); }

    /// Through two halves of pinned memory, which every card reaches whatever the context that took it: the second card empties one while
    /// the first fills the other.
    void relay(End& from, End& to, std::uint64_t bytes) {
        HostMemory           left(*from.context, part), right(*to.context, part);
        const std::array     staging{left.at, right.at};
        Event                read0(*from.context), read1(*from.context), written0(*to.context), written1(*to.context);
        const std::array     read{read0.it, read1.it}, written{written0.it, written1.it};
        std::array<bool, 2>  used{};
        for (std::uint64_t at = 0, half = 0; at < bytes; at += part, half ^= 1U) {
            const auto count = std::min(part, bytes - at);
            if (used[half]) to.context->wait(written[half]);
            used[half] = true;
            from.context->copy(from.stream, staging[half], static_cast<const std::byte*>(from.memory) + at, count);
            from.context->record(from.stream, read[half]);
            to.context->follow(to.stream, read[half]);   // the host does not wait: only the second card does
            to.context->copy(to.stream, static_cast<std::byte*>(to.memory) + at, staging[half], count);
            to.context->record(to.stream, written[half]);
        }
        for (std::size_t half = 0; half < 2; ++half)
            if (used[half]) to.context->wait(written[half]);
    }
    void straight(End& from, End& to, std::uint64_t bytes) {
        const auto address = [](const void* memory) { return static_cast<CUdeviceptr>(reinterpret_cast<std::uintptr_t>(memory)); };
        Event      over(*to.context);
        check(LOCALMIND_DRIVER(cuMemcpyPeerAsync)(address(to.memory), to.handle, address(from.memory), from.handle, bytes, static_cast<CUstream>(to.stream)), "cuMemcpyPeerAsync");
        to.context->record(to.stream, over.it);
        to.context->wait(over.it);
    }
    /// Access of the current context, `to`, to the memory of `from`; none is needed inside one card.
    class Access {
    public:
        Access(const End& from, const End& to) : reader(to.handle), owner(from.handle), taken(from.handle != to.handle) {
            if (!taken) return;
            check(LOCALMIND_DRIVER(cuCtxSetCurrent)(reader), "cuCtxSetCurrent");
            check(LOCALMIND_DRIVER(cuCtxEnablePeerAccess)(owner, 0), "cuCtxEnablePeerAccess");
        }
        ~Access() {
            if (taken && LOCALMIND_DRIVER(cuCtxSetCurrent)(reader) == CUDA_SUCCESS) (void)LOCALMIND_DRIVER(cuCtxDisablePeerAccess)(owner);
        }
        Access(const Access&)            = delete;
        Access& operator=(const Access&) = delete;

    private:
        CUcontext reader, owner;
        bool      taken;
    };

    /// Sets the memory of `end` to the pattern, or compares it with the pattern.
    void write(End& end, std::uint64_t bytes) {
        HostMemory host(*end.context, bytes);
        for (std::uint64_t i = 0; i < bytes / 4; ++i) host.at[i] = valueAt(i);
        Event over(*end.context);
        end.context->copy(end.stream, end.memory, host.at, bytes);
        end.context->record(end.stream, over.it);
        end.context->wait(over.it);
    }
    bool holds(End& end, std::uint64_t bytes) {
        HostMemory host(*end.context, bytes);
        std::fill_n(host.at, bytes / 4, 0U);
        Event over(*end.context);
        end.context->copy(end.stream, host.at, end.memory, bytes);
        end.context->record(end.stream, over.it);
        end.context->wait(over.it);
        for (std::uint64_t i = 0; i < bytes / 4; ++i)
            if (host.at[i] != valueAt(i)) return false;
        return true;
    }
}   // namespace

Copy copyBetween(int from, int to, bool direct, std::uint64_t bytes) {
    Copy out{.from = from, .to = to, .direct = direct, .bytes = std::max<std::uint64_t>(bytes / 4, 1) * 4, .unavailable = {}};
    try {
        End source(from, out.bytes), target(to, out.bytes);
        write(source, out.bytes);
        std::vector<double> seconds;
        const auto          timed = [&](auto&& copy) {
            for (int i = 0; i < 5; ++i) {
                target.context->zero(target.stream, target.memory, out.bytes);
                Event ready(*target.context);
                target.context->record(target.stream, ready.it);
                target.context->wait(ready.it);
                const auto start = std::chrono::steady_clock::now();
                copy(source, target, out.bytes);
                seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
            }
        };
        if (direct) {
            const Access access(source, target);
            timed(straight);
        }
        else timed(relay);
        std::ranges::sort(seconds);
        out.seconds = seconds[seconds.size() / 2];
        out.exact   = holds(target, out.bytes);
    }
    catch (const std::exception& failure) {
        out.unavailable = failure.what();
    }
    return out;
}

#endif

std::vector<Copy> copies(const Runtime& runtime, std::uint64_t bytes) {
    std::vector<Copy> out;
    const auto        usable = std::ranges::count_if(runtime.devices, [](const DeviceInfo& each) { return each.unsupported.empty(); });
    for (const auto& from : runtime.devices)
        for (const auto& to : runtime.devices) {
            if (!from.unsupported.empty() || !to.unsupported.empty() || (from.index == to.index && usable > 1)) continue;
            for (const bool direct : {true, false}) out.push_back(copyBetween(from.index, to.index, direct, bytes));
        }
    return out;
}

Json copiesReport(const Runtime& runtime, std::span<const Copy> made) {
    Json list = Json::array();
    for (const auto& copy : made)
        list.push(Json::object().set("from", copy.from).set("to", copy.to).set("route", copy.direct ? "direct" : "host").set("bytes", copy.bytes).set("seconds", copy.seconds)
                      .set("bytesPerSecond", copy.seconds > 0 ? static_cast<double>(copy.bytes) / copy.seconds : 0.0).set("exact", copy.exact).set("unavailable", copy.unavailable));
    Json out = Json::object();
    out.set("built", built()).set("unavailable", runtime.unavailable).set("copies", std::move(list));
    return out;
}

}   // namespace lm::cuda
