// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-22
//
// LocalMind — core
// Role: What a compute device asks of an API that runs kernels on streams and gives memory by address: the common ground of the backends that are not Vulkan.
// Thread: a Context is used by one thread at a time | Alloc: none here
// LLM: ComputeStreams.cpp is the only user and holds the whole device; a backend (HipContext.cpp, CudaContext.cpp, MetalContext.cpp) only moves bytes and starts kernels. A device address is never read by the host, and a host address reaches a kernel only as an argument of its own, which the backend may translate

module;
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
export module lm.streams;

export namespace lm::streams {

/// What stands for a stream, an event or a kernel of the API, whose types stay in its backend.
using Stream = void*;
using Event  = void*;
using Kernel = void*;

/// The error a call of the API gave. `lost`: the device does not come back.
struct Failure : std::runtime_error {
    Failure(const std::string& what, bool deviceLost) : std::runtime_error(what), lost(deviceLost) {}
    bool lost;
};

/// What the kernels of a device were compiled for.
struct Traits {
    std::uint32_t rowsPerGroup = 64;      // of a matrix, that one workgroup computes: its partial sums must fit the shared memory
    std::uint32_t aloneRows    = 0;       // the same for the product of one vector by a matrix of floats; 0: rowsPerGroup
    bool          integerDot   = false;   // products of int8 (W4A8 experts)
    bool          sharedMemory = false;   // allocateShared() gives some
    bool          manyVectors  = false;   // matmatBf16, which the encoder then uses too, and matmatFp8, by tiles of tileRows x tileVectors, those of its kernels
    bool          wholeNumbers = false;   // matvecWhole8, matvecWhole6 and, with sharedVectors, sharedWhole8 and sharedWhole6
    bool          sixBitsFirst = false;   // with them, six bits per weight unless someone chose otherwise (Device::prefersWhole6)
    std::uint32_t mostDown     = UINT32_MAX;   // workgroups of a launch along its second axis

    std::uint32_t tileRows = 8, tileVectors = 4;

    /// The most vectors that sharedBf16 and sharedFp8 read a row of the weights once for; 0: a context without these kernels. Unlike the
    /// tiles they read the flag of a program, take strides and round, so that every product of several tokens goes through them.
    std::uint32_t sharedVectors = 0, sharedRows = 1;   // and the rows of one of their workgroups
    bool          sharedEncoder = false;               // the vision encoder uses sharedBf16 too, instead of encoderMatmul
    /// wideFp8, wideWhole8 and wideWhole6, the same for more vectors than sharedVectors: a weight that takes time to decode then serves
    /// more of them. 0: a context without them.
    std::uint32_t wideVectors = 0, wideRows = 1;

    /// groupedShort and groupedLong, and copies from allocateHost() on a stream beside the products: experts computed once for the tokens
    /// that chose them, those of the host too.
    bool groupedExperts = false;
};

/// One argument of a kernel. `address`: a pointer to memory of the context, on the device or on the host; a pointer inside a structure
/// is what kernelAddress() gives.
struct Argument {
    const void*   value = nullptr;
    std::uint32_t size = 0, alignment = 1;
    bool          address = false;
};

/// One device and the kernels compiled for it. Every call throws Failure when the API refuses it.
class Context {
public:
    virtual ~Context() = default;

    virtual std::string name() const   = 0;   // of the device, with the API that drives it
    virtual Traits      traits() const = 0;

    /// Device memory, or null when there is not enough left.
    virtual void* allocate(std::uint64_t bytes) = 0;
    /// Host memory the device reads and writes, null when refused. The address is that of the host.
    virtual void* allocateHost(std::uint64_t bytes) = 0;
    virtual void  release(void* device)   = 0;
    virtual void  releaseHost(void* host) = 0;

    /// Device memory as a kernel that reads its address in a structure or in a table needs it.
    virtual std::uint64_t kernelAddress(const void* device) const { return reinterpret_cast<std::uintptr_t>(device); }

    /// Device memory that the processor reaches too, through hostView(); null when there is not enough left, or none of that kind.
    virtual void* allocateShared(std::uint64_t /*bytes*/) { return nullptr; }
    /// Where the processor finds the bytes of allocateShared(); null for other memory.
    virtual void* hostView(const void* /*device*/) const { return nullptr; }

    /// Work given to one stream runs in order; that of two streams runs in any order, but for follow().
    virtual Stream openStream() = 0;
    virtual void   closeStream(Stream stream) = 0;   // null: nothing
    virtual void   copy(Stream stream, void* to, const void* from, std::uint64_t bytes) = 0;   // host or device, not waited for
    virtual void   zero(Stream stream, void* at, std::uint64_t bytes) = 0;
    /// What the stream is given next starts after the event.
    virtual void   follow(Stream stream, Event event) = 0;

    virtual Event  makeEvent() = 0;
    virtual void   dropEvent(Event event) = 0;
    virtual void   record(Stream stream, Event event) = 0;   // over once what the stream holds is
    virtual bool   over(Event event) = 0;
    virtual void   wait(Event event) = 0;
    /// An event that only takes the time between the work before it and the work after: read by secondsBetween() once a later record() is over.
    virtual void   stamp(Stream stream, Event event) { record(stream, event); }
    virtual double secondsBetween(Event earlier, Event later) = 0;

    virtual Kernel kernel(const char* name) = 0;
    /// `arguments`: each argument of the kernel, in order. Workgroups have 64 invocations.
    virtual void   launch(Stream stream, Kernel kernel, std::uint32_t across, std::uint32_t down, std::span<const Argument> arguments) = 0;
};

}   // namespace lm::streams
