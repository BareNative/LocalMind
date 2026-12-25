// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-25
//
// LocalMind — core
// Role: One adapter through Direct3D 12 as streams: its memory, compute queues, fences, and the kernels compiled for it during the build.
// Thread: one thread at a time per context | Alloc: heap (buffers at load, command allocators used again once their work is over)
// LLM: A device address is a GPU address with its top bit set, so that it is never taken for one of the host; only the kernels see it without that bit. Direct3D 12 frees nothing by itself and orders nothing inside a list: release() waits for the queues, and every launch and copy goes through ordered(). The root signature is that of d3d12/common.hlsl

module;
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#if defined(LOCALMIND_D3D12_KERNELS)
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#endif
module lm.d3d12;
import lm.streams;

namespace lm::d3d12 {

#if !defined(LOCALMIND_D3D12_KERNELS)

bool hasKernels() {
    return false;
}
std::unique_ptr<streams::Context> openContext(int) {
    throw std::runtime_error("LocalMind was built without the Direct3D 12 kernels");
}

#else

namespace {

    using Microsoft::WRL::ComPtr;

    struct Code {
        std::string_view               name;
        std::span<const std::uint32_t> words;
    };
#include "d3d12_kernels.inc"

    /// What common.hlsl declares: the constants, which addresses are given, then the addresses.
    enum : UINT { constantsSlot, presenceSlot, firstAddress };
    constexpr std::size_t   mostAddresses = 8, mostConstants = 32;
    constexpr std::uint32_t mostGroups    = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;

    class D3D12Context final : public streams::Context {
    public:
        D3D12Context(const DeviceInfo& info, bool debug) : about(info) {
            const Opened opened = openDevice(info, debug);
            device.Attach(static_cast<ID3D12Device*>(opened.device));
            adapter.Attach(static_cast<IDXGIAdapter3*>(opened.adapter));
            if (debug) (void)device.As(&messages);
            // The first kernel holds the root signature of them all.
            check(device->CreateRootSignature(about.nodeMask, codes[0].words.data(), codes[0].words.size_bytes(), IID_PPV_ARGS(&signature)), "CreateRootSignature");
            const D3D12_QUERY_HEAP_DESC clocks{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, mostStamps, about.nodeMask};
            check(device->CreateQueryHeap(&clocks, IID_PPV_ARGS(&clock)), "CreateQueryHeap");
            const D3D12_DESCRIPTOR_HEAP_DESC views{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, mostTables, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, about.nodeMask};
            check(device->CreateDescriptorHeap(&views, IID_PPV_ARGS(&tables)), "CreateDescriptorHeap");
            times = make(mostStamps * sizeof(std::uint64_t), D3D12_HEAP_TYPE_READBACK);
            zeros = make(zeroBytes, D3D12_HEAP_TYPE_DEFAULT);
            if (!times.resource || !zeros.resource) throw std::runtime_error("Direct3D 12: no memory left for the context");
        }
        ~D3D12Context() override { settle(); }
        D3D12Context(const D3D12Context&)            = delete;
        D3D12Context& operator=(const D3D12Context&) = delete;

        std::string     name() const override { return about.name + " (Direct3D 12)"; }
        streams::Traits traits() const override { return {.rowsPerGroup = ROWS, .integerDot = true, .sharedMemory = false, .manyVectors = true, .mostDown = mostGroups, .tileRows = TILE_ROWS, .tileVectors = TILE_VECTORS}; }

        void* allocate(std::uint64_t bytes) override {
            // Windows gives more than the card holds, then moves buffers out of it while it computes: refused here instead.
            DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
            const auto                   node = static_cast<UINT>(std::countr_zero(about.nodeMask));
            if (adapter && SUCCEEDED(adapter->QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory)) && memory.Budget != 0 &&
                (memory.CurrentUsage >= memory.Budget || bytes > memory.Budget - memory.CurrentUsage))
                return nullptr;
            Buffer buffer = make(bytes, D3D12_HEAP_TYPE_DEFAULT);
            if (!buffer.resource) return nullptr;
            const std::uint64_t at = buffer.address | deviceBit;
            onDevice.emplace(at, std::move(buffer));
            return reinterpret_cast<void*>(at);
        }
        void* allocateHost(std::uint64_t bytes) override {
            Buffer buffer = make(bytes, D3D12_HEAP_TYPE_CUSTOM);
            if (!buffer.resource) return nullptr;
            void* at = nullptr;   // mapped until it is released, which Direct3D 12 allows
            if (FAILED(buffer.resource->Map(0, nullptr, &at)) || at == nullptr) return nullptr;
            onHost.emplace(reinterpret_cast<std::uintptr_t>(at), std::move(buffer));
            return at;
        }
        void release(void* memory) override { drop(onDevice, memory); }
        void releaseHost(void* memory) override { drop(onHost, memory); }

        /// A kernel reads no address: what it finds in a table is the index of a descriptor, which views a whole buffer (docs/adr/0098).
        std::uint64_t kernelAddress(const void* memory) const override {
            const Place place = placeOf(memory, 4);
            if (place.offset != 0) throw std::runtime_error("the Direct3D 12 kernels find whole buffers, not what is inside");
            if (const auto known = std::ranges::find(viewed, place.buffer->resource.Get()); known != viewed.end()) return static_cast<std::uint64_t>(known - viewed.begin());
            auto free = std::ranges::find(viewed, nullptr);
            if (free == viewed.end()) {
                if (viewed.size() == mostTables) throw std::runtime_error("too many buffers for the tables of the Direct3D 12 kernels");
                free = viewed.insert(viewed.end(), nullptr);
            }
            const auto                       index = static_cast<std::size_t>(free - viewed.begin());
            D3D12_UNORDERED_ACCESS_VIEW_DESC described{};
            described.ViewDimension              = D3D12_UAV_DIMENSION_BUFFER;
            described.Buffer.NumElements         = static_cast<UINT>(std::min<std::uint64_t>((place.buffer->bytes + 3) / 4, UINT32_MAX));
            described.Buffer.StructureByteStride = 4;
            D3D12_CPU_DESCRIPTOR_HANDLE at       = tables->GetCPUDescriptorHandleForHeapStart();
            at.ptr += index * device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            device->CreateUnorderedAccessView(place.buffer->resource.Get(), nullptr, &described, at);
            *free = place.buffer->resource.Get();
            return index;
        }

        streams::Stream openStream() override {
            auto                           lane = std::make_unique<Lane>();
            const D3D12_COMMAND_QUEUE_DESC queue{D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL, D3D12_COMMAND_QUEUE_FLAG_NONE, about.nodeMask};
            check(device->CreateCommandQueue(&queue, IID_PPV_ARGS(&lane->queue)), "CreateCommandQueue");
            check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&lane->fence)), "CreateFence");
            check(lane->queue->GetTimestampFrequency(&lane->ticksPerSecond), "GetTimestampFrequency");
            return lanes.emplace_back(std::move(lane)).get();
        }
        void closeStream(streams::Stream stream) override {
            if (stream == nullptr) return;
            finish(lane(stream));   // what it was given is done, though nobody recorded its end
            std::erase_if(lanes, [&](const auto& each) { return each.get() == stream; });
        }

        void copy(streams::Stream stream, void* to, const void* from, std::uint64_t bytes) override {
            if (bytes == 0) return;
            const Place source = placeOf(from, bytes), target = placeOf(to, bytes);
            if (source.buffer == target.buffer) throw std::runtime_error("Direct3D 12 does not copy within a buffer");
            Lane&      on   = lane(stream);
            auto*const list = commands(on);
            // Two copies to one buffer are not ordered by themselves: it leaves the state of a target in between.
            const Need before{target.buffer->resource.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
            if (stateOf(on, before.resource) == D3D12_RESOURCE_STATE_COPY_DEST) ordered(on, std::span(&before, 1));
            const Need needs[] = {{source.buffer->resource.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE}, {target.buffer->resource.Get(), D3D12_RESOURCE_STATE_COPY_DEST}};
            ordered(on, needs);
            list->CopyBufferRegion(target.buffer->resource.Get(), target.offset, source.buffer->resource.Get(), source.offset, bytes);
        }
        void zero(streams::Stream stream, void* at, std::uint64_t bytes) override {
            if (bytes % 4 != 0) throw std::runtime_error("Direct3D 12 sets whole words to zero");
            (void)placeOf(at, bytes);
            if (zeroing == nullptr) zeroing = kernel("zeroWords");
            for (std::uint64_t done = 0; done < bytes;) {
                const auto                words = static_cast<std::uint32_t>(std::min<std::uint64_t>((bytes - done) / 4, std::uint64_t{mostGroups} * 64));
                const void* const         from  = static_cast<std::uint8_t*>(at) + done;
                const streams::Argument   arguments[] = {{&from, sizeof from, alignof(void*), true}, {&words, sizeof words, alignof(std::uint32_t), false}};
                launch(stream, zeroing, (words + 63) / 64, 1, arguments);
                done += std::uint64_t{words} * 4;
            }
        }
        void follow(streams::Stream stream, streams::Event event) override {
            const Moment& moment = *static_cast<const Moment*>(event);
            if (!moment.fence) return;   // never recorded: nothing to wait for
            Lane& on = lane(stream);
            submit(on);
            check(on.queue->Wait(moment.fence.Get(), moment.value), "Wait");
        }

        streams::Event makeEvent() override { return new Moment; }
        void           dropEvent(streams::Event event) override {
            const std::unique_ptr<Moment> moment(static_cast<Moment*>(event));
            if (moment && moment->stamp != noStamp) spareStamps.push_back({moment->stamp, moment->stampFence, moment->stampValue});
        }
        void record(streams::Stream stream, streams::Event event) override {
            Lane&   on     = lane(stream);
            Moment& moment = *static_cast<Moment*>(event);
            submit(on);
            check(on.queue->Signal(on.fence.Get(), ++on.sent), "Signal");
            moment.fence = on.fence;
            moment.value = on.sent;
            watch();
        }
        bool over(streams::Event event) override {
            const Moment& moment = *static_cast<const Moment*>(event);
            return !moment.fence || reached(*moment.fence.Get(), moment.value);
        }
        void wait(streams::Event event) override {
            const Moment& moment = *static_cast<const Moment*>(event);
            if (moment.fence) waitFor(*moment.fence.Get(), moment.value);
            watch();   // what the debug layer finds on the card is only known now
        }
        void stamp(streams::Stream stream, streams::Event event) override {
            Moment& moment = *static_cast<Moment*>(event);
            if (moment.stamp == noStamp) {
                // One of a dropped event may still be written by the list that took it: it serves again once that list is over.
                const auto spare = std::ranges::find_if(spareStamps, [&](const SpareStamp& each) { return !each.fence || reached(*each.fence.Get(), each.value); });
                if (spare != spareStamps.end()) {
                    moment.stamp = spare->stamp;
                    spareStamps.erase(spare);
                }
                else if (stampsMade < mostStamps) moment.stamp = stampsMade++;
                else return;
            }
            Lane&       on   = lane(stream);
            auto* const list = commands(on);
            ordered(on, {});   // after the work before it
            list->EndQuery(clock.Get(), D3D12_QUERY_TYPE_TIMESTAMP, moment.stamp);
            on.stamps.push_back(moment.stamp);
            moment.stampFence     = on.fence;
            moment.stampValue     = on.sent + 1;   // what submit() will signal after this list
            moment.ticksPerSecond = on.ticksPerSecond;
        }
        double secondsBetween(streams::Event earlier, streams::Event later) override {
            const Moment &from = *static_cast<const Moment*>(earlier), &to = *static_cast<const Moment*>(later);
            if (from.ticksPerSecond == 0 || to.ticksPerSecond == 0) throw std::runtime_error("no time was taken");
            void*             at = nullptr;
            const D3D12_RANGE all{0, mostStamps * sizeof(std::uint64_t)}, none{0, 0};
            check(times.resource->Map(0, &all, &at), "Map");
            std::uint64_t ticks[2];
            std::memcpy(&ticks[0], static_cast<const std::uint8_t*>(at) + from.stamp * sizeof(std::uint64_t), sizeof ticks[0]);
            std::memcpy(&ticks[1], static_cast<const std::uint8_t*>(at) + to.stamp * sizeof(std::uint64_t), sizeof ticks[1]);
            times.resource->Unmap(0, &none);
            if (ticks[0] == 0 || ticks[1] < ticks[0]) throw std::runtime_error("no time was taken");
            return static_cast<double>(ticks[1] - ticks[0]) / static_cast<double>(to.ticksPerSecond);
        }

        streams::Kernel kernel(const char* name) override {
            const auto code = std::ranges::find(codes, std::string_view(name), &Code::name);
            if (code == std::end(codes)) throw std::runtime_error(std::string("no Direct3D 12 kernel ") + name);
            D3D12_COMPUTE_PIPELINE_STATE_DESC described{};
            described.pRootSignature = signature.Get();
            described.CS             = {code->words.data(), code->words.size_bytes()};
            described.NodeMask       = about.nodeMask;
            ComPtr<ID3D12PipelineState> pipeline;
            check(device->CreateComputePipelineState(&described, IID_PPV_ARGS(&pipeline)), name);
            // Those of two dimensions, and the attention, whose index does not start at zero, count their workgroups themselves.
            const bool experts = code->name.starts_with("expertProduct"), folds = !experts && !code->name.starts_with("matmat") && code->name != "encoderAttend";
            return &pipelines.emplace_back(std::move(pipeline), experts, folds);
        }
        void launch(streams::Stream stream, streams::Kernel kernel, std::uint32_t across, std::uint32_t down, std::span<const streams::Argument> arguments) override {
            const auto& asked = *static_cast<const Pipeline*>(kernel);
            if (across > mostGroups && down == 1 && asked.folds) {   // GROUP_INDEX of common.hlsl counts them on
                down   = (across + mostGroups - 1) / mostGroups;
                across = mostGroups;
            }
            if (across > mostGroups || down > mostGroups) throw std::runtime_error("too many workgroups for Direct3D 12");
            alignas(8) std::array<std::byte, mostConstants * 4>         constants{};
            std::array<D3D12_GPU_VIRTUAL_ADDRESS, mostAddresses>        addresses{};
            std::array<Need, mostAddresses>                             needs{};
            std::size_t                                                 end = 0, count = 0, needed = 0;
            std::uint32_t                                               given = 0;
            for (const auto& argument : arguments) {
                if (!argument.address) {
                    const std::size_t at = (end + argument.alignment - 1) / argument.alignment * argument.alignment;
                    end                  = at + argument.size;
                    if (end > constants.size()) throw std::runtime_error("too large arguments of a kernel");
                    std::memcpy(constants.data() + at, argument.value, argument.size);
                    continue;
                }
                if (count == mostAddresses) throw std::runtime_error("too many addresses for a kernel");
                const void* pointer = nullptr;
                std::memcpy(&pointer, argument.value, sizeof pointer);
                if (pointer == nullptr) addresses[count] = zeros.address;
                else {
                    const Place place = placeOf(pointer, 1);   // a kernel reads and writes something there
                    addresses[count]  = place.buffer->address + place.offset;
                    needs[needed++]   = {place.buffer->resource.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
                    given |= 1U << count;
                }
                ++count;
            }
            for (std::size_t i = count; i < mostAddresses; ++i) addresses[i] = zeros.address;
            Lane&       on   = lane(stream);
            auto* const list = commands(on);
            if (asked.readsTables) {   // it may open any of those buffers, which no argument names
                tabled.assign(needs.begin(), needs.begin() + static_cast<std::ptrdiff_t>(needed));
                for (auto* const each : viewed)
                    if (each != nullptr) tabled.push_back({each, D3D12_RESOURCE_STATE_UNORDERED_ACCESS});
                ordered(on, tabled);
            }
            else ordered(on, std::span(needs).first(needed));
            list->SetPipelineState(asked.state.Get());
            if (end != 0) list->SetComputeRoot32BitConstants(constantsSlot, static_cast<UINT>((end + 3) / 4), constants.data(), 0);
            list->SetComputeRoot32BitConstant(presenceSlot, given, 0);
            for (UINT i = 0; i < mostAddresses; ++i) list->SetComputeRootUnorderedAccessView(firstAddress + i, addresses[i]);
            list->Dispatch(across, down, 1);
        }

    private:
        static constexpr std::uint64_t deviceBit  = std::uint64_t{1} << 63;
        static constexpr UINT          mostStamps = 4096, noStamp = ~0U;
        static constexpr std::uint64_t zeroBytes  = 65536;   // a buffer takes no less
        static constexpr UINT          mostTables = 1024;    // buffers with a descriptor

        struct Buffer {
            ComPtr<ID3D12Resource>    resource;
            D3D12_GPU_VIRTUAL_ADDRESS address = 0;
            std::uint64_t             bytes   = 0;
        };
        using Buffers = std::map<std::uint64_t, Buffer>;   // by the address of their first byte
        struct Place {
            const Buffer* buffer;
            std::uint64_t offset;
        };
        struct Need {
            ID3D12Resource*       resource = nullptr;
            D3D12_RESOURCE_STATES state    = D3D12_RESOURCE_STATE_COMMON;
        };
        struct Pipeline {
            ComPtr<ID3D12PipelineState> state;
            bool                        readsTables = false;   // it finds buffers through the heap of descriptors
            bool                        folds       = false;   // a launch over one dimension may take several lines of workgroups
        };
        /// A stream: a queue, and the list that takes work until submit() sends it.
        struct Lane {
            ComPtr<ID3D12CommandQueue>        queue;
            ComPtr<ID3D12Fence>               fence;
            ComPtr<ID3D12GraphicsCommandList> list;
            ComPtr<ID3D12CommandAllocator>    allocator;                                       // of the open list; null: none is open
            std::deque<std::pair<std::uint64_t, ComPtr<ID3D12CommandAllocator>>> used;         // each with the value of the fence that ends its work
            std::vector<Need>                 states;                                          // of the buffers the open list has touched: they are forgotten with it
            std::vector<UINT>                 stamps;                                          // taken by the open list
            std::uint64_t                     sent = 0, ticksPerSecond = 0;
        };
        struct Moment {
            ComPtr<ID3D12Fence> fence;   // that of the stream, which may be closed before the event is followed
            std::uint64_t       value = 0, ticksPerSecond = 0;
            UINT                stamp = noStamp;
            ComPtr<ID3D12Fence> stampFence;   // with its value, the end of the list that takes the time
            std::uint64_t       stampValue = 0;
        };
        struct SpareStamp {
            UINT                stamp;
            ComPtr<ID3D12Fence> fence;
            std::uint64_t       value;
        };

        static Lane& lane(streams::Stream stream) { return *static_cast<Lane*>(stream); }

        Buffer make(std::uint64_t bytes, D3D12_HEAP_TYPE type) const {
            if (bytes == 0) return {};
            // The kernels reach the memory of the host too, which the heaps for uploads do not allow: this one has the pages of a readback.
            const D3D12_HEAP_PROPERTIES heap = type == D3D12_HEAP_TYPE_CUSTOM ? device->GetCustomHeapProperties(about.nodeMask, D3D12_HEAP_TYPE_READBACK)
                                                                             : D3D12_HEAP_PROPERTIES{type, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, about.nodeMask, about.nodeMask};
            const bool                  readback = type == D3D12_HEAP_TYPE_READBACK;
            D3D12_RESOURCE_DESC         described{};
            described.Dimension        = D3D12_RESOURCE_DIMENSION_BUFFER;
            described.Width            = (bytes + 3) / 4 * 4;   // the kernels read whole words
            described.Height           = 1;
            described.DepthOrArraySize = 1;
            described.MipLevels        = 1;
            described.SampleDesc.Count = 1;
            described.Layout           = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            described.Flags            = readback ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            Buffer out{{}, 0, bytes};
            if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &described, readback ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&out.resource)))) return {};
            out.address = out.resource->GetGPUVirtualAddress();
            return out;
        }
        void drop(Buffers& among, void* memory) {
            const auto known = among.find(reinterpret_cast<std::uintptr_t>(memory));
            if (known == among.end()) return;
            settle();
            std::ranges::replace(viewed, known->second.resource.Get(), static_cast<ID3D12Resource*>(nullptr));   // its descriptor serves again
            among.erase(known);
        }
        /// The buffer that holds those bytes; a range that leaves it is refused, which Direct3D 12 would not do for a kernel.
        Place placeOf(const void* memory, std::uint64_t bytes) const {
            const std::uint64_t at    = reinterpret_cast<std::uintptr_t>(memory);
            const Buffers&      among = (at & deviceBit) != 0 ? onDevice : onHost;
            auto                known = among.upper_bound(at);
            if (known == among.begin() || at - (--known)->first > known->second.bytes || bytes > known->second.bytes - (at - known->first)) throw std::runtime_error("an address outside the memory of the device");
            return {&known->second, at - known->first};
        }

        ID3D12GraphicsCommandList* commands(Lane& on) {
            if (on.allocator) return on.list.Get();
            ComPtr<ID3D12CommandAllocator> allocator;
            if (!on.used.empty() && reached(*on.fence.Get(), on.used.front().first)) {
                allocator = std::move(on.used.front().second);
                on.used.pop_front();
                check(allocator->Reset(), "Reset of an allocator");
            }
            else check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&allocator)), "CreateCommandAllocator");
            if (on.list) check(on.list->Reset(allocator.Get(), nullptr), "Reset of a list");
            else check(device->CreateCommandList(about.nodeMask, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator.Get(), nullptr, IID_PPV_ARGS(&on.list)), "CreateCommandList");
            on.allocator = std::move(allocator);
            ID3D12DescriptorHeap* const heaps[] = {tables.Get()};
            on.list->SetDescriptorHeaps(1, heaps);   // before the signature, which lets the kernels index it
            on.list->SetComputeRootSignature(signature.Get());
            return on.list.Get();
        }

        static D3D12_RESOURCE_STATES stateOf(const Lane& on, const ID3D12Resource* resource) {
            const auto known = std::ranges::find(on.states, resource, &Need::resource);
            return known == on.states.end() ? D3D12_RESOURCE_STATE_COMMON : known->state;
        }
        /// What the open list does next starts after what it holds, and finds each buffer in the state it needs. A buffer the list has not touched
        /// takes that state by itself; Windows forgets the states of buffers when a list ends.
        void ordered(Lane& on, std::span<const Need> needs) {
            barriers.clear();
            D3D12_RESOURCE_BARRIER written{};   // whatever a kernel wrote, in any buffer
            written.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            barriers.push_back(written);
            for (const Need& need : needs) {
                const auto known = std::ranges::find(on.states, need.resource, &Need::resource);
                if (known == on.states.end()) {
                    on.states.push_back(need);
                    continue;
                }
                if (known->state == need.state) continue;
                D3D12_RESOURCE_BARRIER changed{};
                changed.Type                   = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                changed.Transition.pResource   = need.resource;
                changed.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
                changed.Transition.StateBefore = known->state;
                changed.Transition.StateAfter  = need.state;
                barriers.push_back(changed);
                known->state = need.state;
            }
            on.list->ResourceBarrier(static_cast<UINT>(barriers.size()), barriers.data());
        }

        /// Sends the open list to the queue, if there is one.
        void submit(Lane& on) {
            if (!on.allocator) return;
            for (const UINT stamp : on.stamps) on.list->ResolveQueryData(clock.Get(), D3D12_QUERY_TYPE_TIMESTAMP, stamp, 1, times.resource.Get(), stamp * sizeof(std::uint64_t));
            on.stamps.clear();
            on.states.clear();
            const auto closed = on.list->Close();
            on.used.emplace_back(on.sent + 1, std::move(on.allocator));
            on.allocator.Reset();
            if (FAILED(closed)) {   // a list that holds a wrong call does nothing, and cannot be used again
                on.list.Reset();
                check(on.queue->Signal(on.fence.Get(), ++on.sent), "Signal");
                watch();
                check(closed, "Close");
            }
            ID3D12CommandList* const lists[] = {on.list.Get()};
            on.queue->ExecuteCommandLists(1, lists);
            check(on.queue->Signal(on.fence.Get(), ++on.sent), "Signal");
        }

        /// Sends what a stream holds and waits for its end, where nothing may be thrown.
        void finish(Lane& on) noexcept {
            try {
                submit(on);
                waitFor(*on.fence.Get(), on.sent);
            }
            catch (const std::exception&) {   // a lost device: its queues do nothing more
            }
        }
        /// Before memory is given back: Direct3D 12 does not keep it for the lists that name it.
        void settle() noexcept {
            for (const auto& each : lanes) finish(*each);
        }

        bool reached(ID3D12Fence& fence, std::uint64_t value) const {
            const std::uint64_t now = fence.GetCompletedValue();
            if (now == UINT64_MAX) check(DXGI_ERROR_DEVICE_REMOVED, "a fence");   // what every fence of a lost device says
            return now >= value;
        }
        void waitFor(ID3D12Fence& fence, std::uint64_t value) const {
            if (reached(fence, value)) return;
            check(fence.SetEventOnCompletion(value, nullptr), "SetEventOnCompletion");   // without an event, it returns once the value is reached
            (void)reached(fence, value);
        }

        void check(HRESULT result, const char* call) const {
            if (SUCCEEDED(result)) return;
            const HRESULT removed = device->GetDeviceRemovedReason();
            char          code[16];
            std::snprintf(code, sizeof code, "0x%08lx", static_cast<unsigned long>(FAILED(removed) ? removed : result));
            throw streams::Failure(std::string("Direct3D 12: ") + call + ": " + code, FAILED(removed));
        }
        /// Throws the first error the debug layer has found since the last time.
        void watch() const {
            if (!messages) return;
            std::string first;
            for (UINT64 i = 0; i < messages->GetNumStoredMessages(); ++i) {
                SIZE_T bytes = 0;
                if (FAILED(messages->GetMessage(i, nullptr, &bytes)) || bytes == 0) continue;
                std::vector<std::max_align_t> storage((bytes + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t));
                auto* const                   message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
                if (SUCCEEDED(messages->GetMessage(i, message, &bytes)) && message->Severity <= D3D12_MESSAGE_SEVERITY_ERROR && first.empty()) first = message->pDescription;
            }
            messages->ClearStoredMessages();
            if (!first.empty()) throw streams::Failure("Direct3D 12, debug layer: " + first, false);
        }

        DeviceInfo                               about;
        ComPtr<ID3D12Device>                     device;
        ComPtr<IDXGIAdapter3>                    adapter;    // for its budgets
        ComPtr<ID3D12InfoQueue>                  messages;   // of the debug layer, when it is on
        ComPtr<ID3D12RootSignature>              signature;
        ComPtr<ID3D12QueryHeap>                  clock;
        Buffer                                   times, zeros;   // the stamps for the host; what a null address reads
        std::vector<SpareStamp>                  spareStamps;
        UINT                                     stampsMade = 0;
        Buffers                                  onDevice, onHost;
        ComPtr<ID3D12DescriptorHeap>             tables;
        mutable std::vector<ID3D12Resource*>     viewed;   // by the index of their descriptor; null: the index is free
        std::vector<Need>                        tabled;
        std::deque<Pipeline>                     pipelines;
        streams::Kernel                          zeroing = nullptr;
        std::vector<D3D12_RESOURCE_BARRIER>      barriers;
        std::vector<std::unique_ptr<Lane>>       lanes;
    };

}   // namespace

bool hasKernels() {
    return true;
}

std::unique_ptr<streams::Context> openContext(int index) {
    const Runtime& all = runtime();
    if (!all.unavailable.empty()) throw std::runtime_error(all.unavailable);
    if (index < 0 || static_cast<std::size_t>(index) >= all.devices.size()) throw std::runtime_error("no such Direct3D 12 adapter");
    const DeviceInfo& info = all.devices[static_cast<std::size_t>(index)];
    if (!info.unsupported.empty()) throw std::runtime_error(info.unsupported);
    static const char* const asked = std::getenv("LOCALMIND_D3D12_DEBUG");
    return std::make_unique<D3D12Context>(info, asked != nullptr && std::string_view(asked) == "1");
}

#endif

}   // namespace lm::d3d12
