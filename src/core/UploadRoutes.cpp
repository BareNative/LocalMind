// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-21
//
// LocalMind — core
// Role: Times the ways bytes of an arena of the host reach the memory of a GPU: through a staging buffer from pageable or locked pages, or from the pages themselves imported as a buffer.
// Thread: one call at a time | Alloc: heap, device memory for the time of the call
// LLM: A measurement, not a path of the engine: every route is checked byte for byte, and one the adapter or the system refuses says why and gives no figure

module;
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#if defined(LOCALMIND_VULKAN)
#include <vulkan/vulkan.h>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#endif
module lm.hw;
import lm.layout;

namespace lm::hw {

#if !defined(LOCALMIND_VULKAN)

std::vector<UploadTiming> measureUploadRoutes(int, std::uint64_t, unsigned) {
    return {};
}

#else

namespace {

    /// Pages of the host, aligned for an import; locked in memory on request.
    class HostArena {
    public:
        HostArena(std::size_t bytes, std::size_t alignment) : size(bytes) {
#if defined(_WIN32)
            data = static_cast<std::uint8_t*>(_aligned_malloc(bytes, alignment));
#else
            data = static_cast<std::uint8_t*>(std::aligned_alloc(alignment, bytes));
#endif
        }
        ~HostArena() {
            unlock();
#if defined(_WIN32)
            _aligned_free(data);
#else
            std::free(data);
#endif
        }
        HostArena(const HostArena&)            = delete;
        HostArena& operator=(const HostArena&) = delete;

        /// Why the pages could not be kept in memory; empty when they are.
        std::string lock() {
#if defined(_WIN32)
            // A process locks no more than its minimum working set: that is raised first.
            // Both limits are put back by unlock(), which every path out goes through.
            if (!GetProcessWorkingSetSize(GetCurrentProcess(), &low, &high) ||
                !(raised = SetProcessWorkingSetSize(GetCurrentProcess(), low + size + (1U << 20), std::max<SIZE_T>(high, low + size + (2U << 20))) != 0))
                return "the working set could not be raised (" + std::to_string(GetLastError()) + ")";
            if (!VirtualLock(data, size)) return "VirtualLock failed (" + std::to_string(GetLastError()) + ")";
#else
            if (mlock(data, size) != 0) return "mlock failed: the limit of locked memory of the process is too low";
#endif
            locked = true;
            return {};
        }
        void unlock() {
#if defined(_WIN32)
            if (locked) VirtualUnlock(data, size);
            if (raised) SetProcessWorkingSetSize(GetCurrentProcess(), low, high);
            raised = false;
#else
            if (locked) munlock(data, size);
#endif
            locked = false;
        }

        std::uint8_t* data = nullptr;
        std::size_t   size = 0;

    private:
        bool locked = false;
#if defined(_WIN32)
        SIZE_T low = 0, high = 0;   // the working-set limits before the lock
        bool   raised = false;
#endif
    };

    struct Probe {
        VkDevice                         device = VK_NULL_HANDLE;
        VkQueue                          queue  = VK_NULL_HANDLE;
        VkCommandPool                    pool   = VK_NULL_HANDLE;
        VkCommandBuffer                  command = VK_NULL_HANDLE;
        VkFence                          fence   = VK_NULL_HANDLE;
        VkPhysicalDeviceMemoryProperties memory{};

        struct Buffer {
            VkBuffer       buffer = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
        };
        std::vector<Buffer> buffers;

        ~Probe() {
            if (device == VK_NULL_HANDLE) return;
            vkDeviceWaitIdle(device);
            for (const Buffer& b : buffers) {
                vkDestroyBuffer(device, b.buffer, nullptr);
                vkFreeMemory(device, b.memory, nullptr);
            }
            if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
            if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }

        /// The first type among `allowed` with the `wanted` properties and none of the `avoided` ones, else with the wanted ones.
        std::uint32_t typeOf(std::uint32_t allowed, VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags avoided) const {
            for (const auto without : {avoided, VkMemoryPropertyFlags{0}})
                for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i)
                    if ((allowed & (1U << i)) && (memory.memoryTypes[i].propertyFlags & wanted) == wanted && (memory.memoryTypes[i].propertyFlags & without) == 0) return i;
            return UINT32_MAX;
        }

        /// A buffer of `size` bytes; with `host`, over those pages of the host, whose memory types `allowed` restricts.
        bool make(VkDeviceSize size, VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags avoided, Buffer& out, void* host = nullptr, std::uint32_t allowed = UINT32_MAX) {
            VkExternalMemoryBufferCreateInfo external{};
            external.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
            external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            VkBufferCreateInfo info{};
            info.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            info.pNext       = host != nullptr ? &external : nullptr;
            info.size        = size;
            info.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            Buffer b;
            if (vkCreateBuffer(device, &info, nullptr, &b.buffer) != VK_SUCCESS) return false;
            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device, b.buffer, &requirements);
            const std::uint32_t type = typeOf(requirements.memoryTypeBits & allowed, wanted, avoided);
            VkImportMemoryHostPointerInfoEXT imported{};
            imported.sType        = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
            imported.handleType   = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            imported.pHostPointer = host;
            VkMemoryAllocateInfo allocation{};
            allocation.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocation.pNext           = host != nullptr ? &imported : nullptr;
            allocation.allocationSize  = host != nullptr ? size : requirements.size;
            allocation.memoryTypeIndex = type;
            if (type == UINT32_MAX || (host != nullptr && requirements.size > size) || vkAllocateMemory(device, &allocation, nullptr, &b.memory) != VK_SUCCESS) {
                vkDestroyBuffer(device, b.buffer, nullptr);
                return false;
            }
            buffers.push_back(b);
            if (vkBindBufferMemory(device, b.buffer, b.memory, 0) != VK_SUCCESS) return false;
            out = b;
            return true;
        }

        /// One copy, submitted and waited for.
        bool copy(VkBuffer from, VkDeviceSize at, VkBuffer to, VkDeviceSize into, VkDeviceSize bytes) {
            VkCommandBufferBeginInfo begin{};
            begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            if (vkBeginCommandBuffer(command, &begin) != VK_SUCCESS) return false;
            // What an earlier submission copied is read by this one: its fence ordered them, not their memory accesses.
            VkMemoryBarrier earlier{};
            earlier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            earlier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            earlier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &earlier, 0, nullptr, 0, nullptr);
            const VkBufferCopy region{at, into, bytes};
            vkCmdCopyBuffer(command, from, to, 1, &region);
            VkMemoryBarrier toHost{};
            toHost.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            toHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &toHost, 0, nullptr, 0, nullptr);
            if (vkEndCommandBuffer(command) != VK_SUCCESS) return false;
            VkSubmitInfo submit{};
            submit.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submit.commandBufferCount = 1;
            submit.pCommandBuffers    = &command;
            return vkResetFences(device, 1, &fence) == VK_SUCCESS && vkQueueSubmit(queue, 1, &submit, fence) == VK_SUCCESS && vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
        }
    };

    double since(std::chrono::steady_clock::time_point start) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); }

}   // namespace

std::vector<UploadTiming> measureUploadRoutes(int vulkanIndex, std::uint64_t bytes, unsigned repeats) {
    std::vector<UploadTiming> out{{UploadRoute::staged}, {UploadRoute::stagedLocked}, {UploadRoute::imported}};
    const auto refuse = [&](const std::string& why) {
        for (auto& route : out) route.reason = why;
        return out;
    };
    const auto physical = static_cast<VkPhysicalDevice>(vulkanPhysicalDevice(vulkanIndex));
    if (physical == VK_NULL_HANDLE) return refuse("no such Vulkan adapter");
    if (bytes == 0 || bytes > (std::uint64_t{256} << 20) || repeats == 0) return refuse("a transfer of 1 byte to 256 MiB, at least once");

    std::uint32_t extensionCount = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &extensionCount, nullptr);
    std::vector<VkExtensionProperties> available(extensionCount);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &extensionCount, available.data());
    bool                     canImport = false;
    std::vector<const char*> extensions;
    for (const auto& e : available) {
        if (std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) canImport = true, extensions.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
        if (std::strcmp(e.extensionName, "VK_KHR_portability_subset") == 0) extensions.push_back("VK_KHR_portability_subset");
    }
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hostProperties{};
    hostProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = canImport ? &hostProperties : nullptr;
    vkGetPhysicalDeviceProperties2(physical, &properties);

    std::uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, families.data());
    std::uint32_t family = UINT32_MAX;
    for (std::uint32_t i = 0; i < familyCount && family == UINT32_MAX; ++i)
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) family = i;   // the queue the engine uploads on
    if (family == UINT32_MAX) return refuse("the adapter has no compute queue");

    // Slots of an arena, gone through in turn so that a transfer does not find its source in the caches of the processor.
    const std::size_t alignment = static_cast<std::size_t>(std::max<VkDeviceSize>(canImport ? hostProperties.minImportedHostPointerAlignment : 0, 4096));
    const std::size_t slot      = static_cast<std::size_t>(*layout::alignUp(bytes, alignment));
    const std::size_t slots     = std::clamp<std::size_t>((std::size_t{256} << 20) / slot, 1, 8);
    // The arena and its imports outlive the device that reads them: declared first.
    HostArena arena(slot * slots, alignment);
    if (arena.data == nullptr) return refuse("not enough memory for the arena");
    for (std::size_t i = 0; i < arena.size; ++i) arena.data[i] = static_cast<std::uint8_t>(i * 131 + (i >> 12));

    Probe                   probe;
    const float             priority = 1.0F;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = family;
    queueInfo.queueCount       = 1;
    queueInfo.pQueuePriorities = &priority;
    VkDeviceCreateInfo deviceInfo{};
    deviceInfo.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.queueCreateInfoCount    = 1;
    deviceInfo.pQueueCreateInfos       = &queueInfo;
    deviceInfo.enabledExtensionCount   = static_cast<std::uint32_t>(extensions.size());
    deviceInfo.ppEnabledExtensionNames = extensions.data();
    if (vkCreateDevice(physical, &deviceInfo, nullptr, &probe.device) != VK_SUCCESS) return refuse("vkCreateDevice failed");
    vkGetDeviceQueue(probe.device, family, 0, &probe.queue);
    vkGetPhysicalDeviceMemoryProperties(physical, &probe.memory);
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = family;
    poolInfo.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateCommandPool(probe.device, &poolInfo, nullptr, &probe.pool) != VK_SUCCESS || vkCreateFence(probe.device, &fenceInfo, nullptr, &probe.fence) != VK_SUCCESS) return refuse("no command pool or fence");
    VkCommandBufferAllocateInfo commandInfo{};
    commandInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commandInfo.commandPool        = probe.pool;
    commandInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandInfo.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(probe.device, &commandInfo, &probe.command) != VK_SUCCESS) return refuse("no command buffer");

    const VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    Probe::Buffer staging, local, back;
    if (!probe.make(slot, visible, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, staging) || !probe.make(slot, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, local) ||
        !probe.make(slot, visible, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, back))
        return refuse("cannot allocate the probe buffers");
    void *sent = nullptr, *received = nullptr;
    if (vkMapMemory(probe.device, staging.memory, 0, VK_WHOLE_SIZE, 0, &sent) != VK_SUCCESS || vkMapMemory(probe.device, back.memory, 0, VK_WHOLE_SIZE, 0, &received) != VK_SUCCESS)
        return refuse("cannot map the probe buffers");
    std::memset(sent, 0, slot);
    std::memset(received, 0, slot);

    const auto length = static_cast<std::size_t>(bytes);
    // `once(s)` brings the slot s of the arena into the device-local buffer.
    const auto time = [&](UploadTiming& route, const auto& once) {
        std::vector<double> seconds;
        for (unsigned r = 0; r < repeats + 1; ++r) {
            const auto start = std::chrono::steady_clock::now();
            if (!once(r % slots)) {
                route.reason = "a transfer could not be submitted";
                return;
            }
            if (r != 0) seconds.push_back(since(start));   // the first one warms the route
        }
        std::sort(seconds.begin(), seconds.end());
        route.available  = true;
        route.p50Seconds = seconds[seconds.size() / 2];
        route.p95Seconds = seconds[std::min(seconds.size() - 1, seconds.size() * 95 / 100)];
        const std::size_t last = repeats % slots;
        route.exact      = probe.copy(local.buffer, 0, back.buffer, 0, bytes) && std::memcmp(received, arena.data + last * slot, length) == 0;
        std::memset(received, 0, slot);
    };
    const auto staged = [&](std::size_t s) {
        std::memcpy(sent, arena.data + s * slot, length);
        return probe.copy(staging.buffer, 0, local.buffer, 0, bytes);
    };

    time(out[0], staged);
    {
        const auto start = std::chrono::steady_clock::now();
        out[1].reason    = arena.lock();
        out[1].setupSeconds = since(start);
        if (out[1].reason.empty()) time(out[1], staged);
        arena.unlock();
    }
    if (!canImport) out[2].reason = "the adapter has no VK_EXT_external_memory_host";
    else {
        const auto pointerProperties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(vkGetDeviceProcAddr(probe.device, "vkGetMemoryHostPointerPropertiesEXT"));
        VkMemoryHostPointerPropertiesEXT types{};
        types.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        Probe::Buffer imported;
        const auto    start = std::chrono::steady_clock::now();
        if (pointerProperties == nullptr || pointerProperties(probe.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, arena.data, &types) != VK_SUCCESS || types.memoryTypeBits == 0)
            out[2].reason = "the driver does not import these pages";
        // Coherent only: the arena is written by the processor and never mapped, so nothing would flush it.
        else if (!probe.make(arena.size, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, imported, arena.data, types.memoryTypeBits))
            out[2].reason = "the import of the arena was refused, or offers no coherent memory";
        else {
            out[2].setupSeconds = since(start);
            time(out[2], [&](std::size_t s) { return probe.copy(imported.buffer, s * slot, local.buffer, 0, bytes); });
        }
    }
    return out;
}

#endif   // LOCALMIND_VULKAN

}   // namespace lm::hw
