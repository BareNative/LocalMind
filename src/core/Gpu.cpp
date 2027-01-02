// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: GPU adapters through Vulkan: enumeration, memory budget, host-to-device and host-import probes, on Windows, Linux and macOS (MoltenVK).
// Thread: thread-safe (each Vulkan instance created once, mutex on the capability cache) | Alloc: heap
// LLM: The only place that creates Vulkan instances: a handle of one never goes with a device of the other, and the second changes the environment, so only before any thread; on macOS the loader is pointed at the MoltenVK of the executable folder

module;
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>
#if defined(LOCALMIND_VULKAN)
#include <vulkan/vulkan.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <filesystem>
#endif
#endif
module lm.hw;
import lm.json;
import lm.util;

namespace lm::hw {

#if !defined(LOCALMIND_VULKAN)

std::vector<Gpu> enumerateVulkan() {
    return {};
}
std::string vulkanUnavailable() {
    return "LocalMind a été construit sans Vulkan";
}
DeviceBudget deviceBudget(int, std::uint64_t) {
    return {};
}
bool vulkanMemoryBudget(int, std::uint64_t&, std::uint64_t&, std::uint64_t&, std::uint64_t*) {
    return false;
}
GpuBench benchGpuTransfer(int vulkanIndex, const Progress&, const std::vector<BackgroundLoad>&) {
    GpuBench bench;
    bench.vulkanIndex = vulkanIndex;
    bench.error       = "LocalMind was built without Vulkan";
    return bench;
}
void          showHiddenCopyEngines() {}
bool          hidesCopyEngines(int) { return false; }
VulkanAdapter vulkanAdapter(int, bool) { return {}; }
void* vulkanPhysicalDevice(int) {
    return nullptr;
}
HostImport probeHostImport(int vulkanIndex, std::uint64_t) {
    HostImport probe;
    probe.vulkanIndex = vulkanIndex;
    probe.error       = "LocalMind was built without Vulkan";
    return probe;
}

#else

namespace {

    struct Instance {
        VkInstance                    handle = VK_NULL_HANDLE;
        std::vector<VkPhysicalDevice> devices;
        std::string                   error;
    };

    void create(Instance& made) {
        VkApplicationInfo app{};
        app.sType            = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "LocalMind";
        app.apiVersion       = VK_API_VERSION_1_2;
        VkInstanceCreateInfo info{};
        info.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        info.pApplicationInfo = &app;
        std::vector<const char*> extensions;
#if defined(__APPLE__)
        extensions.push_back("VK_KHR_portability_enumeration");
        info.flags |= 0x00000001;   // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
#endif
        info.enabledExtensionCount   = static_cast<std::uint32_t>(extensions.size());
        info.ppEnabledExtensionNames = extensions.data();
        if (const VkResult result = vkCreateInstance(&info, nullptr, &made.handle); result != VK_SUCCESS) {
            made.error = "vkCreateInstance failed (" + std::to_string(result) + ")";
            return;
        }
        std::uint32_t count = 0;
        vkEnumeratePhysicalDevices(made.handle, &count, nullptr);
        made.devices.resize(count);
        vkEnumeratePhysicalDevices(made.handle, &count, made.devices.data());
        made.devices.resize(count);
    }

    /// The Vulkan instance of the process, created on first use and never destroyed (drivers dislike late teardown).
    Instance& instance() {
        static Instance       shared;
        static std::once_flag once;
        std::call_once(once, [] {
#if defined(__APPLE__)
            // A packaged build carries its own MoltenVK next to the executable: the loader must be told, since it looks
            // for drivers in system folders only.
            if (!std::getenv("VK_DRIVER_FILES") && !std::getenv("VK_ICD_FILENAMES")) {
                char          buffer[4096];
                std::uint32_t size = sizeof buffer;
                if (_NSGetExecutablePath(buffer, &size) == 0) {
                    std::error_code    error;
                    const auto         manifest = std::filesystem::weakly_canonical(buffer, error).parent_path() / "MoltenVK_icd.json";
                    if (!error && std::filesystem::exists(manifest, error)) ::setenv("VK_DRIVER_FILES", manifest.c_str(), 0);
                }
            }
#endif
            create(shared);
        });
        return shared;
    }

    /// A second one, whose RADV shows the engines of the card that only copy: it hides them unless an option of its own is in the environment when
    /// an instance is created (docs/adr/0134). Empty until showHiddenCopyEngines() made it, and for good where nothing is hidden.
    Instance& unveiled() {
        static Instance shared;
        return shared;
    }

    bool showsCopyEngines(VkPhysicalDevice device) {
        std::uint32_t count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
        constexpr VkQueueFlags others = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_VIDEO_DECODE_BIT_KHR | VK_QUEUE_VIDEO_ENCODE_BIT_KHR;
        return std::ranges::any_of(families, [](const auto& f) { return (f.queueFlags & VK_QUEUE_TRANSFER_BIT) != 0 && (f.queueFlags & others) == 0; });
    }

    struct Identity {
        VkDriverId                              driver;
        VkPhysicalDeviceType                    type;
        std::array<std::uint8_t, VK_UUID_SIZE> uuid;
    };
    Identity identify(VkPhysicalDevice device) {
        VkPhysicalDeviceIDProperties identity{};
        identity.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceDriverProperties driver{};
        driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        driver.pNext = &identity;
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties.pNext = &driver;
        vkGetPhysicalDeviceProperties2(device, &properties);
        return {driver.driverID, properties.properties.deviceType, std::to_array(identity.deviceUUID)};
    }
    bool mayHideCopyEngines(VkPhysicalDevice device) {
        const Identity found = identify(device);
        return found.driver == VK_DRIVER_ID_MESA_RADV && found.type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !showsCopyEngines(device);
    }

    /// The adapter `vulkanIndex` as the second instance shows it, when that is what brings its copy engines into sight; else null.
    VkPhysicalDevice withCopyEngines(int vulkanIndex) {
        const auto& vk = instance();
        if (unveiled().devices.empty() || vulkanIndex < 0 || static_cast<std::size_t>(vulkanIndex) >= vk.devices.size()) return VK_NULL_HANDLE;
        const VkPhysicalDevice plain = vk.devices[static_cast<std::size_t>(vulkanIndex)];
        if (!mayHideCopyEngines(plain)) return VK_NULL_HANDLE;
        const Identity wanted = identify(plain);
        for (const VkPhysicalDevice device : unveiled().devices)
            if (const Identity found = identify(device); found.driver == wanted.driver && found.uuid == wanted.uuid && showsCopyEngines(device)) return device;
        return VK_NULL_HANDLE;
    }

    bool hasExtension(VkPhysicalDevice device, const char* name) {
        std::uint32_t count = 0;
        vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr);
        std::vector<VkExtensionProperties> extensions(count);
        vkEnumerateDeviceExtensionProperties(device, nullptr, &count, extensions.data());
        return std::any_of(extensions.begin(), extensions.end(), [&](const auto& e) { return std::strcmp(e.extensionName, name) == 0; });
    }

    /// Lower-case hexadecimal digits of an identifier; empty when the driver left it at zero.
    std::string hexadecimal(const std::uint8_t* bytes, std::size_t count) {
        if (std::all_of(bytes, bytes + count, [](std::uint8_t b) { return b == 0; })) return {};
        std::string out;
        for (std::size_t i = 0; i < count; ++i) {
            constexpr char digits[] = "0123456789abcdef";
            out += digits[bytes[i] >> 4];
            out += digits[bytes[i] & 0x0f];
        }
        return out;
    }

    std::string vendorName(std::uint32_t id) {
        switch (id) {
        case 0x1002: return "AMD";
        case 0x10de: return "NVIDIA";
        case 0x8086: return "Intel";
        case 0x106b: return "Apple";
        case 0x10005: return "Mesa";
        default: return "unknown";
        }
    }

    std::uint32_t findMemoryType(const VkPhysicalDeviceMemoryProperties& memory, std::uint32_t typeBits, VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags avoided = 0) {
        for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i)
            if ((typeBits & (1U << i)) && (memory.memoryTypes[i].propertyFlags & wanted) == wanted && (memory.memoryTypes[i].propertyFlags & avoided) == 0) return i;
        return UINT32_MAX;
    }

}   // namespace

void showHiddenCopyEngines() {
#if defined(__linux__)
    if (!unveiled().devices.empty() || std::ranges::none_of(instance().devices, mayHideCopyEngines)) return;
    constexpr const char* name   = "RADV_EXPERIMENTAL";
    const char* const     before = std::getenv(name);
    const std::string     kept   = before ? before : "";
    ::setenv(name, (kept.empty() ? std::string("transfer_queue") : kept + ",transfer_queue").c_str(), 1);
    create(unveiled());
    if (before) ::setenv(name, kept.c_str(), 1);   // neither the first instance nor another program sees the option
    else ::unsetenv(name);
#endif
}

bool hidesCopyEngines(int vulkanIndex) { return withCopyEngines(vulkanIndex) != VK_NULL_HANDLE; }

VulkanAdapter vulkanAdapter(int vulkanIndex, bool copyEngines) {
    if (copyEngines)
        if (const VkPhysicalDevice device = withCopyEngines(vulkanIndex); device != VK_NULL_HANDLE) return {unveiled().handle, device};
    return {instance().handle, vulkanPhysicalDevice(vulkanIndex)};
}
void* vulkanPhysicalDevice(int vulkanIndex) {
    auto& vk = instance();
    return vulkanIndex >= 0 && static_cast<std::size_t>(vulkanIndex) < vk.devices.size() ? vk.devices[static_cast<std::size_t>(vulkanIndex)] : nullptr;
}

std::string vulkanUnavailable() {
    const auto& vk = instance();
    if (!vk.error.empty()) return vk.error;
    return vk.devices.empty() ? "aucun pilote Vulkan ne montre d'adaptateur" : "";
}

std::vector<Gpu> enumerateVulkan() {
    std::vector<Gpu> gpus;
    auto&            vk = instance();
    for (std::size_t index = 0; index < vk.devices.size(); ++index) {
        const VkPhysicalDevice device = vk.devices[index];

        VkPhysicalDeviceDriverProperties driver{};
        driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        VkPhysicalDeviceMaintenance3Properties maintenance3{};
        maintenance3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
        maintenance3.pNext = &driver;
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{};
        pci.sType          = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
        const bool hasPci  = hasExtension(device, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
        if (hasPci) driver.pNext = &pci;
        VkPhysicalDeviceIDProperties identity{};
        identity.sType     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        identity.pNext     = driver.pNext;
        driver.pNext       = &identity;
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties.pNext = &maintenance3;
        vkGetPhysicalDeviceProperties2(device, &properties);

        VkPhysicalDeviceShaderFloat16Int8Features float16Int8{};
        float16Int8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        VkPhysicalDeviceFeatures2 features{};
        features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features.pNext = &float16Int8;
        vkGetPhysicalDeviceFeatures2(device, &features);

        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(device, &memory);

        Gpu gpu;
        gpu.vulkanIndex = static_cast<int>(index);
        gpu.name        = properties.properties.deviceName;
        gpu.vendorId    = properties.properties.vendorID;
        gpu.deviceId    = properties.properties.deviceID;
        gpu.vendor      = vendorName(gpu.vendorId);
        gpu.uuid        = hexadecimal(identity.deviceUUID, VK_UUID_SIZE);
        if (identity.deviceLUIDValid == VK_TRUE) {
            gpu.luid     = hexadecimal(identity.deviceLUID, VK_LUID_SIZE);
            gpu.nodeMask = identity.deviceNodeMask;
        }
        switch (properties.properties.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: gpu.kind = GpuKind::discrete; break;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: gpu.kind = GpuKind::integrated; break;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: gpu.kind = GpuKind::software; break;
        default: gpu.kind = GpuKind::other;
        }
        gpu.driver = std::string(driver.driverName) + " " + driver.driverInfo;
        const auto version = properties.properties.apiVersion;
        gpu.apiVersion     = std::to_string(VK_API_VERSION_MAJOR(version)) + "." + std::to_string(VK_API_VERSION_MINOR(version)) + "." + std::to_string(VK_API_VERSION_PATCH(version));
        for (std::uint32_t h = 0; h < memory.memoryHeapCount; ++h) {
            if (memory.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) gpu.vramTotalBytes += memory.memoryHeaps[h].size;
            else gpu.sharedTotalBytes += memory.memoryHeaps[h].size;
        }
        if (hasPci) {
            char address[32];
            std::snprintf(address, sizeof address, "%04x:%02x:%02x.%x", pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction);
            gpu.pciAddress = address;
        }
        gpu.fp16               = float16Int8.shaderFloat16 == VK_TRUE;
        gpu.int8               = float16Int8.shaderInt8 == VK_TRUE;
        gpu.int16              = features.features.shaderInt16 == VK_TRUE;
        gpu.maxAllocationBytes = maintenance3.maxMemoryAllocationSize;
        gpus.push_back(std::move(gpu));
    }
    return gpus;
}

bool vulkanMemoryBudget(int vulkanIndex, std::uint64_t& deviceUsed, std::uint64_t& deviceBudget, std::uint64_t& sharedUsed, std::uint64_t* sharedBudget) {
    auto& vk = instance();
    if (vulkanIndex < 0 || static_cast<std::size_t>(vulkanIndex) >= vk.devices.size()) return false;
    const VkPhysicalDevice device = vk.devices[static_cast<std::size_t>(vulkanIndex)];
    static std::vector<int> supported;   // -1 unknown, 0 no, 1 yes
    static std::mutex       mutex;
    {
        const std::scoped_lock lock(mutex);
        if (supported.size() < vk.devices.size()) supported.resize(vk.devices.size(), -1);
        int& known = supported[static_cast<std::size_t>(vulkanIndex)];
        if (known < 0) known = hasExtension(device, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) ? 1 : 0;
        if (known == 0) return false;
    }
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 memory{};
    memory.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    memory.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(device, &memory);
    deviceUsed = deviceBudget = sharedUsed = 0;
    if (sharedBudget != nullptr) *sharedBudget = UINT64_MAX;   // no such heap
    for (std::uint32_t h = 0; h < memory.memoryProperties.memoryHeapCount; ++h) {
        if (memory.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            deviceUsed += budget.heapUsage[h];
            deviceBudget += budget.heapBudget[h];
        }
        else {
            sharedUsed += budget.heapUsage[h];
            if (sharedBudget != nullptr) *sharedBudget = (*sharedBudget == UINT64_MAX ? 0 : *sharedBudget) + budget.heapBudget[h];
        }
    }
    return true;
}

namespace {
    /// Allocates device memory piece by piece up to `bound`, frees it, and tells how much was obtained.
    std::uint64_t reservable(VkPhysicalDevice physical, std::uint64_t bound) {
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
        std::uint32_t type = findMemoryType(memory, UINT32_MAX, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (type == UINT32_MAX) type = findMemoryType(memory, UINT32_MAX, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (type == UINT32_MAX) return 0;
        bound = std::min<std::uint64_t>(bound, memory.memoryHeaps[memory.memoryTypes[type].heapIndex].size);

        std::uint32_t familyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, families.data());
        std::uint32_t family = 0;
        while (family < familyCount && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        if (family == familyCount) return 0;

        const float             priority = 1.0F;
        VkDeviceQueueCreateInfo queueInfo{};
        queueInfo.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueInfo.queueFamilyIndex = family;
        queueInfo.queueCount       = 1;
        queueInfo.pQueuePriorities = &priority;
        VkDeviceCreateInfo deviceInfo{};
        deviceInfo.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceInfo.queueCreateInfoCount = 1;
        deviceInfo.pQueueCreateInfos    = &queueInfo;
        std::vector<const char*> extensions;
        if (hasExtension(physical, "VK_KHR_portability_subset")) extensions.push_back("VK_KHR_portability_subset");
        deviceInfo.enabledExtensionCount   = static_cast<std::uint32_t>(extensions.size());
        deviceInfo.ppEnabledExtensionNames = extensions.data();
        VkDevice device                    = VK_NULL_HANDLE;
        if (vkCreateDevice(physical, &deviceInfo, nullptr, &device) != VK_SUCCESS) return 0;

        std::vector<VkDeviceMemory> kept;
        const auto reservation = reserveUpTo(bound, std::uint64_t{256} << 20, std::uint64_t{16} << 20, [&](std::uint64_t bytes) {
            VkMemoryAllocateInfo allocation{};
            allocation.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocation.allocationSize  = bytes;
            allocation.memoryTypeIndex = type;
            VkDeviceMemory block       = VK_NULL_HANDLE;
            if (vkAllocateMemory(device, &allocation, nullptr, &block) != VK_SUCCESS) return false;
            kept.push_back(block);
            return true;
        });
        for (const VkDeviceMemory block : kept) vkFreeMemory(device, block, nullptr);
        vkDestroyDevice(device, nullptr);
        return reservation.bytes;
    }
}   // namespace

DeviceBudget deviceBudget(int vulkanIndex, std::uint64_t bound) {
    std::uint64_t used = 0, budget = 0, shared = 0;
    // A budget of zero the driver gives is a figure: nothing is left. Only the absence of the extension is unknown.
    if (vulkanMemoryBudget(vulkanIndex, used, budget, shared)) return {budget > used ? budget - used : 0, true};
    auto& vk = instance();
    if (vulkanIndex < 0 || static_cast<std::size_t>(vulkanIndex) >= vk.devices.size()) return {};
    return {reservable(vk.devices[static_cast<std::size_t>(vulkanIndex)], bound), false};
}

GpuBench benchGpuTransfer(int vulkanIndex, const Progress& progress, const std::vector<BackgroundLoad>& beside) {
    GpuBench bench;
    bench.vulkanIndex = vulkanIndex;
    auto& vk          = instance();
    if (!vk.error.empty()) {
        bench.error = vk.error;
        return bench;
    }
    if (vulkanIndex < 0 || static_cast<std::size_t>(vulkanIndex) >= vk.devices.size()) {
        bench.error = "no such Vulkan adapter";
        return bench;
    }
    const VkPhysicalDevice physical = vk.devices[static_cast<std::size_t>(vulkanIndex)];

    std::uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, families.data());
    std::uint32_t family = UINT32_MAX;
    for (std::uint32_t i = 0; i < familyCount; ++i)
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            family = i;
            break;
        }
    if (family == UINT32_MAX) {
        bench.error = "the adapter has no compute queue";
        return bench;
    }

    // A second queue carries the traffic against the measured one: of a family that only transfers when there is one (the
    // copy engines of a discrete card), else another queue of the compute family.
    std::uint32_t reverseFamily = UINT32_MAX, reverseQueue = 0;
    for (std::uint32_t i = 0; i < familyCount; ++i)
        if (i != family && (families[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(families[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT))) {
            reverseFamily = i;
            break;
        }
    if (reverseFamily == UINT32_MAX && families[family].queueCount > 1) reverseFamily = family, reverseQueue = 1;

    const float             priorities[] = {1.0F, 1.0F};
    VkDeviceQueueCreateInfo queueInfos[2]{};
    queueInfos[0].sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfos[0].queueFamilyIndex = family;
    queueInfos[0].queueCount       = reverseFamily == family ? 2 : 1;
    queueInfos[0].pQueuePriorities = priorities;
    queueInfos[1]                  = queueInfos[0];
    queueInfos[1].queueFamilyIndex = reverseFamily;
    queueInfos[1].queueCount       = 1;
    VkDeviceCreateInfo deviceInfo{};
    deviceInfo.sType                = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.queueCreateInfoCount = reverseFamily != UINT32_MAX && reverseFamily != family ? 2 : 1;
    deviceInfo.pQueueCreateInfos    = queueInfos;
    std::vector<const char*> extensions;
    if (hasExtension(physical, "VK_KHR_portability_subset")) extensions.push_back("VK_KHR_portability_subset");
    deviceInfo.enabledExtensionCount   = static_cast<std::uint32_t>(extensions.size());
    deviceInfo.ppEnabledExtensionNames = extensions.data();
    VkDevice device                    = VK_NULL_HANDLE;
    if (vkCreateDevice(physical, &deviceInfo, nullptr, &device) != VK_SUCCESS) {
        bench.error = "vkCreateDevice failed";
        return bench;
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, family, 0, &queue);

    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);

    const VkDeviceSize size = VkDeviceSize{256} << 20;
    struct Buffer {
        VkBuffer       buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };
    const auto makeBuffer = [&](VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags avoided, Buffer& out) {
        VkBufferCreateInfo info{};
        info.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size        = size;
        info.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &info, nullptr, &out.buffer) != VK_SUCCESS) return false;
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device, out.buffer, &requirements);
        std::uint32_t type = findMemoryType(memory, requirements.memoryTypeBits, wanted, avoided);
        if (type == UINT32_MAX) type = findMemoryType(memory, requirements.memoryTypeBits, wanted);
        if (type == UINT32_MAX) return false;
        VkMemoryAllocateInfo allocation{};
        allocation.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocation.allocationSize  = requirements.size;
        allocation.memoryTypeIndex = type;
        if (vkAllocateMemory(device, &allocation, nullptr, &out.memory) != VK_SUCCESS) return false;
        return vkBindBufferMemory(device, out.buffer, out.memory, 0) == VK_SUCCESS;
    };

    Buffer          host, local;
    VkCommandPool   pool  = VK_NULL_HANDLE;
    VkFence         fence = VK_NULL_HANDLE;
    const auto      destroy = [&] {
        vkDeviceWaitIdle(device);
        if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
        if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, pool, nullptr);
        for (Buffer* b : {&host, &local}) {
            if (b->buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, b->buffer, nullptr);
            if (b->memory != VK_NULL_HANDLE) vkFreeMemory(device, b->memory, nullptr);
        }
        vkDestroyDevice(device, nullptr);
    };

    // Host side: mapped system memory. Device side: memory the host cannot see, when the adapter has such a type.
    if (!makeBuffer(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host) ||
        !makeBuffer(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, local)) {
        bench.error = "cannot allocate the probe buffers (256 MiB on each side)";
        destroy();
        return bench;
    }
    void* mapped = nullptr;
    if (vkMapMemory(device, host.memory, 0, size, 0, &mapped) != VK_SUCCESS) {
        bench.error = "cannot map the host buffer";
        destroy();
        return bench;
    }
    std::memset(mapped, 0x5a, static_cast<std::size_t>(size));   // touch every page before timing

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = family;
    poolInfo.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vkCreateCommandPool(device, &poolInfo, nullptr, &pool);
    VkCommandBufferAllocateInfo commandInfo{};
    commandInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commandInfo.commandPool        = pool;
    commandInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandInfo.commandBufferCount = 1;
    VkCommandBuffer command        = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &commandInfo, &command);
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(device, &fenceInfo, nullptr, &fence);

    // Seconds from the submission of a copy to its end; 0 when it could not be submitted.
    const auto timed = [&](VkBuffer source, VkBuffer destination, VkDeviceSize bytes) {
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(command, &begin);
        VkBufferCopy region{0, 0, bytes};
        vkCmdCopyBuffer(command, source, destination, 1, &region);
        vkEndCommandBuffer(command);
        VkSubmitInfo submit{};
        submit.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers    = &command;
        vkResetFences(device, 1, &fence);
        const double start = util::seconds();
        if (vkQueueSubmit(queue, 1, &submit, fence) != VK_SUCCESS) return 0.0;
        vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
        return util::seconds() - start;
    };
    const auto copy = [&](VkBuffer source, VkBuffer destination) {
        const double elapsed = timed(source, destination, size);
        return elapsed > 0 ? static_cast<double>(size) / elapsed / 1.0e9 : 0.0;
    };

    copy(host.buffer, local.buffer);   // first use pays for page table set-up on both sides
    for (int round = 0; round < 4; ++round) {
        if (progress) progress(0.1 + 0.1 * round, "pcie: host to device");
        bench.uploadGBps = std::max(bench.uploadGBps, copy(host.buffer, local.buffer));
    }
    for (int round = 0; round < 4; ++round) {
        if (progress) progress(0.5 + 0.1 * round, "pcie: device to host");
        bench.downloadGBps = std::max(bench.downloadGBps, copy(local.buffer, host.buffer));
    }

    // A pattern that goes to the adapter and comes back as it was: both directions carry the data they were given.
    bool verified = false;
    {
        const std::size_t checked = 64 << 20;
        auto* const       words   = static_cast<std::uint32_t*>(mapped);
        const auto        pattern = [](std::size_t i) { return static_cast<std::uint32_t>(i) * 2654435761U + 1U; };
        for (std::size_t i = 0; i < checked / 4; ++i) words[i] = pattern(i);
        const bool sent = timed(host.buffer, local.buffer, checked) > 0;
        std::memset(mapped, 0, checked);
        if (sent && timed(local.buffer, host.buffer, checked) > 0) {
            verified = true;
            for (std::size_t i = 0; verified && i < checked / 4; ++i) verified = words[i] == pattern(i);
        }
    }

    // By size, from a few values of an activation to a slab of weights; 3456 KiB is an expert of Mistral 5 Nano.
    constexpr VkDeviceSize sizes[] = {4 << 10, 16 << 10, 256 << 10, 3456 << 10, 64 << 20};
    const auto             measureOne = [&](LinkLoad load, bool up) {
        DirectedLink link;
        link.from     = up ? "host" : "";
        link.to       = up ? "" : "host";
        link.load     = load;
        link.verified = verified;
        for (const VkDeviceSize bytes : sizes) {
            const int           rounds = bytes <= (256 << 10) ? 64 : bytes <= (4 << 20) ? 32 : 12;
            std::vector<double> times;
            for (int round = 0; round < rounds; ++round) {
                const double elapsed = up ? timed(host.buffer, local.buffer, bytes) : timed(local.buffer, host.buffer, bytes);
                if (elapsed > 0) times.push_back(elapsed * 1.0e6);
            }
            if (!times.empty()) link.points.push_back(linkPoint(bytes, std::move(times)));
        }
        bench.links.push_back(std::move(link));
    };
    const auto measure = [&](LinkLoad load) { measureOne(load, true), measureOne(load, false); };

    if (progress) progress(0.9, "pcie: by size");
    measure(LinkLoad::idle);
    for (const auto& background : beside) {
        if (progress) progress(0.93, std::string("pcie: beside ") + name(background.load));
        std::atomic<bool> stop{false}, ready{false}, over{false};
        bool              kept = false;
        std::thread       worker([&] {
            kept = background.run(stop, ready);
            over = true;
        });
        while (!ready && !over) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (ready) measure(background.load);
        stop = true;
        worker.join();
        if (ready && !kept) bench.links.resize(bench.links.size() - 2);   // as good as idle: both directions are dropped
    }
    if (reverseFamily != UINT32_MAX) {
        if (progress) progress(0.97, "pcie: against reverse traffic");
        VkQueue back = VK_NULL_HANDLE;
        vkGetDeviceQueue(device, reverseFamily, reverseQueue, &back);
        // Each direction is measured while the other runs on the second queue, in buffers of its own.
        const VkDeviceSize load = VkDeviceSize{64} << 20;
        Buffer             backHost, backLocal;
        VkCommandPool      backPool  = VK_NULL_HANDLE;
        VkFence            backFence = VK_NULL_HANDLE;
        poolInfo.queueFamilyIndex    = reverseFamily;
        fenceInfo.flags              = 0;
        if (makeBuffer(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, backHost) &&
            makeBuffer(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, backLocal) &&
            vkCreateCommandPool(device, &poolInfo, nullptr, &backPool) == VK_SUCCESS && vkCreateFence(device, &fenceInfo, nullptr, &backFence) == VK_SUCCESS) {
            VkCommandBuffer backCommand = VK_NULL_HANDLE;
            commandInfo.commandPool     = backPool;
            const bool allocated        = vkAllocateCommandBuffers(device, &commandInfo, &backCommand) == VK_SUCCESS;
            for (const bool up : {true, false}) {
                if (!allocated) break;   // the reverse traffic stays unknown
                VkCommandBufferBeginInfo begin{};
                begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                vkResetCommandBuffer(backCommand, 0);
                vkBeginCommandBuffer(backCommand, &begin);
                VkBufferCopy region{0, 0, load};
                vkCmdCopyBuffer(backCommand, up ? backLocal.buffer : backHost.buffer, up ? backHost.buffer : backLocal.buffer, 1, &region);
                vkEndCommandBuffer(backCommand);
                std::atomic<bool> stop{false}, failed{false};
                std::thread       worker([&] {
                    VkSubmitInfo submit{};
                    submit.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    submit.commandBufferCount = 1;
                    submit.pCommandBuffers    = &backCommand;
                    while (!stop) {
                        vkResetFences(device, 1, &backFence);
                        if (vkQueueSubmit(back, 1, &submit, backFence) != VK_SUCCESS) {
                            failed = true;
                            return;
                        }
                        vkWaitForFences(device, 1, &backFence, VK_TRUE, UINT64_MAX);
                    }
                });
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                measureOne(LinkLoad::reverse, up);
                stop = true;
                worker.join();
                if (failed) bench.links.pop_back();   // nothing ran against it
            }
        }
        if (backFence != VK_NULL_HANDLE) vkDestroyFence(device, backFence, nullptr);
        if (backPool != VK_NULL_HANDLE) vkDestroyCommandPool(device, backPool, nullptr);
        for (Buffer* b : {&backHost, &backLocal}) {
            if (b->buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, b->buffer, nullptr);
            if (b->memory != VK_NULL_HANDLE) vkFreeMemory(device, b->memory, nullptr);
        }
    }
    vkUnmapMemory(device, host.memory);
    destroy();
    if (progress) progress(1.0, "pcie: done");
    return bench;
}

namespace {

    /// The Vulkan objects of one host import probe, given back in the order their uses require.
    struct ImportProbe {
        struct Buffer {
            VkBuffer       buffer = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
        };
        struct HostRegion {   // what is imported: it must outlive the memory made of it, so it is freed last
            void*       at        = nullptr;
            std::size_t alignment = 0;
            ~HostRegion() {
                if (at) ::operator delete(at, std::align_val_t{alignment});
            }
        } region;
        VkDevice      device = VK_NULL_HANDLE;
        Buffer        imported, staging, local;
        std::vector<Buffer> pieces;   // of the region the driver allocates
        VkCommandPool pool  = VK_NULL_HANDLE;
        VkFence       fence = VK_NULL_HANDLE;

        void release(const Buffer& b) const {
            if (b.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, b.buffer, nullptr);
            if (b.memory != VK_NULL_HANDLE) vkFreeMemory(device, b.memory, nullptr);   // which unmaps it
        }
        void releasePieces() {
            for (const auto& piece : pieces) release(piece);
            pieces.clear();
        }

        ~ImportProbe() {
            if (device == VK_NULL_HANDLE) return;
            vkDeviceWaitIdle(device);
            if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
            if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, pool, nullptr);
            releasePieces();
            for (const Buffer* b : {&imported, &staging, &local}) release(*b);
            vkDestroyDevice(device, nullptr);
        }
    };

}   // namespace

HostImport probeHostImport(int vulkanIndex, std::uint64_t arenaBytes) {
    HostImport probe;
    probe.vulkanIndex = vulkanIndex;
    const auto failed = [&](const char* why) {
        probe.error = why;
        return probe;
    };
    auto& vk = instance();
    if (!vk.error.empty()) return failed(vk.error.c_str());
    if (vulkanIndex < 0 || static_cast<std::size_t>(vulkanIndex) >= vk.devices.size()) return failed("no such Vulkan adapter");
    const VkPhysicalDevice physical = vk.devices[static_cast<std::size_t>(vulkanIndex)];
    probe.extension                 = hasExtension(physical, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    if (probe.extension) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT host{};
        host.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties.pNext = &host;
        vkGetPhysicalDeviceProperties2(physical, &properties);
        probe.alignment = host.minImportedHostPointerAlignment;
        if (probe.alignment == 0) return failed("the driver reports no alignment");
    }

    std::uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &familyCount, families.data());
    std::uint32_t family = 0;
    while (family < familyCount && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
    if (family == familyCount) return failed("the adapter has no compute queue");

    ImportProbe             own;
    const float             priority = 1.0F;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = family;
    queueInfo.queueCount       = 1;
    queueInfo.pQueuePriorities = &priority;
    std::vector<const char*> extensions;
    if (probe.extension) extensions.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    if (hasExtension(physical, "VK_KHR_portability_subset")) extensions.push_back("VK_KHR_portability_subset");
    VkDeviceCreateInfo deviceInfo{};
    deviceInfo.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.queueCreateInfoCount    = 1;
    deviceInfo.pQueueCreateInfos       = &queueInfo;
    deviceInfo.enabledExtensionCount   = static_cast<std::uint32_t>(extensions.size());
    deviceInfo.ppEnabledExtensionNames = extensions.data();
    if (vkCreateDevice(physical, &deviceInfo, nullptr, &own.device) != VK_SUCCESS) {
        own.device = VK_NULL_HANDLE;
        return failed("vkCreateDevice failed");
    }
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(own.device, family, 0, &queue);
    const std::uint64_t alignment = std::max<std::uint64_t>(probe.alignment, 4096);
    const std::uint64_t size      = (std::max<std::uint64_t>(arenaBytes, alignment) + alignment - 1) / alignment * alignment;
    probe.arenaBytes              = size;

    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    constexpr auto     handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    const auto         usage  = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size        = size;
    bufferInfo.usage       = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    const std::uint64_t window = std::min<std::uint64_t>(size, std::uint64_t{64} << 20);
    const auto          make   = [&](VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags avoided, std::uint64_t bytes, ImportProbe::Buffer& out) {
        bufferInfo.pNext = nullptr;
        bufferInfo.size  = bytes;
        if (vkCreateBuffer(own.device, &bufferInfo, nullptr, &out.buffer) != VK_SUCCESS) return false;
        VkMemoryRequirements needed{};
        vkGetBufferMemoryRequirements(own.device, out.buffer, &needed);
        std::uint32_t type = findMemoryType(memory, needed.memoryTypeBits, wanted, avoided);
        if (type == UINT32_MAX) type = findMemoryType(memory, needed.memoryTypeBits, wanted);
        if (type == UINT32_MAX) return false;
        VkMemoryAllocateInfo plain{};
        plain.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        plain.allocationSize  = needed.size;
        plain.memoryTypeIndex = type;
        return vkAllocateMemory(own.device, &plain, nullptr, &out.memory) == VK_SUCCESS && vkBindBufferMemory(own.device, out.buffer, out.memory, 0) == VK_SUCCESS;
    };
    void* mapped = nullptr;
    if (!make(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, window, own.staging) ||
        !make(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, window, own.local) || vkMapMemory(own.device, own.staging.memory, 0, window, 0, &mapped) != VK_SUCCESS)
        return failed("cannot allocate the buffers to compare with");
    auto* const staged = static_cast<std::uint8_t*>(mapped);
    std::memset(staged, 0, static_cast<std::size_t>(window));

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = family;
    poolInfo.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateCommandPool(own.device, &poolInfo, nullptr, &own.pool) != VK_SUCCESS || vkCreateFence(own.device, &fenceInfo, nullptr, &own.fence) != VK_SUCCESS)
        return failed("cannot create the command pool");
    VkCommandBufferAllocateInfo commandInfo{};
    commandInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commandInfo.commandPool        = own.pool;
    commandInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandInfo.commandBufferCount = 1;
    VkCommandBuffer command        = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(own.device, &commandInfo, &command) != VK_SUCCESS) return failed("cannot allocate a command buffer");

    // Milliseconds of one copy, from submission to end; negative when it could not be submitted.
    const auto copy = [&](VkBuffer source, std::uint64_t from, VkBuffer destination, std::uint64_t to, std::uint64_t count) {
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(command, &begin);
        // What the host wrote and what an earlier copy wrote are both read by this one.
        VkMemoryBarrier barrier{};
        barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        const VkBufferCopy region{from, to, count};
        vkCmdCopyBuffer(command, source, destination, 1, &region);
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
        vkEndCommandBuffer(command);
        VkSubmitInfo submit{};
        submit.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers    = &command;
        vkResetFences(own.device, 1, &own.fence);
        const double start = util::seconds();
        if (vkQueueSubmit(queue, 1, &submit, own.fence) != VK_SUCCESS || vkWaitForFences(own.device, 1, &own.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return -1.0;
        return (util::seconds() - start) * 1000.0;
    };

    // Median milliseconds of a small staged copy: what a submission costs, apart from the bytes it moves.
    const auto submission = [&] {
        std::vector<double> times;
        for (int round = 0; round < 32; ++round)
            if (const double taken = copy(own.staging.buffer, 0, own.local.buffer, 0, 4096); taken >= 0) times.push_back(taken);
        std::ranges::sort(times);
        return times.empty() ? 0.0 : times[times.size() / 2];
    };
    probe.submissionMsBefore = submission();

    // The region as the host and the device see it: one import, or as many pieces as the driver made.
    struct View {
        std::uint8_t* host   = nullptr;
        VkBuffer      buffer = VK_NULL_HANDLE;
        std::uint64_t bytes  = 0;
    };
    // Written twice after the device knows the region: it copies what the region holds now, not what it held then.
    const auto verify = [&](std::span<const View> views) {
        for (const std::uint32_t seed : {1U, 77U})
            for (const View& view : views) {
                for (std::uint64_t at = 0; at + 4 <= view.bytes; at += 4) {
                    const std::uint32_t word = static_cast<std::uint32_t>(at / 4) * 2654435761U + seed;
                    std::memcpy(view.host + at, &word, 4);
                }
                for (std::uint64_t at = 0; at < view.bytes; at += window) {
                    const std::uint64_t count = std::min(window, view.bytes - at);
                    std::memset(staged, 0, static_cast<std::size_t>(count));
                    if (copy(view.buffer, at, own.local.buffer, 0, count) < 0 || copy(own.local.buffer, 0, own.staging.buffer, 0, count) < 0 ||
                        std::memcmp(staged, view.host + at, static_cast<std::size_t>(count)) != 0)
                        return false;
                }
            }
        return true;
    };
    // Median milliseconds to bring `count` bytes of the region to the device, straight or through the staging buffer. Another part of
    // the region each time, so that the host copy does not come out of the processor's cache.
    const auto timed = [&](std::span<const View> views, std::uint64_t count, bool through) {
        std::vector<double> times;
        std::uint64_t       at = 0;
        std::size_t         in = 0;
        for (int round = 0; round < 16; ++round) {
            if (at + count > views[in].bytes) at = 0, in = (in + 1) % views.size();
            if (count > views[in].bytes) continue;
            double copied = 0;
            if (through) {
                const double start = util::seconds();
                std::memcpy(staged, views[in].host + at, static_cast<std::size_t>(count));
                copied = (util::seconds() - start) * 1000.0;
            }
            if (const double sent = copy(through ? own.staging.buffer : views[in].buffer, through ? 0 : at, own.local.buffer, 0, count); sent >= 0) times.push_back(copied + sent);
            at += count;
        }
        std::ranges::sort(times);
        return times.empty() ? 0.0 : times[times.size() / 2];
    };
    // An expert of Mistral 5 Nano, ten of them (one token at one layer), and a slab.
    for (const std::uint64_t count : {std::uint64_t{3456} << 10, std::uint64_t{34560} << 10, std::uint64_t{64} << 20})
        if (count <= window) probe.points.push_back({.bytes = count});

    // The memory of the driver, in pieces: an allocation has a bound (maxMemoryAllocationSize, under 4 GiB on some drivers).
    {
        constexpr auto    cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        std::vector<View> views;
        const double      start = util::seconds();
        probe.allocated         = true;
        for (std::uint64_t left = size; probe.allocated && left > 0;) {
            const std::uint64_t bytes = std::min(left, std::uint64_t{1} << 30);
            void*               at    = nullptr;
            own.pieces.emplace_back();
            probe.allocated = make(cached, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bytes, own.pieces.back()) && vkMapMemory(own.device, own.pieces.back().memory, 0, bytes, 0, &at) == VK_SUCCESS;
            if (!probe.allocated) break;
            std::memset(at, 0, static_cast<std::size_t>(bytes));
            views.push_back({static_cast<std::uint8_t*>(at), own.pieces.back().buffer, bytes});
            left -= bytes;
        }
        if (probe.allocated) {
            probe.allocateMs            = (util::seconds() - start) * 1000.0;
            probe.submissionMsAllocated = submission();
            probe.allocatedVerified     = verify(views);
            for (auto& point : probe.points) point.stagedMs = timed(views, point.bytes, true), point.allocatedMs = timed(views, point.bytes, false);
        }
        own.releasePieces();
    }
    if (!probe.extension) {
        vkUnmapMemory(own.device, own.staging.memory);
        return probe;
    }

    const auto pointerProperties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(vkGetDeviceProcAddr(own.device, "vkGetMemoryHostPointerPropertiesEXT"));
    if (!pointerProperties) return failed("the driver lacks vkGetMemoryHostPointerPropertiesEXT");
    own.region.alignment = static_cast<std::size_t>(alignment);
    own.region.at        = ::operator new(static_cast<std::size_t>(size), std::align_val_t{own.region.alignment}, std::nothrow);
    if (!own.region.at) return failed("no memory for the region to import");
    auto* const bytes = static_cast<std::uint8_t*>(own.region.at);
    std::memset(bytes, 0, static_cast<std::size_t>(size));   // every page exists before it is imported

    VkMemoryHostPointerPropertiesEXT pointer{};
    pointer.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    if (pointerProperties(own.device, handle, own.region.at, &pointer) != VK_SUCCESS) return failed("the driver refuses the host pointer");
    VkExternalMemoryBufferCreateInfo external{};
    external.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    external.handleTypes = handle;
    bufferInfo.pNext     = &external;
    bufferInfo.size      = size;
    const double importStart = util::seconds();
    if (vkCreateBuffer(own.device, &bufferInfo, nullptr, &own.imported.buffer) != VK_SUCCESS) return failed("cannot create the imported buffer");
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(own.device, own.imported.buffer, &requirements);
    // A type that is not coherent would need flushes of the host's writes, which an arena filled by reads would not make.
    const std::uint32_t importType = findMemoryType(memory, requirements.memoryTypeBits & pointer.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (importType == UINT32_MAX || requirements.size > size) return failed("no coherent memory type takes the host pointer");
    VkImportMemoryHostPointerInfoEXT import{};
    import.sType        = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    import.handleType   = handle;
    import.pHostPointer = own.region.at;
    VkMemoryAllocateInfo allocation{};
    allocation.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocation.pNext           = &import;
    allocation.allocationSize  = size;
    allocation.memoryTypeIndex = importType;
    if (vkAllocateMemory(own.device, &allocation, nullptr, &own.imported.memory) != VK_SUCCESS) return failed("the import is refused");
    if (vkBindBufferMemory(own.device, own.imported.buffer, own.imported.memory, 0) != VK_SUCCESS) return failed("cannot bind the imported memory");
    probe.importMs = (util::seconds() - importStart) * 1000.0;
    probe.imported             = true;
    probe.submissionMsImported = submission();

    const View whole[] = {{bytes, own.imported.buffer, size}};
    probe.verified     = verify(whole);
    for (auto& point : probe.points) {
        point.importedMs = timed(whole, point.bytes, false);
        if (point.stagedMs == 0) point.stagedMs = timed(whole, point.bytes, true);   // the driver had no memory to give
    }
    vkUnmapMemory(own.device, own.staging.memory);
    return probe;
}

#endif   // LOCALMIND_VULKAN

Json toJson(const HostImport& probe) {
    Json points = Json::array();
    for (const auto& point : probe.points)
        points.push(Json::object().set("bytes", point.bytes).set("stagedMs", point.stagedMs).set("allocatedMs", point.allocatedMs).set("importedMs", point.importedMs));
    Json out = Json::object()
                   .set("vulkanIndex", probe.vulkanIndex)
                   .set("externalMemoryHost", probe.extension)
                   .set("alignment", probe.alignment)
                   .set("imported", probe.imported)
                   .set("verified", probe.verified)
                   .set("bytes", probe.arenaBytes)
                   .set("importMs", probe.importMs)
                   .set("allocated", probe.allocated)
                   .set("allocatedVerified", probe.allocatedVerified)
                   .set("allocateMs", probe.allocateMs)
                   .set("submissionMs", Json::object().set("before", probe.submissionMsBefore).set("allocated", probe.submissionMsAllocated).set("imported", probe.submissionMsImported))
                   .set("points", std::move(points));
    if (!probe.error.empty()) out.set("error", probe.error);
    return out;
}

}   // namespace lm::hw
