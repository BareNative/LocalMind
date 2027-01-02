// SPDX-License-Identifier: EUPL-1.2
// Author: Ambroise Leclerc
// Created: 2026-12-18
//
// LocalMind — core
// Role: Vulkan compute device: arenas of weights, matrix products, programs of chained steps, routed experts, device submissions.
// Thread: single (the engine serialises its calls), and three of its own that copy experts while a program runs | Alloc: heap-init (arenas at load)
// LLM: Shaders are in shaders/*.comp and compiled to SPIR-V by cmake/Shaders.cmake; a submission of run(operations) holds at most 2^20 floats of inputs and outputs; run(Program) records the barriers its steps need from the ranges they read and write, and orders those of a stopping program by them; the commands of a program that stops are kept for the next one like it, so whatever they name beside its steps must move `epoch` when it changes

module;
#include <stop_token>
#include <expected>
#include <functional>
#include <deque>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <cstring>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
#if defined(LOCALMIND_GPU_ENGINE)
#include <vulkan/vulkan.h>
#endif
module lm.compute;
import lm.execution;
import lm.segment;
import lm.steptimes;
import lm.timeline;
import lm.trials;
import lm.util;
import lm.hw;
import lm.kernels;
import lm.layout;

namespace lm::compute {

#if !defined(LOCALMIND_GPU_ENGINE)

bool available() {
    return false;
}
std::unique_ptr<Device> open(int, std::uint64_t, HostMemory, std::uint32_t, bool) {
    throw std::runtime_error("LocalMind was built without the GPU engine (Vulkan SDK or glslc missing)");
}

#else

namespace {

    const std::uint32_t matvecBf16Code[] = {
#include "matvec_bf16.spv.inc"
    };
    const std::uint32_t matvecFp8Code[] = {
#include "matvec_fp8.spv.inc"
    };
    const std::uint32_t matvecInt6Code[] = {
#include "matvec_int6.spv.inc"
    };
    const std::uint32_t matmatBf16Code[] = {
#include "matmat_bf16.spv.inc"
    };
    const std::uint32_t matmatFp8Code[] = {
#include "matmat_fp8.spv.inc"
    };
    const std::uint32_t weaveTokensCode[] = {
#include "weave_tokens.spv.inc"
    };
    const std::uint32_t gdpRecurWideCode[] = {
#include "gdp_recur_wide.spv.inc"
    };
#if defined(LOCALMIND_COOPMAT_SHADERS) && defined(VK_KHR_cooperative_matrix) && defined(VK_KHR_shader_bfloat16) && defined(VK_EXT_shader_float8)
#define LOCALMIND_COOPMAT 1
    const std::uint32_t packTokensCode[] = {
#include "pack_tokens.spv.inc"
    };
    const std::uint32_t coopmatBf16Code[] = {
#include "coopmat_bf16.spv.inc"
    };
    const std::uint32_t coopmatFp8Code[] = {
#include "coopmat_fp8.spv.inc"
    };
    const std::uint32_t coopmatInt8Code[] = {
#include "coopmat_int8.spv.inc"
    };
    const std::uint32_t coopmatInt6Code[] = {
#include "coopmat_int6.spv.inc"
    };
const std::uint32_t groupedCoopmatCode[] = {
#include "grouped_coopmat.spv.inc"
};
const std::uint32_t groupedCoopmatFoursCode[] = {
#include "grouped_coopmat_fours.spv.inc"
};
#endif
    const std::uint32_t matvecQ8Code[] = {
#include "matvec_q8_0.spv.inc"
    };
    const std::uint32_t matvecQ6Code[] = {
#include "matvec_q6_k.spv.inc"
    };
    const std::uint32_t matvecQ4Code[] = {
#include "matvec_q4_k.spv.inc"
    };
    const std::uint32_t matvecMxfp4Code[] = {
#include "matvec_mxfp4.spv.inc"
    };
    const std::uint32_t fakeQuantFp8Code[] = {
#include "fake_quant_fp8.spv.inc"
    };
    const std::uint32_t matvecW4A8Code[] = {
#include "matvec_w4a8.spv.inc"
    };
    const std::uint32_t quantizeInt8Code[] = {
#include "quantize_int8.spv.inc"
    };
    const std::uint32_t roundBf16Code[] = {
#include "round_bf16.spv.inc"
    };
    const std::uint32_t gdpConvolveCode[] = {
#include "gdp_convolve.spv.inc"
    };
    const std::uint32_t gdpRecurCode[] = {
#include "gdp_recur.spv.inc"
    };
    const std::uint32_t gdpGateCode[] = {
#include "gdp_gate.spv.inc"
    };
    const std::uint32_t mixStreamsCode[] = {
#include "mix_streams.spv.inc"
    };
    const std::uint32_t writeStreamsCode[] = {
#include "write_streams.spv.inc"
    };
    const std::uint32_t exactNormCode[] = {
#include "rms_norm_exact.spv.inc"
    };
    const std::uint32_t rmsNormCode[] = {
#include "rms_norm.spv.inc"
    };
    const std::uint32_t clampedRelu2Code[] = {
#include "clamped_relu2.spv.inc"
    };
    const std::uint32_t addCode[] = {
#include "add.spv.inc"
    };
    const std::uint32_t fakeQuantBlocksCode[] = {
#include "fake_quant_blocks.spv.inc"
    };
    const std::uint32_t sparseAttendCode[] = {
#include "sparse_attend.spv.inc"
    };
    const std::uint32_t topKCode[] = {
#include "top_k.spv.inc"
    };
    const std::uint32_t shortlistCode[] = {
#include "shortlist.spv.inc"
    };
    const std::uint32_t indexerScoresCode[] = {
#include "indexer_scores.spv.inc"
    };
    const std::uint32_t indexerScoresSharedCode[] = {
#include "indexer_scores_shared.spv.inc"
    };
    const std::uint32_t layerNormCode[] = {
#include "layer_norm.spv.inc"
    };
    const std::uint32_t fp8RowsCode[] = {
#include "fp8_rows.spv.inc"
    };
    const std::uint32_t mixExpertsCode[] = {
#include "mix_experts.spv.inc"
    };
    const std::uint32_t groupedExpertCode[] = {
#include "grouped_expert.spv.inc"
    };
    const std::uint32_t routedExpertCode[] = {
#include "routed_expert.spv.inc"
    };
    const std::uint32_t routeCode[] = {
#include "route.spv.inc"
    };
    const std::uint32_t expertArgsCode[] = {
#include "expert_args.spv.inc"
    };
    const std::uint32_t encoderMatmulCode[] = {
#include "encoder_matmul.spv.inc"
    };
    const std::uint32_t encoderAttendCode[] = {
#include "encoder_attend.spv.inc"
    };

    void check(VkResult result, const char* what) {
        if (result != VK_SUCCESS) throw std::runtime_error(std::string("Vulkan: ") + what + " failed (" + std::to_string(result) + ")");
    }

    /// The rows of a matrix a workgroup computes when nobody chose. One was measured faster on a discrete card of AMD (docs/adr/0075); the
    /// others keep the 64 that suited an integrated adapter (#35) until somebody measures them.
    std::uint32_t chosenRows(const VkPhysicalDeviceProperties& adapter) {
        constexpr std::uint32_t amd = 0x1002;
        return adapter.vendorID == amd && adapter.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 1 : maxRowsPerGroup;
    }

    class VulkanDevice final : public Device, private execution::Driver {
        struct Frame;
        struct Run;
        struct Recording;
        struct Section;
        /// What the commands of a program will leave to read.
        struct Commands {
            std::size_t                received = 0;   // floats of its downloads
            std::vector<std::uint32_t> marked;         // the part of each of its timestamps
            std::uint32_t              place = 0;      // whose spare frame has them, when they were prepared
            std::uint32_t              asks = 0;       // of the courier
            bool                       tells = false;  // they set the event of their frame at the milestone
        };

    public:
        VulkanDevice(int vulkanIndex, std::uint64_t bindingRange, HostMemory hostMemory, std::uint32_t wantedRows, bool showCopyEngines) : flushAlways(hostMemory == HostMemory::flushed) {
            if (wantedRows > maxRowsPerGroup) throw std::runtime_error("a workgroup computes at most 64 rows of a matrix");
            const hw::VulkanAdapter adapterFound = hw::vulkanAdapter(vulkanIndex, showCopyEngines);
            instance = static_cast<VkInstance>(adapterFound.instance);
            physical = static_cast<VkPhysicalDevice>(adapterFound.device);
            if (physical == VK_NULL_HANDLE) throw std::runtime_error("no such Vulkan adapter");
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(physical, &properties);
            deviceName = properties.deviceName;
            rowsOfGroup = wantedRows != 0 ? wantedRows : chosenRows(properties);
            atom       = std::max<VkDeviceSize>(properties.limits.nonCoherentAtomSize, 1);
            maxRange   = properties.limits.maxStorageBufferRange;
            if (bindingRange != 0) maxRange = std::min<VkDeviceSize>(maxRange, bindingRange);
            if (properties.apiVersion >= VK_API_VERSION_1_1) {
                VkPhysicalDeviceMaintenance3Properties allocations{};
                allocations.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
                VkPhysicalDeviceProperties2 more{};
                more.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                more.pNext = &allocations;
                vkGetPhysicalDeviceProperties2(physical, &more);
                // A driver may ask a little more than the buffer has.
                largestArena = std::clamp(allocations.maxMemoryAllocationSize - std::min<VkDeviceSize>(allocations.maxMemoryAllocationSize, 1U << 16), arenaBytes, 4 * arenaBytes - (1U << 16));
            }
            if (const char* forced = std::getenv("LOCALMIND_EXPERT_ARENA_MIB"); forced != nullptr && *forced != 0)   // to compare speeds
                largestArena = std::clamp(VkDeviceSize{std::strtoul(forced, nullptr, 10)} << 20, VkDeviceSize{1} << 20, largestArena);
            if (const char* anew = std::getenv("LOCALMIND_RECORD_ANEW"); anew != nullptr && *anew != 0 && *anew != '0') recordAnew = true;
            if (const char* times = std::getenv("LOCALMIND_STEP_TIMES"); times != nullptr && *times != 0 && *times != '0') timesSteps = true;
            offsetAlignment = std::max<VkDeviceSize>(properties.limits.minStorageBufferOffsetAlignment, 1);
            maxGroups  = properties.limits.maxComputeWorkGroupCount[0];
            maxGroupsDown = properties.limits.maxComputeWorkGroupCount[1];
            maxGroupsDeep = properties.limits.maxComputeWorkGroupCount[2];
            vkGetPhysicalDeviceMemoryProperties(physical, &memory);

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
            if (family == UINT32_MAX) throw std::runtime_error("the adapter has no compute queue");

            const float             priority = 1.0F;
            VkDeviceQueueCreateInfo queueInfo{};
            queueInfo.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            queueInfo.queueFamilyIndex = family;
            queueInfo.queueCount       = 1;
            queueInfo.pQueuePriorities = &priority;
            std::vector<const char*> extensions;
            std::uint32_t            extensionCount = 0;
            vkEnumerateDeviceExtensionProperties(physical, nullptr, &extensionCount, nullptr);
            std::vector<VkExtensionProperties> available(extensionCount);
            vkEnumerateDeviceExtensionProperties(physical, nullptr, &extensionCount, available.data());
            bool hasDotExtension = false;
            for (const auto& e : available) {
                if (std::strcmp(e.extensionName, "VK_KHR_portability_subset") == 0) extensions.push_back("VK_KHR_portability_subset");
                if (std::strcmp(e.extensionName, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME) == 0) hasDotExtension = true;
            }
            VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR dotFeatures{};
            dotFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
            if (hasDotExtension) {
                VkPhysicalDeviceFeatures2 features{};
                features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                features.pNext = &dotFeatures;
                vkGetPhysicalDeviceFeatures2(physical, &features);
                hasIntegerDot = dotFeatures.shaderIntegerDotProduct == VK_TRUE;
                if (hasIntegerDot) extensions.push_back(VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
            }
            VkDeviceCreateInfo deviceInfo{};
            deviceInfo.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
            dotFeatures.pNext                  = nullptr;
            deviceInfo.pNext                   = hasIntegerDot ? &dotFeatures : nullptr;
#if defined(LOCALMIND_COOPMAT)
            MatrixFeatures matrixFeatures;
            const std::uint32_t matrixSubgroup = matrixFeatures.offered(instance, physical, available, properties);
            if (matrixSubgroup != 0) {
                extensions.insert(extensions.end(), std::begin(MatrixFeatures::extensions), std::end(MatrixFeatures::extensions));
                deviceInfo.pNext = matrixFeatures.chain(const_cast<void*>(deviceInfo.pNext));
            }
#else
            constexpr std::uint32_t matrixSubgroup = 0;
#endif
            const std::uint32_t                            wholeSubgroup = subgroupOffered(physical, available, properties);
            VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sizing{};
            if (wholeSubgroup != 0 && matrixSubgroup == 0) {   // the matrices ask for it too, and a feature is asked for in one structure only
                extensions.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
                sizing.sType               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
                sizing.subgroupSizeControl = sizing.computeFullSubgroups = VK_TRUE;
                sizing.pNext               = const_cast<void*>(deviceInfo.pNext);
                deviceInfo.pNext           = &sizing;
            }
            // Their copies are followed by a semaphore that counts: one that does not could be signalled again only once its last wait is over.
            VkPhysicalDeviceTimelineSemaphoreFeatures counting{};
            counting.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
            if (properties.apiVersion >= VK_API_VERSION_1_2) {
                VkPhysicalDeviceFeatures2 features{};
                features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                features.pNext = &counting;
                vkGetPhysicalDeviceFeatures2(physical, &features);
            }
            const bool besidePrograms = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && counting.timelineSemaphore == VK_TRUE;
            // Copies in queues of their own go beside the programs, which one queue would do in turn: those of the engines that only copy,
            // where the driver shows them, else those of a family that computes without drawing.
            const auto only = [&](std::uint32_t i, VkQueueFlags does, VkQueueFlags never) { return i != family && (families[i].queueFlags & does) != 0 && (families[i].queueFlags & never) == 0; };
            std::uint32_t apartFrom = familyCount;
            for (std::uint32_t i = familyCount; i-- > 0;)
                if (only(i, VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT)) apartFrom = i;
            for (std::uint32_t i = familyCount; i-- > 0;)
                if (only(i, VK_QUEUE_TRANSFER_BIT, VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_VIDEO_DECODE_BIT_KHR | VK_QUEUE_VIDEO_ENCODE_BIT_KHR)) apartFrom = i, beside.engines = besidePrograms;
            VkDeviceQueueCreateInfo queueInfos[2] = {queueInfo, queueInfo};
            const float             priorities[]  = {1.0F, 1.0F};
            static_assert(std::size(priorities) == Beside::most);
            if (besidePrograms && apartFrom < familyCount) {
                beside.family                  = apartFrom;
                beside.queues                  = std::min(families[apartFrom].queueCount, Beside::most);
                queueInfos[1].queueFamilyIndex = apartFrom;
                queueInfos[1].queueCount       = beside.queues;
                queueInfos[1].pQueuePriorities = priorities;
            }
            if (beside.queues > 0) {
                bool asked = false;
#if defined(LOCALMIND_COOPMAT)
                if (matrixSubgroup != 0) matrixFeatures.v12.timelineSemaphore = VK_TRUE, asked = true;   // a feature is asked for in one structure only
#endif
                if (!asked) {
                    counting.pNext   = const_cast<void*>(deviceInfo.pNext);
                    deviceInfo.pNext = &counting;
                }
            }
            programFamily                      = family;
            deviceInfo.queueCreateInfoCount    = beside.queues > 0 ? 2 : 1;
            deviceInfo.pQueueCreateInfos       = queueInfos;
            deviceInfo.enabledExtensionCount   = static_cast<std::uint32_t>(extensions.size());
            deviceInfo.ppEnabledExtensionNames = extensions.data();
            check(vkCreateDevice(physical, &deviceInfo, nullptr, &device), "vkCreateDevice");
            vkGetDeviceQueue(device, family, 0, &queue);
            if (families[family].timestampValidBits > 0) {
                VkQueryPoolCreateInfo queryInfo{};
                queryInfo.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                queryInfo.queryType  = VK_QUERY_TYPE_TIMESTAMP;
                queryInfo.queryCount = maxMarks;
                check(vkCreateQueryPool(device, &queryInfo, nullptr, &queryPool), "vkCreateQueryPool");
                for (Frame* spare : frames()) check(vkCreateQueryPool(device, &queryInfo, nullptr, &spare->queryPool), "vkCreateQueryPool");
                tickSeconds = static_cast<double>(properties.limits.timestampPeriod) * 1e-9;
                const std::uint32_t valid = families[family].timestampValidBits;
                tickMask                  = valid >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << valid) - 1;
            }

            VkCommandPoolCreateInfo poolInfo{};
            poolInfo.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            poolInfo.queueFamilyIndex = family;
            poolInfo.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            check(vkCreateCommandPool(device, &poolInfo, nullptr, &commandPool), "vkCreateCommandPool");
            VkCommandBufferAllocateInfo commandInfo{};
            commandInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            commandInfo.commandPool        = commandPool;
            commandInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            commandInfo.commandBufferCount = 1;
            check(vkAllocateCommandBuffers(device, &commandInfo, &command), "vkAllocateCommandBuffers");
            check(vkAllocateCommandBuffers(device, &commandInfo, &expertCommand), "vkAllocateCommandBuffers");
            for (Frame* spare : frames()) check(vkAllocateCommandBuffers(device, &commandInfo, &spare->command), "vkAllocateCommandBuffers");
            check(vkAllocateCommandBuffers(device, &commandInfo, &keeping.command), "vkAllocateCommandBuffers");
            VkFenceCreateInfo fenceInfo{};
            fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            check(vkCreateFence(device, &fenceInfo, nullptr, &fence), "vkCreateFence");
            check(vkCreateFence(device, &fenceInfo, nullptr, &expertFence), "vkCreateFence");
            if (beside.queues > 0) {
                poolInfo.queueFamilyIndex = beside.family;
                check(vkCreateCommandPool(device, &poolInfo, nullptr, &beside.pool), "vkCreateCommandPool");
                commandInfo.commandPool = beside.pool;
                for (std::uint32_t q = 0; q < beside.queues; ++q) {
                    vkGetDeviceQueue(device, beside.family, q, &beside.queue[q]);
                    for (auto& batch : beside.batches) {
                        check(vkAllocateCommandBuffers(device, &commandInfo, &batch.command[q]), "vkAllocateCommandBuffers");
                        check(vkCreateFence(device, &fenceInfo, nullptr, &batch.fence[q]), "vkCreateFence");
                    }
                    VkSemaphoreCreateInfo semaphoreInfo{};
                    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
                    VkSemaphoreTypeCreateInfo counted{};
                    counted.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
                    counted.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
                    semaphoreInfo.pNext   = &counted;
                    check(vkCreateSemaphore(device, &semaphoreInfo, nullptr, &beside.copied[q]), "vkCreateSemaphore");
                }
            }
            check(vkCreateFence(device, &fenceInfo, nullptr, &keeping.fence), "vkCreateFence");
            for (Frame* spare : frames()) check(vkCreateFence(device, &fenceInfo, nullptr, &spare->fence), "vkCreateFence");
            VkEventCreateInfo eventInfo{};
            eventInfo.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
            const auto make = [&](VkEvent& of) {   // some layers over other interfaces have none: the milestones are then not told
                if (vkCreateEvent(device, &eventInfo, nullptr, &of) != VK_SUCCESS) of = VK_NULL_HANDLE;
            };
            make(event);
            for (Frame* spare : frames()) make(spare->event);

            // Pipeline: three storage buffers (weights, inputs, outputs) and the geometry as push constants.
            // A fourth one for the table of the activation, which the shaders that compute one read.
            VkDescriptorSetLayoutBinding bindings[4]{};
            for (std::uint32_t i = 0; i < 4; ++i) {
                bindings[i].binding         = i;
                bindings[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                bindings[i].descriptorCount = 1;
                bindings[i].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            VkDescriptorSetLayoutCreateInfo layoutInfo{};
            layoutInfo.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            layoutInfo.bindingCount = 4;
            layoutInfo.pBindings    = bindings;
            check(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &setLayout), "vkCreateDescriptorSetLayout");
            VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(StepPush)};
            VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
            pipelineLayoutInfo.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pipelineLayoutInfo.setLayoutCount         = 1;
            pipelineLayoutInfo.pSetLayouts            = &setLayout;
            pipelineLayoutInfo.pushConstantRangeCount = 1;
            pipelineLayoutInfo.pPushConstantRanges    = &range;
            check(vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipelineLayout), "vkCreatePipelineLayout");
            VkShaderModuleCreateInfo moduleInfo{};
            moduleInfo.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            moduleInfo.codeSize = sizeof matvecBf16Code;
            moduleInfo.pCode    = matvecBf16Code;
            check(vkCreateShaderModule(device, &moduleInfo, nullptr, &shader), "vkCreateShaderModule");
            // What the shaders are specialised with; one that lacks a constant ignores it.
            const Constants usual{0, 0, rowsOfGroup, columnsInTurn()};
            pipeline = kernel(shader, pipelineLayout, usual);
            moduleInfo.codeSize = sizeof matvecFp8Code;
            moduleInfo.pCode    = matvecFp8Code;
            check(vkCreateShaderModule(device, &moduleInfo, nullptr, &fp8Shader), "vkCreateShaderModule");
            fp8Pipeline   = kernel(fp8Shader, pipelineLayout, usual);
            wholePipeline = kernel(fp8Shader, pipelineLayout, {0, 0, rowsOfGroup, columnsInTurn(), 1, 1});   // the shader of FP8 again, its codes read as whole numbers
            moduleInfo.codeSize = sizeof matvecInt6Code;
            moduleInfo.pCode    = matvecInt6Code;
            check(vkCreateShaderModule(device, &moduleInfo, nullptr, &whole6Shader), "vkCreateShaderModule");
            whole6Pipeline = kernel(whole6Shader, pipelineLayout, usual);
            // The same for the few tokens of a pass of multi-token prediction: the weights are read once, the order of the sums is kept.
            for (std::uint32_t k = 0; k < 4; ++k)
                for (std::uint32_t tokens = 2; tokens <= fewTokens; ++tokens)
                    fewPipeline[k][tokens - 2] = kernel(k == 0 ? shader : k == 3 ? whole6Shader : fp8Shader, pipelineLayout, {0, 0, rowsOfFew(tokens), columnsInTurn(), tokens, k == 2 ? 1U : 0U});
            // The products with the blocks of a GGUF file: one pipeline per format, in the order of BlockFormat.
            const std::uint32_t* const blockCode[3]  = {matvecQ8Code, matvecQ6Code, matvecQ4Code};
            const std::size_t          blockBytes[3] = {sizeof matvecQ8Code, sizeof matvecQ6Code, sizeof matvecQ4Code};
            for (std::size_t f = 0; f < 3; ++f) {
                moduleInfo.codeSize = blockBytes[f];
                moduleInfo.pCode    = blockCode[f];
                check(vkCreateShaderModule(device, &moduleInfo, nullptr, &blockShader[f]), "vkCreateShaderModule");
                blockPipeline[f] = kernel(blockShader[f], pipelineLayout, usual);
            }

            // The steps of a program share the layout of the products: constants, then the working memory twice.
            const auto stepPipeline = [&](const std::uint32_t* code, std::size_t bytes, StepShader& out, std::uint32_t whole = 0) {
                moduleInfo.codeSize = bytes;
                moduleInfo.pCode    = code;
                check(vkCreateShaderModule(device, &moduleInfo, nullptr, &out.module), "vkCreateShaderModule");
                Constants constants = usual;
                constants.whole     = whole;
                out.pipeline        = kernel(out.module, pipelineLayout, constants);
            };
            stepPipeline(roundBf16Code, sizeof roundBf16Code, roundStep);
            stepPipeline(weaveTokensCode, sizeof weaveTokensCode, weaveStep);
            stepPipeline(matmatBf16Code, sizeof matmatBf16Code, tileStep[0]);
            stepPipeline(matmatFp8Code, sizeof matmatFp8Code, tileStep[1]);
            stepPipeline(matmatFp8Code, sizeof matmatFp8Code, tileStep[2], 1);
#if defined(LOCALMIND_COOPMAT)
            if (matrixSubgroup != 0) {
                stepPipeline(packTokensCode, sizeof packTokensCode, packStep);
                openMatrixProducts(matrixSubgroup, matrixFeatures.wholes);
            }
#endif
            if (wholeSubgroup != 0) {
                if (openRecurrence(recurWideStep, wholeSubgroup, usualColumns, usualUpdates)) subgroupLanes = wholeSubgroup;
                else closeSubgroupStep(recurWideStep);
            }
            // The tiles give the bits of a product per token; this only serves to compare their speed.
            if (const char* off = std::getenv("LOCALMIND_NO_TILES"); off != nullptr && *off != 0 && *off != '0') hasTiles = false;
            stepPipeline(fakeQuantFp8Code, sizeof fakeQuantFp8Code, quantStep);
            stepPipeline(gdpConvolveCode, sizeof gdpConvolveCode, convolveStep);
            stepPipeline(gdpRecurCode, sizeof gdpRecurCode, recurStep);
            stepPipeline(gdpGateCode, sizeof gdpGateCode, gateStep);
            stepPipeline(mixStreamsCode, sizeof mixStreamsCode, mixStep);
            stepPipeline(writeStreamsCode, sizeof writeStreamsCode, writeStep);
            stepPipeline(rmsNormCode, sizeof rmsNormCode, normStep);
            stepPipeline(exactNormCode, sizeof exactNormCode, exactNormStep);
            stepPipeline(clampedRelu2Code, sizeof clampedRelu2Code, activationStep);
            stepPipeline(addCode, sizeof addCode, addStep);
            stepPipeline(fakeQuantBlocksCode, sizeof fakeQuantBlocksCode, blockQuantStep);
            stepPipeline(fp8RowsCode, sizeof fp8RowsCode, rowsStep);
            stepPipeline(layerNormCode, sizeof layerNormCode, layerStep);
            stepPipeline(indexerScoresCode, sizeof indexerScoresCode, scoreStep);
            stepPipeline(indexerScoresSharedCode, sizeof indexerScoresSharedCode, sharedScoreStep);
            stepPipeline(topKCode, sizeof topKCode, topStep);
            stepPipeline(shortlistCode, sizeof shortlistCode, listStep);
            for (std::uint32_t pass = 0; pass < 6; ++pass) stepPipeline(sparseAttendCode, sizeof sparseAttendCode, attendStep[pass], pass);
            stepPipeline(routeCode, sizeof routeCode, routeStep);
            stepPipeline(expertArgsCode, sizeof expertArgsCode, argsStep);
            stepPipeline(mixExpertsCode, sizeof mixExpertsCode, mixExpertsStep);
            stepPipeline(encoderMatmulCode, sizeof encoderMatmulCode, matmulStep);
            stepPipeline(encoderAttendCode, sizeof encoderAttendCode, encoderAttendStep);

            // Expert pipelines: the arena of expert slots, a scratch buffer for the activations and the table of the activation.
            const VkDescriptorSetLayoutBinding expertBindings[3] = {bindings[0], bindings[1], bindings[3]};
            layoutInfo.bindingCount                              = 3;
            layoutInfo.pBindings                                 = expertBindings;
            check(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &expertSetLayout), "vkCreateDescriptorSetLayout");
            VkPushConstantRange expertRange{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ExpertPush)};
            pipelineLayoutInfo.pSetLayouts         = &expertSetLayout;
            pipelineLayoutInfo.pPushConstantRanges = &expertRange;
            check(vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &expertPipelineLayout), "vkCreatePipelineLayout");
            const auto expertPipeline = [&](const std::uint32_t* code, std::size_t bytes, VkShaderModule& module, Kernel*& out) {
                moduleInfo.codeSize = bytes;
                moduleInfo.pCode    = code;
                check(vkCreateShaderModule(device, &moduleInfo, nullptr, &module), "vkCreateShaderModule");
                out = kernel(module, expertPipelineLayout, usual, false);
            };
            expertPipeline(matvecMxfp4Code, sizeof matvecMxfp4Code, expertShader, expertMatvec);
            expertPipeline(fakeQuantFp8Code, sizeof fakeQuantFp8Code, quantShader, expertQuant);
            if (hasIntegerDot) {
                expertPipeline(matvecW4A8Code, sizeof matvecW4A8Code, integerShader, integerMatvec);
                expertPipeline(quantizeInt8Code, sizeof quantizeInt8Code, integerQuantShader, integerQuant);
            }

            VkDescriptorPoolSize       poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16 * maxArenas + 16};
            VkDescriptorPoolCreateInfo descriptorPoolInfo{};
            descriptorPoolInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            descriptorPoolInfo.maxSets       = 5 * maxArenas + 4;
            descriptorPoolInfo.poolSizeCount = 1;
            descriptorPoolInfo.pPoolSizes    = &poolSize;
            check(vkCreateDescriptorPool(device, &descriptorPoolInfo, nullptr, &descriptorPool), "vkCreateDescriptorPool");

            // Inputs and outputs live in host memory the device maps: no copy command around a product. The output
            // side must be cached memory, or reading the results back from the CPU would crawl.
            const VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            inputs  = makeBuffer(ioFloats * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, visible | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            outputs = makeBuffer(ioFloats * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, visible | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            // The experts have buffers of their own: products run between their submission and the collection of their outputs.
            expertInputs  = makeBuffer(expertIoFloats * sizeof(float), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, visible, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            expertOutputs = makeBuffer(maxBatch * expertIoFloats * sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT, visible | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            staging = makeBuffer(stagingBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, visible, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            activations = makeBuffer(VkDeviceSize{maxActivations} * activationEntries * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            void* mapped = nullptr;
            check(vkMapMemory(device, inputs.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
            inputData = static_cast<float*>(mapped);
            check(vkMapMemory(device, outputs.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
            outputData = static_cast<float*>(mapped);
            check(vkMapMemory(device, staging.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
            stagingData = static_cast<std::uint8_t*>(mapped);
            check(vkMapMemory(device, expertInputs.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
            expertInputData = static_cast<float*>(mapped);
            check(vkMapMemory(device, expertOutputs.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
            expertOutputData = static_cast<float*>(mapped);
            adapterKey = deviceName + "/" + std::to_string(vulkanIndex);
            measureTiles(properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
            discrete = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        }

        /// The fewest tokens for which a tile is faster than the products per token it replaces, timed on this adapter for each
        /// format (docs/adr/0076). No constant does: it went from 8 tokens to never between two cards, and with the rows a workgroup
        /// computes. The matrices have the width of Mistral 5's trunk and more bytes than the cache of an integrated chip, so that
        /// the passes of a product per token read memory as they do in a model. Nothing here changes a result: the tiles give the
        /// bits of a product per token.
        void measureTiles(bool software) {
            tilesFromOf[0] = tilesFromOf[1] = tilesFromOf[2] = Program::tilesFrom;
            if (!hasTiles) return;   // LOCALMIND_NO_TILES, for comparisons: the cooperative matrices are then not measured either
            const char* const forced = std::getenv("LOCALMIND_TILES_FROM");   // to compare speeds; 0: never
            const bool        asked  = forced != nullptr && *forced != 0;
            if (!asked || matrixLanes != 0) timeProducts(software);           // which also decides on the cooperative matrices
            if (asked) tilesFromOf[0] = tilesFromOf[1] = tilesFromOf[2] = static_cast<std::uint32_t>(std::strtoul(forced, nullptr, 10));
            // The shape of the workgroups of the cooperative matrices, whatever was measured: to compare speeds, the bits are the same.
            if (const char* const rows = std::getenv("LOCALMIND_PRODUCT_ROWS"); rows != nullptr && *rows != 0) tallProducts(std::strtoul(rows, nullptr, 10) >= tallRows);
            if (const char* const beside = std::getenv("LOCALMIND_PRODUCT_TOKENS"); beside != nullptr && *beside != 0) wideProducts(std::strtoul(beside, nullptr, 10) >= wideTokens);
        }

        void timeProducts(bool software) {
            constexpr std::uint32_t columns = 3072, tokens = 32, rowsOf[2] = {8192, 12288};   // 48 MiB of BF16, 37 MiB of FP8
            constexpr VkDeviceSize  weightBytes = VkDeviceSize{rowsOf[0]} * columns * 2;
            static_assert(weightBytes >= VkDeviceSize{rowsOf[1]} * (columns + columns / 32));
            // A software rasteriser keeps the default: its times say nothing of a card, and the tests need it to take the tiles.
            if (software || maxRange < weightBytes || groupsOfRows(rowsOf[1]) > maxGroups) return;
            const std::uint32_t xAt = 64, wovenAt = xAt + tokens * columns, yAt = wovenAt + tokens * columns;
            Buffer              weights, scratch;
            VkDescriptorPool    pool    = VK_NULL_HANDLE;
            VkCommandBuffer     trial   = VK_NULL_HANDLE;
            VkFence             over    = VK_NULL_HANDLE;
            const auto          release = [&] {
                if (over != VK_NULL_HANDLE) vkDestroyFence(device, over, nullptr);
                if (trial != VK_NULL_HANDLE) vkFreeCommandBuffers(device, commandPool, 1, &trial);
                if (pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, pool, nullptr);
                destroy(weights);
                destroy(scratch);
            };
            try {
                const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                weights = makeBuffer(weightBytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                scratch = makeBuffer((VkDeviceSize{yAt} + VkDeviceSize{rowsOf[1]} * 2 * tokens) * sizeof(float), usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                const VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
                VkDescriptorPoolCreateInfo poolInfo{};
                poolInfo.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                poolInfo.maxSets       = 1;
                poolInfo.poolSizeCount = 1;
                poolInfo.pPoolSizes    = &poolSize;
                check(vkCreateDescriptorPool(device, &poolInfo, nullptr, &pool), "vkCreateDescriptorPool");
                VkDescriptorSet             set = VK_NULL_HANDLE;
                VkDescriptorSetAllocateInfo setInfo{};
                setInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                setInfo.descriptorPool     = pool;
                setInfo.descriptorSetCount = 1;
                setInfo.pSetLayouts        = &setLayout;
                check(vkAllocateDescriptorSets(device, &setInfo, &set), "vkAllocateDescriptorSets");
                const VkDescriptorBufferInfo buffers[4] = {{weights.buffer, 0, VK_WHOLE_SIZE}, {scratch.buffer, 0, VK_WHOLE_SIZE}, {scratch.buffer, 0, VK_WHOLE_SIZE}, {activations.buffer, 0, VK_WHOLE_SIZE}};
                VkWriteDescriptorSet         writes[4]{};
                for (std::uint32_t i = 0; i < 4; ++i) {
                    writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[i].dstSet          = set;
                    writes[i].dstBinding      = i;
                    writes[i].descriptorCount = 1;
                    writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[i].pBufferInfo     = &buffers[i];
                }
                vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
                VkCommandBufferAllocateInfo commandInfo{};
                commandInfo.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                commandInfo.commandPool        = commandPool;
                commandInfo.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                commandInfo.commandBufferCount = 1;
                check(vkAllocateCommandBuffers(device, &commandInfo, &trial), "vkAllocateCommandBuffers");
                VkFenceCreateInfo fenceInfo{};
                fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
                check(vkCreateFence(device, &fenceInfo, nullptr, &over), "vkCreateFence");

                // The seconds one submission takes, from its recording to its end.
                const auto timed = [&](auto&& record) {
                    const double             began = util::seconds();
                    VkCommandBufferBeginInfo info{};
                    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    check(vkBeginCommandBuffer(trial, &info), "vkBeginCommandBuffer");
                    vkCmdBindDescriptorSets(trial, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &set, 0, nullptr);
                    record();
                    check(vkEndCommandBuffer(trial), "vkEndCommandBuffer");
                    VkSubmitInfo submit{};
                    submit.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    submit.commandBufferCount = 1;
                    submit.pCommandBuffers    = &trial;
                    check(vkResetFences(device, 1, &over), "vkResetFences");
                    check(vkQueueSubmit(queue, 1, &submit, over), "vkQueueSubmit");
                    check(vkWaitForFences(device, 1, &over, VK_TRUE, UINT64_MAX), "vkWaitForFences");
                    return util::seconds() - began;
                };
                const auto launch = [&](Kernel* wanted, std::initializer_list<std::uint32_t> values, std::uint32_t across, std::uint32_t down = 1) {
                    vkCmdBindPipeline(trial, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineFor(*wanted));
                    StepPush push{};
                    std::copy(values.begin(), values.end(), push.values);
                    vkCmdPushConstants(trial, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
                    vkCmdDispatch(trial, across, down, 1);
                };
                for (Kernel* const timedOne : {pipeline, fp8Pipeline, weaveStep.pipeline, tileStep[0].pipeline, tileStep[1].pipeline}) pipelineFor(*timedOne);   // no time below holds the making of one
                timed([&] {   // weights and inputs of ordinary sizes: no time depends on their values
                    vkCmdFillBuffer(trial, weights.buffer, 0, VK_WHOLE_SIZE, 0x3C003C00U);
                    vkCmdFillBuffer(trial, scratch.buffer, 0, VK_WHOLE_SIZE, 0x3F800000U);
                });
                // Enough products in a submission for its own cost, which is measured and taken off, not to decide.
                constexpr int passes = 16, tiles = 2;
                double        empty  = 1e30;
                for (int i = 0; i < 4; ++i) empty = std::min(empty, timed([] {}));
                double others[2] = {};   // the seconds of a tile's tokens without the cooperative matrices, by the faster way
                for (std::uint32_t k = 0; k < 2; ++k) {
                    const std::uint32_t rows = rowsOf[k];
                    const auto perToken = [&] {
                        for (int i = 0; i < passes; ++i) launch(k == 0 ? pipeline : fp8Pipeline, {rows, columns, 0, xAt, yAt}, groupsOfRows(rows));
                    };
                    const auto tile = [&] {
                      for (int i = 0; i < tiles; ++i) {
                        launch(weaveStep.pipeline, {tokens * columns, xAt, wovenAt, tokens, columns, columns}, (tokens * columns + 63) / 64);
                        VkMemoryBarrier woven{};
                        woven.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                        woven.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                        woven.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                        vkCmdPipelineBarrier(trial, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &woven, 0, nullptr, 0, nullptr);
                        launch(tileStep[k].pipeline, {rows, columns, 0, wovenAt, yAt, tokens, rows}, (rows + 1) / 2);
                      }
                    };
                    // Near 32 tokens the answer can still go either way from one opening to the next: the two paths then take the same time, and
                    // give the same bits.
                    const auto [one, all, rounds, settled] = trials::against([&] { return std::max(timed(perToken) - empty, 1e-9) / passes; }, [&] { return std::max(timed(tile) - empty, 1e-9) / tiles; });
                    // A tile must beat the products by a margin, or noise decides; beyond 32 tokens another tile starts.
                    const double from = std::floor(all * 1.05 / one) + 1;
                    tilesFromOf[k]    = from > tokens ? 0 : static_cast<std::uint32_t>(std::max(from, 2.0));
                    others[k]         = std::min(all, tokens * one);
                }
                tilesFromOf[2] = tilesFromOf[1];   // the same bytes, decoded in fewer instructions
                // The rows of a workgroup of the cooperative matrices (docs/adr/0162): more of them read the inputs fewer times and hold more
                // registers. Then its tokens, which read the weights fewer times and hold more sums (docs/adr/0196). The bits are the same.
                for (std::uint32_t k = 0; k < 4; ++k) {
                    if (coopmatStep[k].pipeline == nullptr) continue;
                    const std::uint32_t rows    = rowsOf[k == 0 ? 0 : 1];
                    const auto          product = [&](bool tall, bool wide) {
                        const std::uint32_t across = tall ? tallRows : 16;
                        Kernel* const       shape  = tall ? widerStep[k][wide ? 2 : 1].pipeline : wide ? widerStep[k][0].pipeline : coopmatStep[k].pipeline;
                        for (int i = 0; i < passes; ++i) launch(shape, {rows, columns, 0, wovenAt, yAt, wideTokens, rows, 0}, (rows + across - 1) / across, wide ? 1 : 2);
                    };
                    const auto rowsTimed = trials::against([&] { return timed([&] { product(true, true); }); }, [&] { return timed([&] { product(false, true); }); });
                    tallOf[k]            = rowsTimed.first <= rowsTimed.second;
                    const auto times     = trials::against([&] { return timed([&] { product(tallOf[k], true); }); }, [&] { return timed([&] { product(tallOf[k], false); }); });
                    wideOf[k]            = times.first <= times.second;
                    if (k >= 2) continue;
                    matricesTimed.first += std::max(std::min(times.first, times.second) - empty, 1e-9) / passes / 2;   // of twice the tokens of a tile
                    matricesTimed.second += others[k];
                }
            }
            catch (const std::runtime_error&) {   // no memory to spare for a trial: the default
                matricesTimed = {};
                tilesFromOf[0] = tilesFromOf[1] = tilesFromOf[2] = Program::tilesFrom;
            }
            vkDeviceWaitIdle(device);
            release();
            if (matrixLanes != 0) keepMatrices();
        }

        /// Gives the cooperative matrices up where they are much slower than what they replace: a driver that offers them may emulate them. As
        /// without them, nothing asks for their arithmetic any more. The answers are then others: far from a tie only, and once per process and
        /// adapter, so that every engine of it answers alike (docs/adr/0182). A first trial without memory holds too: the matrices stay.
        void keepMatrices() {
            constexpr double margin = 1.5;
            if (const char* asked = std::getenv("LOCALMIND_NO_COOPMAT"); asked != nullptr && std::strcmp(asked, "0") == 0) return;
            static std::mutex                                       access;
            static std::map<std::string, std::pair<double, double>> known;
            {
                const std::lock_guard lock(access);
                matricesTimed = known.emplace(adapterKey, matricesTimed).first->second;
            }
            if (matricesTimed.first > margin * matricesTimed.second) closeMatrixProducts();
        }

        ~VulkanDevice() override {
            if (device == VK_NULL_HANDLE) return;
            tickets.drain();   // what nobody waited for is never delivered
            vkDeviceWaitIdle(device);
            if (timesSteps) std::fputs(("\n" + stepTimes.report()).c_str(), stderr);   // after the line of progress, if there is one
            if (stepPool != VK_NULL_HANDLE) vkDestroyQueryPool(device, stepPool, nullptr);
            closeCourier();
            closePorters();
            for (auto& arena : arenas) destroy(arena.buffer);
            releaseEncoder();
            destroy(work);
            destroy(hostUpload);
            destroy(hostDownload);
            for (Frame* spare : frames()) {
                destroy(spare->hostUpload);
                destroy(spare->hostDownload);
                if (spare->queryPool != VK_NULL_HANDLE) vkDestroyQueryPool(device, spare->queryPool, nullptr);
                if (spare->stepPool != VK_NULL_HANDLE) vkDestroyQueryPool(device, spare->stepPool, nullptr);
                if (spare->fence != VK_NULL_HANDLE) vkDestroyFence(device, spare->fence, nullptr);
                if (spare->event != VK_NULL_HANDLE) vkDestroyEvent(device, spare->event, nullptr);
            }
            for (auto& store : stores) destroy(store.buffer);
            for (const StepShader& step : {weaveStep, tileStep[0], tileStep[1], tileStep[2], packStep, coopmatStep[0], coopmatStep[1], coopmatStep[2], coopmatStep[3], recurWideStep, widerStep[3][0], widerStep[3][1], widerStep[3][2], widerStep[0][0], widerStep[0][1], widerStep[0][2], widerStep[1][0], widerStep[1][1], widerStep[1][2], widerStep[2][0], widerStep[2][1], widerStep[2][2], roundStep, quantStep, convolveStep, recurStep, gateStep, mixStep, writeStep, normStep, exactNormStep, activationStep, addStep, rowsStep, layerStep, scoreStep, sharedScoreStep, topStep, listStep, attendStep[0], attendStep[1], attendStep[2], attendStep[3], attendStep[4], attendStep[5], blockQuantStep, routeStep, mixExpertsStep, expertStep, groupedStep, groupedWideStep, groupedFoursStep, argsStep, matmulStep, encoderAttendStep}) {
                if (step.module != VK_NULL_HANDLE) vkDestroyShaderModule(device, step.module, nullptr);
            }
            for (const Recurrence& other : otherRecurrences) vkDestroyShaderModule(device, other.step.module, nullptr);
            for (auto& arena : expertArenas)
                if (!arena.ofHost) destroy(arena.buffer);
            destroy(passing.buffer);
            for (auto& piece : hostRegions) destroy(piece.buffer);
            for (Kernel& k : kernels) destroy(k);
            if (queryPool != VK_NULL_HANDLE) vkDestroyQueryPool(device, queryPool, nullptr);
            destroy(scratch);
            for (const VkShaderModule m : {expertShader, quantShader, integerShader, integerQuantShader})
                if (m != VK_NULL_HANDLE) vkDestroyShaderModule(device, m, nullptr);
            if (expertPipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, expertPipelineLayout, nullptr);
            if (expertSetLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, expertSetLayout, nullptr);
            if (expertFence != VK_NULL_HANDLE) vkDestroyFence(device, expertFence, nullptr);
            destroy(inputs);
            destroy(outputs);
            destroy(staging);
            destroy(activations);
            destroy(expertInputs);
            destroy(expertOutputs);
            if (descriptorPool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, descriptorPool, nullptr);
            if (shader != VK_NULL_HANDLE) vkDestroyShaderModule(device, shader, nullptr);
            if (fp8Shader != VK_NULL_HANDLE) vkDestroyShaderModule(device, fp8Shader, nullptr);
            if (whole6Shader != VK_NULL_HANDLE) vkDestroyShaderModule(device, whole6Shader, nullptr);
            for (std::size_t f = 0; f < 3; ++f) {
                if (blockShader[f] != VK_NULL_HANDLE) vkDestroyShaderModule(device, blockShader[f], nullptr);
            }
            if (pipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
            if (setLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
            if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
            if (event != VK_NULL_HANDLE) vkDestroyEvent(device, event, nullptr);
            if (keeping.fence != VK_NULL_HANDLE) vkDestroyFence(device, keeping.fence, nullptr);
            for (const auto& batch : beside.batches)
                for (const VkFence over : batch.fence)
                    if (over != VK_NULL_HANDLE) vkDestroyFence(device, over, nullptr);
            for (const VkSemaphore copied : beside.copied)
                if (copied != VK_NULL_HANDLE) vkDestroySemaphore(device, copied, nullptr);
            if (beside.pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, beside.pool, nullptr);
            if (commandPool != VK_NULL_HANDLE) vkDestroyCommandPool(device, commandPool, nullptr);
            vkDestroyDevice(device, nullptr);
        }

        MatrixId addMatrix(const std::uint16_t* weights, std::size_t rows, std::size_t columns) override {
            if (columns % 8 != 0) throw std::runtime_error("matrix width must be a multiple of 8");
            matrixBytes(layout::Format::bf16, rows, columns);
            return placeRows(rows, columns, std::uint8_t{0}, columns * 2, [&](std::size_t first, std::size_t count) {
                return std::vector<Part>{{reinterpret_cast<const std::uint8_t*>(weights + first * columns), count * columns * 2}};
            });
        }

        MatrixId addMatrixFp8(const std::uint8_t* codes, const std::uint8_t* exponents, std::size_t rows, std::size_t columns) override {
            if (columns % 32 != 0) throw std::runtime_error("the width of an FP8 matrix must be a multiple of 32");
            matrixBytes(layout::Format::fp8, rows, columns);
            return placeRows(rows, columns, std::uint8_t{1}, columns + columns / 32, [&](std::size_t first, std::size_t count) {
                return std::vector<Part>{{codes + first * columns, count * columns}, {exponents + first * (columns / 32), count * (columns / 32)}};
            });
        }

        bool     takesWhole8() const override { return true; }
        MatrixId addMatrixWhole8(const std::int8_t* codes, const std::uint8_t* exponents, std::size_t rows, std::size_t columns) override {
            if (columns % 32 != 0) throw std::runtime_error("the width of a matrix of whole numbers must be a multiple of 32");
            matrixBytes(layout::Format::fp8, rows, columns);   // the same bytes
            return placeRows(rows, columns, std::uint8_t{2}, columns + columns / 32, [&](std::size_t first, std::size_t count) {
                return std::vector<Part>{{reinterpret_cast<const std::uint8_t*>(codes) + first * columns, count * columns}, {exponents + first * (columns / 32), count * (columns / 32)}};
            });
        }

        bool     takesWhole6() const override { return true; }
        MatrixId addMatrixWhole6(const std::uint8_t* low, const std::uint8_t* high, const std::uint8_t* scales, std::size_t rows, std::size_t columns) override {
            if (columns % 32 != 0) throw std::runtime_error("the width of a matrix of whole numbers must be a multiple of 32");
            matrixBytes(layout::Format::fp8, rows, columns);   // more bytes than it takes: a shape that has them is one these products take
            return placeRows(rows, columns, std::uint8_t{3}, columns / 2 + columns / 4 + columns / 32, [&](std::size_t first, std::size_t count) {
                return std::vector<Part>{{low + first * (columns / 2), count * (columns / 2)}, {high + first * (columns / 4), count * (columns / 4)}, {scales + first * (columns / 32), count * (columns / 32)}};
            });
        }

        MatrixId addMatrixBlocks(BlockFormat format, const std::uint8_t* blocks, std::size_t rows, std::size_t columns) override {
            const layout::Format layoutFormat = format == BlockFormat::q8_0 ? layout::Format::q8_0 : format == BlockFormat::q6_k ? layout::Format::q6_k : layout::Format::q4_k;
            if (rows == 0 || columns == 0 || columns % layout::blockOf(layoutFormat).weights != 0) throw std::runtime_error("the width of a matrix of blocks must be a whole number of blocks");
            const std::size_t rowBytes = matrixBytes(layoutFormat, rows, columns) / rows;
            return placeRows(rows, columns, static_cast<std::uint8_t>(firstBlocks + static_cast<int>(format)), rowBytes, [&](std::size_t first, std::size_t count) {
                return std::vector<Part>{{blocks + first * rowBytes, count * rowBytes}};
            });
        }

        void run(std::span<const Operation> operations) override {
            // Lay the inputs and outputs out in the shared buffers; an input given twice is sent once.
            struct Placed {
                const float*  x;
                std::uint32_t offset;
            };
            std::vector<Placed>        placed;
            std::vector<std::uint32_t> inputOffsets(operations.size()), outputOffsets(operations.size());
            std::uint32_t              inputUsed = 0, outputUsed = 0;
            for (std::size_t i = 0; i < operations.size(); ++i) {
                const Matrix& m     = matrices.at(operations[i].matrix.value);
                const auto    known = std::find_if(placed.begin(), placed.end(), [&](const Placed& p) { return p.x == operations[i].x; });
                for (const Matrix& segment : segmentsOf(operations[i].matrix))
                    if (groupsOf(segment) > maxGroups) throw std::runtime_error("a matrix is larger than the device dispatches at once");
                if (known != placed.end()) inputOffsets[i] = known->offset;
                else {
                    if (std::uint64_t{inputUsed} + m.columns > ioFloats) throw std::runtime_error("too many inputs in one submission");
                    std::memcpy(inputData + inputUsed, operations[i].x, m.columns * sizeof(float));
                    placed.push_back({operations[i].x, inputUsed});
                    inputOffsets[i] = inputUsed;
                    inputUsed += m.columns;
                }
                if (std::uint64_t{outputUsed} + m.wholeRows > ioFloats) throw std::runtime_error("too many outputs in one submission");
                outputOffsets[i] = outputUsed;
                outputUsed += m.wholeRows;
            }
            begin();
            std::uint32_t bound   = UINT32_MAX;
            VkPipeline    running = VK_NULL_HANDLE;
            for (std::size_t i = 0; i < operations.size(); ++i) {
                std::uint32_t at = outputOffsets[i];
                for (const Matrix& m : segmentsOf(operations[i].matrix)) {
                    const VkPipeline wanted = pipelineFor(*pipelineOf(m));
                    if (wanted != running) {
                        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, wanted);
                        running = wanted;
                    }
                    if (m.arena != bound) {
                        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &arenas[m.arena].set, 0, nullptr);
                        bound = m.arena;
                    }
                    const Push push{m.rows, m.columns, m.wordOffset, inputOffsets[i], at, 0};
                    vkCmdPushConstants(command, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
                    vkCmdDispatch(command, groupsOf(m), 1, 1);
                    at += m.rows;
                }
            }
            written(inputs, 0, inputUsed * sizeof(float));
            submitAndWait();
            toRead(outputs, 0, outputUsed * sizeof(float));
            for (std::size_t i = 0; i < operations.size(); ++i)
                std::memcpy(operations[i].y, outputData + outputOffsets[i], matrices[operations[i].matrix.value].wholeRows * sizeof(float));
        }

        void matmul(const std::uint16_t* weights, std::size_t rows, std::size_t columns, const float* x, std::size_t count, float* y) override {
            const std::size_t weightBytes = static_cast<std::size_t>(layout::multiply(rows, layout::multiply(columns, 2).value_or(UINT64_MAX)).value_or(UINT64_MAX));
            if (rows == 0 || columns == 0 || columns % 4 != 0 || weightBytes > encoderWeightBytes || rows * sizeof(float) > encoderIoBytes || columns * sizeof(float) > encoderIoBytes || (rows + 31) / 32 > maxGroups)
                throw std::runtime_error("unsupported matrix of the encoder");
            reserveEncoder();
            // A submission takes what fits the two regions, what one dispatch counts in workgroups of 32 vectors, and no more work
            // than a slow adapter does well within a second.
            const std::size_t fit = std::min({encoderIoBytes / (std::max(rows, columns) * sizeof(float)), std::size_t{maxGroupsDown} * 32,
                                              std::max<std::size_t>(32, encoderWork / (rows * columns))});
            for (std::size_t at = 0; at < count; at += fit) {
                const std::size_t part = std::min(fit, count - at);
                std::memcpy(encoderSent + encoderWeightBytes, x + at * columns, part * columns * sizeof(float));
                if (at == 0) std::memcpy(encoderSent, weights, weightBytes);
                if (at == 0) written(encoderUpload, 0, weightBytes);
                written(encoderUpload, encoderWeightBytes, part * columns * sizeof(float));
                begin();
                if (at == 0) copyRegion(encoderUpload.buffer, 0, encoder.buffer, 0, weightBytes);
                copyRegion(encoderUpload.buffer, encoderWeightBytes, encoder.buffer, encoderWeightBytes, part * columns * sizeof(float));
                barrier();
                dispatchEncoder(matmulStep.pipeline, {static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(columns), static_cast<std::uint32_t>(part)},
                                static_cast<std::uint32_t>((rows + 31) / 32), static_cast<std::uint32_t>((part + 31) / 32));
                barrier();
                copyRegion(encoder.buffer, encoderWeightBytes + encoderIoBytes, encoderDownload.buffer, 0, part * rows * sizeof(float));
                submitAndWait();
                toRead(encoderDownload, 0, part * rows * sizeof(float));
                std::memcpy(y + at * rows, encoderReceived, part * rows * sizeof(float));
            }
        }

        void attend(const float* q, const float* k, const float* v, std::size_t count, std::size_t width, std::size_t headDim, float* out) override {
            const std::size_t head = count * headDim * sizeof(float);
            if (count == 0 || headDim == 0 || headDim % 4 != 0 || headDim > 256 || width % headDim != 0 || 3 * head > encoderIoBytes)
                throw std::runtime_error("unsupported attention of the encoder");
            reserveEncoder();
            const float         scale   = 1.0F / std::sqrt(static_cast<float>(headDim));
            const std::size_t   queries = std::min<std::size_t>(maxGroups, std::max<std::size_t>(64, encoderWork / (count * 2 * headDim)));
            float* const        sent    = reinterpret_cast<float*>(encoderSent + encoderWeightBytes);
            const float* const  received = reinterpret_cast<const float*>(encoderReceived);
            for (std::size_t at = 0; at < width; at += headDim) {
                const float* const from[3] = {q, k, v};
                for (std::size_t m = 0; m < 3; ++m)
                    for (std::size_t n = 0; n < count; ++n) std::memcpy(sent + (m * count + n) * headDim, from[m] + n * width + at, headDim * sizeof(float));
                written(encoderUpload, encoderWeightBytes, 3 * head);
                for (std::size_t first = 0; first < count; first += queries) {
                    const std::size_t part = std::min(queries, count - first);
                    begin();
                    if (first == 0) copyRegion(encoderUpload.buffer, encoderWeightBytes, encoder.buffer, encoderWeightBytes, 3 * head);
                    barrier();
                    dispatchEncoder(encoderAttendStep.pipeline,
                                    {static_cast<std::uint32_t>(count), static_cast<std::uint32_t>(headDim), static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(part), std::bit_cast<std::uint32_t>(scale)},
                                    static_cast<std::uint32_t>(part), 1);
                    barrier();
                    if (first + part == count) copyRegion(encoder.buffer, encoderWeightBytes + encoderIoBytes, encoderDownload.buffer, 0, head);
                    submitAndWait();
                }
                toRead(encoderDownload, 0, head);
                for (std::size_t n = 0; n < count; ++n) std::memcpy(out + n * width + at, received + n * headDim, headDim * sizeof(float));
            }
        }

        void releaseEncoder() override {
            destroy(encoder);
            destroy(encoderUpload);
            destroy(encoderDownload);
            encoderSent     = nullptr;
            encoderReceived = nullptr;
        }

        MatrixId addData(const void* data, std::size_t bytes) override {
            // Read by the shaders at any index: never split.
            const Part whole{static_cast<const std::uint8_t*>(data), bytes};
            return place(std::span(&whole, 1), 1, bytes, std::uint8_t{0});
        }

        static constexpr std::size_t pastWork = 4;   // floats that no program addresses: the last group of coopmat_int8.comp may load them
        std::size_t mostWorkingFloats() const override { return static_cast<std::size_t>(maxRange / sizeof(float)) - pastWork; }
        void reserveWorkingMemory(std::size_t floats) override {
            if (work.buffer != VK_NULL_HANDLE) throw std::runtime_error("the working memory is already allocated");
            // Within the range of a binding, every address of a program is a 32-bit index the shaders can hold.
            if (floats == 0 || floats > mostWorkingFloats()) throw std::runtime_error("unsupported size of working memory");
            const VkDeviceSize bytes = VkDeviceSize{floats + pastWork} * sizeof(float);
            work = makeBuffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            workFloats = floats;
            total += bytes;
            for (auto& arena : arenas) bindProgramSet(arena.buffer.buffer, arena.programSet);
            for (auto& arena : expertArenas) bindProgramSet(arena.buffer.buffer, arena.programSet, arena.ofHost ? passing.buffer.buffer : VK_NULL_HANDLE);
            if (passing.buffer.buffer != VK_NULL_HANDLE) bindProgramSet(passing.buffer.buffer, passing.programSet);
            bindProgramSet(work.buffer, plainSet);   // the steps without constants run before any matrix too
        }

        StoreId addStore(std::size_t floats) override {
            const VkDeviceSize bytes = VkDeviceSize{std::max<std::size_t>(floats, 1)} * sizeof(float);
            Store              store{makeBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), floats};
            stores.push_back(store);
            total += bytes;
            return {static_cast<std::uint32_t>(stores.size() - 1)};
        }

        std::array<double, Program::parts> partSeconds() const override { return seconds; }

        void run(const Program& program) override { wait(submit(program)); }

        execution::Ticket submit(const Program& program) override {
            if (program.empty()) return {};
            holdable(program);
            return dispatchProgram(program, nullptr);
        }

        /// Records the program in the spare frame of its place, which nothing in flight uses.
        void prepare(Program program, std::uint32_t place) override {
            auto& waiting = ready.at(place);
            waiting.reset();
            if (work.buffer == VK_NULL_HANDLE) throw std::runtime_error("the working memory is not allocated");
            makeTables(program);
            const double began = util::seconds();
            swapFrames(place);
            chooseFrame(program);
            Commands commands;
            try {
                commands = recorded(program);
            }
            catch (...) {
                swapFrames(place);
                throw;
            }
            swapFrames(place);
            commands.place = place;
            waiting.emplace(std::move(program), std::move(commands));
            done.recording += util::seconds() - began;
        }

        execution::Ticket submitPrepared(std::uint32_t place) override {
            auto& waiting = ready.at(place);
            if (!waiting) throw std::runtime_error("no program was prepared");
            holdable(waiting->program);   // refused, it can be sent later
            const Prepared taken = std::move(*waiting);
            waiting.reset();
            return taken.program.empty() ? execution::Ticket{} : dispatchProgram(taken.program, &taken.commands);
        }

        bool complete(const execution::Ticket& ticket) override {
            if (ticket.value == 0) return true;
            const auto state = tickets.poll(ticket);
            if (!state) throw std::runtime_error(state.error().what);
            return *state == execution::Status::complete;
        }

        void wait(const execution::Ticket& ticket) override {
            if (ticket.value == 0) return;
            if (const auto over = tickets.wait(ticket); !over) throw std::runtime_error(over.error().what);
            deliver(ticket);
        }

        void waitMilestone(const execution::Ticket& ticket) override {
            if (!current || current->ticket != ticket || current->over || !current->tells || current->to.size() < current->early) return wait(ticket);   // the last: cancelled
            const double began = util::seconds();
            VkResult     told  = VK_EVENT_RESET;
            // An event cannot be waited for by the host: it is asked for its state, and so is the fence, which a program that failed signals too.
            while ((told = vkGetEventStatus(device, event)) == VK_EVENT_RESET && !signalled(fence)) std::this_thread::sleep_for(std::chrono::microseconds(10));
            done.programWait += util::seconds() - began;
            if (told != VK_EVENT_SET) return wait(ticket);
            const double      gives = util::seconds();
            std::size_t       from  = 0;
            for (std::size_t i = 0; i < current->early; ++i) from += current->to[i].second;
            toRead(hostDownload, 0, from * sizeof(float));
            give(*current, downloadData, current->early);
            done.readback += util::seconds() - gives;
        }

        void cancel(const execution::Ticket& ticket) override {
            if (ticket.value == 0) return;
            tickets.cancel(ticket);
            if (ticket == expertTicket) {   // collectExperts() then gives nothing
                pendingExperts = 0;
                expertTicket   = {};
            }
            if (current && current->ticket == ticket) current->to.clear();
            std::erase_if(unclaimed, [&](const Run& run) { return run.ticket == ticket; });
        }

        timeline::DeviceActivity activity() override {
            idleSince = 0;
            return done;
        }

        bool integerDotProduct() const override { return hasIntegerDot; }
        bool exactNorms() const override { return true; }
        bool shortlists() const override { return true; }
        bool productTiles() const override { return hasTiles && (tilesFromOf[0] != 0 || tilesFromOf[1] != 0); }
        std::uint32_t tilesFrom(bool fp8) const override { return hasTiles ? tilesFromOf[fp8 ? 1 : 0] : 0; }

        bool reorderedProducts() const override { return coopmatStep[0].pipeline != nullptr; }

        void configureExperts(std::size_t latentSize, std::size_t hiddenSize, float clamp, bool quantizeActivation, std::uint32_t slots, bool integer) override {
            if (!expertArenas.empty()) throw std::runtime_error("the expert cache is already configured");
            if (integer && !hasIntegerDot) throw std::runtime_error("the adapter has no packed integer dot products");
            integerExperts = integer;
            latent      = static_cast<std::uint32_t>(latentSize);
            hidden      = static_cast<std::uint32_t>(hiddenSize);
            activationAt = activationTable(clamp);
            quantize    = quantizeActivation;
            // Of what a slot and the scratch take, computed wide: a geometry whose words do not fit a shader is refused.
            if (latentSize > expertIoFloats || hiddenSize == 0 || hiddenSize > maxRange / std::max<std::size_t>(latentSize, 1)) throw std::runtime_error("unsupported expert geometry");
            codeWords   = hidden * latent / 8;    // one matrix: 4 bits per weight
            scaleWords1 = hidden * (latent / 32) / 4;
            scaleWords2 = latent * (hidden / 32) / 4;
            slotWords   = 2 * codeWords + scaleWords1 + scaleWords2;
            const VkDeviceSize slotBytes = VkDeviceSize{slotWords} * 4;
            slotsPerArena                = static_cast<std::uint32_t>(std::min(largestArena, maxRange) / slotBytes);
            // An expert goes to the device through the staging buffer, whole.
            if (slotBytes > stagingBytes) throw std::runtime_error("an expert is larger than the transfer buffer");
            if (std::max(groupsOfRows(hidden), groupsOfRows(latent)) > maxGroups) throw std::runtime_error("an expert is larger than the device dispatches at once");
            if (slotsPerArena == 0 || latent % 32 != 0 || hidden % 32 != 0) throw std::runtime_error("unsupported expert geometry");
            // Scratch: the latent input, then per expert its hidden activation (raw and quantised) and its output, then the
            // int8 latent and its scales (the integer path; its hidden ones take the place of the FP8 ones).
            const VkDeviceSize scratchBytes = (2 * VkDeviceSize{latent} + maxBatch * (2 * VkDeviceSize{hidden} + latent)) * sizeof(float);
            if (scratchBytes > maxRange) throw std::runtime_error("the activations of the experts are larger than the device binds");
            scratch = makeBuffer(scratchBytes,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            while (slotCount < slots && arenas.size() + expertArenas.size() < 2 * maxArenas - 1 && expertArenas.size() < Program::maxExpertArenas) {
                const std::uint32_t wanted = std::min(slotsPerArena, slots - slotCount), step = static_cast<std::uint32_t>(std::max<VkDeviceSize>(arenaBytes / slotBytes, 1));
                Arena               arena;
                std::uint32_t       given = wanted;
                for (; given > 0; given -= std::min(given, step)) {   // where so much is not free, what is: no arena may follow one that is not whole
                    arena.size = VkDeviceSize{given} * slotBytes;
                    // Where the processor reaches it if threads may write there; what it reaches may be scarcer, and the cache is worth more than their help.
                    for (const VkMemoryPropertyFlags wanted : {mayShareCopies() ? shown : local, local}) {
                        try {
                            arena.buffer = makeBuffer(arena.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, wanted, local, 0, true);
                            break;
                        }
                        catch (const std::exception&) {   // the other kind, then less
                        }
                    }
                    if (arena.buffer.buffer != VK_NULL_HANDLE) break;
                }
                if (given == 0) break;   // the device memory is full: the cache is as large as it could get
                bindSets(arena);
                expertArenas.push_back(arena);
                slotCount += given;
                total += arena.size;
                if (given < wanted) break;
            }
            // The products of the experts a program routes to: where the table of their activation lies is a constant of the pipeline.
            const auto make = [&](StepShader& step, const std::uint32_t* code, std::size_t bytes, std::uint32_t rowsPer) {
                VkShaderModuleCreateInfo moduleInfo{};
                moduleInfo.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                moduleInfo.codeSize = bytes;
                moduleInfo.pCode    = code;
                check(vkCreateShaderModule(device, &moduleInfo, nullptr, &step.module), "vkCreateShaderModule");
                step.pipeline = kernel(step.module, pipelineLayout, {0, activationAt, rowsPer, columnsInTurn()});
            };
            make(expertStep, routedExpertCode, sizeof routedExpertCode, rowsOfExpert());
            make(groupedStep, groupedExpertCode, sizeof groupedExpertCode, rowsOfGroup);
#if defined(LOCALMIND_COOPMAT)
            if (matrixLanes != 0) {
                if (!openSubgroupStep(groupedWideStep, groupedCoopmatCode, sizeof groupedCoopmatCode, matrixLanes, 32, activationAt)) closeSubgroupStep(groupedWideStep);
                else if (!openSubgroupStep(groupedFoursStep, groupedCoopmatFoursCode, sizeof groupedCoopmatFoursCode, matrixLanes, 32, activationAt, 16, std::gcd(groupsAhead, std::gcd(latent, hidden) / 32))) closeSubgroupStep(groupedFoursStep);
            }
#endif
        }

        bool          groupedExperts(std::size_t latentSize, std::size_t hiddenSize) const override { return std::max(latentSize, hiddenSize) <= maxGroups; }   // a row each
        bool          canPairExperts() const override { return groupedFoursStep.pipeline != nullptr && quantize; }   // the others do not go through these products
        void          pairExperts(bool wanted) override { pairs = wanted; }
        void          tallProducts(bool wanted) override { std::ranges::fill(tallOf, wanted); }
        void          wideProducts(bool wanted) override { std::ranges::fill(wideOf, wanted); }
        std::uint32_t fourHeadsFrom() const override { return attendStep[0].pipeline == nullptr ? 0 : fillingTokens; }
        void          weighFourHeadsFrom(std::uint32_t attentions) override { fillingTokens = std::max(attentions, 1U); }
        bool          canHoldFewer() const override { return attendStep[0].pipeline != nullptr; }
        void          holdFewer(bool few) override { fewRegisters = few; }
        bool          holdsFewer() const override { return canHoldFewer() && fewRegisters; }
        std::uint32_t sharedKeysFrom() const override { return sharedScoreStep.pipeline == nullptr ? 0 : sharingTokens; }
        void          shareKeysFrom(std::uint32_t tokens) override { sharingTokens = std::max(tokens, 1U); }
        std::pair<double, double> matricesMeasured() const override { return matricesTimed; }
        std::uint32_t productRows(int format) const override { return coopmatStep[format].pipeline == nullptr ? 0 : tallOf[format] ? tallRows : 16; }
        std::uint32_t productTokens(int format) const override { return coopmatStep[format].pipeline == nullptr ? 0 : wideOf[format] ? wideTokens : 32; }
        bool          pairsExperts() const override { return pairs && canPairExperts(); }
        bool          canSpreadRecurrence() const override { return subgroupLanes != 0; }
        void          spreadRecurrence(bool wanted) override { spreads = wanted; }
        bool          spreadsRecurrence() const override { return spreads && canSpreadRecurrence(); }
        bool          imposesRoutes() const override { return true; }
        std::uint32_t expertSlots() const override { return slotCount; }
        std::uint32_t rowsPerGroup() const override { return rowsOfGroup; }
        std::size_t   pipelinesMade() const override {
            std::size_t made = 0;
            for (const Kernel& k : kernels) made += static_cast<std::size_t>(std::ranges::count_if(k.made, [](VkPipeline p) { return p != VK_NULL_HANDLE; }));
            return made;
        }

        std::vector<std::uint8_t*> hostBlocks(std::size_t bytes, std::size_t count) override {
            if (bytes == 0 || count == 0 || !hostRegions.empty() || std::getenv("LOCALMIND_NO_DRIVER_ARENA") != nullptr) return {};
            // Blocks of the size of a slot are laid out as an arena of the cache, for the shaders to read the experts where they are.
            const bool            asSlots  = slotWords != 0 && bytes == std::size_t{slotWords} * 4;
            const std::size_t     small    = std::max<std::size_t>((std::size_t{1} << 30) / bytes, 1);   // every driver allocates 1 GiB at once, not all of them 4
            // An arena of the host need not be whole: its slots keep their numbers.
            for (std::size_t perPiece = asSlots ? slotsPerArena : small;; perPiece = small) {
                auto blocks = hostPieces(bytes, count, perPiece);
                if (blocks.empty() && perPiece > small) continue;
                if (!blocks.empty() && asSlots) reachBlocks();
                return blocks;
            }
        }

        /// The blocks of hostBlocks(), `perPiece` of them in each allocation; none when the memory is not there.
        std::vector<std::uint8_t*> hostPieces(std::size_t bytes, std::size_t count, std::size_t perPiece) {
            constexpr auto             kind = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            std::vector<std::uint8_t*> blocks;
            try {
                while (blocks.size() < count) {
                    const std::size_t here = std::min(perPiece, count - blocks.size());
                    auto&             piece = hostRegions.emplace_back();
                    piece.bytes             = here * bytes;
                    // The memory of a discrete card seen through the bus is not where its overflow goes.
                    piece.buffer = makeBuffer(piece.bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, kind, kind, discrete ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0, true);
                    void* at = nullptr;
                    check(vkMapMemory(device, piece.buffer.memory, 0, VK_WHOLE_SIZE, 0, &at), "vkMapMemory");
                    piece.at = static_cast<std::uint8_t*>(at);
                    for (std::size_t b = 0; b < here; ++b) blocks.push_back(piece.at + b * bytes);
                }
            }
            catch (const std::exception&) {   // no such memory, or not enough: the caller has its own
                for (auto& piece : hostRegions) destroy(piece.buffer);
                hostRegions.clear();
                return {};
            }
            return blocks;
        }

        void releaseHostBlocks() override {
            keep();
            vkDeviceWaitIdle(device);
            closeCourier();
            closePorters();
            if (hostArenas) {
                expertArenas.resize(*hostArenas);
                total -= VkDeviceSize{passingSlots} * slotWords * 4;
                destroy(passing.buffer);
                passing = {};
            }
            hostArenas.reset();
            for (auto& region : hostRegions) destroy(region.buffer);
            hostRegions.clear();
        }

        /// Makes the regions of hostBlocks() arenas of experts, after those of the device; none of them when one cannot be, and the blocks only
        /// serve as the source of copies.
        void reachBlocks() {
            const std::size_t own = expertArenas.size();
            if (integerExperts || own + hostRegions.size() > Program::maxExpertArenas || arenas.size() + own + hostRegions.size() >= 2 * maxArenas - 1) return;
            if ((own + hostRegions.size()) * std::uint64_t{slotsPerArena} >= noSlot) return;   // a slot is a 32-bit number
            // Two halves, or a single slot where a binding or the memory takes no more.
            for (passingSlots = slotsPerArena == 1 ? 1 : std::min(slotsPerArena, passingBeside(slotCount)) / 2 * 2; passing.buffer.buffer == VK_NULL_HANDLE; passingSlots = passingSlots == 2 ? 1 : passingSlots / 4 * 2) {
                if (passingSlots == 0) return;
                for (const VkMemoryPropertyFlags wanted : {mayCarry() ? shown : local, local}) {   // the card may show the processor less than that
                    try {
                        passing.buffer = makeBuffer(VkDeviceSize{passingSlots} * slotWords * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, wanted, local);
                        break;
                    }
                    catch (const std::exception&) {   // a smaller one does, with less copied beside each product
                    }
                }
                if (passing.buffer.buffer != VK_NULL_HANDLE) break;
            }
            total += VkDeviceSize{passingSlots} * slotWords * 4;
            bindSets(passing);
            for (const HostRegion& region : hostRegions) {
                Arena arena;
                arena.size   = region.bytes;
                arena.buffer = region.buffer;
                arena.ofHost = true;
                bindSets(arena);
                expertArenas.push_back(arena);
            }
            hostArenas = own;
            openCourier();
            ++epoch;
        }

        std::uint32_t hostSlot(const std::uint8_t* block) const override {
            if (!hostArenas) return noSlot;
            for (std::size_t r = 0; r < hostRegions.size(); ++r) {
                const HostRegion& region = hostRegions[r];
                if (std::less<>{}(block, region.at) || !std::less<>{}(block, region.at + region.bytes)) continue;
                const auto at = static_cast<std::size_t>(block - region.at), bytes = std::size_t{slotWords} * 4;
                return at % bytes != 0 ? noSlot : static_cast<std::uint32_t>((*hostArenas + r) * slotsPerArena + at / bytes);
            }
            return noSlot;
        }

        void exchangeExperts(std::span<const ExpertExchange> exchanges) override {
            awaitExperts();   // a reading that was stopped leaves copies on their way from these blocks
            const VkDeviceSize bytes = VkDeviceSize{slotWords} * 4;
            for (std::size_t first = 0; first < exchanges.size();) {
                // Those of one submission are copied side by side: one that takes a slot or a block again waits for the next.
                std::size_t count = 0;
                const auto  again = [&](const ExpertExchange& e) { return std::ranges::any_of(exchanges.subspan(first, count), [&](const ExpertExchange& o) { return o.slot == e.slot || o.block == e.block; }); };
                while (first + count < exchanges.size() && count < passingSlots && !again(exchanges[first + count])) ++count;
                const auto place = [&](std::uint32_t slot) { return std::pair{expertArenas.at(slot / slotsPerArena).buffer.buffer, VkDeviceSize{slot % slotsPerArena} * bytes}; };
                for (std::size_t i = 0; i < count; ++i)
                    if (exchanges[first + i].slot >= slotCount || hostSlot(exchanges[first + i].block) == noSlot) throw std::runtime_error("an exchange takes a slot of the cache and a block of the host");
                begin();
                barrier();   // what an earlier submission wrote in the slots
                for (std::size_t i = 0; i < count; ++i) {
                    const auto [slot, at] = place(exchanges[first + i].slot);
                    copyRegion(slot, at, passing.buffer.buffer, i * bytes, bytes);
                }
                barrier();
                for (std::size_t i = 0; i < count; ++i) {
                    const auto [slot, at]    = place(exchanges[first + i].slot);
                    const auto [block, from] = place(hostSlot(exchanges[first + i].block));
                    copyRegion(block, from, slot, at, bytes);
                }
                barrier();
                for (std::size_t i = 0; i < count; ++i) {
                    const auto [block, into] = place(hostSlot(exchanges[first + i].block));
                    copyRegion(passing.buffer.buffer, i * bytes, block, into, bytes);
                }
                toHost(command);
                submitAndWait();
                done.straight += count;
                first += count;
            }
        }

        /// Whether threads of the processor may copy the experts a program lacks: LOCALMIND_COURIER=0 or 1 decides for the measure, to compare speeds.
        bool mayCarry() const {
            const char* const asked = std::getenv("LOCALMIND_COURIER");
            if (asked != nullptr && (*asked == '0' || *asked == '1')) return *asked == '1';
            return discrete && std::thread::hardware_concurrency() >= 8;   // three threads are taken while a program runs
        }

        /// Where the processor reaches the memory the device keeps experts in, as with the cards that show their whole memory on the bus, and copies
        /// them there as fast as the device does.
        void openCourier() {
            if (courier.on || !mayCarry() || !passing.buffer.reached || !passing.buffer.coherent) return;
            try {
                void* places = nullptr;
                check(vkMapMemory(device, passing.buffer.memory, 0, VK_WHOLE_SIZE, 0, &places), "vkMapMemory");
                courier.places  = static_cast<std::uint8_t*>(places);
                // The system maps that memory at its first use, page by page, which made the copies of the first passes ten times longer.
                for (std::size_t at = 0, bytes = std::size_t{passingSlots} * slotWords * 4; at < bytes; at += 4096) [[maybe_unused]] const std::uint8_t mapped = *const_cast<const volatile std::uint8_t*>(courier.places + at);
                const auto open = [&](Asks& of) {
                    constexpr auto kind = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                    of.words = makeBuffer(VkDeviceSize{Asks::together} * 2 * Asks::most * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, kind | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, kind);
                    void* at = nullptr;
                    check(vkMapMemory(device, of.words.memory, 0, VK_WHOLE_SIZE, 0, &at), "vkMapMemory");
                    of.at = static_cast<std::uint32_t*>(at);
                };
                open(asks);
                for (Frame* spare : frames()) open(spare->asks);
                VkEvent           trial = VK_NULL_HANDLE;   // some layers over other interfaces have none
                VkEventCreateInfo eventInfo{};
                eventInfo.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
                check(vkCreateEvent(device, &eventInfo, nullptr, &trial), "vkCreateEvent");
                vkDestroyEvent(device, trial, nullptr);
                courier.leaves = false;
                courier.left   = std::vector<std::atomic<std::uint32_t>>(Asks::together);
                courier.pieces.reserve(std::size_t{passingSlots} * (std::size_t{slotWords} * 4 / Courier::pieceBytes + 1));   // never moved while they are read
                courier.threads.emplace_back([this] { runCourier(); });
                for (std::size_t h = 0; h < Courier::helpers; ++h) courier.threads.emplace_back([this] { helpCourier(); });
                const char* const asked = std::getenv("LOCALMIND_COURIER");
                courier.on              = asked != nullptr && *asked == '1' ? true : carriesFaster();
                if (!courier.on) closeCourier();
            }
            catch (const std::exception&) {   // the device reads what it lacks in the host
                closeCourier();
            }
        }

        /// Whether the threads copy experts in no more than five quarters of the time the device takes: it computes something else meanwhile, and nothing
        /// while it reads them itself. That hides a quarter of the copies of a block that lacks four, and more when it lacks fewer.
        bool carriesFaster() {
            const std::size_t bytes = std::size_t{slotWords} * 4, experts = std::min<std::size_t>({4, passingSlots, hostRegions.front().bytes / bytes});
            const auto        empty = [&] {
                const double from = util::seconds();
                begin();
                submitAndWait();
                return util::seconds() - from;
            };
            const auto threads = [&] {
                std::vector<std::uint32_t> slots(experts), places(experts);
                for (std::size_t i = 0; i < experts; ++i) slots[i] = static_cast<std::uint32_t>(*hostArenas * slotsPerArena + i), places[i] = static_cast<std::uint32_t>(i);
                const double from = util::seconds();
                startCarrying();
                givePieces(slots, places.data(), 0);
                while (carryPiece(courier)) {}
                while (courier.left[0].load() != 0) std::this_thread::yield();
                arrived();
                const double spent = util::seconds() - from;
                std::unique_lock held(courier.lock);
                stopCarrying(held);
                return spent;
            };
            const auto card = [&] {
                const double from = util::seconds();
                begin();
                copyRegion(hostRegions.front().buffer.buffer, 0, passing.buffer.buffer, 0, VkDeviceSize{experts} * bytes);
                submitAndWait();
                return util::seconds() - from;
            };
            double nothing = 1e30;
            for (int i = 0; i < 4; ++i) nothing = std::min(nothing, empty());
            const auto times = trials::against(threads, card);
            return times.first <= 1.25 * (times.second - nothing);
        }

        /// The device is at rest.
        void closeCourier() {
            {
                const std::lock_guard held(courier.lock);
                courier.leaves = true;
            }
            courier.changed.notify_all();
            for (auto& thread : courier.threads) thread.join();
            courier.threads.clear();
            courier.places = nullptr;   // unmapped with its memory
            const auto close = [&](Asks& of) {
                for (const auto& one : of.all) vkDestroyEvent(device, one.asked, nullptr), vkDestroyEvent(device, one.brought, nullptr);
                destroy(of.words);
                of = {};
            };
            close(asks);
            for (Frame* spare : frames()) close(spare->asks);
            courier.on = false;
            ++epoch;
        }

        /// The program just sent is in flight, with its first `count` asks.
        void sendCourier(std::uint32_t count) {
            {
                const std::lock_guard held(courier.lock);
                courier.errand = Courier::Errand{{asks.all.begin(), asks.all.begin() + count}, asks.at, fence};
            }
            courier.changed.notify_all();
        }

        /// The errand of a program that is over is too.
        void courierBack() {
            if (!courier.on) return;
            std::unique_lock held(courier.lock);
            courier.changed.wait(held, [&] { return !courier.errand; });
            done.passed += std::exchange(courier.carried, 0);
            if (const auto failed = std::exchange(courier.failed, nullptr)) std::rethrow_exception(failed);
        }

        /// Memory of the device that the processor reaches.
        static constexpr VkMemoryPropertyFlags local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, shown = local | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

        /// LOCALMIND_SHARE_COPIES=0 or 1 decides for the measure, to compare speeds.
        bool mayShareCopies() const override {
            if (beside.queues == 0 || beside.engines || flushAlways || integerExperts || !showsWholeMemory()) return false;
            return copiesShared().value_or(discrete && std::thread::hardware_concurrency() >= 8);
        }
        static std::optional<bool> copiesShared() {
            const char* const asked = std::getenv("LOCALMIND_SHARE_COPIES");
            return asked != nullptr && (*asked == '0' || *asked == '1') ? std::optional(*asked == '1') : std::nullopt;
        }
        /// A card may show the processor no more than a window of its memory, in a heap of its own: too small for the cache.
        bool showsWholeMemory() const {
            VkDeviceSize whole = 0, reached = 0;
            for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
                const auto&        type = memory.memoryTypes[i];
                const VkDeviceSize size = memory.memoryHeaps[type.heapIndex].size;
                if ((type.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) whole = std::max(whole, size);
                if ((type.propertyFlags & shown) == shown) reached = std::max(reached, size);
            }
            return whole > 0 && reached == whole;
        }
        bool sharesCopies() const override { return porters.on; }

        bool shareCopies(std::uint32_t first, std::uint32_t count) override {
            closePorters();
            if (!hostArenas || !mayShareCopies() || count == 0 || first + count > slotCount) return false;
            try {
                porters.at.assign(*hostArenas, nullptr);
                for (std::uint32_t a = first / slotsPerArena; a <= (first + count - 1) / slotsPerArena; ++a) {
                    const Buffer& buffer = expertArenas[a].buffer;
                    void*         at     = nullptr;
                    if (!buffer.reached || !buffer.coherent || vkMapMemory(device, buffer.memory, 0, VK_WHOLE_SIZE, 0, &at) != VK_SUCCESS) return closePorters(), false;
                    porters.at[a] = static_cast<std::uint8_t*>(at);
                }
                porters.leaves = false;
                for (std::size_t t = 0; t < Porters::together; ++t) porters.threads.emplace_back([this] { carryBeside(); });
                porters.on = copiesShared() ? *copiesShared() : sharesFaster(first, count);
            }
            catch (const std::system_error&) {   // no thread to be had
                porters.on = false;
            }
            if (!porters.on) return closePorters(), false;
            const std::lock_guard held(porters.lock);   // the rest while nothing is asked
            for (std::uint32_t slot = first; slot < first + count; ++slot) porters.unmapped.push_back(placeOf(slot));
            porters.changed.notify_all();
            return true;
        }
        std::uint8_t* placeOf(std::uint32_t slot) const { return porters.at.at(slot / slotsPerArena) + slot % slotsPerArena * (std::size_t{slotWords} * 4); }
        /// The system maps that memory at its first use, page by page, which takes longer than the copy.
        void map(const std::uint8_t* place) const {
            for (std::size_t at = 0; at < std::size_t{slotWords} * 4; at += 4096) [[maybe_unused]] const std::uint8_t mapped = *const_cast<const volatile std::uint8_t*>(place + at);
        }

        /// Whether the queues and the threads together bring experts sooner than the queues alone, while the device moves its own memory: at rest, the
        /// queues fill the link by themselves.
        bool sharesFaster(std::uint32_t first, std::uint32_t count) {
            const std::size_t    bytes = std::size_t{slotWords} * 4;
            const std::uint32_t  some  = std::min({16U, count / 3, static_cast<std::uint32_t>(hostRegions.front().bytes / bytes)});
            if (some < 2 || first / slotsPerArena != (first + 3 * some - 1) / slotsPerArena) return false;
            std::vector<ExpertBrought> experts;
            for (std::uint32_t i = 0; i < some; ++i) experts.push_back({first + i, hostRegions.front().at + i * bytes}), map(placeOf(first + i));
            const auto timed = [&](bool shared) {
                porters.on         = shared;
                const VkBuffer own = expertArenas[first / slotsPerArena].buffer.buffer;
                const auto     at  = [&](std::uint32_t slot) { return VkDeviceSize{(first + slot) % slotsPerArena} * bytes; };
                begin();
                for (int again = 0; again < 48; ++again) {   // some 20 ms where the memory gives 300 GB/s, more than the copies take
                    copyRegion(own, at(some), own, at(2 * some), VkDeviceSize{some} * bytes);
                    barrier();
                }
                send(command, fence);
                const double from = util::seconds();
                bringExperts(experts, false);
                awaitExperts();
                const double spent = util::seconds() - from;
                waitFor(fence, done.immediateWait);
                ended(programOut);
                return spent;
            };
            const auto times = trials::against([&] { return timed(true); }, [&] { return timed(false); });
            return times.first <= 0.9 * times.second;   // threads are not taken for less
        }

        void carryBeside() {
            std::unique_lock held(porters.lock);
            while (true) {
                porters.changed.wait(held, [&] { return porters.leaves || !porters.waiting.empty() || !porters.unmapped.empty(); });
                if (!porters.waiting.empty()) {
                    const Porters::Piece piece = porters.waiting.front();
                    porters.waiting.pop_front();
                    held.unlock();
                    std::memcpy(piece.to, piece.from, piece.bytes);
                    // Read back: the writes may still be on the bus, and a read comes back after them, as in arrived().
                    [[maybe_unused]] const std::uint8_t last = *const_cast<const volatile std::uint8_t*>(piece.to + piece.bytes - 1);
                    held.lock();
                    if (--porters.out == 0) porters.over.notify_all();
                }
                else if (porters.leaves) return;
                else {
                    const std::uint8_t* const place = porters.unmapped.front();
                    porters.unmapped.pop_front();
                    porters.mapping.push_back(place);
                    held.unlock();
                    map(place);
                    held.lock();
                    std::erase(porters.mapping, place);
                    porters.over.notify_all();
                }
            }
        }
        /// Nothing reads the slots of `experts` to have them mapped while they are written.
        void leaveToWriters(std::span<const ExpertBrought> experts) {
            if (!porters.on) return;
            std::unique_lock held(porters.lock);
            if (porters.unmapped.empty() && porters.mapping.empty()) return;
            const auto taken = [&](const std::uint8_t* place) {
                return std::ranges::any_of(experts, [&](const ExpertBrought& e) { return porters.at.at(e.slot / slotsPerArena) != nullptr && placeOf(e.slot) == place; });
            };
            std::erase_if(porters.unmapped, taken);
            porters.over.wait(held, [&] { return std::ranges::none_of(porters.mapping, taken); });
        }
        /// The first half of `experts`, for the threads; how many that is.
        std::size_t giveToPorters(std::span<const ExpertBrought> experts) {
            if (!porters.on) return 0;
            const std::size_t taken = (experts.size() + 1) / 2, bytes = std::size_t{slotWords} * 4;
            if (std::ranges::any_of(experts.first(taken), [&](const ExpertBrought& e) { return porters.at.at(e.slot / slotsPerArena) == nullptr; })) return 0;
            {
                const std::lock_guard held(porters.lock);
                for (const auto& e : experts.first(taken))
                    for (std::size_t from = 0; from < bytes; from += Porters::pieceBytes, ++porters.out)
                        porters.waiting.push_back({placeOf(e.slot) + from, e.block + from, std::min(Porters::pieceBytes, bytes - from)});
            }
            porters.changed.notify_all();
            return taken;
        }
        void awaitPorters() {
            if (!porters.on) return;
            const double     from = util::seconds();
            std::unique_lock held(porters.lock);
            porters.over.wait(held, [&] { return porters.out == 0; });
            done.expertWait += util::seconds() - from;
        }
        void closePorters() {
            {
                const std::lock_guard held(porters.lock);
                porters.leaves = true;
                porters.unmapped.clear();
            }
            porters.changed.notify_all();
            for (auto& thread : porters.threads) thread.join();
            porters.threads.clear();
            for (std::size_t arena = 0; arena < porters.at.size(); ++arena)
                if (porters.at[arena] != nullptr) vkUnmapMemory(device, expertArenas[arena].buffer.memory);
            porters.at.clear();
            porters.on = false;
        }

        void runCourier() {
            std::unique_lock held(courier.lock);
            while (true) {
                courier.changed.wait(held, [&] { return courier.leaves || courier.errand; });
                if (courier.leaves) return;
                held.unlock();
                startCarrying();
                std::exception_ptr failed;
                std::uint64_t      carried = 0;
                try {
                    carried = carry(*courier.errand);
                }
                catch (const std::exception&) {
                    failed = std::current_exception();
                    for (const auto& one : courier.errand->asks) vkSetEvent(device, one.brought);   // the device must not wait for ever
                }
                held.lock();
                stopCarrying(held);
                courier.errand.reset();
                courier.failed = failed;
                courier.carried += carried;
                courier.changed.notify_all();
            }
        }
        /// The helpers take the pieces that are given from now on, until stopCarrying().
        void startCarrying() {
            {
                const std::lock_guard held(courier.lock);
                courier.pieces.clear();
                courier.given = courier.taken = 0;
                courier.running               = true;
            }
            courier.changed.notify_all();
        }
        void stopCarrying(std::unique_lock<std::mutex>& held) {
            courier.running = false;
            courier.changed.wait(held, [&] { return courier.helping == 0; });
        }
        /// The writes of the threads may still be on the bus when the device sees an event, which need not take the same way: a read of that memory
        /// comes back after them. Without it, some experts were computed from what the place held before.
        void arrived() const { [[maybe_unused]] const std::uint8_t last = *const_cast<const volatile std::uint8_t*>(courier.places); }

        void helpCourier() {
            std::unique_lock held(courier.lock);
            while (true) {
                courier.changed.wait(held, [&] { return courier.leaves || courier.running; });
                if (courier.leaves) return;
                ++courier.helping;
                held.unlock();
                while (courier.running)
                    if (!carryPiece(courier)) std::this_thread::yield();
                held.lock();
                --courier.helping;
                courier.changed.notify_all();
            }
        }

        /// Tells the courier what `experts` experts chosen have for slots and for places, in the words from there on.
        void ask(std::uint32_t number, std::uint32_t experts, Address slotsAt, Address placesAt) {
            if (number >= Asks::together) throw std::runtime_error("a program asks for experts too many times");
            VkEventCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO;
            while (asks.all.size() <= number) {
                Asks::One one;
                check(vkCreateEvent(device, &info, nullptr, &one.asked), "vkCreateEvent");
                if (const auto made = vkCreateEvent(device, &info, nullptr, &one.brought); made != VK_SUCCESS) {
                    vkDestroyEvent(device, one.asked, nullptr);
                    check(made, "vkCreateEvent");
                }
                asks.all.push_back(one);
            }
            asks.all[number].experts = experts;
            const VkDeviceSize at = VkDeviceSize{number} * 2 * Asks::most * 4;
            copyRegion(work.buffer, VkDeviceSize{slotsAt} * 4, asks.words.buffer, at, VkDeviceSize{experts} * 4);
            copyRegion(work.buffer, VkDeviceSize{placesAt} * 4, asks.words.buffer, at + Asks::most * 4, VkDeviceSize{experts} * 4);
            toHost(command);
            vkCmdSetEvent(command, asks.all[number].asked, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        }

        /// The steps that follow find in their places the experts of an ask.
        void awaitErrand(std::uint32_t number) {
            VkMemoryBarrier b{};
            b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            b.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdWaitEvents(command, 1, &asks.all[number].brought, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 1, &b, 0, nullptr, 0, nullptr);
        }

        std::uint32_t passingBeside(std::uint64_t slots) const override {
            // A pass keeps no more of the experts it lacked than there are places, and the next one reads the others again: a pass of eight
            // tokens lacked 148 with Mistral 5 Nano. One place for 56 slots takes less than 2 % of the cache (docs/adr/0147).
            return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(slots / 56, passingExperts, 128));
        }
        bool          carriesExperts() const override { return courier.on; }
        std::uint32_t keptExperts() const override { return hostArenas ? passingSlots : 0; }

        bool bringsExperts() const override { return beside.queues > 0; }
        bool copyEngines() const override { return beside.engines; }

        void bringExperts(std::span<const ExpertBrought> experts, bool more) override {
            if (!more || beside.batch + 1 == Beside::together) awaitExperts();
            else ++beside.batch;
            auto& batch = beside.batches[beside.batch];
            waitKept();   // it may still write a slot that these take, from another queue
            const VkDeviceSize bytes = VkDeviceSize{slotWords} * 4;
            for (const auto& e : experts)
                if (e.slot >= slotCount || hostSlot(e.block) == noSlot) throw std::runtime_error("an expert is brought from a block of the host to a slot of the cache");
            const std::size_t all = experts.size();
            leaveToWriters(experts);
            experts = experts.subspan(giveToPorters(experts));
            for (std::uint32_t q = 0; q < beside.queues; ++q) {   // a queue alone does not fill the link
                const std::size_t first = experts.size() * q / beside.queues, end = experts.size() * (q + 1) / beside.queues;
                if (first == end) continue;
                VkCommandBufferBeginInfo info{};
                info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                check(vkBeginCommandBuffer(batch.command[q], &info), "vkBeginCommandBuffer");
                for (const auto& e : experts.subspan(first, end - first)) {
                    const std::uint32_t from = hostSlot(e.block);
                    const VkBufferCopy  region{VkDeviceSize{from % slotsPerArena} * bytes, VkDeviceSize{e.slot % slotsPerArena} * bytes, bytes};
                    vkCmdCopyBuffer(batch.command[q], expertArenas.at(from / slotsPerArena).buffer.buffer, expertArenas.at(e.slot / slotsPerArena).buffer.buffer, 1, &region);
                }
                check(vkEndCommandBuffer(batch.command[q]), "vkEndCommandBuffer");
                VkSubmitInfo submit{};
                submit.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                submit.commandBufferCount = 1;
                submit.pCommandBuffers    = &batch.command[q];
                submit.signalSemaphoreCount = 1;
                submit.pSignalSemaphores    = &beside.copied[q];
                const std::uint64_t           next = beside.made[q] + 1;
                VkTimelineSemaphoreSubmitInfo counted{};
                counted.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                counted.signalSemaphoreValueCount = 1;
                counted.pSignalSemaphoreValues    = &next;
                submit.pNext                      = &counted;
                check(vkResetFences(device, 1, &batch.fence[q]), "vkResetFences");
                const VkResult result = vkQueueSubmit(beside.queue[q], 1, &submit, batch.fence[q]);
                lostWhen(result);
                check(result, "vkQueueSubmit");
                beside.made[q] = next;
                batch.out[q]   = true;
            }
            done.straight += all;
        }

        void awaitExperts() override {   // for the host; the next submission waits for them on the device, which makes what they wrote visible to it
            for (auto& batch : beside.batches)
                for (std::uint32_t q = 0; q < beside.queues; ++q)
                    if (std::exchange(batch.out[q], false)) waitFor(batch.fence[q], done.expertWait);
            awaitPorters();
            std::ranges::copy(beside.made, beside.over);
            beside.batch = 0;
        }

        void keepExperts(std::span<const KeptExpert> experts) override {
            awaitExperts();
            if (experts.empty()) return;
            const VkDeviceSize bytes = VkDeviceSize{slotWords} * 4;
            const auto         place = [&](std::uint32_t slot) { return std::pair{expertArenas.at(slot / slotsPerArena).buffer.buffer, VkDeviceSize{slot % slotsPerArena} * bytes}; };
            for (const auto& e : experts)
                if (e.slot >= slotCount || e.kept >= passingSlots || (e.block != nullptr && hostSlot(e.block) == noSlot)) throw std::runtime_error("an expert kept goes to a slot of the cache");
            // In a frame of its own, which nobody waits for here: the programs that follow on the queue start with a barrier, and every other work
            // of the host waits for it, awaitKept() before it reads or replaces a block (docs/adr/0119, 0154).
            waitKept();
            std::swap(command, keeping.command);
            const struct Back {
                VulkanDevice& on;
                ~Back() { std::swap(on.command, on.keeping.command); }
            } swapped{*this};
            const double began = util::seconds();
            open();
            bool back = false;
            for (std::size_t first = 0, end = 0; first < experts.size(); first = end) {   // one that takes a slot again waits for those before it
                const auto again = [&](std::uint32_t slot) { return std::ranges::any_of(experts.subspan(first, end - first), [&](const KeptExpert& o) { return o.slot == slot; }); };
                while (end < experts.size() && !again(experts[end].slot)) ++end;
                const auto some = experts.subspan(first, end - first);
                barrier();   // what the programs wrote there, or the experts before
                for (const auto& e : some) {
                    if (e.block == nullptr) continue;
                    const auto [slot, at]    = place(e.slot);
                    const auto [block, into] = place(hostSlot(e.block));
                    copyRegion(slot, at, block, into, bytes);
                    back = true;
                }
                if (back) barrier();
                for (const auto& e : some) {
                    const auto [slot, at] = place(e.slot);
                    copyRegion(passing.buffer.buffer, e.kept * bytes, slot, at, bytes);
                }
            }
            if (back) toHost(command);
            const bool idle = !programOut;
            send(command, keeping.fence);
            if (idle) ended(programOut);
            keptOut = true;
            done.recording += util::seconds() - began;
            ++done.immediate;
            done.straight += experts.size();
        }
        void awaitKept() override { waitKept(); }

        void storeExperts(std::span<const ExpertUpload> uploads) override {
            awaitExperts();
            for (const ExpertUpload& u : uploads)
                if (u.slot >= slotCount) throw std::runtime_error("an expert goes to a slot of the cache");
            const std::size_t slotBytes = std::size_t{slotWords} * 4, perBatch = static_cast<std::size_t>(stagingBytes / slotBytes);
            for (std::size_t first = 0; first < uploads.size(); first += perBatch) {
                const std::size_t count = std::min(perBatch, uploads.size() - first);
                begin();
                for (std::size_t i = 0; i < count; ++i) {
                    const ExpertUpload& u    = uploads[first + i];
                    const VkBuffer      slot = expertArenas.at(u.slot / slotsPerArena).buffer.buffer;
                    const VkDeviceSize  at   = VkDeviceSize{u.slot % slotsPerArena} * slotBytes;
                    if (const HostRegion* region = regionOf(u)) {
                        const auto   from = static_cast<VkDeviceSize>(u.w1 - region->at);
                        VkBufferCopy direct{from, at, slotBytes};
                        written(region->buffer, from, slotBytes);
                        vkCmdCopyBuffer(command, region->buffer.buffer, slot, 1, &direct);
                        ++done.straight;
                        continue;
                    }
                    std::uint8_t* to = stagingData + i * slotBytes;
                    std::memcpy(to, u.w1, std::size_t{codeWords} * 4);
                    std::memcpy(to + std::size_t{codeWords} * 4, u.scale1, std::size_t{scaleWords1} * 4);
                    std::memcpy(to + std::size_t{codeWords + scaleWords1} * 4, u.w2, std::size_t{codeWords} * 4);
                    std::memcpy(to + std::size_t{2 * codeWords + scaleWords1} * 4, u.scale2, std::size_t{scaleWords2} * 4);
                    VkBufferCopy region{i * slotBytes, at, slotBytes};
                    vkCmdCopyBuffer(command, staging.buffer, slot, 1, &region);
                }
                written(staging, 0, count * slotBytes);
                submitAndWait();
            }
        }

        execution::Ticket submitExperts(std::span<const std::uint32_t> slots, const float* latentInput) override {
            if (slots.size() > maxBatch) throw std::runtime_error("too many experts in one submission");
            pendingExperts = 0;   // of a submission nobody collected: its outputs are not wanted
            expertTicket   = {};
            if (slots.empty()) return {};
            auto run    = std::make_shared<ExpertRun>();
            run->slots  = slots;
            run->latent = latentInput;
            expertTicket   = dispatchTicket(expertQueue, std::move(run));
            pendingExperts = static_cast<std::uint32_t>(slots.size());
            return expertTicket;
        }

        void startExperts(const execution::Ticket& ticket, std::span<const std::uint32_t> slots, const float* latentInput) {
            // The submission before must be over before its command buffer is reused.
            if (expertsRunning) {
                waitFor(expertFence, done.expertWait);
                finishExperts();
            }
            waitKept();
            const double began = util::seconds();
            const auto count = static_cast<std::uint32_t>(slots.size());
            std::memcpy(expertInputData, latentInput, latent * sizeof(float));
            written(expertInputs, 0, latent * sizeof(float));
            const std::uint32_t rawBase = latent, quantBase = rawBase + maxBatch * hidden, outBase = quantBase + maxBatch * hidden;
            VkCommandBufferBeginInfo info{};
            info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            check(vkBeginCommandBuffer(expertCommand, &info), "vkBeginCommandBuffer");
            const auto barrier = [&] {   // what the previous stage wrote is read by the next
                VkMemoryBarrier b{};
                b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
                vkCmdPipelineBarrier(expertCommand, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 1, &b, 0, nullptr, 0, nullptr);
            };
            VkBufferCopy in{0, 0, latent * sizeof(float)};
            vkCmdCopyBuffer(expertCommand, expertInputs.buffer, scratch.buffer, 1, &in);
            barrier();
            const auto bind = [&](std::uint32_t slot) { vkCmdBindDescriptorSets(expertCommand, VK_PIPELINE_BIND_POINT_COMPUTE, expertPipelineLayout, 0, 1, &expertArenas.at(slot / slotsPerArena).set, 0, nullptr); };
            pendingExperts = count;
            if (integerExperts) recordIntegerExperts(slots, rawBase, quantBase, outBase, barrier, bind);
            else recordFloatExperts(slots, rawBase, quantBase, outBase, barrier, bind);
            barrier();
            VkBufferCopy out{VkDeviceSize{outBase} * sizeof(float), 0, VkDeviceSize{pendingExperts} * latent * sizeof(float)};
            vkCmdCopyBuffer(expertCommand, scratch.buffer, expertOutputs.buffer, 1, &out);
            toHost(expertCommand);
            send(expertCommand, expertFence);
            done.recording += util::seconds() - began;
            ++done.expertBatches;
            expertsRunning = ticket;
        }

        void finishExperts() {
            if (!expertsRunning) return;
            const auto ticket = *expertsRunning;
            expertsRunning.reset();
            ended(expertsOut);
            tickets.finished(ticket);
        }

        /// Tables of the activation that a program needs and the device lacks: each is a submission of its own, before any recording.
        void makeTables(const Program& program) {
            for (const auto& step : program.steps())
                if (step.kind == Program::Kind::clampedRelu2) activationTable(step.epsilon);
        }

        /// The commands of a program, in the frame of `command`: ready for the queue, but for the values of its uploads.
        Commands recorded(const Program& program) {
            std::size_t uploaded = 0, downloaded = 0;
            for (const auto& step : program.steps()) {
                if (step.kind == Program::Kind::upload) uploaded += step.count;
                if (step.kind == Program::Kind::download) downloaded += step.count;
            }
            // Before any recording: growing a transfer buffer destroys the previous one.
            grow(hostUpload, uploadData, uploadFloats, uploaded, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            grow(hostDownload, downloadData, downloadFloats, downloaded, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            open();
            // What earlier programs wrote in the working memory and the stores: the fence their run waited on made it available,
            // not yet visible to the steps of this one.
            barrier();
            marked.clear();
            launched.clear();
            clocksSteps();
            if (queryPool != VK_NULL_HANDLE) vkCmdResetQueryPool(command, queryPool, 0, maxMarks);
            Recording recording;
            recording.stops = program.stops();
            const Geometry shapes = geometry();
            std::size_t sent = 0, received = 0;
            std::vector<EvenRun> runs;
            try {
                const auto& steps = program.steps();
                // Beyond what the courier can be asked in a program, the device reads all that program lacks.
                carrying = courier.on && std::cmp_less_equal(std::ranges::count(steps, Program::Kind::routedProducts, &Program::Step::kind), Asks::together);
                if (recording.stops) recordInWaves(steps, shapes, recording, received);
                else for (std::size_t first = 0; first < steps.size(); first += steps[first].abreast) {
                    const std::uint32_t passes = steps[first].abreast > 1 ? passesOf(steps[first]) : 1;
                    evenRuns(std::span(steps).subspan(first, steps[first].abreast), shapes, runs);
                    for (std::uint32_t pass = 0; pass < passes; ++pass)
                        for (std::size_t i = first, run = 0; run < runs.size(); i += runs[run++].tokens) {
                            recording.declared = footprint(steps[i], shapes, recording.stops);
                            recording.run      = runs[run];
                            recording.pass     = passes > 1 ? pass : everyPass;
                            recording.follows  = i != first;
                            recording.abreast  = steps[first].abreast;
                            record(steps[i], recording, sent, received);
                        }
                    recording.run = {};
                }
            }
            catch (...) {   // a refused step: the command buffer must not stay in the recording state
                if (primary != VK_NULL_HANDLE) command = std::exchange(primary, VK_NULL_HANDLE);
                for (Section& section : sections) section.epoch = 0;
                vkResetCommandBuffer(command, 0);
                throw;
            }
            close(command);
            return {received, marked, 0, recording.asks, event != VK_NULL_HANDLE && std::ranges::find(program.steps(), Program::Kind::milestone, &Program::Step::kind) != program.steps().end()};
        }

        /// The steps of a program that stops at its flag, in waves: between two steps that may raise it, each pass of a step goes with
        /// the first wave where all it needs is over, so that the experts are computed beside the mixer (docs/adr/0112). The time
        /// of a wave counts for the part of its first step.
        void recordInWaves(const std::vector<Program::Step>& steps, const Geometry& shapes, auto& recording, std::size_t& received) {
            using Kind = Program::Kind;
            struct Touched {
                std::uint32_t space;
                std::uint64_t begin, end;
            };
            struct Member {
                Footprint                  declared;
                std::vector<Touched>       reads, writes;
                std::vector<std::uint32_t> then;   // the members that wait for it
                const Program::Step*       step = nullptr;
                std::uint32_t              waiting = 0, pass = 0, part = 0, ask = 0;
                std::size_t                sent = 0, received = 0;   // where its transfer goes in the buffers of the host: in the order of the program
            };
            const auto list = [](std::span<const Place> places, std::vector<Touched>& into) {
                into.clear();
                for (const Place& place : places)
                    if (place.space != Place::Space::host) into.push_back({place.space == Place::Space::work ? 0 : 1 + place.store.value, place.begin, place.end});
            };
            const auto meet = [](const std::vector<Touched>& a, const std::vector<Touched>& b) {
                for (const Touched& x : a)
                    for (const Touched& y : b)
                        if (x.begin < y.end && y.begin < x.end && x.space == y.space) return true;
                return false;
            };
            // The wave by which what the courier brings is needed, for the steps that wait for it not to end later than the others: they go through
            // `fromFetched` passes first.
            const auto dueOf = [this](const std::vector<Member>& of, std::uint32_t count) {
                constexpr std::uint32_t    fromFetched = 3;
                std::vector<std::uint32_t> begins(count, 0), before(count);
                const auto                 lasts = [&](std::uint32_t i) { return passesOf(*of[i].step); };
                std::uint32_t              waves = 0;
                for (std::uint32_t i = 0; i < count; ++i) {
                    waves = std::max(waves, begins[i] + lasts(i));
                    for (const auto j : of[i].then) begins[j] = std::max(begins[j], begins[i] + lasts(i));
                }
                std::uint32_t due = waves;
                for (std::uint32_t i = count; i-- > 0;) {
                    before[i] = waves;
                    for (const auto j : of[i].then) before[i] = std::min(before[i], before[j] - lasts(j));
                    if (fetches(*of[i].step)) due = std::min(due, before[i] - fromFetched);
                }
                return due;
            };
            const auto mayStop = [](const Program::Step& step) { return step.kind == Kind::route && step.gdp.valueDim != 0; };
            std::vector<Member>        members;
            std::vector<std::uint32_t> over;
            std::uint32_t              part = Program::parts, timed = Program::parts;   // none yet
            std::size_t                sent = 0, number = 0;
            for (std::size_t first = 0, end = 0; first < steps.size(); first = end) {
                for (end = first; end < steps.size() && !mayStop(steps[end]) && steps[end].kind != Kind::milestone; ++end) {}
                if (end < steps.size()) ++end;
                if (number == sections.size()) sections.emplace_back();
                Section&             section = sections[number++];
                const Section::State before{sent, received, marked.size(), part, timed, recording.asks, carrying};
                const auto           tell = [&] {   // after all that the section holds, and outside its commands
                    if (steps[end - 1].kind == Kind::milestone) record(steps[end - 1], recording, sent, received);
                };
                const bool           again = !recordAnew && !timesSteps && section.epoch == epoch && section.before == before && std::ranges::equal(section.steps, std::span(steps).subspan(first, end - first), alike);
                if (again && section.held) {
                    replay(section, recording);
                    marked.insert(marked.end(), section.marked.begin(), section.marked.end());
                    done += section.counted;
                    done.reused += section.counted.steps;
                    std::tie(sent, received, part, timed, recording.asks) = std::tuple(section.after.sent, section.after.received, section.after.part, section.after.timed, section.after.asks);
                    tell();
                    continue;
                }
                section.held = false;
                if (!again) {
                    section.steps.assign(steps.begin() + static_cast<std::ptrdiff_t>(first), steps.begin() + static_cast<std::ptrdiff_t>(end));
                    section.before = before;
                    section.epoch  = epoch;
                }
                timeline::DeviceActivity uncounted = done;
                if (again) beginSection(section, recording);
                std::uint32_t count = 0;
                for (std::size_t s = first; s < end; ++s) {
                    const Program::Step& step = steps[s];
                    if (step.kind == Kind::mark) {
                        part = step.count;
                        continue;
                    }
                    if (step.kind == Kind::milestone) continue;
                    if (count == members.size()) members.emplace_back();
                    Member& member  = members[count];
                    member.declared = footprint(step, shapes, recording.stops);
                    list(member.declared.read(), member.reads);
                    list(member.declared.written(), member.writes);
                    member.then.clear();
                    member.waiting = member.pass = 0;
                    member.part     = part;
                    member.sent     = sent;
                    member.received = received;
                    member.step     = &step;
                    if (step.kind == Kind::upload) sent += step.count;
                    if (step.kind == Kind::download) received += step.count;
                    for (std::uint32_t j = 0; j < count; ++j)
                        if (meet(members[j].writes, member.reads) || meet(members[j].writes, member.writes) || meet(members[j].reads, member.writes)) {
                            members[j].then.push_back(count);
                            ++member.waiting;
                        }
                    ++count;
                }
                const std::uint32_t due = dueOf(members, count);
                for (std::uint32_t left = count, wave = 0; left > 0; ++wave) {
                    over.clear();
                    bool       begun = false;
                    const auto make  = [&](std::uint32_t i) {
                        Member&             member = members[i];
                        const std::uint32_t passes = passesOf(*member.step);
                        if (!std::exchange(begun, true) && member.part != timed && member.part < Program::parts) {
                            Program::Step mark;
                            mark.kind  = Kind::mark;
                            mark.count = timed = member.part;
                            std::size_t none = 0;
                            record(mark, recording, none, none);
                        }
                        recording.declared = member.declared;
                        recording.pass     = passes > 1 ? member.pass : everyPass;
                        recording.ask      = member.ask;
                        std::size_t to = member.sent, from = member.received;
                        record(*member.step, recording, to, from);
                        if (++member.pass == passes) over.push_back(i);
                    };
                    const auto at = [&](const Member& member, std::uint32_t pass) { return member.waiting == 0 && member.pass == pass && fetches(*member.step); };
                    // The courier is asked before anything else is launched, since the device tells it when all that precedes is over; and what waits for
                    // it comes last, since nothing is launched meanwhile.
                    for (std::uint32_t i = 0; i < count; ++i)
                        if (at(members[i], askPass)) members[i].ask = recording.asks++, make(i);
                    for (std::uint32_t i = 0; i < count; ++i)
                        if (members[i].waiting == 0 && members[i].pass != passesOf(*members[i].step) && !at(members[i], fetchedPass)) make(i);
                    if (wave >= due || !begun)
                        for (std::uint32_t i = 0; i < count; ++i)
                            if (at(members[i], fetchedPass)) make(i);
                    left -= static_cast<std::uint32_t>(over.size());
                    for (const auto i : over)
                        for (const auto j : members[i].then) --members[j].waiting;
                }
                if (again) {
                    endSection(section);
                    section.after = {sent, received, marked.size(), part, timed, recording.asks, carrying};
                    section.marked.assign(marked.begin() + static_cast<std::ptrdiff_t>(before.marks), marked.end());
                    section.counted = done;
                    section.counted -= uncounted;
                    replay(section, recording);
                }
                tell();
            }
        }

        /// Whether two steps are recorded the same: the memory of the host they name is only read or written around the program.
        static bool alike(const Program::Step& a, const Program::Step& b) {
            return a.kind == b.kind && a.matrix.value == b.matrix.value && a.store.value == b.store.value && std::ranges::equal(a.at, b.at) && a.count == b.count && a.tokens == b.tokens && a.gdp.heads == b.gdp.heads &&
                   a.gdp.keyDim == b.gdp.keyDim && a.gdp.valueDim == b.gdp.valueDim && a.gdp.updates == b.gdp.updates && a.epsilon == b.epsilon && std::ranges::equal(a.factors, b.factors) && a.exact == b.exact &&
                   a.reordered == b.reordered && a.abreast == b.abreast && a.kind != Program::Kind::groupedProducts;   // whose jobs are in the memory of the host
        }

        /// The commands that follow are those of the section, in a buffer of its own.
        void beginSection(Section& section, Recording& recording) {
            if (section.commands == VK_NULL_HANDLE) {
                VkCommandBufferAllocateInfo info{};
                info.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                info.commandPool        = commandPool;
                info.level              = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
                info.commandBufferCount = 1;
                check(vkAllocateCommandBuffers(device, &info, &section.commands), "vkAllocateCommandBuffers");
            }
            VkCommandBufferInheritanceInfo inherited{};
            inherited.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
            VkCommandBufferBeginInfo info{};
            info.sType            = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            info.pInheritanceInfo = &inherited;
            check(vkBeginCommandBuffer(section.commands, &info), "vkBeginCommandBuffer");
            apartFrom(recording);
            primary = std::exchange(command, section.commands);
        }
        void endSection(Section& section) {
            command = std::exchange(primary, VK_NULL_HANDLE);
            check(vkEndCommandBuffer(section.commands), "vkEndCommandBuffer");
            section.held = true;
        }
        void replay(const Section& section, Recording& recording) {
            apartFrom(recording);
            vkCmdExecuteCommands(command, 1, &section.commands);
            barrier();   // the lists do not say what it wrote
            ++done.barriers;
            recording.read.clear();
            recording.written.clear();
        }
        /// Nothing recorded so far is known to what follows, neither what it touched nor what it bound.
        void apartFrom(Recording& recording) {
            if (!recording.read.empty() || !recording.written.empty()) {
                barrier();
                ++done.barriers;
            }
            recording.read.clear();
            recording.written.clear();
            recording.pipeline = VK_NULL_HANDLE;
            recording.arena    = UINT32_MAX;
        }

        /// Hands a program to the queue, recorded now or already in a spare frame; finishProgram() is what follows its fence.
        void start(const execution::Ticket& ticket, const Program& program, const Commands* prepared) {
            keep();   // one program in flight: the one before is over and its results are safe
            if (work.buffer == VK_NULL_HANDLE) throw std::runtime_error("the working memory is not allocated");
            if (prepared == nullptr) makeTables(program);
            const double began = util::seconds();
            Run          run;
            if (prepared != nullptr) swapFrames(prepared->place);
            else chooseFrame(program);
            const Commands commands = prepared != nullptr ? *prepared : recorded(program);
            std::size_t    sent     = 0;
            for (const auto& step : program.steps()) {
                if (step.kind == Program::Kind::upload && step.count != 0) {
                    kernels::copyFloats(uploadData + sent, step.from, step.count);
                    sent += step.count;
                }
                if (step.kind == Program::Kind::download && step.count != 0) run.to.emplace_back(step.to, step.count);
                if (step.kind == Program::Kind::milestone) run.early = run.to.size(), run.passes = true;
            }
            run.tells = commands.tells && hostDownload.coherent;   // else what is invalidated for the first results may reach what the device still writes
            if (run.tells) check(vkResetEvent(device, event), "vkResetEvent");
            written(hostUpload, 0, sent * sizeof(float));
            seconds = {};
            if (commands.asks > 0)
                for (const Asks::One& one : std::span(asks.all).first(commands.asks))
                    check(vkResetEvent(device, one.asked), "vkResetEvent"), check(vkResetEvent(device, one.brought), "vkResetEvent");
            enqueue(command, fence);
            if (commands.asks > 0) sendCourier(commands.asks);
            done.recording += util::seconds() - began;
            ++done.programs;
            run.ticket   = ticket;
            run.marked   = commands.marked;
            run.received = commands.received;
            current      = std::move(run);
        }

        /// A spare frame takes the place of the one the submissions use, and back.
        void swapFrames(std::uint32_t place) { swapFrames(spares[place]); }
        void swapFrames(Frame& spare) {
            std::swap(command, spare.command);
            std::swap(fence, spare.fence);
            std::swap(event, spare.event);
            std::swap(queryPool, spare.queryPool);
            std::swap(stepPool, spare.stepPool);
            std::swap(launched, spare.launched);
            std::swap(hostUpload, spare.hostUpload);
            std::swap(hostDownload, spare.hostDownload);
            std::swap(uploadData, spare.uploadData);
            std::swap(downloadData, spare.downloadData);
            std::swap(uploadFloats, spare.uploadFloats);
            std::swap(downloadFloats, spare.downloadFloats);
            std::swap(sections, spare.sections);
            std::swap(asks, spare.asks);
            std::swap(shape, spare.shape);
            std::swap(lastRecorded, spare.lastRecorded);
        }

        /// Before a program that stops at its flag is recorded: gives the submissions a frame at rest that recorded one of its shape, whose
        /// commands may serve again (docs/adr/0142); else one that recorded none, or the one that has rested the longest.
        void chooseFrame(const Program& program) {
            if (!program.stops()) return;   // of a prompt: hardly two are alike
            std::uint64_t wanted = program.steps().size();
            for (const auto& step : program.steps())
                if (step.kind == Program::Kind::upload || step.kind == Program::Kind::download) wanted = wanted * 31 + step.count;
            if (shape != wanted) {
                const auto like = std::ranges::find(resting, wanted, &Frame::shape);
                if (like != resting.end()) swapFrames(*like);
                else if (shape != 0) swapFrames(*std::ranges::min_element(resting, {}, &Frame::lastRecorded));
            }
            shape        = wanted;
            lastRecorded = ++recordings;
        }

        /// The fence of the current program has been waited for: its figures are read and its ticket is over.
        void finishProgram() {
            if (!current || current->over) return;
            current->over = true;
            ended(programOut);
            try {
                courierBack();
                tellsSteps();
                toRead(hostDownload, 0, current->received * sizeof(float));
                const auto& marks = current->marked;
                if (marks.size() > 1) {
                    std::vector<std::uint64_t> ticks(marks.size());
                    check(vkGetQueryPoolResults(device, queryPool, 0, static_cast<std::uint32_t>(ticks.size()), ticks.size() * sizeof(std::uint64_t), ticks.data(), sizeof(std::uint64_t),
                                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                          "vkGetQueryPoolResults");
                    for (std::size_t i = 0; i + 1 < ticks.size(); ++i) seconds[marks[i]] += static_cast<double>((ticks[i + 1] - ticks[i]) & tickMask) * tickSeconds;
                }
            }
            catch (const std::exception& error) {
                current->to.clear();   // nothing to give: it holds no place among the results waited for
                tickets.finished(current->ticket, std::unexpected(execution::Error{execution::Fault::executionFailed, error.what()}));
                return;
            }
            tickets.finished(current->ticket);
        }

        /// Ends the current program and keeps what it gave back, before the buffers it used are used again.
        void keep() {
            if (!current) return;
            if (!current->over) {
                waitFor(fence, done.programWait);
                finishProgram();
            }
            if (!current->to.empty()) {
                const double began = util::seconds();
                current->kept.assign(downloadData, downloadData + current->received);
                done.readback += util::seconds() - began;
                unclaimed.push_back(std::move(*current));
            }
            current.reset();
        }

        /// Writes the downloads of a run that are not written yet, up to `end`.
        static void give(Run& run, const float* from, std::size_t end) {
            for (std::size_t i = 0; i < end; ++i) {
                const auto& [to, count] = run.to[i];
                if (i >= run.given) kernels::copyFloats(to, from, count);
                from += count;
            }
            run.given = std::max(run.given, end);
        }

        /// Writes the downloads of a ticket where its program asked.
        void deliver(const execution::Ticket& ticket) {
            const auto copy = [this](Run& run, const float* from) {
                const double began = util::seconds();
                give(run, from, run.to.size());
                done.readback += util::seconds() - began;
            };
            if (current && current->ticket == ticket) {
                copy(*current, downloadData);
                current->to.clear();
                return;
            }
            for (auto it = unclaimed.begin(); it != unclaimed.end(); ++it)
                if (it->ticket == ticket) {
                    copy(*it, it->kept.data());
                    unclaimed.erase(it);
                    return;
                }
        }

        // --- The driver of the tickets (lm.execution) ----------------------------------------------------------------------

        std::shared_ptr<execution::Allocation> allocate(std::uint64_t) override { return nullptr; }   // the arenas are the device's own
        execution::Result<std::shared_ptr<execution::Executable>> prepare(segment::Segment, segment::Order) override {
            return std::unexpected(execution::Error{execution::Fault::unsupported, "a program is recorded when it is submitted"});
        }

        execution::Result<void> launch(const execution::Ticket& ticket, const execution::Executable& executable, const execution::Bindings&) override {
            try {
                if (ticket.queue == programQueue) {
                    const auto& run = static_cast<const ProgramRun&>(executable);
                    start(ticket, *run.program, run.commands);
                }
                else {
                    const auto& run = static_cast<const ExpertRun&>(executable);
                    startExperts(ticket, run.slots, run.latent);
                }
            }
            catch (const std::exception& error) {
                return std::unexpected(execution::Error{execution::Fault::executionFailed, error.what()});
            }
            return {};
        }

        void report() override {
            if (current && !current->over && signalled(fence)) finishProgram();
            if (expertsRunning && signalled(expertFence)) finishExperts();
        }

        void block(const execution::Ticket& ticket, std::stop_token stop) override {
            const bool experts = ticket.queue == expertQueue;
            if (experts ? !(expertsRunning && *expertsRunning == ticket) : !(current && !current->over && current->ticket == ticket)) return;
            const VkFence wanted = experts ? expertFence : fence;
            // In slices, so that a stop is heard.
            const std::uint64_t slice = stop.stop_possible() ? 10'000'000 : UINT64_MAX;
            const double        began = util::seconds();
            const auto          count = [&] { (experts ? done.expertWait : done.programWait) += util::seconds() - began; };
            for (;;) {
                const VkResult result = vkWaitForFences(device, 1, &wanted, VK_TRUE, slice);
                if (result == VK_TIMEOUT) {
                    if (stop.stop_requested()) return count();
                    continue;
                }
                lostWhen(result);
                check(result, "vkWaitForFences");
                break;
            }
            count();
            if (experts) finishExperts();
            else finishProgram();
        }

        /// A lost device ends every ticket; the call that saw it still throws.
        void lostWhen(VkResult result) {
            if (result == VK_ERROR_DEVICE_LOST) tickets.lost("Vulkan: the device was lost");
        }
        bool signalled(VkFence wanted) {
            const VkResult result = vkGetFenceStatus(device, wanted);
            if (result == VK_NOT_READY) return false;
            lostWhen(result);
            return result == VK_SUCCESS;
        }
        /// Waits for a fence, the time it takes being added to `spent`.
        void waitFor(VkFence wanted, double& spent) {
            const double   began  = util::seconds();
            const VkResult result = vkWaitForFences(device, 1, &wanted, VK_TRUE, UINT64_MAX);
            spent += util::seconds() - began;
            lostWhen(result);
            check(result, "vkWaitForFences");
        }
        void send(VkCommandBuffer what, VkFence over) {
            close(what);
            enqueue(what, over);
        }
        void close(VkCommandBuffer what) {
            if (what == command) toHost(what);
            check(vkEndCommandBuffer(what), "vkEndCommandBuffer");
        }
        /// Queues beside that of the programs, for the copies of bringExperts().
        struct Beside {
            static constexpr std::uint32_t most = 2;   // as fast as four, on the card it was measured on (docs/adr/0125)
            std::uint32_t                  family = 0, queues = 0;
            bool                           engines = false;   // they only copy
            VkQueue                        queue[most]{};
            VkCommandPool                  pool = VK_NULL_HANDLE;
            static constexpr std::uint32_t together = 2;   // calls of bringExperts() on their way at once: the experts guessed, then those chosen (docs/adr/0168)
            struct Batch {
                VkCommandBuffer command[most]{};
                VkFence         fence[most]{};
                bool            out[most]{};   // the host has not waited for them
            } batches[together];
            std::uint32_t                  batch = 0;   // the last one submitted
            VkSemaphore                    copied[most]{};
            std::uint64_t                  made[most]{}, over[most]{}, seen[most]{};   // copies submitted, those the host has waited for, and those the queue of the programs has
        };
        /// The copies of awaitExperts() that no submission of this one has waited for; those still on their way delay no program. A fence says to the host that they are over, only a
        /// semaphore makes what they wrote visible here.
        struct Seen {
            explicit Seen(const Beside& beside) {
                for (std::uint32_t q = 0; q < beside.queues; ++q)
                    if (beside.seen[q] != beside.over[q]) semaphores[count] = beside.copied[q], values[count++] = beside.over[q];
                counted.sType                   = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                counted.waitSemaphoreValueCount = count;
                counted.pWaitSemaphoreValues    = values;
            }
            Seen(const Seen&)            = delete;   // it points into itself
            Seen& operator=(const Seen&) = delete;
            void into(VkSubmitInfo& submit) const {
                if (count == 0) return;
                submit.pNext              = &counted;
                submit.waitSemaphoreCount = count;
                submit.pWaitSemaphores    = semaphores;
                submit.pWaitDstStageMask  = stages;
            }

            VkSemaphore                   semaphores[Beside::most]{};
            std::uint64_t                 values[Beside::most]{};
            VkPipelineStageFlags          stages[2] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
            std::uint32_t                 count     = 0;
            VkTimelineSemaphoreSubmitInfo counted{};
            static_assert(Beside::most == 2, "a stage for each");
        };
        void enqueue(VkCommandBuffer what, VkFence over) {
            VkSubmitInfo submit{};
            submit.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submit.commandBufferCount = 1;
            submit.pCommandBuffers    = &what;
            const Seen seen(beside);
            seen.into(submit);
            check(vkResetFences(device, 1, &over), "vkResetFences");
            const VkResult result = vkQueueSubmit(queue, 1, &submit, over);
            lostWhen(result);
            check(result, "vkQueueSubmit");
            std::ranges::copy(beside.over, beside.seen);
            if (!programOut && !expertsOut && idleSince > 0) done.idle += util::seconds() - idleSince;
            (what == command ? programOut : expertsOut) = true;
        }

        /// The host has seen the end of what was on one of the two command buffers.
        void ended(bool& out) {
            out = false;
            if (!programOut && !expertsOut) idleSince = util::seconds();
        }

        /// Results held for their wait() are bounded: a caller that does not want some says so with cancel().
        void holdable(const Program& program) const {
            const bool gives = std::ranges::any_of(program.steps(), [](const Program::Step& step) { return step.kind == Program::Kind::download && step.count != 0; });
            if (gives && unclaimed.size() + (current && !current->to.empty() ? 1 : 0) >= mostUnwaited)
                throw std::runtime_error("too many programs with downloads are waiting to be waited for");
        }

        /// `commands`: those of the program when they are in a spare frame, or none: it is recorded now.
        execution::Ticket dispatchProgram(const Program& program, const Commands* commands) {
            auto run      = std::make_shared<ProgramRun>();
            run->program  = &program;
            run->commands = commands;
            return dispatchTicket(programQueue, std::move(run));
        }

        execution::Ticket dispatchTicket(execution::QueueId on, std::shared_ptr<execution::Executable> executable) {
            tickets.adopt(*executable);
            const auto ticket = tickets.submit(on, std::move(executable), {});
            if (!ticket) throw std::runtime_error(ticket.error().what);
            return *ticket;
        }

        /// W1, the activation, its FP8 rounding and W2, in floats.
        template <class Barrier, class Bind>
        void recordFloatExperts(std::span<const std::uint32_t> slots, std::uint32_t rawBase, std::uint32_t quantBase, std::uint32_t outBase, const Barrier& barrier, const Bind& bind) {
            vkCmdBindPipeline(expertCommand, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineFor(*expertMatvec));
            for (std::uint32_t k = 0; k < pendingExperts; ++k) {   // hidden = activation(W1 latent)
                const std::uint32_t base = (slots[k] % slotsPerArena) * slotWords;
                bind(slots[k]);
                const ExpertPush push{hidden, latent / 32, base, base + codeWords, 0, rawBase + k * hidden, 1, activationAt};
                vkCmdPushConstants(expertCommand, expertPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
                vkCmdDispatch(expertCommand, groupsOfRows(hidden), 1, 1);
            }
            barrier();
            if (quantize) {
                vkCmdBindPipeline(expertCommand, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineFor(*expertQuant));
                bind(slots[0]);
                // The hidden activations of every expert are contiguous: one dispatch rounds them all.
                const std::uint32_t quantPush[3] = {pendingExperts * hidden / 32, rawBase, quantBase};
                vkCmdPushConstants(expertCommand, expertPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof quantPush, quantPush);
                vkCmdDispatch(expertCommand, (pendingExperts * hidden / 32 + 63) / 64, 1, 1);
                barrier();
                vkCmdBindPipeline(expertCommand, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineFor(*expertMatvec));
            }
            for (std::uint32_t k = 0; k < pendingExperts; ++k) {   // output = W2 hidden
                const std::uint32_t base = (slots[k] % slotsPerArena) * slotWords + codeWords + scaleWords1;
                bind(slots[k]);
                const ExpertPush push{latent, hidden / 32, base, base + codeWords, (quantize ? quantBase : rawBase) + k * hidden, outBase + k * latent, 0, activationAt};
                vkCmdPushConstants(expertCommand, expertPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
                vkCmdDispatch(expertCommand, groupsOfRows(latent), 1, 1);
            }
        }

        /// The same with int8 activations: each of the two is quantised on the device before its product.
        template <class Barrier, class Bind>
        void recordIntegerExperts(std::span<const std::uint32_t> slots, std::uint32_t rawBase, std::uint32_t quantBase, std::uint32_t outBase, const Barrier& barrier, const Bind& bind) {
            const std::uint32_t latentValues = outBase + maxBatch * latent, latentScales = latentValues + latent / 4;
            const std::uint32_t hiddenScales = quantBase + maxBatch * hidden / 4;
            const auto quantise = [&](std::uint32_t blocks, std::uint32_t from, std::uint32_t values, std::uint32_t scales) {
                vkCmdBindPipeline(expertCommand, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineFor(*integerQuant));
                const std::uint32_t push[4] = {blocks, from, values, scales};
                vkCmdPushConstants(expertCommand, expertPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, push);
                vkCmdDispatch(expertCommand, (blocks + 63) / 64, 1, 1);
                barrier();
                vkCmdBindPipeline(expertCommand, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineFor(*integerMatvec));
            };
            bind(slots[0]);
            quantise(latent / 32, 0, latentValues, latentScales);
            for (std::uint32_t k = 0; k < pendingExperts; ++k) {   // hidden = activation(W1 latent)
                const std::uint32_t base = (slots[k] % slotsPerArena) * slotWords;
                bind(slots[k]);
                const ExpertPush push{hidden, latent / 32, base, base + codeWords, latentValues, rawBase + k * hidden, 1, activationAt, latentScales};
                vkCmdPushConstants(expertCommand, expertPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
                vkCmdDispatch(expertCommand, groupsOfRows(hidden), 1, 1);
            }
            barrier();
            // The hidden activations of every expert are contiguous: one dispatch quantises them all.
            bind(slots[0]);
            quantise(pendingExperts * hidden / 32, rawBase, quantBase, hiddenScales);
            for (std::uint32_t k = 0; k < pendingExperts; ++k) {   // output = W2 hidden
                const std::uint32_t base = (slots[k] % slotsPerArena) * slotWords + codeWords + scaleWords1;
                bind(slots[k]);
                const ExpertPush push{latent, hidden / 32, base, base + codeWords, quantBase + k * (hidden / 4), outBase + k * latent, 0, activationAt, hiddenScales + k * (hidden / 32)};
                vkCmdPushConstants(expertCommand, expertPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
                vkCmdDispatch(expertCommand, groupsOfRows(latent), 1, 1);
            }
        }

        void collectExperts(float* out) override {
            if (pendingExperts == 0) return;
            if (const auto over = tickets.wait(expertTicket); !over) throw std::runtime_error(over.error().what);
            toRead(expertOutputs, 0, std::size_t{pendingExperts} * latent * sizeof(float));
            const double began = util::seconds();
            std::memcpy(out, expertOutputData, std::size_t{pendingExperts} * latent * sizeof(float));
            done.readback += util::seconds() - began;
            pendingExperts = 0;
        }

        Geometry geometry() const override {
            Geometry out;
            out.matrix = [this](MatrixId id) {
                const Matrix& head = matrices.at(id.value);
                return Geometry::Matrix{head.wholeRows, head.columns, head.kind >= firstBlocks};
            };
            out.stores.reserve(stores.size());
            for (const Store& s : stores) out.stores.push_back(s.floats);
            out.workFloats = workFloats;
            out.latent     = latent;
            out.hidden     = hidden;
            return out;
        }

        std::uint64_t allocatedBytes() const override { return total; }
        std::uint32_t expertPieces() const override { return static_cast<std::uint32_t>(expertArenas.size()); }
        std::string   name() const override { return deviceName; }

    private:
        struct Buffer {
            VkBuffer       buffer = VK_NULL_HANDLE;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            VkDeviceSize   allocated = 0;
            bool           coherent  = true;   // the host and the device see each other without a flush
            bool           reached   = false;  // the host may map it
        };
        struct HostRegion {
            Buffer        buffer;
            std::uint8_t* at    = nullptr;
            VkDeviceSize  bytes = 0;
        };
        struct Arena {
            Buffer          buffer;
            VkDeviceSize    size = 0, used = 0;
            VkDescriptorSet set  = VK_NULL_HANDLE;
            VkDescriptorSet programSet = VK_NULL_HANDLE;   // of an arena of matrices: its weights and the working memory
            bool            ofHost     = false;            // of experts: a region of hostBlocks(), which owns the buffer
        };
        /// A matrix, or a run of its rows: one that no binding holds whole, or no dispatch computes whole, is kept as consecutive entries, each in the
        /// layout of the checkpoint, and `wholeRows` of the first one says how many rows they make together.
        static constexpr std::uint8_t firstBlocks = 4;
        struct Matrix {
            std::uint32_t arena, wordOffset, rows, columns;
            std::uint8_t  kind;   // 0: BF16, 1: FP8, 2: whole numbers on one byte, 3: on six bits, firstBlocks + BlockFormat: blocks of a GGUF file
            std::uint32_t wholeRows;
        };
        /// The constants of the shaders, by their constant_id. `inTurn` is part of the arithmetic of a product, since it orders its sums; the
        /// others are free: they change no bit (docs/adr/0083).
        struct Constants {
            std::uint32_t stops, activationAt, rows, inTurn, tokens = 1, whole = 0;
        };
        /// A shader with its constants, and its pipelines once made: the plain one, and the one that stops at the flag of a program.
        struct Kernel {
            VkShaderModule   module = VK_NULL_HANDLE;
            VkPipelineLayout layout = VK_NULL_HANDLE;
            Constants        constants{};
            VkPipeline       made[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        };
        /// Makes the pipelines of a shader, unless LOCALMIND_LATE_PIPELINES leaves each to its first use (docs/adr/0185).
        /// `halts`: a program that stops may run it.
        Kernel* kernel(VkShaderModule module, VkPipelineLayout layout, const Constants& constants, bool halts = true) {
            Kernel& k = kernels.emplace_back(module, layout, constants);
            if (!late) {
                pipelineFor(k);
                if (halts) pipelineFor(k, true);
            }
            return &k;
        }
        static bool latePipelines() {
            const char* const asked = std::getenv("LOCALMIND_LATE_PIPELINES");
            return asked != nullptr && *asked != 0 && *asked != '0';
        }
        /// The pipeline of a kernel, made now if it was not.
        VkPipeline pipelineFor(Kernel& k, bool stops = false) {
            VkPipeline& made = k.made[stops ? 1 : 0];
            if (made != VK_NULL_HANDLE) return made;
            Constants constants = k.constants;
            constants.stops     = stops ? 1 : 0;
            const VkSpecializationInfo  specialised = specialisation(constants);
            VkComputePipelineCreateInfo info{};
            info.sType                     = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            info.stage.sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            info.stage.stage               = VK_SHADER_STAGE_COMPUTE_BIT;
            info.stage.module              = k.module;
            info.stage.pName               = "main";
            info.stage.pSpecializationInfo = &specialised;
            info.layout                    = k.layout;
            check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &made), "vkCreateComputePipelines");
            return made;
        }
        void destroy(Kernel& k) {
            for (VkPipeline& made : k.made) {
                if (made != VK_NULL_HANDLE) vkDestroyPipeline(device, made, nullptr);
                made = VK_NULL_HANDLE;
            }
        }
        /// How the invocations of a product share its columns: in turn, unless a workgroup computes the 64 rows that ranges were measured with
        /// (docs/inference/lignes.md). So every count of rows below 64 gives the same bits.
        std::uint32_t columnsInTurn() const { return rowsOfGroup < maxRowsPerGroup ? 1U : 0U; }
        static VkSpecializationInfo specialisation(const Constants& constants) {   // points at `constants`
            static constexpr VkSpecializationMapEntry entries[6] = {{0, offsetof(Constants, stops), sizeof(std::uint32_t)}, {1, offsetof(Constants, activationAt), sizeof(std::uint32_t)},
                                                                    {2, offsetof(Constants, rows), sizeof(std::uint32_t)}, {3, offsetof(Constants, inTurn), sizeof(std::uint32_t)}, {4, offsetof(Constants, tokens), sizeof(std::uint32_t)}, {5, offsetof(Constants, whole), sizeof(std::uint32_t)}};
            return {6, entries, sizeof constants, &constants};
        }
        /// Workgroups of a product. Every dispatch of a shader that has the constant ROWS takes its count from here: more groups than its rows
        /// fill would read and write far outside the matrix.
        /// Rows of a workgroup that computes them for a few tokens: its shared memory holds 64 sums.
/// Of a product for a few tokens: when the invocations take the columns in turn, each loads the inputs once for several rows. Four are
        /// enough for a Radeon AI PRO R9700, where more fill the registers (docs/adr/0146).
        std::uint32_t rowsOfFew(std::uint32_t tokens) const { return std::min(columnsInTurn() != 0 ? std::max(rowsOfGroup, 4U) : rowsOfGroup, 64 / tokens); }
        /// Rows of a workgroup in the products of the routed experts: an invocation loads its inputs once for all of them. The bits do not depend on
        /// it (docs/adr/0117).
        std::uint32_t rowsOfExpert() const { return columnsInTurn() != 0 ? std::max(rowsOfGroup, 8U) : rowsOfGroup; }
        std::uint32_t groupsOfExpert(std::uint32_t rows) const { return (rows + rowsOfExpert() - 1) / rowsOfExpert(); }
        std::uint32_t groupsOfRows(std::uint32_t rows) const { return (rows + rowsOfGroup - 1) / rowsOfGroup; }
        std::uint32_t groupsOf(const Matrix& m) const { return m.kind < firstBlocks ? groupsOfRows(m.rows) : (m.rows + 63) / 64; }   // one row per invocation for the blocks of a GGUF file
        std::span<const Matrix> segmentsOf(MatrixId id) const {
            const Matrix& head = matrices.at(id.value);
            std::size_t   end  = id.value;
            for (std::uint32_t rows = 0; rows < head.wholeRows; ++end) rows += matrices.at(end).rows;
            return std::span(matrices).subspan(id.value, end - id.value);
        }
        /// The constants of a step, which its shader reads at any index: in one binding.
        const Matrix& constants(MatrixId id) const {
            const Matrix& m = matrices.at(id.value);
            if (m.rows != m.wholeRows) throw std::runtime_error("the constants of a step are in several bindings");
            return m;
        }
        /// Whether the cooperative matrices compute a matrix: they load 16 rows and 16 columns at a time, 32 columns of FP8 together, and
        /// the scales of 16 rows in shared memory.
        bool takesCoopmat(MatrixId id) const {
            const Matrix& head = matrices.at(id.value);
            if (head.kind >= firstBlocks || coopmatStep[head.kind].pipeline == nullptr || head.columns % (head.kind == 0 ? 16 : 32) != 0 || (head.kind != 0 && head.columns > 16384)) return false;
            return std::ranges::all_of(segmentsOf(id), [&](const Matrix& m) { return m.rows >= 16 && (std::uint64_t{m.rows} + 15) / 16 <= maxGroups; });
        }
        Kernel* pipelineOf(const Matrix& m) const { return m.kind == 0 ? pipeline : m.kind == 1 ? fp8Pipeline : m.kind == 2 ? wholePipeline : m.kind == 3 ? whole6Pipeline : blockPipeline[m.kind - firstBlocks]; }
        struct StepShader {
            VkShaderModule module   = VK_NULL_HANDLE;
            Kernel*        pipeline = nullptr;
        };
        /// The size of the subgroups that gdp_recur_wide.comp can run in, or 0 when the adapter lacks something it needs: a size asked for, whole
        /// subgroups, and their sums. It needs none of the cooperative matrices.
        static std::uint32_t subgroupOffered(VkPhysicalDevice physical, const std::vector<VkExtensionProperties>& available, const VkPhysicalDeviceProperties& adapter) {
            if (adapter.apiVersion < VK_API_VERSION_1_1) return 0;
            if (std::ranges::none_of(available, [](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0; })) return 0;
            VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sizes{};
            sizes.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
            VkPhysicalDeviceFeatures2 features{};
            features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            features.pNext = &sizes;
            vkGetPhysicalDeviceFeatures2(physical, &features);
            if (!sizes.subgroupSizeControl || !sizes.computeFullSubgroups) return 0;
            VkPhysicalDeviceSubgroupSizeControlPropertiesEXT range{};
            range.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
            VkPhysicalDeviceSubgroupProperties operations{};
            operations.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            operations.pNext = &range;
            VkPhysicalDeviceProperties2 more{};
            more.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            more.pNext = &operations;
            vkGetPhysicalDeviceProperties2(physical, &more);
            const bool sums = (operations.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 && (operations.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) != 0;
            const bool asks = (range.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 && range.maxSubgroupSize >= 4 && range.maxSubgroupSize <= adapter.limits.maxComputeWorkGroupSize[0];
            return sums && asks ? range.maxSubgroupSize : 0;
        }
        void closeSubgroupStep(StepShader& step) {
            if (step.pipeline != nullptr) destroy(*step.pipeline);
            if (step.module != VK_NULL_HANDLE) vkDestroyShaderModule(device, step.module, nullptr);
            step = {};
        }
        /// A shader that runs one whole subgroup of `lanes` invocations per workgroup, plain and for the programs that stop. `together`: the
        /// tokens of a workgroup, `activation`: where the table of the experts lies, for the shaders that have the constant. False when the driver refuses it.
        bool openSubgroupStep(StepShader& step, const std::uint32_t* code, std::size_t bytes, std::uint32_t lanes, std::uint32_t together = 32, std::uint32_t activation = 0, std::uint32_t rows = 16, std::uint32_t ahead = 1) {
            constexpr std::uint32_t        word = sizeof(std::uint32_t);
            const VkSpecializationMapEntry entries[6] = {{0, 0, word}, {4, word, word}, {5, 2 * word, word}, {1, 3 * word, word}, {6, 4 * word, word}, {7, 5 * word, word}};
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT size{};
            size.sType                = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
            size.requiredSubgroupSize = lanes;
            VkShaderModuleCreateInfo moduleInfo{};
            moduleInfo.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            moduleInfo.codeSize = bytes;
            moduleInfo.pCode    = code;
            if (vkCreateShaderModule(device, &moduleInfo, nullptr, &step.module) != VK_SUCCESS) return false;
            Kernel& made = kernels.emplace_back();   // both at once, whatever `late` says: the driver may refuse them, and the answer decides what is used
            for (std::uint32_t stops = 0; stops < 2; ++stops) {
                const std::uint32_t         constants[6] = {stops, lanes, together, activation, rows, ahead};
                const VkSpecializationInfo  specialised{6, entries, sizeof constants, constants};
                VkComputePipelineCreateInfo info{};
                info.sType                     = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
                info.stage.sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                info.stage.pNext               = &size;
                info.stage.flags               = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
                info.stage.stage               = VK_SHADER_STAGE_COMPUTE_BIT;
                info.stage.module              = step.module;
                info.stage.pName               = "main";
                info.stage.pSpecializationInfo = &specialised;
                info.layout                    = pipelineLayout;
                if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &made.made[stops]) != VK_SUCCESS) return false;
                step.pipeline = &made;   // from the first: closeSubgroupStep then destroys it if the second is refused
            }
            return true;
        }
        bool openRecurrence(StepShader& step, std::uint32_t lanes, std::uint32_t columns, std::uint32_t updates) { return openSubgroupStep(step, gdpRecurWideCode, sizeof gdpRecurWideCode, lanes, columns, 0, updates); }
        /// The recurrence over whole subgroups, for keys of `columns` times their size and `updates` of the memory per token: its loops are
        /// unrolled, so that a token waits once for all that it loads (docs/adr/0165). Other shapes than the usual one are opened when first met.
        /// None when the driver refuses it: gdp_recur.comp takes them all.
        Kernel* recurrenceOf(std::uint32_t columns, std::uint32_t updates) {
            if (columns == usualColumns && updates == usualUpdates) return recurWideStep.pipeline;
            const auto known = std::ranges::find_if(otherRecurrences, [&](const Recurrence& r) { return r.columns == columns && r.updates == updates; });
            if (known != otherRecurrences.end()) return known->step.pipeline;
            StepShader step;
            if (!openRecurrence(step, subgroupLanes, columns, updates)) closeSubgroupStep(step);   // kept as refused: a shape never changes its shader
            return otherRecurrences.emplace_back(columns, updates, step).step.pipeline;
        }
#if defined(LOCALMIND_COOPMAT)
        /// What the cooperative matrix products ask of an adapter: BF16 and E4M3 components, and whole subgroups of a known size.
        struct MatrixFeatures {
            static constexpr const char* extensions[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME};
            VkPhysicalDeviceVulkan11Features              v11{};
            VkPhysicalDeviceVulkan12Features              v12{};
            VkPhysicalDeviceSubgroupSizeControlFeaturesEXT sizes{};
            VkPhysicalDeviceCooperativeMatrixFeaturesKHR  matrices{};
            VkPhysicalDeviceShaderBfloat16FeaturesKHR     bf16{};
            VkPhysicalDeviceShaderFloat8FeaturesEXT       fp8{};
            bool                                          wholes = false;   // whether they load int8 matrices, for coopmat_int8.comp

            void* link(void* next) {
                fp8.sType      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT;
                bf16.sType     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;
                matrices.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
                sizes.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES_EXT;
                v12.sType      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
                v11.sType      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
                fp8.pNext      = next;
                bf16.pNext     = &fp8;
                matrices.pNext = &bf16;
                sizes.pNext    = &matrices;
                v12.pNext      = &sizes;
                v11.pNext      = &v12;
                return &v11;
            }
            /// The size of the subgroups the products will run in, or 0 when the adapter lacks something they need.
            std::uint32_t offered(VkInstance instance, VkPhysicalDevice physical, const std::vector<VkExtensionProperties>& available, const VkPhysicalDeviceProperties& adapter) {
                if (const char* off = std::getenv("LOCALMIND_NO_COOPMAT"); off != nullptr && *off != 0 && *off != '0') return 0;   // to compare the two arithmetics
                if (adapter.apiVersion < VK_API_VERSION_1_2 || adapter.limits.maxComputeSharedMemorySize < 40960) return 0;
                for (const char* wanted : extensions)
                    if (std::ranges::none_of(available, [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, wanted) == 0; })) return 0;
                VkPhysicalDeviceFeatures2 features{};
                features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                features.pNext = link(nullptr);
                vkGetPhysicalDeviceFeatures2(physical, &features);
                if (!v11.storageBuffer16BitAccess || !v12.storageBuffer8BitAccess || !v12.vulkanMemoryModel || !sizes.subgroupSizeControl || !sizes.computeFullSubgroups || !matrices.cooperativeMatrix || !bf16.shaderBFloat16Type ||
                    !bf16.shaderBFloat16CooperativeMatrix || !fp8.shaderFloat8 || !fp8.shaderFloat8CooperativeMatrix)
                    return 0;
                // Only the instance functions the loader exports are linked: this one is asked for.
                const auto list = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
                if (list == nullptr) return 0;
                std::uint32_t count = 0;
                if (list(physical, &count, nullptr) != VK_SUCCESS) return 0;
                VkCooperativeMatrixPropertiesKHR one{};
                one.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                std::vector<VkCooperativeMatrixPropertiesKHR> kinds(count, one);
                if (list(physical, &count, kinds.data()) < 0) return 0;
                const auto has = [&](VkComponentTypeKHR of) {
                    return std::ranges::any_of(kinds, [&](const VkCooperativeMatrixPropertiesKHR& k) {
                        return k.MSize == 16 && k.NSize == 16 && k.KSize == 16 && k.AType == of && k.BType == of && k.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && k.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && k.scope == VK_SCOPE_SUBGROUP_KHR;
                    });
                };
                if (!has(VK_COMPONENT_TYPE_BFLOAT16_KHR) || !has(VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT)) return 0;
                // The products of whole numbers load int8 matrices to convert them: some combination has to take them at this size.
                wholes = v12.shaderInt8 != VK_FALSE && std::ranges::any_of(kinds, [](const VkCooperativeMatrixPropertiesKHR& k) { return k.MSize == 16 && k.KSize == 16 && k.AType == VK_COMPONENT_TYPE_SINT8_KHR && k.scope == VK_SCOPE_SUBGROUP_KHR; });
                VkPhysicalDeviceSubgroupSizeControlPropertiesEXT range{};
                range.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;
                VkPhysicalDeviceProperties2 more{};
                more.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
                more.pNext = &range;
                vkGetPhysicalDeviceProperties2(physical, &more);
                return (range.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 && range.maxSubgroupSize <= adapter.limits.maxComputeWorkGroupSize[0] ? range.maxSubgroupSize : 0;
            }
            /// The features to open the device with, before `next`: what the shaders use, and nothing else the adapter offers.
            void* chain(void* next) {
                *this = {.wholes = wholes};
                void* const first = link(next);
                v11.storageBuffer16BitAccess = v12.storageBuffer8BitAccess = v12.vulkanMemoryModel = sizes.subgroupSizeControl = sizes.computeFullSubgroups = matrices.cooperativeMatrix = VK_TRUE;
                bf16.shaderBFloat16Type = bf16.shaderBFloat16CooperativeMatrix = fp8.shaderFloat8 = fp8.shaderFloat8CooperativeMatrix = VK_TRUE;
                v12.shaderInt8 = wholes ? VK_TRUE : VK_FALSE;
                return first;
            }
        };
        /// The pipelines of the cooperative matrix products. A driver that refuses one leaves the device without any, but for that of the whole
        /// numbers, which the others do without.
        void openMatrixProducts(std::uint32_t subgroup, bool wholes) {
            const std::uint32_t* const code[4]  = {coopmatBf16Code, coopmatFp8Code, coopmatInt8Code, coopmatInt6Code};
            const std::size_t          bytes[4] = {sizeof coopmatBf16Code, sizeof coopmatFp8Code, sizeof coopmatInt8Code, sizeof coopmatInt6Code};
            bool                       opened   = true;
            for (std::size_t k = 0; k < 4 && opened; ++k) {
                if (k >= 2 && !wholes) continue;
                opened = openSubgroupStep(coopmatStep[k], code[k], bytes[k], subgroup);
                for (std::uint32_t shape = 1; shape < 4 && opened; ++shape)
                    opened = openSubgroupStep(widerStep[k][shape - 1], code[k], bytes[k], subgroup, shape % 2 != 0 ? 64 : 32, 0, shape >= 2 ? tallRows : 16, shape >= 2 ? tallAhead : 1);
                if (k >= 2 && !std::exchange(opened, true)) {
                    closeSubgroupStep(coopmatStep[k]);
                    for (StepShader& step : widerStep[k]) closeSubgroupStep(step);
                }
            }
            if (opened) {
                matrixLanes = subgroup;
                return;
            }
            closeMatrixProducts();
        }
#endif
        void closeMatrixProducts() {
            for (StepShader& step : coopmatStep) closeSubgroupStep(step);
            for (auto& ofKind : widerStep)
                for (StepShader& step : ofKind) closeSubgroupStep(step);
            matrixLanes = 0;
        }
        struct Store {
            Buffer      buffer;
            std::size_t floats = 0;
        };
        struct StepPush {
            std::uint32_t values[16];
        };
        /// A run of steps of a program that stops at its flag, up to one that may raise it. Its commands serve again as long as the steps,
        /// what precedes them and the buffers stay what they were: from one token to the next, only those of an attention change (docs/adr/0142).
        struct Section {
            struct State {
                std::size_t   sent = 0, received = 0, marks = 0;
                std::uint32_t part = Program::parts, timed = Program::parts;   // none yet
                std::uint32_t asks = 0;
                bool          carrying = false;
                bool          operator==(const State&) const = default;
            };
            std::vector<Program::Step> steps;
            State                      before, after;
            std::uint64_t              epoch = 0;
            VkCommandBuffer            commands = VK_NULL_HANDLE;   // secondary; made when the steps come a second time
            bool                       held = false;                // it has them
            std::vector<std::uint32_t> marked;                      // the parts of its timestamps
            timeline::DeviceActivity   counted;
        };
        /// What the programs of a frame ask of the courier: each time, the experts one token chose and where the device keeps those it lacks.
        struct Asks {
            static constexpr std::uint32_t most = 32, together = 2048;   // experts of one, and how many a program makes
            struct One {
                VkEvent       asked = VK_NULL_HANDLE, brought = VK_NULL_HANDLE;
                std::uint32_t experts = 0;
            };
            std::vector<One> all;
            Buffer           words;   // of one: the slots, then the places
            std::uint32_t*   at = nullptr;
        };
        /// The threads that copy the experts a program lacks into the memory of the device, while it computes what does not need them
        /// (docs/adr/0174). They write there themselves: a copy submitted to a queue may wait for the program in flight, which would be waiting for
        /// it. One errand at a time, that of the program in flight.
        struct Courier {
            struct Errand {
                std::vector<Asks::One> asks;
                const std::uint32_t*   at   = nullptr;
                VkFence                over = VK_NULL_HANDLE;   // of the program
            };
            struct Piece {
                std::uint8_t*       to;
                const std::uint8_t* from;
                std::size_t         bytes;
                std::size_t         ask;
            };
            static constexpr std::size_t helpers = 2, pieceBytes = std::size_t{128} << 10;   // three threads fill the link of the card they were timed on
            bool                         on      = false;
            std::uint8_t*                places  = nullptr;   // where the device keeps the experts
            std::vector<std::thread>     threads;
            std::mutex                   lock;
            std::condition_variable      changed;
            std::optional<Errand>        errand;   // until it is done
            bool                         leaves = false;
            std::exception_ptr           failed;
            std::uint64_t                carried = 0;
            // Of the errand: pieces are given before `given` tells it, and taken one by one.
            std::vector<Piece>                      pieces;
            std::vector<std::atomic<std::uint32_t>> left;   // of the pieces of each ask
            std::atomic<std::size_t>                given{0}, taken{0};
            std::atomic<bool>                       running{false};
            std::size_t                             helping = 0;
        };
        /// Threads that write half of the experts of bringExperts() into their slots, while the queues copy the others: two queues of computing do not
        /// fill the link beside a program, nor do the threads (docs/adr/0220). The host waits for them in awaitExperts(), before the submission that
        /// reads the slots, which makes what they wrote visible to it.
        struct Porters {
            struct Piece {
                std::uint8_t*       to;
                const std::uint8_t* from;
                std::size_t         bytes;
            };
            static constexpr std::size_t    together = 2, pieceBytes = std::size_t{256} << 10;
            bool                            on = false;
            std::vector<std::uint8_t*>      at;   // where the processor sees each arena of the cache; null: not one of those slots
            std::vector<std::thread>        threads;
            std::mutex                      lock;
            std::condition_variable         changed, over;
            std::deque<Piece>               waiting;
            std::deque<const std::uint8_t*> unmapped;   // slots never touched
            std::vector<const std::uint8_t*> mapping;   // those being touched
            std::size_t                     out    = 0;       // pieces given and not copied yet
            bool                            leaves = false;
        };
        /// Copies a piece that nobody has taken; false when there is none.
        static bool carryPiece(Courier& courier) {
            std::size_t next = courier.taken.load(std::memory_order_relaxed);
            while (true) {
                if (next >= courier.given.load(std::memory_order_acquire)) return false;
                if (courier.taken.compare_exchange_weak(next, next + 1, std::memory_order_relaxed)) break;
            }
            const Courier::Piece& piece = courier.pieces[next];
            std::memcpy(piece.to, piece.from, piece.bytes);
            courier.left[piece.ask].fetch_sub(1);   // in order after the copy, write-combined as it is
            return true;
        }

        /// Copies what the program of an errand asks for, as it asks for it. How many experts.
        std::uint64_t carry(const Courier::Errand& errand) {
            std::uint64_t experts = 0;
            std::uint32_t idle    = 0;
            for (std::size_t asked = 0, brought = 0; brought < errand.asks.size();) {
                bool moved = false;
                if (asked < errand.asks.size() && vkGetEventStatus(device, errand.asks[asked].asked) == VK_EVENT_SET) {
                    const auto* slots = errand.at + asked * 2 * Asks::most;
                    experts += givePieces(std::span(slots, errand.asks[asked].experts), slots + Asks::most, asked);
                    ++asked, moved = true;
                }
                while (brought < asked && courier.left[brought].load() == 0) {
                    if (courier.given.load() > 0) arrived();
                    check(vkSetEvent(device, errand.asks[brought].brought), "vkSetEvent");
                    ++brought, moved = true;
                }
                if (carryPiece(courier) || moved) continue;
                if (++idle % 64 == 0 && signalled(errand.over)) break;   // it asks for nothing more; throws when the device is lost
                std::this_thread::yield();
            }
            return experts;
        }

        /// Gives the threads the experts of the host among `slots`, for their places.
        std::uint64_t givePieces(std::span<const std::uint32_t> slots, const std::uint32_t* places, std::size_t ask) {
            const std::size_t   bytes = std::size_t{slotWords} * 4;
            const std::uint32_t first = static_cast<std::uint32_t>(*hostArenas) * slotsPerArena;
            const std::size_t   before = courier.pieces.size();
            std::uint64_t       experts = 0;
            for (std::size_t j = 0; j < slots.size(); ++j) {
                if (places[j] == noSlot || slots[j] == noSlot || slots[j] < first) continue;
                const std::size_t region = (slots[j] - first) / slotsPerArena, at = slots[j] % slotsPerArena * bytes;
                if (courier.pieces.size() + bytes / Courier::pieceBytes + 1 > courier.pieces.capacity() || places[j] >= passingSlots || region >= hostRegions.size() || at + bytes > hostRegions[region].bytes) throw std::runtime_error("an expert is asked for that nobody has");
                for (std::size_t from = 0; from < bytes; from += Courier::pieceBytes)
                    courier.pieces.push_back({courier.places + places[j] * bytes + from, hostRegions[region].at + at + from, std::min(Courier::pieceBytes, bytes - from), ask});
                ++experts;
            }
            courier.left[ask].store(static_cast<std::uint32_t>(courier.pieces.size() - before));
            courier.given.store(courier.pieces.size(), std::memory_order_release);
            return experts;
        }

        /// What a program needs of its own to be recorded while another one is in flight. The members of the same names are those of
        /// the submissions; swapFrames() exchanges them with those of a spare one.
        struct Frame {
            VkCommandBuffer command   = VK_NULL_HANDLE;
            VkFence         fence     = VK_NULL_HANDLE;
            VkEvent         event     = VK_NULL_HANDLE;   // set at the milestone of its program; none on a device without events
            VkQueryPool     queryPool = VK_NULL_HANDLE;
            VkQueryPool     stepPool  = VK_NULL_HANDLE;   // the clocks around each launch of its program, with LOCALMIND_STEP_TIMES
            std::vector<steptimes::Launch> launched;
            Buffer          hostUpload, hostDownload;
            float *         uploadData = nullptr, *downloadData = nullptr;
            std::size_t     uploadFloats = 0, downloadFloats = 0;
            std::vector<Section> sections;           // of the last program that stops recorded here
            Asks                 asks;
            std::uint64_t        shape = 0, lastRecorded = 0;   // of that program: 0, there is none
        };
        struct Prepared {
            Program  program;
            Commands commands;
        };
        /// What a ticket of each queue runs. The pointers are read while submit() launches it, which it does at once.
        struct ProgramRun final : execution::Executable {
            const Program*  program  = nullptr;
            const Commands* commands = nullptr;   // already in a spare frame
        };
        struct ExpertRun final : execution::Executable {
            std::span<const std::uint32_t> slots;
            const float*                   latent = nullptr;
        };
        static constexpr execution::QueueId programQueue = 0, expertQueue = 1;
        /// A program on the queue or just over: where its downloads go, and they themselves once their buffer is needed.
        struct Run {
            execution::Ticket                            ticket;
            std::vector<std::pair<float*, std::uint32_t>> to;
            std::vector<std::uint32_t>                   marked;
            std::vector<float>                           kept;
            bool                                         passes = false;      // it has a milestone, as a pass of the trunk does
            std::size_t                                  received = 0;
            bool                                         over     = false;
            bool                                         tells    = false;       // that it passed its milestone, by the event of its frame
            std::size_t                                  early = 0, given = 0;   // of `to`: those before the milestone, and those written
        };
        static constexpr std::size_t mostUnwaited = 4;   // programs whose downloads are held
        /// Floats of the working memory (space 0) or of a store (space 1 + its number) that a step reads or writes.
        struct Range {
            std::uint32_t space = 0;
            std::uint64_t begin = 0, end = 0;   // wide: the addresses and counts of a step add and multiply beyond 32 bits
        };
        /// What has been accessed since the last barrier, and the pipeline and set bound.
        static constexpr std::uint32_t everyPass = UINT32_MAX;
        /// Of the products of routed experts that the courier completes: the first one asks it, another waits for it.
        static constexpr std::uint32_t askPass = 1, fetchedPass = 5;
        /// Steps abreast that differ only by addresses that move by as much from one to the next: one dispatch does for them all, where recording
        /// one per token kept the host busy longer than the device (docs/adr/0167).
        struct EvenRun {
            std::uint32_t                              tokens = 1;
            std::uint32_t                              more   = 0;   // what the count grows by
            std::array<std::uint32_t, 8>               strides{};    // of Step::at
            std::array<std::uint64_t, Footprint::most> readsGrow{}, writesGrow{};   // how much further the last step ends than the first, place by place
        };
        struct Recording {
            std::vector<Range> read, written;
            VkPipeline         pipeline = VK_NULL_HANDLE;
            std::uint32_t      arena    = UINT32_MAX;
            bool               stops    = false;
            Footprint          declared{};   // of the step being recorded, the first of its run
            EvenRun            run{};
            std::uint32_t      asks = 0;           // of the courier, so far
            std::uint32_t      ask  = 0;           // of the step being recorded
            std::uint32_t      pass = everyPass;   // the only one to record, of a step among steps abreast
            std::uint32_t      abreast = 1;         // the steps of that group, where they are recorded so
            bool               follows = false;     // the step before is abreast with this one, and the same but for its addresses
            std::array<std::uint64_t, 5> packed{};   // the inputs the step before packed for the cooperative matrices: from, tokens, columns, stride, to

            bool makes(std::uint32_t which) const { return pass == everyPass || pass == which; }
        };
        /// The addresses a shader moves from one token to the next, a bit per place of Step::at; none for a step that takes no run.
        static std::uint32_t movingOf(Program::Kind kind) {
            using Kind = Program::Kind;
            switch (kind) {
            case Kind::mixStreams:
            case Kind::writeStreams: return 0b11;
            case Kind::rmsNorm:
            case Kind::layerNorm:
            case Kind::mixExperts:
            case Kind::topK: return 0b111;
            case Kind::indexerScores: return 0b11100;
            case Kind::sparseAttend: return 0b11100001;
            default: return 0;
            }
        }

        /// Cuts steps abreast into runs, the longest ones whose steps can go in one dispatch.
        void evenRuns(std::span<const Program::Step> steps, const Geometry& shapes, std::vector<EvenRun>& runs) const {
            using Kind = Program::Kind;
            runs.clear();
            const Kind          kind   = steps.front().kind;
            const std::uint32_t moving = movingOf(kind);
            const bool          grows  = kind == Kind::indexerScores || kind == Kind::topK;
            const std::size_t   most   = kind == Kind::sparseAttend ? maxGroupsDeep : maxGroupsDown;
            const auto          same   = [](const Program::Step& a, const Program::Step& b) {
                return a.kind == b.kind && a.matrix.value == b.matrix.value && a.tokens == b.tokens && a.gdp.heads == b.gdp.heads && a.gdp.keyDim == b.gdp.keyDim && a.gdp.valueDim == b.gdp.valueDim &&
                       (a.gdp.updates == b.gdp.updates || (a.kind == Kind::sparseAttend && a.at[5] != Program::everyPosition && a.gdp.updates < b.gdp.updates)) &&   // the rows the cache holds: only declared
                       a.epsilon == b.epsilon && std::ranges::equal(a.factors, b.factors) && a.exact == b.exact;
            };
            const auto follows = [&](const Program::Step& a, const Program::Step& b, const EvenRun& run) {
                for (std::size_t k = 0; k < run.strides.size(); ++k)
                    if (b.at[k] < a.at[k] || b.at[k] - a.at[k] != run.strides[k]) return false;
                return b.count >= a.count && b.count - a.count == run.more && same(a, b);
            };
            for (std::size_t first = 0; first < steps.size(); first += runs.back().tokens) {
                EvenRun run;
                if (moving != 0 && first + 1 < steps.size()) {
                    const Program::Step &a = steps[first], &b = steps[first + 1];
                    run.more     = b.count - a.count;
                    bool allowed = grows || run.more == 0;
                    for (std::size_t k = 0; k < run.strides.size(); ++k) {
                        run.strides[k] = b.at[k] - a.at[k];
                        allowed        = allowed && (run.strides[k] == 0 || (moving >> k & 1U) != 0);
                    }
                    std::size_t end = first + 1;
                    while (allowed && end < steps.size() && end - first < most && follows(steps[end - 1], steps[end], run)) ++end;
                    run.tokens = static_cast<std::uint32_t>(end - first);
                    if (run.tokens > 1 && !shareNothing(footprint(a, shapes, false), footprint(steps[end - 1], shapes, false), run)) run.tokens = 1;
                }
                if (run.tokens == 1) run = {};
                runs.push_back(run);
            }
        }

        /// Whether no step of a run writes what another one touches, or what it reads itself but in place: they are then free to run at once. Sets how
        /// far the places grow. Steps that would not be are recorded one by one, where order() puts the barriers they need.
        static bool shareNothing(const Footprint& first, const Footprint& last, EvenRun& run) {
            if (first.readCount != last.readCount || first.writeCount != last.writeCount) return false;
            struct Moving {
                std::uint64_t begin, length, stride, end;   // of the first step, the longest of a step, from one to the next, of the last one
            };
            const std::uint64_t others = run.tokens - 1;
            bool                even   = true;
            const auto          movingOver = [&](const Place& a, const Place& b, std::uint64_t& grows) {
                even  = even && a.space == Place::Space::work && b.space == Place::Space::work && b.begin >= a.begin && b.end >= a.end;
                grows = b.end - a.end;
                return Moving{a.begin, b.end - b.begin, (b.begin - a.begin) / others, b.end};
            };
            std::array<Moving, Footprint::most> reads{}, writes{};
            for (std::size_t i = 0; i < first.readCount; ++i) reads[i] = movingOver(first.reads[i], last.reads[i], run.readsGrow[i]);
            for (std::size_t i = 0; i < first.writeCount; ++i) writes[i] = movingOver(first.writes[i], last.writes[i], run.writesGrow[i]);
            if (!even) return false;
            const auto apartAlways = [](const Moving& a, const Moving& b) {
                if (a.end <= b.begin || b.end <= a.begin) return true;
                if (a.stride != b.stride || a.stride == 0) return false;   // interleaved: what one leaves between two steps must hold the other
                const std::uint64_t after = b.begin >= a.begin ? (b.begin - a.begin) % a.stride : (a.stride - (a.begin - b.begin) % a.stride) % a.stride;
                return after >= a.length && after + b.length <= a.stride;
            };
            for (std::size_t w = 0; w < first.writeCount; ++w) {
                const Moving& written = writes[w];
                if (written.stride < written.length) return false;
                for (std::size_t other = 0; other < w; ++other)
                    if (!apartAlways(written, writes[other])) return false;
                for (std::size_t r = 0; r < first.readCount; ++r) {
                    const bool inPlace = first.inPlace && reads[r].begin == written.begin && reads[r].length == written.length && reads[r].stride == written.stride;
                    if (!inPlace && !apartAlways(written, reads[r])) return false;
                }
            }
            return true;
        }

        /// Whether `range` lies in one of the places a footprint declares, in its space.
        static bool declares(std::span<const Place> places, const Range& range) {
            if (range.begin == range.end) return true;
            return std::any_of(places.begin(), places.end(), [&](const Place& p) {
                const std::uint32_t space = p.space == Place::Space::work ? 0 : 1 + p.store.value;
                return p.space != Place::Space::host && space == range.space && p.begin <= range.begin && range.end <= p.end;
            });
        }
        /// A part of the weights of a matrix, as the device keeps it: the parts follow each other.
        struct Part {
            const std::uint8_t* data;
            std::size_t         bytes;
        };
        struct Push {
            std::uint32_t rows, columns, weightOffset, inputOffset, outputOffset, rounded, inputStride = 0, outputStride = 0, skipped = 0;
        };
        struct ExpertPush {
            std::uint32_t rows, groups, codeOffset, scaleOffset, inputOffset, outputOffset, mode;
            std::uint32_t activationAt;
            std::uint32_t inputScaleOffset = 0;   // the integer path only
        };
        static constexpr std::uint32_t maxBatch = 16;   // experts evaluated per submission
        static constexpr std::size_t expertIoFloats = 4096;   // the widest latent space of an expert
        static constexpr std::uint32_t activationEntries = 1U << 15;   // of a table: the positive BF16 values
        static constexpr std::uint32_t maxActivations    = 4;          // clamps a device can hold a table for

        static constexpr std::uint32_t noConstants  = UINT32_MAX - 1;   // the set of the steps that read no matrix
        static constexpr std::uint32_t maxArenas    = 128;
        static constexpr std::uint32_t passingArena    = (1U << 20) - 1;
        static constexpr std::uint32_t expertArenaBase = 1U << 20;   // of the sets of the arenas of experts, for the steps
        static constexpr std::uint32_t maxMarks        = 4096;
        static constexpr VkDeviceSize  arenaBytes   = VkDeviceSize{1} << 30;

        // The buffer of the encoder: its weights, its inputs then its outputs.
        static constexpr std::size_t encoderWeightBytes = std::size_t{64} << 20;
        static constexpr std::size_t encoderIoBytes     = std::size_t{32} << 20;
        static constexpr std::size_t encoderWork        = std::size_t{4} << 30;   // products of one submission

        void reserveEncoder() {
            if (encoderReceived != nullptr) return;
            releaseEncoder();   // what an earlier failure left
            constexpr std::size_t       sent    = encoderWeightBytes + encoderIoBytes;
            const VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if (maxRange < encoderWeightBytes) throw std::runtime_error("the adapter binds buffers too small for the encoder");
            // The three regions are bound at their offsets in one buffer.
            if (encoderWeightBytes % offsetAlignment != 0 || sent % offsetAlignment != 0) throw std::runtime_error("the adapter binds offsets the encoder cannot give");
            encoder         = makeBuffer(sent + encoderIoBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            encoderUpload   = makeBuffer(sent, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, visible, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            encoderDownload = makeBuffer(encoderIoBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, visible | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            void* mapped    = nullptr;
            check(vkMapMemory(device, encoderUpload.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
            encoderSent = static_cast<std::uint8_t*>(mapped);
            check(vkMapMemory(device, encoderDownload.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
            if (encoderSet == VK_NULL_HANDLE) {
                VkDescriptorSetAllocateInfo setInfo{};
                setInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                setInfo.descriptorPool     = descriptorPool;
                setInfo.descriptorSetCount = 1;
                setInfo.pSetLayouts        = &setLayout;
                check(vkAllocateDescriptorSets(device, &setInfo, &encoderSet), "vkAllocateDescriptorSets");
            }
            const VkDescriptorBufferInfo buffers[4] = {{encoder.buffer, 0, encoderWeightBytes}, {encoder.buffer, encoderWeightBytes, encoderIoBytes},
                                                       {encoder.buffer, sent, encoderIoBytes}, {activations.buffer, 0, VK_WHOLE_SIZE}};
            VkWriteDescriptorSet         writes[4]{};
            for (std::uint32_t i = 0; i < 4; ++i) {
                writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet          = encoderSet;
                writes[i].dstBinding      = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo     = &buffers[i];
            }
            vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
            encoderReceived = static_cast<std::uint8_t*>(mapped);   // last: the buffers are whole
        }

        void copyRegion(VkBuffer from, VkDeviceSize at, VkBuffer to, VkDeviceSize into, VkDeviceSize bytes) {
            const VkBufferCopy region{at, into, bytes};
            vkCmdCopyBuffer(command, from, to, 1, &region);
        }

        void dispatchEncoder(Kernel* wanted, std::initializer_list<std::uint32_t> values, std::uint32_t across, std::uint32_t down) {
            vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineFor(*wanted));
            vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &encoderSet, 0, nullptr);
            StepPush push{};
            std::copy(values.begin(), values.end(), push.values);
            vkCmdPushConstants(command, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
            vkCmdDispatch(command, across, down, 1);
        }

        static bool overlap(const std::vector<Range>& ranges, const Range& wanted) {
            return std::any_of(ranges.begin(), ranges.end(), [&](const Range& r) { return r.space == wanted.space && r.begin < wanted.end && wanted.begin < r.end; });
        }

        /// Invocations of one dispatch run in any order: an output that others still read is a race, so it is refused.
        static void apart(const Range& output, std::initializer_list<Range> inputs) {
            for (const auto& input : inputs)
                if (input.space == output.space && input.begin < output.end && output.begin < input.end) throw std::runtime_error("a step of the program writes over what it reads");
        }

        /// What compute shaders and transfers wrote before it is seen by those after it.
        void barrier() {
            afterBarrier = true;
            VkMemoryBarrier b{};
            b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &b, 0,
                                 nullptr, 0, nullptr);
        }

        /// A barrier when the step touches what an earlier one wrote, or writes what an earlier one read.
        void order(Recording& recording, std::initializer_list<Range> reads, std::initializer_list<Range> writes) {
            const auto along = [&recording](Range r) {   // over the steps of the run
                if (recording.run.tokens == 1 || r.begin == r.end) return r;
                std::uint64_t grows = 0;
                const auto    in    = [&](std::span<const Place> places, const auto& growing) {
                    for (std::size_t i = 0; i < places.size(); ++i)
                        if (places[i].begin <= r.begin && r.end <= places[i].end) grows = std::max(grows, growing[i]);
                };
                in(recording.declared.read(), recording.run.readsGrow);
                in(recording.declared.written(), recording.run.writesGrow);
                r.end += grows;
                return r;
            };
            const auto check_ = [&](const Range& r) {
                const std::size_t size = r.space == 0 ? workFloats : stores.at(r.space - 1).floats;
                if (r.begin > r.end || r.end > size) throw std::runtime_error("a step of the program leaves its buffer");
            };
            // A stopping step reads the flag, whatever else it reads: a transfer that set it must be over.
            bool needed = recording.stops && overlap(recording.written, {0, 0, 1});
            for (const auto& one : reads) {
                const Range r = along(one);
                check_(r);
                if (!declares(recording.declared.read(), one) && !declares(recording.declared.written(), one)) throw std::runtime_error("a step of the program reads what it does not declare");
                needed = needed || overlap(recording.written, r);
            }
            for (const auto& one : writes) {
                const Range r = along(one);
                check_(r);
                if (!declares(recording.declared.written(), one)) throw std::runtime_error("a step of the program writes what it does not declare");
                needed = needed || overlap(recording.written, r) || overlap(recording.read, r);
            }
            if (needed) {
                barrier();
                ++done.barriers;
                recording.read.clear();
                recording.written.clear();
            }
            const auto keep_ = [&recording](std::vector<Range>& list, const Range& r) {   // steps abreast touch runs that follow each other
                for (std::size_t i = list.size(); i-- > 0 && list.size() - i <= 8;)
                    if (list[i].space == r.space && list[i].begin <= r.end && r.begin <= list[i].end) {
                        list[i].begin = std::min(list[i].begin, r.begin);
                        list[i].end   = std::max(list[i].end, r.end);
                        return;
                    }
                // Those that leave a gap from one step to the next are kept as one range over them all, or the list of a prompt would be walked
                // whole for each of its tokens. It covers more than was touched: at worst a barrier too many (docs/adr/0138).
                if (recording.follows) {
                    Range* before = nullptr;
                    for (std::size_t i = list.size(); i-- > 0 && list.size() - i <= 8;)
                        if (list[i].space == r.space && list[i].end <= r.begin && (before == nullptr || list[i].end > before->end)) before = &list[i];
                    if (before != nullptr) {
                        before->end = r.end;
                        return;
                    }
                }
                list.push_back(r);
            };
            for (const auto& r : reads) keep_(recording.read, along(r));
            for (const auto& r : writes) keep_(recording.written, along(r));
        }

        void bind(Recording& recording, Kernel* kernel, std::uint32_t arena, std::initializer_list<std::uint32_t> values) {
            const VkPipeline wanted = pipelineFor(*kernel, recording.stops);
            if (wanted != recording.pipeline) {
                vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, wanted);
                recording.pipeline = wanted;
            }
            if (arena != recording.arena) {
                const VkDescriptorSet set = arena == noConstants ? plainSet : arena == passingArena ? passing.programSet : arena >= expertArenaBase ? expertArenas.at(arena - expertArenaBase).programSet : arenas.at(arena).programSet;
                vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &set, 0, nullptr);
                recording.arena = arena;
            }
            StepPush push{};
            std::copy(values.begin(), values.end(), push.values);
            vkCmdPushConstants(command, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof push, &push);
        }

        void dispatch(Recording& recording, Kernel* wanted, std::uint32_t arena, std::initializer_list<std::uint32_t> values, std::uint32_t items) {
            dispatchGroups(recording, wanted, arena, values, (std::uint64_t{items} + 63) / 64, recording.run.tokens);
        }
        void dispatchGroups(Recording& recording, Kernel* wanted, std::uint32_t arena, std::initializer_list<std::uint32_t> values, std::uint64_t groups, std::uint32_t down = 1, std::uint32_t deep = 1) {
            if (groups > maxGroups || down > maxGroupsDown || deep > maxGroupsDeep) throw std::runtime_error("a step of the program is larger than the device dispatches at once");
            bind(recording, wanted, arena, values);
            ++done.steps;
            launchGroups(static_cast<std::uint32_t>(groups), down, deep);
        }

        /// On request (LOCALMIND_STEP_TIMES), the clock of the device is read before and after each launch. Before: when the front of the queue
        /// gets there, which is after the wait of a barrier where the queue itself waits. Vulkan does not promise it, so the report counts the
        /// launches that seem to start too soon. Those past the room are not timed.
        static constexpr std::uint32_t maxTimed = 16384;
        void clocksSteps() {
            if (!timesSteps || queryPool == VK_NULL_HANDLE) return;
            if (stepPool == VK_NULL_HANDLE) {
                VkQueryPoolCreateInfo info{};
                info.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                info.queryType  = VK_QUERY_TYPE_TIMESTAMP;
                info.queryCount = 2 * maxTimed;
                check(vkCreateQueryPool(device, &info, nullptr, &stepPool), "vkCreateQueryPool");
            }
            vkCmdResetQueryPool(command, stepPool, 0, 2 * maxTimed);
        }
        void timed(VkPipelineStageFlagBits stage, std::uint64_t reading, const auto& launches) {
            const auto at      = static_cast<std::uint32_t>(2 * launched.size());
            const bool clocked = timesSteps && stepPool != VK_NULL_HANDLE && launched.size() < maxTimed;
            if (clocked) {
                vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stepPool, at);
                launched.push_back({launching.kernel, reading, std::exchange(afterBarrier, false)});
            }
            launches();
            if (clocked) vkCmdWriteTimestamp(command, stage, stepPool, at + 1);
        }
        /// A workgroup column reads the weights once for its tokens: `down` of them read them as many times.
        void launchGroups(std::uint32_t across, std::uint32_t down, std::uint32_t deep) {
            timed(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, launching.bytes * down, [&] { vkCmdDispatch(command, across, down, deep); });
        }
        void launchIndirect(VkDeviceSize at) {
            timed(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, launching.bytes, [&] { vkCmdDispatchIndirect(command, work.buffer, at); });
        }
        void moving(const auto& copies) { timed(VK_PIPELINE_STAGE_TRANSFER_BIT, 0, copies); }
        /// The next launches are products by this segment of a matrix, or by the experts a step chose: the first or the second of each.
        void reads(const Matrix& whole, const Matrix& m) {
            if (!timesSteps) return;
            static constexpr const char* formats[] = {"BF16", "FP8", "8 bits", "6 bits"};
            static constexpr std::uint32_t bits[]  = {16, 8, 8, 6};
            const bool known = m.kind < firstBlocks;
            launching        = {stepTimes.kernel("product " + std::to_string(whole.wholeRows) + "x" + std::to_string(m.columns) + " " + (known ? formats[m.kind] : "blocks")),
                                known ? std::uint64_t{m.rows} * m.columns * bits[m.kind] / 8 : 0};
        }
        void names(const char* kind) {
            if (timesSteps) launching = {stepTimes.kernel(kind)};
        }
        void readsExperts(std::uint32_t matrix, std::uint32_t experts) {
            if (timesSteps) launching = {stepTimes.kernel(matrix == 0 ? "experts, first matrix" : "experts, second matrix"), std::uint64_t{experts} * latent * hidden};
        }
        /// The program in the frame of the submissions is over.
        void tellsSteps() {
            if (!timesSteps || launched.empty()) return;
            std::vector<std::uint64_t> ticks(2 * launched.size());
            check(vkGetQueryPoolResults(device, stepPool, 0, static_cast<std::uint32_t>(ticks.size()), ticks.size() * sizeof(std::uint64_t), ticks.data(), sizeof(std::uint64_t),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                  "vkGetQueryPoolResults");
            stepTimes.add(current->passes ? steptimes::Times::passes : steptimes::Times::others, launched, ticks, tickMask, tickSeconds);
        }

        /// Blocks of `block` values that a workgroup rounds to FP8, four values per invocation.
        static constexpr std::uint32_t blocksTogether(std::uint32_t block) { return block < 256 && 256 % block == 0 ? 256 / block : 1; }
        /// Their workgroups, in lines when a device does not take as many across. The shaders leave those past the last block.
        void dispatchBlocks(Recording& recording, Kernel* wanted, std::uint32_t arena, std::initializer_list<std::uint32_t> values, std::uint32_t blocks, std::uint32_t block) {
            const std::uint64_t groups = (std::uint64_t{blocks} + blocksTogether(block) - 1) / blocksTogether(block), across = std::min<std::uint64_t>(groups, maxGroups);
            dispatchGroups(recording, wanted, arena, values, across, across == 0 ? 1 : static_cast<std::uint32_t>((groups + across - 1) / across));
        }

        /// The dispatches a step makes one after the other, for those that steps abreast interleave.
        std::uint32_t passesOf(const Program::Step& step) const {
            using Kind = Program::Kind;
            const Kind kind = step.kind;
            return kind == Kind::rmsNorm ? 2 : kind == Kind::layerNorm || kind == Kind::sparseAttend || kind == Kind::shortlist ? 3 : kind == Kind::topK ? 12 : fetches(step) ? fetchedPass + 3 : kind == Kind::routedProducts ? 4 : 1;
        }
        /// Whether the experts of a step that the device lacks are copied by the courier while it computes something else. Only a program that
        /// stops at its flag keeps experts, and goes in waves. Their list takes the place of one more arena in the scratch of the step.
        bool fetches(const Program::Step& step) const { return step.kind == Program::Kind::routedProducts && step.at[5] != 0 && step.count <= Asks::most && hostArenas && carrying && expertArenas.size() < Program::maxExpertArenas; }

        void record(const Program::Step& step, Recording& recording, std::size_t& sent, std::size_t& received) {
            using Kind            = Program::Kind;
            const auto*        at = step.at;
            const auto&        by = recording.run.strides;
            const auto         bits = [](float value) { return std::bit_cast<std::uint32_t>(value); };
            const auto         n  = step.count;
            const auto         in = [](std::uint64_t begin, std::uint64_t count) { return Range{0, begin, begin + count}; };
            const std::uint32_t any = recording.arena < expertArenaBase ? recording.arena : noConstants;   // any set of the trunk does for them
            const auto          packedBefore = std::exchange(recording.packed, {});
            if (timesSteps) launching = {stepTimes.kernel(Program::name(step.kind))};
            switch (step.kind) {
            case Kind::upload: {
                if (n == 0) return;
                order(recording, {}, {in(at[0], n)});   // the values themselves are written by start()
                const VkBufferCopy region{sent * sizeof(float), VkDeviceSize{at[0]} * sizeof(float), VkDeviceSize{n} * sizeof(float)};
                moving([&] { vkCmdCopyBuffer(command, hostUpload.buffer, work.buffer, 1, &region); });
                sent += n;
                return;
            }
            case Kind::download: {
                if (n == 0) return;
                order(recording, {in(at[0], n)}, {});
                const VkBufferCopy region{VkDeviceSize{at[0]} * sizeof(float), received * sizeof(float), VkDeviceSize{n} * sizeof(float)};
                moving([&] { vkCmdCopyBuffer(command, work.buffer, hostDownload.buffer, 1, &region); });
                received += n;
                return;
            }
            case Kind::zero: {
                if (n == 0) return;
                order(recording, {}, {in(at[0], n)});
                moving([&] { vkCmdFillBuffer(command, work.buffer, VkDeviceSize{at[0]} * sizeof(float), VkDeviceSize{n} * sizeof(float), 0); });
                return;
            }
            case Kind::copy: {
                if (n == 0) return;
                if (step.tokens > 1 && (at[2] < n || at[3] < n)) throw std::runtime_error("the rows of a copy overlap");
                const Range from = in(at[0], std::uint64_t{at[2]} * (step.tokens - 1) + n), to = in(at[1], std::uint64_t{at[3]} * (step.tokens - 1) + n);
                apart(to, {from});   // Vulkan forbids overlapping regions of one buffer
                order(recording, {from}, {to});
                std::vector<VkBufferCopy> regions(step.tokens);
                for (std::uint32_t t = 0; t < step.tokens; ++t)
                    regions[t] = {(from.begin + std::uint64_t{at[2]} * t) * sizeof(float), (to.begin + std::uint64_t{at[3]} * t) * sizeof(float), VkDeviceSize{n} * sizeof(float)};
                moving([&] { vkCmdCopyBuffer(command, work.buffer, work.buffer, step.tokens, regions.data()); });
                return;
            }
            case Kind::save:
            case Kind::restore: {
                if (n == 0) return;
                const bool          saving = step.kind == Kind::save;
                const std::uint32_t space  = 1 + step.store.value;
                const Address       inWork = saving ? at[0] : at[1], inStore = saving ? at[1] : at[0];
                const Range         there{space, inStore, std::uint64_t{inStore} + n};
                if (saving) order(recording, {in(inWork, n)}, {there});
                else order(recording, {there}, {in(inWork, n)});
                const VkBuffer     store = stores.at(step.store.value).buffer.buffer;
                const VkBufferCopy region{VkDeviceSize{at[0]} * sizeof(float), VkDeviceSize{at[1]} * sizeof(float), VkDeviceSize{n} * sizeof(float)};
                moving([&] { vkCmdCopyBuffer(command, saving ? work.buffer : store, saving ? store : work.buffer, 1, &region); });
                return;
            }
            case Kind::matvec: {
                const Matrix& head = matrices.at(step.matrix.value);
                if (n != 0 && ((head.kind != 0 && head.kind != 2 && head.kind != 3) || n > head.wholeRows)) throw std::runtime_error("this matrix does not give its first rows");
                std::uint32_t left = n != 0 ? n : head.wholeRows;
                apart(in(at[1], left), {in(at[0], head.columns)});
                order(recording, {in(at[0], head.columns)}, {in(at[1], left)});
                Address out = at[1];
                for (Matrix m : segmentsOf(step.matrix)) {
                    if (left == 0) break;
                    const std::uint32_t whole = m.rows;
                    m.rows = std::min(m.rows, left);
                    // The scales on one byte lie after all the rows of the segment: the shader is given these, and the ones to leave.
                    const bool scaled = m.kind >= 1 && m.kind < firstBlocks;
                    reads(head, m);
                    dispatchGroups(recording, pipelineOf(m), m.arena, {scaled ? whole : m.rows, m.columns, m.wordOffset, at[0], out, at[2], 0, 0, scaled ? whole - m.rows : 0}, groupsOf(m));
                    out += m.rows;
                    left -= m.rows;
                }
                return;
            }
            case Kind::matmat: {
                const Matrix& head = matrices.at(step.matrix.value);
                const std::uint32_t stride = at[2] != 0 ? at[2] : head.wholeRows, inputStride = at[3] != 0 ? at[3] : head.columns;
                const std::uint64_t read = n == 0 ? 0 : std::uint64_t{inputStride} * (n - 1) + head.columns, written = n == 0 ? 0 : std::uint64_t{stride} * (n - 1) + head.wholeRows;
                apart(in(at[1], written), {in(at[0], read)});
                if (n == 0) return;
                // The cooperative matrices read the weights once for 32 tokens too, in an order of the driver. The matrix alone decides
                // whether they serve, never the tokens: a token must have the same bits in any chunk.
                if (at[6] != 0 && at[4] != 0 && takesCoopmat(step.matrix)) {
                    // A workgroup takes 64 tokens where that was measured to be faster, then 32 for those left: never more than were packed (docs/adr/0127, 0196). Where that was measured
                    // to be faster it computes 32 rows of a matrix that has them, which read the tokens once (docs/adr/0162), and loads the weights
                    // by whole lines of the cache, when the rows are made of such (docs/adr/0163).
                    const std::uint32_t groups = (n + 31) / 32;
                    const std::uint64_t packed = std::uint64_t{(n + 31) / 32} * 16 * head.columns, area = std::uint64_t{(n + 31) / 32} * 32 * head.columns;
                    const Address       packedAt = (at[4] + 3) / 4 * 4;   // the shader loads whole runs of 16 bytes
                    if (area > UINT32_MAX || groups > maxGroupsDown) throw std::runtime_error("a step of the program is larger than the device dispatches at once");
                    apart(in(at[4], area), {in(at[0], read)});
                    apart(in(at[1], written), {in(at[4], area)});
                    // Products of the same inputs, one after the other, pack them once: a product writes neither its inputs nor their area.
                    recording.packed = {at[0], n, head.columns, inputStride, packedAt};
                    if (recording.packed != packedBefore) {
                        order(recording, {in(at[0], read)}, {in(packedAt, packed)});
                        names("tokens, packed for the products");
                        dispatch(recording, packStep.pipeline, any, {static_cast<std::uint32_t>(packed), at[0], packedAt, n, head.columns, inputStride}, static_cast<std::uint32_t>(packed));
                    }
                    order(recording, {in(packedAt, packed)}, {in(at[1], written)});
                    done.reordered += n;
                    Address out = at[1];
                    for (const Matrix& m : segmentsOf(step.matrix)) {
                        const bool          tall = tallOf[m.kind] && m.rows >= tallRows && m.columns % (tallAhead * (m.kind == 0 ? 16 : 32)) == 0;
                        const std::uint32_t rows = tall ? tallRows : 16;
                        reads(head, m);
                        for (std::uint32_t from = 0, left = groups; left > 0;) {   // in groups of 32 tokens
                            const std::uint32_t wide = left >= 2 && wideOf[m.kind] ? 2 : 1, down = left / wide, shape = (tall ? 2 : 0) + wide - 1, token = from * 32;
                            bind(recording, shape == 0 ? coopmatStep[m.kind].pipeline : widerStep[m.kind][shape - 1].pipeline, m.arena,
                                 {m.rows, m.columns, m.wordOffset, packedAt + token * (m.columns / 2), out + token * stride, n - token, stride, at[5]});
                            ++done.steps;
                            launchGroups((m.rows + rows - 1) / rows, down, 1);
                            from += down * wide;
                            left -= down * wide;
                        }
                        out += m.rows;
                    }
                    return;
                }
                // With room to weave them, and tokens enough, the weights are read once for 32 tokens. Below, a tile costs more than the
                // products it replaces: it computes 32 sums whatever the tokens it has. measureTiles() found where that turns.
                const std::uint32_t from = head.kind <= 2 ? tilesFromOf[head.kind] : 0;
                if (hasTiles && at[4] != 0 && from != 0 && n >= from) {
                    const std::uint32_t groups = (n + 31) / 32;
                    const std::uint64_t woven  = std::uint64_t{groups} * 32 * head.columns;
                    if (woven > UINT32_MAX || groups > maxGroupsDown) throw std::runtime_error("a step of the program is larger than the device dispatches at once");
                    apart(in(at[4], woven), {in(at[0], read)});
                    apart(in(at[1], written), {in(at[4], woven)});
                    order(recording, {in(at[0], read)}, {in(at[4], woven)});
                    names("tokens, packed for the products");
                    dispatch(recording, weaveStep.pipeline, any, {static_cast<std::uint32_t>(woven), at[0], at[4], n, head.columns, inputStride}, static_cast<std::uint32_t>(woven));
                    order(recording, {in(at[4], woven)}, {in(at[1], written)});
                    Address out = at[1];
                    for (const Matrix& m : segmentsOf(step.matrix)) {
                        if ((std::uint64_t{m.rows} + 1) / 2 > maxGroups) throw std::runtime_error("a step of the program is larger than the device dispatches at once");
                        reads(head, m);
                        bind(recording, tileStep[m.kind].pipeline, m.arena, {m.rows, m.columns, m.wordOffset, at[4], out, n, stride, at[5]});
                        launchGroups((m.rows + 1) / 2, groups, 1);
                        out += m.rows;
                    }
                    return;
                }
                order(recording, {in(at[0], read)}, {in(at[1], written)});
                Address out = at[1];
                for (const Matrix& m : segmentsOf(step.matrix)) {   // a few tokens at a time, which share the weights; those of a GGUF file one by one
                    reads(head, m);
                    const auto groupsFor = [&](std::uint32_t tokens) { return tokens == 1 ? groupsOf(m) : (m.rows + rowsOfFew(tokens) - 1) / rowsOfFew(tokens); };
                    for (std::uint32_t t = 0, few = 1; t < n; t += few) {
                        few = m.kind < firstBlocks ? std::min(n - t, fewTokens) : 1;
                        if (groupsFor(few) > maxGroups) few = 1;   // which the segments of a matrix are cut for
                        dispatchGroups(recording, few == 1 ? pipelineOf(m) : fewPipeline[m.kind][few - 2], m.arena, {m.rows, m.columns, m.wordOffset, at[0] + t * inputStride, out + t * stride, at[5], inputStride, stride},
                                       groupsFor(few));
                    }
                    out += m.rows;
                }
                return;
            }
            case Kind::roundBf16:
                order(recording, {in(at[0], n)}, {in(at[0], n)});
                dispatch(recording, roundStep.pipeline, any, {n, at[0]}, n);
                return;
            case Kind::fakeQuantFp8: {
                const std::uint32_t block = at[2];
                if (block == 0 || n % block != 0) throw std::runtime_error("FP8 rounding goes by whole blocks");
                if (at[0] != at[1]) apart(in(at[1], n), {in(at[0], n)});   // in place, a block is read before it is written
                order(recording, {in(at[0], n)}, {in(at[1], n)});
                // Blocks of 32, those of the matrices, have a shader the experts share.
                if (block == 32) dispatch(recording, quantStep.pipeline, any, {n / 32, at[0], at[1]}, n / 32);
                else {
                    if (block % 4 != 0) throw std::runtime_error("FP8 rounding goes by blocks of a multiple of 4 values");
                    dispatchBlocks(recording, blockQuantStep.pipeline, any, {n / block, at[0], at[1], block, blocksTogether(block)}, n / block, block);
                }
                return;
            }
            case Kind::mixStreams: {
                const auto streams = in(at[0], std::uint64_t{n} * 3);
                apart(in(at[1], n), {streams});
                order(recording, {streams}, {in(at[1], n)});
                dispatch(recording, mixStep.pipeline, any, {n, at[0], at[1], bits(step.factors[0]), bits(step.factors[1]), bits(step.factors[2]), by[0], by[1]}, n);
                return;
            }
            case Kind::writeStreams: {
                const auto streams = in(at[1], std::uint64_t{n} * 3);
                apart(streams, {in(at[0], n)});
                order(recording, {in(at[0], n), streams}, {streams});
                const float* f = step.factors;
                dispatch(recording, writeStep.pipeline, any, {n, at[0], at[1], bits(f[0]), bits(f[1]), bits(f[2]), bits(f[3]), bits(f[4]), bits(f[5]), by[0], by[1]}, n);
                return;
            }
            case Kind::rmsNorm: {
                const Matrix&       m      = constants(step.matrix);
                const std::uint32_t blocks = (n + 63) / 64;
                const auto          partials = in(at[2], step.exact ? 2 * blocks : blocks);
                apart(partials, {in(at[0], n), in(at[1], n)});
                if (at[0] != at[1]) apart(in(at[1], n), {in(at[0], n)});
                for (std::uint32_t pass = 0; pass < 2; ++pass) {
                    if (!recording.makes(pass)) continue;
                    if (pass == 0) order(recording, {in(at[0], n)}, {partials});
                    else order(recording, {in(at[0], n), partials}, {in(at[1], n)});
                    dispatch(recording, (step.exact ? exactNormStep : normStep).pipeline, m.arena, {pass, n, m.wordOffset, at[0], at[1], at[2], bits(step.epsilon), by[0], by[1], by[2]}, pass == 0 ? blocks : n);
                }
                return;
            }
            case Kind::clampedRelu2:
                order(recording, {in(at[0], n)}, {in(at[0], n)});
                dispatch(recording, activationStep.pipeline, any, {n, at[0], activationTable(step.epsilon)}, n);
                return;
            case Kind::add:
                if (at[0] != at[1]) apart(in(at[1], n), {in(at[0], n)});
                order(recording, {in(at[0], n), in(at[1], n)}, {in(at[1], n)});
                dispatch(recording, addStep.pipeline, any, {n, at[0], at[1]}, n);
                return;
            case Kind::fp8Rows: {
                const std::uint32_t block = at[3];
                if (block == 0 || block % 4 != 0) throw std::runtime_error("an FP8 cache goes by blocks of a multiple of 4 values");
                const auto from = in(at[0], std::uint64_t{n} * block), codes = in(at[1], std::uint64_t{n} * (block / 4)), scales = in(at[2], n);
                apart(codes, {from});
                apart(scales, {from, codes});
                order(recording, {from}, {codes, scales});
                dispatchBlocks(recording, rowsStep.pipeline, any, {n, block, at[0], at[1], at[2], blocksTogether(block)}, n, block);
                return;
            }
            case Kind::layerNorm: {
                const Matrix&       m        = constants(step.matrix);
                const std::uint32_t blocks   = (n + 63) / 64;
                const auto          partials = in(at[2], 2 * std::uint64_t{blocks});
                apart(partials, {in(at[0], n), in(at[1], n)});
                if (at[0] != at[1]) apart(in(at[1], n), {in(at[0], n)});
                for (std::uint32_t pass = 0; pass < 3; ++pass) {
                    if (!recording.makes(pass)) continue;
                    order(recording, {in(at[0], n), partials}, {pass < 2 ? in(std::uint64_t{at[2]} + pass * blocks, blocks) : in(at[1], n)});
                    dispatch(recording, layerStep.pipeline, m.arena, {pass, n, m.wordOffset, n, at[0], at[1], at[2], bits(step.epsilon), by[0], by[1], by[2]}, pass < 2 ? blocks : n);
                }
                return;
            }
            case Kind::indexerScores: {
                const std::uint32_t heads = at[5], width = at[6], last = n + (recording.run.tokens - 1) * recording.run.more;   // of the last token
                const auto          codes = in(at[0], std::uint64_t{n} * (width / 4)), scales = in(at[1], n), queries = in(at[2], std::uint64_t{heads} * width), weights = in(at[3], heads), out = in(at[4], n);
                apart(out, {codes, scales, queries, weights});
                order(recording, {codes, scales, queries, weights}, {out});
                if (recording.run.tokens >= sharingTokens && heads <= 4 && width % 16 == 0) {   // what indexer_scores_shared.comp takes
                    constexpr std::uint32_t positions = 16, tokens = 64;   // of a workgroup
                    dispatchGroups(recording, sharedScoreStep.pipeline, any, {n, heads, width, at[0], at[1], at[2], at[3], at[4], bits(step.epsilon), by[2], by[3], by[4], recording.run.more, recording.run.tokens},
                                   (std::uint64_t{last} + positions - 1) / positions, (recording.run.tokens + tokens - 1) / tokens);
                    return;
                }
                dispatch(recording, scoreStep.pipeline, any, {n, heads, width, at[0], at[1], at[2], at[3], at[4], bits(step.epsilon), by[2], by[3], by[4], recording.run.more}, last);
                return;
            }
            case Kind::topK: {
                const std::uint32_t k = at[3], last = n + (recording.run.tokens - 1) * recording.run.more, blocks = (last + 63) / 64;   // of the last token of a run
                if (k == 0 || k > n) throw std::runtime_error("a selection keeps between one and all of its scores");
                const auto scores = in(at[0], n), scratch = in(at[1], Program::topKScratch(n)), out = in(at[2], k);
                apart(scratch, {scores});
                apart(out, {scores, scratch});
                std::uint32_t passes = 0;
                const auto    pass   = [&](std::uint32_t which, std::uint32_t byte, std::uint32_t items) {
                    if (!recording.makes(passes++)) return;
                    order(recording, {scores, scratch}, {scratch, out});
                    dispatch(recording, topStep.pipeline, any, {which, n, k, byte, at[0], at[1], at[2], by[0], by[1], by[2], recording.run.more}, items);
                };
                pass(5, 0, 256);
                for (std::uint32_t byte = 4; byte-- > 0;) {
                    pass(0, byte, last);
                    pass(1, byte, 1);
                }
                pass(2, 0, blocks);
                pass(3, 0, 1);
                pass(4, 0, blocks);
                return;
            }
            case Kind::shortlist: {
                constexpr std::uint32_t each = 1024;   // values of a workgroup
                const auto values = in(at[0], n), list = in(at[1], Program::shortlistFloats(at[2]));
                if (n == 0 || at[2] == 0 || !(step.epsilon >= 0)) throw std::runtime_error("a list of the largest values needs values, room and a reach");
                apart(list, {values});
                for (std::uint32_t pass = 0; pass < 3; ++pass) {
                    if (!recording.makes(pass)) continue;
                    order(recording, {values, list}, {list});
                    dispatchGroups(recording, listStep.pipeline, any, {pass, n, at[0], at[1], at[2], std::bit_cast<std::uint32_t>(step.epsilon)}, pass == 0 ? 1 : (std::uint64_t{n} + each - 1) / each);
                }
                return;
            }
            case Kind::sparseAttend: {
                const std::uint32_t heads = step.gdp.heads, width = step.gdp.valueDim;
                if (n == 0 || width == 0 || width % 8 != 0) throw std::runtime_error("sparse attention needs positions, and keys of a multiple of 8 values");
                const bool all     = at[5] == Program::everyPosition;
                const auto queries = in(at[0], std::uint64_t{heads} * width), scratch = in(at[6], std::uint64_t{heads} * (std::uint64_t{n} + 1)), out = in(at[7], std::uint64_t{heads} * width);
                const std::uint32_t rows = step.gdp.updates;   // of the cache: where the selected positions lie
                if (all ? n != rows : n > rows) throw std::runtime_error("sparse attention over more positions than the cache holds");
                const Range keyCodes = in(at[1], std::uint64_t{rows} * (width / 4)), keyScales = in(at[2], std::uint64_t{rows} * 2), valueCodes = in(at[3], std::uint64_t{rows} * (width / 4)), valueScales = in(at[4], std::uint64_t{rows} * 2),
                            chosen = in(all ? 0 : at[5], all ? 0 : n);
                for (const Range& written : {scratch, out}) apart(written, {queries, keyCodes, keyScales, valueCodes, valueScales, chosen});
                apart(out, {scratch});
                // Four heads at a time: for the logits of the positions, for the weights, and for the values when enough tokens fill the device. The bits are
                // the same (docs/adr/0166).
                const std::uint32_t fours = (heads + 3) / 4, together = recording.abreast >= fillingTokens ? fours : heads;
                const std::uint64_t groups[3] = {(std::uint64_t{n} + 63) / 64, fours, std::uint64_t{together} * ((width / 4 + 63) / 64)};
                for (std::uint32_t pass = 0; pass < 3; ++pass) {
                    if (!recording.makes(pass)) continue;
                    order(recording, {queries, scratch, keyCodes, keyScales, valueCodes, valueScales, chosen}, {pass < 2 ? scratch : out});
                    dispatchGroups(recording, attendStep[pass == 0 ? (fewRegisters ? 0 : 4) : pass == 2 && together == fours ? (fewRegisters ? 3 : 5) : pass].pipeline, any, {0, heads, width, n, at[0], at[1], at[2], at[3], at[4], at[5], at[6], at[7], by[0], by[5], by[6], by[7]}, groups[pass], pass == 0 ? fours : 1, recording.run.tokens);
                }
                return;
            }
            case Kind::route: {
                const Matrix&       m      = constants(step.matrix);
                const std::uint32_t k      = step.gdp.heads;
                if (k == 0 || k > n || n > 1024) throw std::runtime_error("a router chooses between one and all of its experts, at most 1024");
                const auto logits = in(at[0], std::uint64_t{n} * step.tokens), table = in(at[1], n), chosen = in(at[2], 3 * std::uint64_t{k} * step.tokens);
                const auto imposed = in(at[2], (step.gdp.keyDim & Program::routeImposed) != 0 ? k : 0);
                apart(chosen, {logits, table});
                order(recording, {logits, table, imposed}, {chosen, in(0, step.gdp.valueDim != 0 ? 1 : 0)});
                dispatch(recording, routeStep.pipeline, m.arena, {n, k, m.wordOffset, at[0], at[1], at[2], step.gdp.keyDim, bits(step.epsilon), step.gdp.valueDim, step.tokens}, 64 * step.tokens);
                if (step.gdp.valueDim != 0) {   // every step after this one reads the flag, whatever else it reads
                    barrier();
                    ++done.barriers;
                    recording.read.clear();
                    recording.written.clear();
                }
                return;
            }
            case Kind::routedProducts: {
                if (expertArenas.empty() || integerExperts) throw std::runtime_error("a program computes float experts of a configured cache");
                const auto arenaCount = static_cast<std::uint32_t>(expertArenas.size());
                const auto chosen = in(at[0], 3 * std::uint64_t{n}), input = in(at[1], latent), activations = in(at[2], std::uint64_t{n} * hidden), outputs = in(at[3], std::uint64_t{n} * latent),
                           scratch_ = in(at[4], Program::routedScratch(n)), kept = in(at[5], at[5] != 0 ? n : 0), count = in(at[6], at[5] != 0 ? 1 : 0);
                for (const Range& written : {activations, outputs, scratch_}) apart(written, {chosen, input});
                apart(outputs, {activations, scratch_});
                apart(activations, {scratch_});
                const std::uint32_t listAt = at[4] + 6 * Program::maxExpertArenas;
                const bool          fetched = recording.stops && fetches(step);
                if (recording.makes(0)) {
                    order(recording, {chosen, count}, {scratch_, kept, count});
                    dispatch(recording, argsStep.pipeline, any,
                             {at[0], n, arenaCount, slotsPerArena, groupsOfExpert(hidden), groupsOfExpert(latent), at[4], listAt, recording.stops ? 1U : 0U, at[5], at[6], at[7] == 0 ? keptExperts() : std::min(at[7], keptExperts()),
                              hostArenas ? static_cast<std::uint32_t>(*hostArenas) * slotsPerArena : noSlot, fetched ? 1U : 0U},
                             1);
                }
                if (fetched && recording.makes(askPass)) {
                    order(recording, {chosen, kept}, {});
                    ask(recording.ask, n, at[0] + n, at[5]);
                    return;
                }
                const std::uint32_t late = fetched ? 1 : 0;   // the passes that follow it
                const auto products = [&](std::uint32_t matrix, std::uint32_t rows, std::uint32_t columns, std::uint32_t codeBase, std::uint32_t scaleBase, Address from, std::uint32_t stride, Address to,
                                          std::uint32_t mode) {
                    for (std::uint32_t a = 0; a < arenaCount; ++a) {
                        readsExperts(matrix, 0);   // the device alone knows how many
                        bind(recording, expertStep.pipeline, expertArenaBase + a, {rows, columns / 32, listAt + a * n, slotsPerArena, slotWords, codeBase, scaleBase, from, stride, to, at[0] + n, mode, !fetched && hostArenas && a >= *hostArenas ? at[5] : 0});
                        ++done.steps;
                        launchIndirect(VkDeviceSize{at[4] + 6 * a + 3 * matrix} * sizeof(float));
                    }
                };
                const auto fetchedProducts = [&](std::uint32_t matrix, std::uint32_t rows, std::uint32_t columns, std::uint32_t codeBase, std::uint32_t scaleBase, Address from, std::uint32_t stride, Address to,
                                                 std::uint32_t mode) {
                    readsExperts(matrix, 0);
                    bind(recording, expertStep.pipeline, passingArena, {rows, columns / 32, listAt + arenaCount * n, slotsPerArena, slotWords, codeBase, scaleBase, from, stride, to, at[5], mode, 0});
                    ++done.steps;
                    launchIndirect(VkDeviceSize{at[4] + 6 * arenaCount + 3 * matrix} * sizeof(float));
                };
                if (recording.makes(1 + late)) {
                    order(recording, {chosen, input, scratch_, kept}, {activations});
                    products(0, hidden, latent, 0, codeWords, at[1], 0, at[2], 1);
                }
                // Those of the device go on without the others, whose activations are rounded again once they are there.
                if (fetched && recording.makes(fetchedPass)) {
                    order(recording, {chosen, input, scratch_, kept}, {activations});
                    awaitErrand(recording.ask);
                    fetchedProducts(0, hidden, latent, 0, codeWords, at[1], 0, at[2], 1);
                    return;
                }
                if (quantize && (recording.makes(2 + late) || (fetched && recording.makes(fetchedPass + 1)))) {
                    order(recording, {activations}, {activations});
                    names("experts, rounding");
                    dispatch(recording, quantStep.pipeline, noConstants, {n * hidden / 32, at[2], at[2]}, n * hidden / 32);
                }
                const bool last = fetched && recording.makes(fetchedPass + 2);
                if (!last && !recording.makes(3 + late)) return;
                order(recording, {chosen, activations, scratch_, kept}, {outputs});
                if (last) fetchedProducts(1, latent, hidden, codeWords + scaleWords1, 2 * codeWords + scaleWords1, at[2], hidden, at[3], 0);
                else products(1, latent, hidden, codeWords + scaleWords1, 2 * codeWords + scaleWords1, at[2], hidden, at[3], 0);
                return;
            }
            case Kind::groupedProducts: {
                if (expertArenas.empty() || integerExperts || !groupedExperts(latent, hidden)) throw std::runtime_error("a program computes float experts of a configured cache");
                const std::uint32_t jobCount = at[5];
                const auto          jobs = in(at[0], 3 * std::uint64_t{jobCount}), uses = in(at[1], 2 * std::uint64_t{n}), input = in(at[2], std::uint64_t{at[6]} * latent),
                           activations = in(at[3], std::uint64_t{n} * hidden), outputs = in(at[4], std::uint64_t{at[7]} * latent);
                if (at[2] % 4 != 0 || at[3] % 4 != 0 || latent % 4 != 0 || hidden % 4 != 0) throw std::runtime_error("the inputs of grouped experts start at a multiple of four floats");
                apart(activations, {jobs, uses, input});
                apart(outputs, {jobs, uses, input, activations});   // the inputs too: an expert may be computed whole before another reads its own
                const auto word = [&](std::uint32_t job, std::uint32_t i) { return std::bit_cast<std::uint32_t>(step.from[3 * std::size_t{job} + i]); };
                for (std::uint32_t j = 0, next = 0; j < jobCount; next += word(j, 2), ++j)
                    if (word(j, 0) / slotsPerArena >= expertArenas.size() || (j > 0 && word(j, 0) < word(j - 1, 0)) || word(j, 1) != next || word(j, 2) == 0 || word(j, 2) > Program::usesPerJob ||
                        std::uint64_t{next} + word(j, 2) > n || (j + 1 == jobCount && next + word(j, 2) != n))
                        throw std::runtime_error("a job of grouped experts is out of range, or out of order");
                constexpr std::uint32_t asListed = UINT32_MAX;
                // The cooperative matrices take their inputs in BF16, which holds what the FP8 rounding of the activations leaves and nothing finer.
                Kernel* const by = step.reordered && quantize && groupedWideStep.pipeline != nullptr ? (pairsExperts() ? groupedFoursStep : groupedWideStep).pipeline : groupedStep.pipeline;
                // Those of a whole block are in one workgroup, which rounds them before it writes them (docs/adr/0189).
                const bool rounded = by != groupedStep.pipeline;
                /// Jobs of one arena; `slot`: where all of them find their expert, if not where the table says.
                const auto product = [&](bool second, std::uint32_t arena, std::uint32_t first, std::uint32_t some, std::uint32_t slot) {
                    const std::uint32_t rows = second ? latent : hidden, columns = second ? hidden : latent;
                    for (const std::uint32_t end = first + some; first < end; first += some) {
                        some = std::min(end - first, maxGroupsDown);
                        readsExperts(second ? 1 : 0, 1);
                        bind(recording, by, arena, {rows, columns / 32, at[0] + 3 * first, at[1] + (second ? n : 0), slotsPerArena, slotWords, second ? codeWords + scaleWords1 : 0,
                                                                      second ? 2 * codeWords + scaleWords1 : codeWords, second ? at[3] : at[2], second ? at[4] : at[3], second ? 1U : rounded ? 2U : 0U, slot});
                        ++done.steps;
                        launchGroups((rows + 63) / 64, some, 1);
                    }
                };
                const auto rounding = [&](std::uint32_t firstUse, std::uint32_t some) {
                    names("experts, rounding");
                    dispatch(recording, quantStep.pipeline, noConstants, {some * hidden / 32, at[3] + firstUse * hidden, at[3] + firstUse * hidden}, some * hidden / 32);
                };
                // The products read the weights of their rows here and there: over the link that is many small reads, so the experts of the
                // host are copied first, half of `passing` at a time, and the device computes those it has meanwhile (docs/adr/0102).
                struct Moved {
                    std::uint32_t slot, first, some;   // jobs
                };
                std::vector<Moved> moved;
                std::uint32_t      here = 0;   // jobs of the experts of the cache
                while (here < jobCount && word(here, 0) < slotCount) ++here;
                for (std::uint32_t j = here; j < jobCount; ++j)
                    if (j > here && word(j, 0) == word(j - 1, 0)) ++moved.back().some;
                    else moved.push_back({word(j, 0), j, 1});
                const std::uint32_t half = std::max(passingSlots / 2, 1u);
                const auto          fill = [&](std::size_t from) {
                    const VkDeviceSize bytes = VkDeviceSize{slotWords} * 4;
                    names("experts, copies from the host");
                    for (std::size_t i = from; i < std::min(moved.size(), from + half); ++i)
                        moving([&] { copyRegion(expertArenas.at(moved[i].slot / slotsPerArena).buffer.buffer, moved[i].slot % slotsPerArena * bytes, passing.buffer.buffer, i % passingSlots * bytes, bytes); });
                };
                const auto between = [&] {
                    barrier();
                    ++done.barriers;
                };
                order(recording, {jobs, uses, input}, {activations});
                order(recording, {}, {outputs});
                if (!moved.empty()) {
                    between();   // an earlier step may still read what the first half held
                    fill(0);
                }
                const auto each = [&](bool second, std::uint32_t first, std::uint32_t end) {   // experts of the cache, those of an arena together
                    while (first < end) {
                        const std::uint32_t arena = word(first, 0) / slotsPerArena;
                        std::uint32_t       some  = 1;
                        while (first + some < end && word(first + some, 0) / slotsPerArena == arena) ++some;
                        product(second, expertArenaBase + arena, first, some, asListed);
                        first += some;
                    }
                };
                if (here > 0) {
                    each(false, 0, here);
                    between();
                    if (quantize && !rounded) {
                        rounding(0, word(here - 1, 1) + word(here - 1, 2));
                        between();
                    }
                    each(true, 0, here);
                }
                for (std::size_t from = 0; from < moved.size(); from += half) {
                    const auto batch = std::span(moved).subspan(from, std::min<std::size_t>(half, moved.size() - from));
                    between();
                    if (passingSlots > 1) fill(from + half);   // while this half is computed
                    else if (from > 0) {                       // a single slot: one expert after the other
                        fill(from);
                        between();
                    }
                    const auto all = [&](bool second) {
                        for (std::size_t i = 0; i < batch.size(); ++i) product(second, passingArena, batch[i].first, batch[i].some, static_cast<std::uint32_t>((from + i) % passingSlots));
                    };
                    all(false);
                    between();
                    if (quantize && !rounded) {
                        const std::uint32_t firstUse = word(batch.front().first, 1), last = batch.back().first + batch.back().some - 1;
                        rounding(firstUse, word(last, 1) + word(last, 2) - firstUse);
                        between();
                    }
                    all(true);
                }
                return;
            }
            case Kind::mixExperts: {
                const std::uint32_t k       = at[3];
                const auto          weights = in(at[0] + 2 * std::uint64_t{k}, k), outputs = in(at[1], std::uint64_t{k} * n), mixed = in(at[2], n);
                apart(mixed, {weights, outputs});
                order(recording, {weights, outputs}, {mixed});
                dispatch(recording, mixExpertsStep.pipeline, any, {n, k, at[0] + 2 * k, at[1], at[2], by[0], by[1], by[2]}, n);
                return;
            }
            case Kind::mark:
                if (queryPool == VK_NULL_HANDLE) return;
                if (n >= Program::parts || marked.size() >= maxMarks) throw std::runtime_error("a program marks too many parts");
                vkCmdWriteTimestamp(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queryPool, static_cast<std::uint32_t>(marked.size()));
                marked.push_back(n);
                return;
            case Kind::milestone: {
                if (event == VK_NULL_HANDLE) return;
                VkMemoryBarrier b{};
                b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
                vkCmdSetEvent(command, event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                return;
            }
            case Kind::gdpConvolve: {
                const Matrix& m = constants(step.matrix);
                const Range state = in(at[1], std::uint64_t{n} * 3), raw = in(at[0], std::uint64_t{n} * step.tokens), out = in(at[2], std::uint64_t{n} * step.tokens);
                apart(out, {raw, state});
                apart(state, {raw});
                order(recording, {raw, state}, {state, out});
                dispatch(recording, convolveStep.pipeline, m.arena, {n, m.wordOffset, at[0], at[1], at[2], step.tokens}, n);
                return;
            }
            case Kind::gdpRecur: {
                const Matrix&   m = constants(step.matrix);
                const GdpSizes& z = step.gdp;
                if (z.keyDim == 0 || z.keyDim % 8 != 0) throw std::runtime_error("the recurrence shader reads keys of a multiple of 8 values");
                const Address       decay = at[4], beta = at[4] + z.heads;
                const std::uint64_t heads = z.heads, keys = heads * z.keyDim, values = heads * z.valueDim, others = std::uint64_t{step.tokens} - 1, inputs = others * at[6];
                const Range         memory = in(at[0], values * z.keyDim), query = in(at[1], inputs + keys), written = in(at[2], inputs + keys * z.updates), taken = in(at[3], inputs + values * z.updates),
                                    logits = in(decay, others * at[7] + heads * (1 + std::uint64_t{z.updates})), read = in(at[5], values * step.tokens);
                apart(memory, {query, written, taken, logits});
                apart(read, {query, written, taken, logits});
                apart(read, {memory});
                order(recording, {memory, query, written, taken, logits}, {memory, read});
                // The shapes alone decide, never the tokens: the two shaders do not give the same bits.
                const bool wide = spreadsRecurrence() && z.keyDim % subgroupLanes == 0 && z.keyDim <= 8 * subgroupLanes && z.valueDim % 4 == 0 && z.updates > 0;
                if (Kernel* const by = wide ? recurrenceOf(z.keyDim / subgroupLanes, z.updates) : nullptr; by != nullptr) {
                    dispatchGroups(recording, by, m.arena, {z.heads, z.keyDim, z.valueDim, z.updates, m.wordOffset, at[0], at[1], at[2], at[3], decay, beta, at[5], step.tokens, at[6], at[7]},
                                   z.heads * z.valueDim / 4);
                    return;
                }
                dispatch(recording, recurStep.pipeline, m.arena, {z.heads, z.keyDim, z.valueDim, z.updates, m.wordOffset, at[0], at[1], at[2], at[3], decay, beta, at[5], step.tokens, at[6], at[7]}, z.heads * z.valueDim);
                return;
            }
            case Kind::gdpGate: {
                const Matrix&       m     = constants(step.matrix);
                const std::uint64_t width = std::uint64_t{step.gdp.heads} * step.gdp.valueDim * step.tokens;
                apart(in(at[2], width), {in(at[0], width), in(at[1], width)});   // every value reads its whole head
                order(recording, {in(at[0], width), in(at[1], width)}, {in(at[2], width)});
                dispatch(recording, gateStep.pipeline, m.arena, {step.gdp.heads, step.gdp.valueDim, m.wordOffset, at[0], at[1], at[2], std::bit_cast<std::uint32_t>(step.epsilon), step.tokens}, static_cast<std::uint32_t>(width));   // within the working memory
                return;
            }
            }
        }

        /// Where the table of the activation clamped at `scale` starts; made by the CPU kernel the first time it is asked for, so that the device
        /// gives its bits whatever the precision of its tanh. The first call for a scale submits a copy: not while a program is recorded.
        std::uint32_t activationTable(float scale) {
            const auto known = std::find(activationScales.begin(), activationScales.end(), scale);
            const auto index = static_cast<std::uint32_t>(known - activationScales.begin());
            if (known != activationScales.end()) return index * activationEntries;
            if (index == maxActivations) throw std::runtime_error("too many clamps of the activation on one device");
            std::vector<float> values(activationEntries);
            for (std::uint32_t i = 0; i < activationEntries; ++i) values[i] = std::bit_cast<float>(i << 16);
            kernels::clampedRelu2(values.data(), values.size(), scale);
            std::memcpy(stagingData, values.data(), values.size() * sizeof(float));
            written(staging, 0, values.size() * sizeof(float));
            begin();
            const VkBufferCopy region{0, VkDeviceSize{index} * activationEntries * sizeof(float), values.size() * sizeof(float)};
            vkCmdCopyBuffer(command, staging.buffer, activations.buffer, 1, &region);
            submitAndWait();
            activationScales.push_back(scale);
            return index * activationEntries;
        }

        /// Makes a host buffer of the programs hold at least `wanted` floats, and maps it.
        void grow(Buffer& buffer, float*& data, std::size_t& size, std::size_t wanted, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties) {
            if (wanted <= size) return;
            destroy(buffer);
            data = nullptr;
            size = 0;
            const std::size_t floats = std::bit_ceil(std::max<std::size_t>(wanted, 1U << 16));
            buffer                   = makeBuffer(floats * sizeof(float), usage, properties, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            void* mapped             = nullptr;
            check(vkMapMemory(device, buffer.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
            data = static_cast<float*>(mapped);
            size = floats;
        }

        /// Gives an arena of experts its descriptor sets and its place after the others.
        /// The descriptor sets of an arena of experts.
        void bindSets(Arena& arena) {
            VkDescriptorSetAllocateInfo setInfo{};
            setInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            setInfo.descriptorPool     = descriptorPool;
            setInfo.descriptorSetCount = 1;
            setInfo.pSetLayouts        = &expertSetLayout;
            check(vkAllocateDescriptorSets(device, &setInfo, &arena.set), "vkAllocateDescriptorSets");
            const VkDescriptorBufferInfo buffers[3] = {{arena.buffer.buffer, 0, VK_WHOLE_SIZE}, {scratch.buffer, 0, VK_WHOLE_SIZE}, {activations.buffer, 0, VK_WHOLE_SIZE}};
            VkWriteDescriptorSet         writes[3]{};
            for (std::uint32_t i = 0; i < 3; ++i) {
                writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet          = arena.set;
                writes[i].dstBinding      = i == 2 ? 3 : i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo     = &buffers[i];
            }
            vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
            if (work.buffer != VK_NULL_HANDLE) bindProgramSet(arena.buffer.buffer, arena.programSet, arena.ofHost ? passing.buffer.buffer : VK_NULL_HANDLE);
        }

        /// The set of the programs for one buffer of constants: it, then the working memory twice, then the table of the activation.
        void bindProgramSet(VkBuffer constants, VkDescriptorSet& set, VkBuffer kept = VK_NULL_HANDLE) {
            VkDescriptorSetAllocateInfo setInfo{};
            setInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            setInfo.descriptorPool     = descriptorPool;
            setInfo.descriptorSetCount = 1;
            setInfo.pSetLayouts        = &setLayout;
            check(vkAllocateDescriptorSets(device, &setInfo, &set), "vkAllocateDescriptorSets");
            const VkDescriptorBufferInfo buffers[4] = {{constants, 0, VK_WHOLE_SIZE}, {work.buffer, 0, VK_WHOLE_SIZE}, {kept != VK_NULL_HANDLE ? kept : work.buffer, 0, VK_WHOLE_SIZE}, {activations.buffer, 0, VK_WHOLE_SIZE}};
            VkWriteDescriptorSet         writes[4]{};
            for (std::uint32_t i = 0; i < 4; ++i) {
                writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet          = set;
                writes[i].dstBinding      = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo     = &buffers[i];
            }
            vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
        }

        /// Bytes of a matrix in the layout of the checkpoint; refused when its shape does not hold or its size does not fit.
        static std::size_t matrixBytes(layout::Format format, std::size_t rows, std::size_t columns) {
            const auto matrix = layout::layoutOf(format, rows, columns);
            const auto bytes  = matrix ? layout::sizeOf(*matrix) : std::nullopt;
            if (!bytes || !layout::narrow<std::uint32_t>(rows) || !layout::narrow<std::uint32_t>(columns) || !layout::narrow<std::size_t>(*bytes))
                throw std::runtime_error("unsupported shape of a matrix");
            return static_cast<std::size_t>(*bytes);
        }

        /// place() for a matrix of `rows` rows of `rowBytes` bytes, in as many runs of rows as bindings and dispatches ask; `partsOf` gives
        /// the parts of a run.
        template <class Parts>
        MatrixId placeRows(std::size_t rows, std::size_t columns, std::uint8_t kind, std::size_t rowBytes, const Parts& partsOf) {
            const VkDeviceSize binding = maxRange / 4 * 4;
            const std::uint64_t dispatched = std::uint64_t{maxGroups} * (kind < firstBlocks ? rowsOfGroup : 64);   // rows of one dispatch
            if (rows * VkDeviceSize{rowBytes} <= binding && rows <= dispatched) return place(partsOf(0, rows), rows, columns, kind);
            const auto perRun = static_cast<std::size_t>(std::min<std::uint64_t>(binding / rowBytes, dispatched));
            if (perRun == 0) throw std::runtime_error("a row of the matrix is larger than the device accepts in one buffer");
            const auto head = static_cast<std::uint32_t>(matrices.size());
            for (std::size_t first = 0; first < rows; first += perRun) place(partsOf(first, std::min(perRun, rows - first)), std::min(perRun, rows - first), columns, kind);
            matrices[head].wholeRows = static_cast<std::uint32_t>(rows);
            return {head};
        }

        /// Copies the parts of a matrix, one after the other, to the end of the last arena.
        MatrixId place(std::span<const Part> parts, std::size_t rows, std::size_t columns, std::uint8_t kind) {
            VkDeviceSize bytes = 0;
            for (const auto& part : parts) bytes += part.bytes;
            // The shaders read 32-bit words: a matrix that fills its own arena must not end in the middle of one.
            const VkDeviceSize words = (bytes + 3) / 4 * 4;
            if (words > maxRange) throw std::runtime_error("matrix larger than the device accepts in one buffer");
            // Matrices are packed in arenas of device memory: few allocations, one descriptor set each.
            if (arenas.empty() || arenas.back().used + bytes > arenas.back().size) {
                if (arenas.size() >= maxArenas) throw std::runtime_error("too many device memory arenas");
                Arena arena;
                // Bound whole: never larger than what a binding takes.
                arena.size   = std::max<VkDeviceSize>(words, std::min<VkDeviceSize>(expected.block(arenaBytes), maxRange / 4 * 4));
                arena.buffer = makeBuffer(arena.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                VkDescriptorSetAllocateInfo setInfo{};
                setInfo.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                setInfo.descriptorPool     = descriptorPool;
                setInfo.descriptorSetCount = 1;
                setInfo.pSetLayouts        = &setLayout;
                check(vkAllocateDescriptorSets(device, &setInfo, &arena.set), "vkAllocateDescriptorSets");
                VkDescriptorBufferInfo buffers[3] = {{arena.buffer.buffer, 0, VK_WHOLE_SIZE}, {inputs.buffer, 0, VK_WHOLE_SIZE}, {outputs.buffer, 0, VK_WHOLE_SIZE}};
                VkWriteDescriptorSet   writes[3]{};
                for (std::uint32_t i = 0; i < 3; ++i) {
                    writes[i].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[i].dstSet          = arena.set;
                    writes[i].dstBinding      = i;
                    writes[i].descriptorCount = 1;
                    writes[i].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[i].pBufferInfo     = &buffers[i];
                }
                vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
                if (work.buffer != VK_NULL_HANDLE) bindProgramSet(arena.buffer.buffer, arena.programSet, arena.ofHost ? passing.buffer.buffer : VK_NULL_HANDLE);
                arenas.push_back(arena);
            }
            Arena&             arena  = arenas.back();
            const VkDeviceSize offset = arena.used;
            VkDeviceSize       at     = offset;
            for (const auto& part : parts)
                for (std::size_t done = 0; done < part.bytes;) {
                    const std::size_t chunk = std::min<std::size_t>(stagingBytes, part.bytes - done);
                    std::memcpy(stagingData, part.data + done, chunk);
                    written(staging, 0, chunk);
                    begin();
                    VkBufferCopy region{0, at, chunk};
                    vkCmdCopyBuffer(command, staging.buffer, arena.buffer.buffer, 1, &region);
                    submitAndWait();
                    done += chunk;
                    at += chunk;
                }
            arena.used += (bytes + 15) / 16 * 16;
            expected.add((bytes + 15) / 16 * 16);
            total += bytes;
            matrices.push_back({static_cast<std::uint32_t>(arenas.size() - 1), static_cast<std::uint32_t>(offset / 4), static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(columns), kind, static_cast<std::uint32_t>(rows)});
            return {static_cast<std::uint32_t>(matrices.size() - 1)};
        }

        /// The memory of hostBlocks() that holds the four tensors of an expert in the order of a slot; null when they are elsewhere.
        const HostRegion* regionOf(const ExpertUpload& u) const {
            const std::size_t codes = std::size_t{codeWords} * 4, scales1 = std::size_t{scaleWords1} * 4;
            if (u.scale1 != u.w1 + codes || u.w2 != u.scale1 + scales1 || u.scale2 != u.w2 + codes) return nullptr;
            for (const auto& region : hostRegions)
                if (!std::less<>{}(u.w1, region.at) && std::less<>{}(u.w1, region.at + region.bytes)) return &region;
            return nullptr;
        }

        /// A type with a property of `excluded` is never taken.
        Buffer makeBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags required, VkMemoryPropertyFlags excluded = 0, bool ofExperts = false) {
            ++epoch;
            Buffer             out;
            VkBufferCreateInfo info{};
            info.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            info.size        = size;
            info.usage       = usage;
            info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            const std::uint32_t both[] = {programFamily, beside.family};
            if (ofExperts && beside.queues > 0) info.sharingMode = VK_SHARING_MODE_CONCURRENT, info.queueFamilyIndexCount = 2, info.pQueueFamilyIndices = both;
            check(vkCreateBuffer(device, &info, nullptr, &out.buffer), "vkCreateBuffer");
            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device, out.buffer, &requirements);
            std::uint32_t type = UINT32_MAX;
            for (const auto wanted : {preferred, required}) {
                for (std::uint32_t i = 0; i < memory.memoryTypeCount && type == UINT32_MAX; ++i)
                    if ((requirements.memoryTypeBits & (1U << i)) && (memory.memoryTypes[i].propertyFlags & wanted) == wanted && (memory.memoryTypes[i].propertyFlags & excluded) == 0) type = i;
            }
            if (type == UINT32_MAX) {
                vkDestroyBuffer(device, out.buffer, nullptr);
                throw std::runtime_error("no suitable device memory type");
            }
            VkMemoryAllocateInfo allocation{};
            allocation.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocation.allocationSize  = requirements.size;
            allocation.memoryTypeIndex = type;
            if (vkAllocateMemory(device, &allocation, nullptr, &out.memory) != VK_SUCCESS) {
                vkDestroyBuffer(device, out.buffer, nullptr);
                throw std::runtime_error("device memory exhausted");
            }
            check(vkBindBufferMemory(device, out.buffer, out.memory, 0), "vkBindBufferMemory");
            out.allocated = requirements.size;
            out.coherent  = !flushAlways && (memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            out.reached   = (memory.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
            return out;
        }
        /// What the shaders and copies wrote is made visible to reads of the host, which the fence alone does not do.
        static void toHost(VkCommandBuffer into) {
            VkMemoryBarrier b{};
            b.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(into, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0, nullptr, 0, nullptr);
        }

        /// The mapped range of whole atoms around `bytes` bytes at `offset`; nothing to do on coherent memory.
        std::optional<VkMappedMemoryRange> mappedRange(const Buffer& b, VkDeviceSize offset, VkDeviceSize bytes) const {
            if (b.coherent || bytes == 0) return std::nullopt;
            const auto atoms = layout::atomRange(offset, bytes, atom, b.allocated);
            if (!atoms) throw std::runtime_error("a transfer beyond its host buffer");
            VkMappedMemoryRange range{};
            range.sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            range.memory = b.memory;
            range.offset = atoms->offset;
            range.size   = atoms->length;
            return range;
        }
        /// After the host wrote and before the submission that reads.
        void written(const Buffer& b, VkDeviceSize offset, VkDeviceSize bytes) {
            if (const auto range = mappedRange(b, offset, bytes)) check(vkFlushMappedMemoryRanges(device, 1, &*range), "vkFlushMappedMemoryRanges");
        }
        /// After the fence of the submission that wrote and before the host reads.
        void toRead(const Buffer& b, VkDeviceSize offset, VkDeviceSize bytes) {
            if (const auto range = mappedRange(b, offset, bytes)) check(vkInvalidateMappedMemoryRanges(device, 1, &*range), "vkInvalidateMappedMemoryRanges");
        }

        void destroy(Buffer& b) {
            if (b.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, b.buffer, nullptr);
            if (b.memory != VK_NULL_HANDLE) vkFreeMemory(device, b.memory, nullptr);
            b = {};
            ++epoch;
        }
        /// The copies of keepExperts() are over.
        void waitKept() {
            if (std::exchange(keptOut, false)) waitFor(keeping.fence, done.immediateWait);
        }
        void begin() {
            keep();
            waitKept();
            recordingSince = util::seconds();
            open();
        }
        void open() {
            VkCommandBufferBeginInfo info{};
            info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            check(vkBeginCommandBuffer(command, &info), "vkBeginCommandBuffer");
        }
        void submitAndWait() {
            send(command, fence);
            done.recording += util::seconds() - recordingSince;
            ++done.immediate;
            waitFor(fence, done.immediateWait);
            ended(programOut);
        }

        VkInstance                       instance = VK_NULL_HANDLE;   // that of hw, which outlives the device
        VkPhysicalDevice                 physical = VK_NULL_HANDLE;
        VkDeviceSize                     atom        = 1;       // of non-coherent mapped memory
        bool                             flushAlways = false;   // HostMemory::flushed
        VkPhysicalDeviceMemoryProperties memory{};
        VkDevice                         device = VK_NULL_HANDLE;
        VkQueue                          queue  = VK_NULL_HANDLE;
        VkCommandPool                    commandPool = VK_NULL_HANDLE;
        VkCommandBuffer                  command     = VK_NULL_HANDLE, primary = VK_NULL_HANDLE;   // primary: that of the program, while a section is recorded in its own
        VkFence                          fence       = VK_NULL_HANDLE;
        VkEvent                          event       = VK_NULL_HANDLE;
        VkDescriptorSetLayout            setLayout   = VK_NULL_HANDLE;
        VkPipelineLayout                 pipelineLayout = VK_NULL_HANDLE;
        VkShaderModule                   shader         = VK_NULL_HANDLE;
        Kernel*                          pipeline       = nullptr;
        VkShaderModule                   fp8Shader      = VK_NULL_HANDLE;
        Kernel*                          fp8Pipeline    = nullptr;
        VkShaderModule                   whole6Shader   = VK_NULL_HANDLE;
        Kernel*                          whole6Pipeline = nullptr;   // whole numbers on six bits
        Kernel*                          wholePipeline  = nullptr;   // of fp8Shader: the codes are whole numbers
        static constexpr std::uint32_t   fewTokens = 8;
        Kernel*                          fewPipeline[4][fewTokens - 1]{};   // of the products for 2 to fewTokens tokens: BF16, FP8, whole numbers on one byte, on six bits
        VkShaderModule                   blockShader[3]   = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
        Kernel*                          blockPipeline[3]{};
        VkDescriptorPool                 descriptorPool = VK_NULL_HANDLE;
        VkCommandBuffer                  expertCommand = VK_NULL_HANDLE;
        VkFence                          expertFence   = VK_NULL_HANDLE;
        VkDescriptorSetLayout            expertSetLayout      = VK_NULL_HANDLE;
        VkPipelineLayout                 expertPipelineLayout = VK_NULL_HANDLE;
        VkShaderModule                   expertShader = VK_NULL_HANDLE, quantShader = VK_NULL_HANDLE;
        Kernel *                         expertMatvec = nullptr, *expertQuant = nullptr;
        Buffer                           scratch;
        std::vector<Arena>               expertArenas;
        std::vector<HostRegion>          hostRegions;   // of hostBlocks()
        std::optional<std::size_t>       hostArenas;    // the first of them among the arenas of experts, when the shaders read them
        std::uint32_t                    passingSlots = 0;
        Beside                           beside;
        Courier                          courier;
        Porters                          porters;
        bool                             carrying = false;   // for the program being recorded
        std::uint32_t                    programFamily = 0;
        Arena                            passing;       // experts on their way between the two memories: in two halves, one computed while the other fills
        bool                             discrete = false;
        std::uint32_t                    latent = 0, hidden = 0, codeWords = 0, scaleWords1 = 0, scaleWords2 = 0, slotWords = 0, slotsPerArena = 0, slotCount = 0;
        timeline::DeviceActivity         done;
        double                           recordingSince = 0;               // when begin() was last called
        double                           idleSince = 0;                    // when the queue was last seen empty
        bool                             programOut = false, expertsOut = false;
        std::uint32_t                    pendingExperts = 0;
        execution::Ticket                expertTicket;                     // of the outputs collectExperts() will give
        std::optional<execution::Ticket> expertsRunning;                   // until its fence has been seen
        std::optional<Run>               current;                          // the last program, until its buffers are needed again
        std::deque<Run>                  unclaimed;                        // programs over that nobody has waited for yet, at most mostUnwaited
        execution::Scheduler             tickets{*this, 0, 2, UINT64_MAX};
        bool                             hasIntegerDot = false, integerExperts = false;
        VkShaderModule                   integerShader = VK_NULL_HANDLE, integerQuantShader = VK_NULL_HANDLE;
        Kernel *                         integerMatvec = nullptr, *integerQuant = nullptr;
        std::uint32_t                    activationAt = 0;   // of the experts, in the tables
        Buffer                           activations;
        std::vector<float>               activationScales;
        bool                             quantize   = true;
        Buffer                           inputs, outputs, staging, expertInputs, expertOutputs;
        float *                          expertInputData = nullptr, *expertOutputData = nullptr;
        float *                          inputData = nullptr, *outputData = nullptr;
        std::uint8_t*                    stagingData = nullptr;
        std::vector<Arena>               arenas;
        std::vector<Matrix>              matrices;
        std::uint64_t                    total = 0;
        Buffer                           work, hostUpload, hostDownload;
        float *                          uploadData = nullptr, *downloadData = nullptr;
        std::size_t                      workFloats = 0, uploadFloats = 0, downloadFloats = 0;
        Frame                                               keeping;   // of keepExperts(): its commands and their fence, no buffers
        bool                                                keptOut = false;
        std::array<Frame, preparedPlaces>                   spares;
        std::array<Frame, 6>                                resting;   // for chooseFrame(): they hold no program to send
        std::vector<Section>                                sections;  // these three: of the frame of the submissions, as in Frame
        Asks                                                asks;      // too
        std::uint64_t                                       shape = 0, lastRecorded = 0;
        std::uint64_t                                       recordings = 0;
        bool                                                timesSteps = false;   // with LOCALMIND_STEP_TIMES (docs/adr/0188)
        steptimes::Times                                    stepTimes;
        bool                                                afterBarrier = false;   // since the last launch
        steptimes::Launch                                   launching;            // what the next launches are
        VkQueryPool                                         stepPool = VK_NULL_HANDLE;   // those of the frame of `command`
        std::vector<steptimes::Launch>                      launched;
        bool                                                recordAnew = false;   // with LOCALMIND_RECORD_ANEW, to compare speeds
        std::uint64_t                                       epoch = 1;   // changes with whatever recorded commands name beside the steps: buffers, descriptor sets, experts
        /// Every frame but that of the submissions.
        std::vector<Frame*> frames() {
            std::vector<Frame*> all;
            for (Frame& frame : spares) all.push_back(&frame);
            for (Frame& frame : resting) all.push_back(&frame);
            return all;
        }
        std::array<std::optional<Prepared>, preparedPlaces> ready;   // in the spare frames
        VkDescriptorSet                  plainSet = VK_NULL_HANDLE;
        /// Every shader of the device with its constants; the others point here, so nothing leaves it before the device closes.
        std::deque<Kernel>               kernels;
        const bool                       late = latePipelines();
        VkQueryPool                        queryPool   = VK_NULL_HANDLE;
        double                             tickSeconds = 0;
        std::uint64_t                      tickMask    = 0;   // the counter wraps at its valid bits
        std::vector<std::uint32_t>         marked;   // the part of each timestamp of the program
        std::array<double, Program::parts> seconds{};
        std::vector<Store>               stores;
        StepShader                       weaveStep, tileStep[3];   // weave_tokens, then matmat_bf16 and matmat_fp8, twice: FP8, whole numbers
        bool                             hasTiles = true;         // off with LOCALMIND_NO_TILES
        StepShader                       packStep, coopmatStep[4], recurWideStep;   // pack_tokens, then coopmat_bf16, coopmat_fp8, coopmat_int8 and coopmat_int6, and gdp_recur_wide: none where the driver lacks their types
        StepShader                       widerStep[4][3];            // the products again, for more than 16 rows and 32 tokens per workgroup: 16 and 64, tallRows and 32, tallRows and 64
        bool                             tallOf[4] = {true, true, true, true};   // BF16, FP8, whole numbers on one byte, on six bits: whether a workgroup of those computes tallRows rows; measureTiles() found out
        bool                             wideOf[4] = {true, true, true, true};   // the same formats: whether it takes wideTokens tokens (docs/adr/0196)
        static constexpr std::uint32_t   wideTokens = 64;            // the most tokens of such a workgroup
        static constexpr std::uint32_t   tallRows = 32;              // a multiple of 16; more hold too many registers for a gain (docs/adr/0162)
        bool                             fewRegisters  = true;       // the sparse attention holds fewer of them, until an engine measures it (docs/adr/0193)
        std::uint32_t                    fillingTokens = 32;         // attentions side by side from which their values are weighed for four heads at a time, until an engine measures it (docs/adr/0171)
        std::uint32_t                    sharingTokens = 16;         // tokens side by side from which positions are scored for 64 of them at once, until an engine measures it (docs/adr/0177)
        static constexpr std::uint32_t   groupsAhead = 4;            // groups of 32 columns of an expert that a workgroup reads together, where its sizes are multiples of them; eight gain nothing more (docs/adr/0164)
        static constexpr std::uint32_t   tallAhead = 4;              // tiles of BF16, or pairs of tiles of bytes, that such a workgroup loads together: a line of cache of the weights (docs/adr/0163)
        bool                             pairs = true;   // whether grouped_coopmat decodes its weights together, where it can
        std::uint32_t                    matrixLanes = 0;             // the invocations of a subgroup of the cooperative matrices; 0: none
        std::pair<double, double>        matricesTimed;               // the seconds of the products of 32 tokens by them, and by the faster of the other ways; 0: not timed
        std::string                      adapterKey;                  // tells the adapters of a process apart
        static constexpr std::uint32_t   usualColumns = 2, usualUpdates = 3;   // of the recurrence of Mistral 5 Nano, on subgroups of 64
        struct Recurrence {
            std::uint32_t columns, updates;
            StepShader    step;
        };
        std::vector<Recurrence>          otherRecurrences;   // of other shapes
        std::uint32_t                    subgroupLanes = 0;           // the invocations of a subgroup of the wide recurrence; 0: none
        bool                             spreads       = true;        // whether it is used where it can be
        std::uint32_t                    tilesFromOf[3] = {Program::tilesFrom, Program::tilesFrom, Program::tilesFrom};   // BF16, FP8, whole numbers: the fewest tokens of a tile; 0: never
        StepShader                       roundStep, quantStep, convolveStep, recurStep, gateStep, mixStep, writeStep, normStep, exactNormStep, activationStep, addStep, rowsStep, layerStep, scoreStep, sharedScoreStep, topStep, listStep, attendStep[6], blockQuantStep, routeStep, mixExpertsStep, expertStep, groupedStep, groupedWideStep, groupedFoursStep, argsStep, matmulStep, encoderAttendStep;   // groupedWideStep: grouped_coopmat, if the driver has its types; groupedFoursStep: the same with PAIRS
        Buffer                           encoder, encoderUpload, encoderDownload;
        std::uint8_t *                   encoderSent = nullptr, *encoderReceived = nullptr;
        VkDescriptorSet                  encoderSet = VK_NULL_HANDLE;
        VkDeviceSize                     maxRange = 0, offsetAlignment = 1;
        VkDeviceSize                     largestArena = arenaBytes;   // of experts. A program dispatches the products of a token for each arena, held there or not: the fewer, the faster (docs/adr/0141)
        std::uint32_t                    maxGroups = 0, maxGroupsDown = 0, maxGroupsDeep = 0;
        std::uint32_t                    rowsOfGroup = maxRowsPerGroup;   // of a matrix, that a workgroup computes
        std::string                      deviceName;
    };

}   // namespace

bool available() {
    return true;
}
std::unique_ptr<Device> open(int vulkanIndex, std::uint64_t bindingRange, HostMemory hostMemory, std::uint32_t rowsPerGroup, bool showCopyEngines) {
    return std::make_unique<VulkanDevice>(vulkanIndex, bindingRange, hostMemory, rowsPerGroup, showCopyEngines);
}

#endif

}   // namespace lm::compute
