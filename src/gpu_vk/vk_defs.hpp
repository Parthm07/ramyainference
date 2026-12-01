#pragma once

#include <cstddef>
#include <cstdint>

namespace winfer::vk {

// Zero-SDK C-ABI subset of Khronos Vulkan 1.0/1.1 definitions (Win64 / LLP64).
#if defined(_WIN32)
#define WINFER_VKAPI __stdcall
#else
#define WINFER_VKAPI
#endif

using VkBool32 = uint32_t;
using VkFlags = uint32_t;
using VkDeviceSize = uint64_t;
using VkResult = int32_t;

using VkInstanceCreateFlags = VkFlags;
using VkDeviceQueueCreateFlags = VkFlags;
using VkDeviceCreateFlags = VkFlags;
using VkBufferCreateFlags = VkFlags;
using VkBufferUsageFlags = VkFlags;
using VkMemoryPropertyFlags = VkFlags;
using VkMemoryHeapFlags = VkFlags;
using VkQueueFlags = VkFlags;
using VkShaderStageFlags = VkFlags;
using VkShaderModuleCreateFlags = VkFlags;
using VkPipelineShaderStageCreateFlags = VkFlags;
using VkPipelineCreateFlags = VkFlags;
using VkPipelineLayoutCreateFlags = VkFlags;
using VkDescriptorSetLayoutCreateFlags = VkFlags;
using VkDescriptorPoolCreateFlags = VkFlags;
using VkCommandPoolCreateFlags = VkFlags;
using VkCommandBufferUsageFlags = VkFlags;
using VkFenceCreateFlags = VkFlags;
using VkPipelineStageFlags = VkFlags;
using VkAccessFlags = VkFlags;
using VkSampleCountFlags = VkFlags;

constexpr VkResult VK_SUCCESS = 0;
constexpr VkResult VK_NOT_READY = 1;
constexpr VkResult VK_TIMEOUT = 2;
constexpr VkDeviceSize VK_WHOLE_SIZE = ~0ull;
constexpr uint32_t VK_MAX_PHYSICAL_DEVICE_NAME_SIZE = 256u;
constexpr uint32_t VK_UUID_SIZE = 16u;
constexpr uint32_t VK_MAX_MEMORY_TYPES = 32u;
constexpr uint32_t VK_MAX_MEMORY_HEAPS = 16u;
constexpr uint32_t VK_API_VERSION_1_0 = (0u << 29) | (1u << 22) | (0u << 12) | 0u;
constexpr uint32_t VK_API_VERSION_1_1 = (0u << 29) | (1u << 22) | (1u << 12) | 0u;

struct VkInstance_T;
struct VkPhysicalDevice_T;
struct VkDevice_T;
struct VkQueue_T;
struct VkCommandBuffer_T;

using VkInstance = VkInstance_T*;
using VkPhysicalDevice = VkPhysicalDevice_T*;
using VkDevice = VkDevice_T*;
using VkQueue = VkQueue_T*;
using VkCommandBuffer = VkCommandBuffer_T*;

using VkDeviceMemory = uint64_t;
using VkCommandPool = uint64_t;
using VkBuffer = uint64_t;
using VkShaderModule = uint64_t;
using VkDescriptorSetLayout = uint64_t;
using VkPipelineLayout = uint64_t;
using VkPipelineCache = uint64_t;
using VkPipeline = uint64_t;
using VkDescriptorPool = uint64_t;
using VkDescriptorSet = uint64_t;
using VkFence = uint64_t;
using VkSemaphore = uint64_t;
using VkSampler = uint64_t;
using VkBufferView = uint64_t;

enum VkStructureType : uint32_t {
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46,
};

enum VkPhysicalDeviceType : uint32_t {
    VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
    VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
    VK_PHYSICAL_DEVICE_TYPE_CPU = 4,
};

enum VkDescriptorType : uint32_t {
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7,
};

enum VkCommandBufferLevel : uint32_t {
    VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0,
};

enum VkSharingMode : uint32_t {
    VK_SHARING_MODE_EXCLUSIVE = 0,
};

enum VkPipelineBindPoint : uint32_t {
    VK_PIPELINE_BIND_POINT_COMPUTE = 1,
};

constexpr VkQueueFlags VK_QUEUE_COMPUTE_BIT = 0x00000002u;
constexpr VkQueueFlags VK_QUEUE_TRANSFER_BIT = 0x00000004u;
constexpr VkBufferUsageFlags VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x00000001u;
constexpr VkBufferUsageFlags VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x00000002u;
constexpr VkBufferUsageFlags VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x00000020u;
constexpr VkMemoryPropertyFlags VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x00000001u;
constexpr VkMemoryPropertyFlags VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x00000002u;
constexpr VkMemoryPropertyFlags VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x00000004u;
constexpr VkMemoryPropertyFlags VK_MEMORY_PROPERTY_HOST_CACHED_BIT = 0x00000008u;
constexpr VkMemoryHeapFlags VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 0x00000001u;
constexpr VkShaderStageFlags VK_SHADER_STAGE_COMPUTE_BIT = 0x00000020u;
constexpr VkCommandPoolCreateFlags VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 0x00000002u;
constexpr VkCommandBufferUsageFlags VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x00000001u;
constexpr VkDescriptorPoolCreateFlags VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT = 0x00000001u;
constexpr VkPipelineStageFlags VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x00000800u;
constexpr VkPipelineStageFlags VK_PIPELINE_STAGE_ALL_COMMANDS_BIT = 0x00010000u;
constexpr VkAccessFlags VK_ACCESS_SHADER_READ_BIT = 0x00000020u;
constexpr VkAccessFlags VK_ACCESS_SHADER_WRITE_BIT = 0x00000040u;
constexpr VkAccessFlags VK_ACCESS_HOST_READ_BIT = 0x00002000u;

struct VkExtent3D { uint32_t width, height, depth; };
struct VkSpecializationInfo;
struct VkPhysicalDeviceFeatures;
struct VkDescriptorImageInfo;
struct VkCommandBufferInheritanceInfo;

struct VkApplicationInfo {
    VkStructureType sType;
    const void*     pNext;
    const char*     pApplicationName;
    uint32_t        applicationVersion;
    const char*     pEngineName;
    uint32_t        engineVersion;
    uint32_t        apiVersion;
};

struct VkInstanceCreateInfo {
    VkStructureType         sType;
    const void*             pNext;
    VkInstanceCreateFlags   flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t                enabledLayerCount;
    const char* const*      ppEnabledLayerNames;
    uint32_t                enabledExtensionCount;
    const char* const*      ppEnabledExtensionNames;
};

struct VkPhysicalDeviceLimits {
    uint32_t           maxImageDimension1D;
    uint32_t           maxImageDimension2D;
    uint32_t           maxImageDimension3D;
    uint32_t           maxImageDimensionCube;
    uint32_t           maxImageArrayLayers;
    uint32_t           maxTexelBufferElements;
    uint32_t           maxUniformBufferRange;
    uint32_t           maxStorageBufferRange;
    uint32_t           maxPushConstantsSize;
    uint32_t           maxMemoryAllocationCount;
    uint32_t           maxSamplerAllocationCount;
    VkDeviceSize       bufferImageGranularity;
    VkDeviceSize       sparseAddressSpaceSize;
    uint32_t           maxBoundDescriptorSets;
    uint32_t           maxPerStageDescriptorSamplers;
    uint32_t           maxPerStageDescriptorUniformBuffers;
    uint32_t           maxPerStageDescriptorStorageBuffers;
    uint32_t           maxPerStageDescriptorSampledImages;
    uint32_t           maxPerStageDescriptorStorageImages;
    uint32_t           maxPerStageDescriptorInputAttachments;
    uint32_t           maxPerStageResources;
    uint32_t           maxDescriptorSetSamplers;
    uint32_t           maxDescriptorSetUniformBuffers;
    uint32_t           maxDescriptorSetUniformBuffersDynamic;
    uint32_t           maxDescriptorSetStorageBuffers;
    uint32_t           maxDescriptorSetStorageBuffersDynamic;
    uint32_t           maxDescriptorSetSampledImages;
    uint32_t           maxDescriptorSetStorageImages;
    uint32_t           maxDescriptorSetInputAttachments;
    uint32_t           maxVertexInputAttributes;
    uint32_t           maxVertexInputBindings;
    uint32_t           maxVertexInputAttributeOffset;
    uint32_t           maxVertexInputBindingStride;
    uint32_t           maxVertexOutputComponents;
    uint32_t           maxTessellationGenerationLevel;
    uint32_t           maxTessellationPatchSize;
    uint32_t           maxTessellationControlPerVertexInputComponents;
    uint32_t           maxTessellationControlPerVertexOutputComponents;
    uint32_t           maxTessellationControlPerPatchOutputComponents;
    uint32_t           maxTessellationControlTotalOutputComponents;
    uint32_t           maxTessellationEvaluationInputComponents;
    uint32_t           maxTessellationEvaluationOutputComponents;
    uint32_t           maxGeometryShaderInvocations;
    uint32_t           maxGeometryInputComponents;
    uint32_t           maxGeometryOutputComponents;
    uint32_t           maxGeometryOutputVertices;
    uint32_t           maxGeometryTotalOutputComponents;
    uint32_t           maxFragmentInputComponents;
    uint32_t           maxFragmentOutputAttachments;
    uint32_t           maxFragmentDualSrcAttachments;
    uint32_t           maxFragmentCombinedOutputResources;
    uint32_t           maxComputeSharedMemorySize;
    uint32_t           maxComputeWorkGroupCount[3];
    uint32_t           maxComputeWorkGroupInvocations;
    uint32_t           maxComputeWorkGroupSize[3];
    uint32_t           subPixelPrecisionBits;
    uint32_t           subTexelPrecisionBits;
    uint32_t           mipmapPrecisionBits;
    uint32_t           maxDrawIndexedIndexValue;
    uint32_t           maxDrawIndirectCount;
    float              maxSamplerLodBias;
    float              maxSamplerAnisotropy;
    uint32_t           maxViewports;
    uint32_t           maxViewportDimensions[2];
    float              viewportBoundsRange[2];
    uint32_t           viewportSubPixelBits;
    size_t             minMemoryMapAlignment;
    VkDeviceSize       minTexelBufferOffsetAlignment;
    VkDeviceSize       minUniformBufferOffsetAlignment;
    VkDeviceSize       minStorageBufferOffsetAlignment;
    int32_t            minTexelOffset;
    uint32_t           maxTexelOffset;
    int32_t            minTexelGatherOffset;
    uint32_t           maxTexelGatherOffset;
    float              minInterpolationOffset;
    float              maxInterpolationOffset;
    uint32_t           subPixelInterpolationOffsetBits;
    uint32_t           maxFramebufferWidth;
    uint32_t           maxFramebufferHeight;
    uint32_t           maxFramebufferLayers;
    VkSampleCountFlags framebufferColorSampleCounts;
    VkSampleCountFlags framebufferDepthSampleCounts;
    VkSampleCountFlags framebufferStencilSampleCounts;
    VkSampleCountFlags framebufferNoAttachmentsSampleCounts;
    uint32_t           maxColorAttachments;
    VkSampleCountFlags sampledImageColorSampleCounts;
    VkSampleCountFlags sampledImageIntegerSampleCounts;
    VkSampleCountFlags sampledImageDepthSampleCounts;
    VkSampleCountFlags sampledImageStencilSampleCounts;
    VkSampleCountFlags storageImageSampleCounts;
    uint32_t           maxSampleMaskWords;
    VkBool32           timestampComputeAndGraphics;
    float              timestampPeriod;
    uint32_t           maxClipDistances;
    uint32_t           maxCullDistances;
    uint32_t           maxCombinedClipAndCullDistances;
    uint32_t           discreteQueuePriorities;
    float              pointSizeRange[2];
    float              lineWidthRange[2];
    float              pointSizeGranularity;
    float              lineWidthGranularity;
    VkBool32           strictLines;
    VkBool32           standardSampleLocations;
    VkDeviceSize       optimalBufferCopyOffsetAlignment;
    VkDeviceSize       optimalBufferCopyRowPitchAlignment;
    VkDeviceSize       nonCoherentAtomSize;
};

struct VkPhysicalDeviceSparseProperties {
    VkBool32 residencyStandard2DBlockShape;
    VkBool32 residencyStandard2DMultisampleBlockShape;
    VkBool32 residencyStandard3DBlockShape;
    VkBool32 residencyAlignedMipSize;
    VkBool32 residencyNonResidentStrict;
};

struct VkPhysicalDeviceProperties {
    uint32_t                         apiVersion;
    uint32_t                         driverVersion;
    uint32_t                         vendorID;
    uint32_t                         deviceID;
    VkPhysicalDeviceType             deviceType;
    char                             deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint8_t                          pipelineCacheUUID[VK_UUID_SIZE];
    VkPhysicalDeviceLimits           limits;
    VkPhysicalDeviceSparseProperties sparseProperties;
};

struct VkMemoryType {
    VkMemoryPropertyFlags propertyFlags;
    uint32_t              heapIndex;
};

struct VkMemoryHeap {
    VkDeviceSize      size;
    VkMemoryHeapFlags flags;
};

struct VkPhysicalDeviceMemoryProperties {
    uint32_t     memoryTypeCount;
    VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES];
    uint32_t     memoryHeapCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
};

struct VkQueueFamilyProperties {
    VkQueueFlags queueFlags;
    uint32_t     queueCount;
    uint32_t     timestampValidBits;
    VkExtent3D   minImageTransferGranularity;
};

struct VkDeviceQueueCreateInfo {
    VkStructureType          sType;
    const void*              pNext;
    VkDeviceQueueCreateFlags flags;
    uint32_t                 queueFamilyIndex;
    uint32_t                 queueCount;
    const float*             pQueuePriorities;
};

struct VkDeviceCreateInfo {
    VkStructureType                 sType;
    const void*                     pNext;
    VkDeviceCreateFlags             flags;
    uint32_t                        queueCreateInfoCount;
    const VkDeviceQueueCreateInfo*  pQueueCreateInfos;
    uint32_t                        enabledLayerCount;
    const char* const*              ppEnabledLayerNames;
    uint32_t                        enabledExtensionCount;
    const char* const*              ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures* pEnabledFeatures;
};

struct VkBufferCreateInfo {
    VkStructureType     sType;
    const void*         pNext;
    VkBufferCreateFlags flags;
    VkDeviceSize        size;
    VkBufferUsageFlags  usage;
    VkSharingMode       sharingMode;
    uint32_t            queueFamilyIndexCount;
    const uint32_t*     pQueueFamilyIndices;
};

struct VkMemoryRequirements {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t     memoryTypeBits;
};

struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkDeviceSize    allocationSize;
    uint32_t        memoryTypeIndex;
};

struct VkShaderModuleCreateInfo {
    VkStructureType           sType;
    const void*               pNext;
    VkShaderModuleCreateFlags flags;
    size_t                    codeSize;
    const uint32_t*           pCode;
};

struct VkDescriptorSetLayoutBinding {
    uint32_t           binding;
    VkDescriptorType   descriptorType;
    uint32_t           descriptorCount;
    VkShaderStageFlags stageFlags;
    const VkSampler*   pImmutableSamplers;
};

struct VkDescriptorSetLayoutCreateInfo {
    VkStructureType                     sType;
    const void*                         pNext;
    VkDescriptorSetLayoutCreateFlags    flags;
    uint32_t                            bindingCount;
    const VkDescriptorSetLayoutBinding* pBindings;
};

struct VkPushConstantRange {
    VkShaderStageFlags stageFlags;
    uint32_t           offset;
    uint32_t           size;
};

struct VkPipelineLayoutCreateInfo {
    VkStructureType              sType;
    const void*                  pNext;
    VkPipelineLayoutCreateFlags  flags;
    uint32_t                     setLayoutCount;
    const VkDescriptorSetLayout* pSetLayouts;
    uint32_t                     pushConstantRangeCount;
    const VkPushConstantRange*   pPushConstantRanges;
};

struct VkPipelineShaderStageCreateInfo {
    VkStructureType                  sType;
    const void*                      pNext;
    VkPipelineShaderStageCreateFlags flags;
    VkShaderStageFlags               stage;
    VkShaderModule                   module;
    const char*                      pName;
    const VkSpecializationInfo*      pSpecializationInfo;
};

struct VkComputePipelineCreateInfo {
    VkStructureType                 sType;
    const void*                     pNext;
    VkPipelineCreateFlags           flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout                layout;
    VkPipeline                      basePipelineHandle;
    int32_t                         basePipelineIndex;
};

struct VkDescriptorPoolSize {
    VkDescriptorType type;
    uint32_t         descriptorCount;
};

struct VkDescriptorPoolCreateInfo {
    VkStructureType             sType;
    const void*                 pNext;
    VkDescriptorPoolCreateFlags flags;
    uint32_t                    maxSets;
    uint32_t                    poolSizeCount;
    const VkDescriptorPoolSize* pPoolSizes;
};

struct VkDescriptorSetAllocateInfo {
    VkStructureType              sType;
    const void*                  pNext;
    VkDescriptorPool             descriptorPool;
    uint32_t                     descriptorSetCount;
    const VkDescriptorSetLayout* pSetLayouts;
};

struct VkDescriptorBufferInfo {
    VkBuffer     buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
};

struct VkWriteDescriptorSet {
    VkStructureType              sType;
    const void*                  pNext;
    VkDescriptorSet              dstSet;
    uint32_t                     dstBinding;
    uint32_t                     dstArrayElement;
    uint32_t                     descriptorCount;
    VkDescriptorType             descriptorType;
    const VkDescriptorImageInfo* pImageInfo;
    const VkDescriptorBufferInfo* pBufferInfo;
    const VkBufferView*          pTexelBufferView;
};

struct VkCommandPoolCreateInfo {
    VkStructureType          sType;
    const void*              pNext;
    VkCommandPoolCreateFlags flags;
    uint32_t                 queueFamilyIndex;
};

struct VkCommandBufferAllocateInfo {
    VkStructureType      sType;
    const void*          pNext;
    VkCommandPool        commandPool;
    VkCommandBufferLevel level;
    uint32_t             commandBufferCount;
};

struct VkCommandBufferBeginInfo {
    VkStructureType                       sType;
    const void*                           pNext;
    VkCommandBufferUsageFlags             flags;
    const VkCommandBufferInheritanceInfo* pInheritanceInfo;
};

struct VkFenceCreateInfo {
    VkStructureType    sType;
    const void*        pNext;
    VkFenceCreateFlags flags;
};

struct VkSubmitInfo {
    VkStructureType             sType;
    const void*                 pNext;
    uint32_t                    waitSemaphoreCount;
    const VkSemaphore*          pWaitSemaphores;
    const VkPipelineStageFlags* pWaitDstStageMask;
    uint32_t                    commandBufferCount;
    const VkCommandBuffer*      pCommandBuffers;
    uint32_t                    signalSemaphoreCount;
    const VkSemaphore*          pSignalSemaphores;
};

struct VkBufferCopy {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
};

struct VkMemoryBarrier {
    VkStructureType sType;
    const void*     pNext;
    VkAccessFlags   srcAccessMask;
    VkAccessFlags   dstAccessMask;
};

using PFN_vkVoidFunction = void(WINFER_VKAPI*)();
using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction(WINFER_VKAPI*)(VkInstance, const char*);
using PFN_vkGetDeviceProcAddr = PFN_vkVoidFunction(WINFER_VKAPI*)(VkDevice, const char*);
using PFN_vkCreateInstance = VkResult(WINFER_VKAPI*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using PFN_vkDestroyInstance = void(WINFER_VKAPI*)(VkInstance, const void*);
using PFN_vkEnumeratePhysicalDevices = VkResult(WINFER_VKAPI*)(VkInstance, uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties = void(WINFER_VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
using PFN_vkGetPhysicalDeviceMemoryProperties = void(WINFER_VKAPI*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void(WINFER_VKAPI*)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
using PFN_vkCreateDevice = VkResult(WINFER_VKAPI*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
using PFN_vkDestroyDevice = void(WINFER_VKAPI*)(VkDevice, const void*);
using PFN_vkGetDeviceQueue = void(WINFER_VKAPI*)(VkDevice, uint32_t, uint32_t, VkQueue*);
using PFN_vkCreateBuffer = VkResult(WINFER_VKAPI*)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
using PFN_vkDestroyBuffer = void(WINFER_VKAPI*)(VkDevice, VkBuffer, const void*);
using PFN_vkGetBufferMemoryRequirements = void(WINFER_VKAPI*)(VkDevice, VkBuffer, VkMemoryRequirements*);
using PFN_vkAllocateMemory = VkResult(WINFER_VKAPI*)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
using PFN_vkFreeMemory = void(WINFER_VKAPI*)(VkDevice, VkDeviceMemory, const void*);
using PFN_vkBindBufferMemory = VkResult(WINFER_VKAPI*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
using PFN_vkMapMemory = VkResult(WINFER_VKAPI*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
using PFN_vkUnmapMemory = void(WINFER_VKAPI*)(VkDevice, VkDeviceMemory);
using PFN_vkCreateShaderModule = VkResult(WINFER_VKAPI*)(VkDevice, const VkShaderModuleCreateInfo*, const void*, VkShaderModule*);
using PFN_vkDestroyShaderModule = void(WINFER_VKAPI*)(VkDevice, VkShaderModule, const void*);
using PFN_vkCreateDescriptorSetLayout = VkResult(WINFER_VKAPI*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const void*, VkDescriptorSetLayout*);
using PFN_vkDestroyDescriptorSetLayout = void(WINFER_VKAPI*)(VkDevice, VkDescriptorSetLayout, const void*);
using PFN_vkCreatePipelineLayout = VkResult(WINFER_VKAPI*)(VkDevice, const VkPipelineLayoutCreateInfo*, const void*, VkPipelineLayout*);
using PFN_vkDestroyPipelineLayout = void(WINFER_VKAPI*)(VkDevice, VkPipelineLayout, const void*);
using PFN_vkCreateComputePipelines = VkResult(WINFER_VKAPI*)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo*, const void*, VkPipeline*);
using PFN_vkDestroyPipeline = void(WINFER_VKAPI*)(VkDevice, VkPipeline, const void*);
using PFN_vkCreateDescriptorPool = VkResult(WINFER_VKAPI*)(VkDevice, const VkDescriptorPoolCreateInfo*, const void*, VkDescriptorPool*);
using PFN_vkDestroyDescriptorPool = void(WINFER_VKAPI*)(VkDevice, VkDescriptorPool, const void*);
using PFN_vkAllocateDescriptorSets = VkResult(WINFER_VKAPI*)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
using PFN_vkUpdateDescriptorSets = void(WINFER_VKAPI*)(VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const void*);
using PFN_vkCreateCommandPool = VkResult(WINFER_VKAPI*)(VkDevice, const VkCommandPoolCreateInfo*, const void*, VkCommandPool*);
using PFN_vkDestroyCommandPool = void(WINFER_VKAPI*)(VkDevice, VkCommandPool, const void*);
using PFN_vkAllocateCommandBuffers = VkResult(WINFER_VKAPI*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
using PFN_vkBeginCommandBuffer = VkResult(WINFER_VKAPI*)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
using PFN_vkEndCommandBuffer = VkResult(WINFER_VKAPI*)(VkCommandBuffer);
using PFN_vkResetCommandBuffer = VkResult(WINFER_VKAPI*)(VkCommandBuffer, VkFlags);
using PFN_vkCmdBindPipeline = void(WINFER_VKAPI*)(VkCommandBuffer, VkPipelineBindPoint, VkPipeline);
using PFN_vkCmdBindDescriptorSets = void(WINFER_VKAPI*)(VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet*, uint32_t, const uint32_t*);
using PFN_vkCmdPushConstants = void(WINFER_VKAPI*)(VkCommandBuffer, VkPipelineLayout, VkShaderStageFlags, uint32_t, uint32_t, const void*);
using PFN_vkCmdDispatch = void(WINFER_VKAPI*)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);
using PFN_vkCmdCopyBuffer = void(WINFER_VKAPI*)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*);
using PFN_vkCmdPipelineBarrier = void(WINFER_VKAPI*)(VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkFlags, uint32_t, const VkMemoryBarrier*, uint32_t, const void*, uint32_t, const void*);
using PFN_vkCreateFence = VkResult(WINFER_VKAPI*)(VkDevice, const VkFenceCreateInfo*, const void*, VkFence*);
using PFN_vkDestroyFence = void(WINFER_VKAPI*)(VkDevice, VkFence, const void*);
using PFN_vkResetFences = VkResult(WINFER_VKAPI*)(VkDevice, uint32_t, const VkFence*);
using PFN_vkWaitForFences = VkResult(WINFER_VKAPI*)(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t);
using PFN_vkQueueSubmit = VkResult(WINFER_VKAPI*)(VkQueue, uint32_t, const VkSubmitInfo*, VkFence);

} // namespace winfer::vk
