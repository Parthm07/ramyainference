#include "gpu_vk/vk_backend.hpp"
#include "gpu_cuda/cuda_backend.hpp"
#include "gpu_vk/spirv_emit.hpp"
#include "core/packed_format.hpp"
#include "core/thread_pool.hpp"
#include "jit_x86/jit_kernels.hpp"
#include "kernels/ref_kernels.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "platform/os.hpp"
#ifndef _WIN32
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace winfer::vk {

namespace {

constexpr VkPipelineStageFlags kStageTransferBit = 0x00001000u;
constexpr VkPipelineStageFlags kStageHostBit     = 0x00004000u;
constexpr VkAccessFlags kAccessTransferReadBit   = 0x00000800u;
constexpr VkAccessFlags kAccessTransferWriteBit  = 0x00001000u;
constexpr uint64_t kFenceTimeoutNs               = 30000000000ull; // 30 s

std::string vk_err(const char* op, VkResult r) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "vulkan: %s failed (VkResult=%d)", op, static_cast<int>(r));
    return std::string(buf);
}

int score_device(const VkPhysicalDeviceProperties& p, const VkPhysicalDeviceMemoryProperties& mp) {
    int base = 0;
    switch (p.deviceType) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:   base = 10000; break;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: base = 2000;  break;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:    base = 500;   break;
    case VK_PHYSICAL_DEVICE_TYPE_OTHER:          base = 200;   break;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:            base = 50;    break;
    }
    uint64_t local_mb = 0;
    for (uint32_t i = 0; i < mp.memoryHeapCount && i < VK_MAX_MEMORY_HEAPS; ++i) {
        if ((mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            local_mb = (std::max)(local_mb, mp.memoryHeaps[i].size >> 20);
        }
    }
    int mem_bonus = static_cast<int>((std::min)(local_mb / 64ull, 500ull));
    return base + mem_bonus;
}

uint64_t largest_device_local_mb(const VkPhysicalDeviceMemoryProperties& mp) {
    uint64_t best = 0;
    for (uint32_t i = 0; i < mp.memoryHeapCount && i < VK_MAX_MEMORY_HEAPS; ++i) {
        if ((mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            best = (std::max)(best, mp.memoryHeaps[i].size >> 20);
        }
    }
    return best;
}

} // namespace

GpuVkBackend::GpuVkBackend() = default;

GpuVkBackend::~GpuVkBackend() {
    shutdown();
}

bool GpuVkBackend::load_vulkan_procs() {
    auto mod = reinterpret_cast<HMODULE>(dll_);
    if (!mod) return false;

#ifdef _WIN32
    vkGetInstanceProcAddr_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        reinterpret_cast<void*>(GetProcAddress(mod, "vkGetInstanceProcAddr")));
#else
    vkGetInstanceProcAddr_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(mod, "vkGetInstanceProcAddr"));
#endif
    if (!vkGetInstanceProcAddr_) return false;

    vkCreateInstance_ = reinterpret_cast<PFN_vkCreateInstance>(
        reinterpret_cast<void*>(vkGetInstanceProcAddr_(nullptr, "vkCreateInstance")));
    return vkCreateInstance_ != nullptr;
}

int32_t GpuVkBackend::find_memory_type(uint32_t type_bits,
                                       VkMemoryPropertyFlags req,
                                       VkMemoryPropertyFlags opt) const {
    int32_t fallback = -1;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount && i < VK_MAX_MEMORY_TYPES; ++i) {
        if ((type_bits & (1u << i)) == 0) continue;
        const VkMemoryPropertyFlags pf = mem_props_.memoryTypes[i].propertyFlags;
        if ((pf & req) != req) continue;
        if ((pf & opt) == opt) return static_cast<int32_t>(i);
        if (fallback < 0) fallback = static_cast<int32_t>(i);
    }
    return fallback;
}

Result<void> GpuVkBackend::init() {
    std::lock_guard<std::mutex> lk(mu_);
    if (ready_) return Result<void>();

    // NVIDIA: prefer the CUDA backend (Auto or forced); fall back to Vulkan only in Auto.
    if (mode_ == GpuMode::Auto || mode_ == GpuMode::Cuda) {
        auto cb = std::make_unique<cuda::CudaBackend>();
        auto cr = cb->init();
        if (cr) {
            const auto& ci = cb->info();
            info_ = VkDeviceInfo{};
            info_.device_name = cb->describe();
            info_.vendor_id = 0x10DE;
            info_.is_discrete = !ci.integrated;
            info_.is_uma = ci.integrated;
            info_.device_local_mb = ci.vram_bytes >> 20;
            cuda_ = std::move(cb);
            ready_ = true;
            return Result<void>();
        }
        if (mode_ == GpuMode::Cuda) return cr;
    }

#ifdef _WIN32
    HMODULE mod = LoadLibraryW(L"vulkan-1.dll");
    if (!mod) {
        return fail("vulkan: vulkan-1.dll not found on system");
    }
#else
    HMODULE mod = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!mod) mod = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!mod) {
        return fail("vulkan: libvulkan.so.1 not found on system");
    }
#endif
    dll_ = mod;
    if (!load_vulkan_procs()) {
        shutdown();
        return fail("vulkan: vkGetInstanceProcAddr / vkCreateInstance missing");
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "ramyainference";
    app.applicationVersion = 1;
    app.pEngineName = "ramyainfer";
    app.engineVersion = 1;
    app.apiVersion = VK_API_VERSION_1_0;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    if (VkResult r = vkCreateInstance_(&ici, nullptr, &instance_); r != VK_SUCCESS || !instance_) {
        shutdown();
        return fail(vk_err("vkCreateInstance", r));
    }

    auto load_inst = [&](const char* name) -> PFN_vkVoidFunction {
        return vkGetInstanceProcAddr_(instance_, name);
    };
    vkDestroyInstance_ = reinterpret_cast<PFN_vkDestroyInstance>(load_inst("vkDestroyInstance"));
    vkEnumeratePhysicalDevices_ = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(load_inst("vkEnumeratePhysicalDevices"));
    vkGetPhysicalDeviceProperties_ = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(load_inst("vkGetPhysicalDeviceProperties"));
    vkGetPhysicalDeviceMemoryProperties_ = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(load_inst("vkGetPhysicalDeviceMemoryProperties"));
    vkGetPhysicalDeviceQueueFamilyProperties_ = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(load_inst("vkGetPhysicalDeviceQueueFamilyProperties"));
    vkCreateDevice_ = reinterpret_cast<PFN_vkCreateDevice>(load_inst("vkCreateDevice"));
    vkGetDeviceProcAddr_ = reinterpret_cast<PFN_vkGetDeviceProcAddr>(load_inst("vkGetDeviceProcAddr"));

    if (!vkDestroyInstance_ || !vkEnumeratePhysicalDevices_ || !vkGetPhysicalDeviceProperties_ ||
        !vkGetPhysicalDeviceMemoryProperties_ || !vkGetPhysicalDeviceQueueFamilyProperties_ ||
        !vkCreateDevice_ || !vkGetDeviceProcAddr_) {
        shutdown();
        return fail("vulkan: incomplete instance proc table");
    }

    uint32_t dev_count = 0;
    if (VkResult r = vkEnumeratePhysicalDevices_(instance_, &dev_count, nullptr);
        r != VK_SUCCESS || dev_count == 0) {
        shutdown();
        return fail("vulkan: no physical GPU devices enumerated");
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    if (VkResult r = vkEnumeratePhysicalDevices_(instance_, &dev_count, devs.data());
        r != VK_SUCCESS || dev_count == 0) {
        shutdown();
        return fail(vk_err("vkEnumeratePhysicalDevices", r));
    }

    int best_score = -1;
    uint32_t best_qf = 0;
    VkPhysicalDeviceProperties best_props{};
    VkPhysicalDeviceMemoryProperties best_mp{};

    for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceProperties props{};
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceProperties_(pd, &props);
        vkGetPhysicalDeviceMemoryProperties_(pd, &mp);

        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties_(pd, &qf_count, nullptr);
        if (qf_count == 0) continue;
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties_(pd, &qf_count, qfs.data());

        // Prefer dedicated compute queue or general compute+transfer queue
        int chosen_qf = -1;
        for (uint32_t qi = 0; qi < qf_count; ++qi) {
            if ((qfs[qi].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0 && qfs[qi].queueCount > 0) {
                chosen_qf = static_cast<int>(qi);
                break;
            }
        }
        if (chosen_qf < 0) continue;

        const int s = score_device(props, mp);
        if (s > best_score) {
            best_score = s;
            phys_dev_ = pd;
            best_qf = static_cast<uint32_t>(chosen_qf);
            best_props = props;
            best_mp = mp;
        }
    }

    if (!phys_dev_) {
        shutdown();
        return fail("vulkan: no compute-capable physical device found");
    }

    mem_props_ = best_mp;
    info_.device_name = best_props.deviceName;
    info_.vendor_id = best_props.vendorID;
    info_.device_id = best_props.deviceID;
    info_.api_version = best_props.apiVersion;
    info_.driver_version = best_props.driverVersion;
    info_.device_type = best_props.deviceType;
    info_.is_discrete = (best_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
    info_.device_local_mb = largest_device_local_mb(best_mp);
    info_.max_storage_mb = best_props.limits.maxStorageBufferRange >> 20;
    info_.compute_queue_family = best_qf;
    info_.subgroup_or_shared_kb = best_props.limits.maxComputeSharedMemorySize >> 10;

    // Detect UMA (heap/type with both DEVICE_LOCAL and HOST_VISIBLE+HOST_COHERENT)
    info_.is_uma = false;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount && i < VK_MAX_MEMORY_TYPES; ++i) {
        const VkMemoryPropertyFlags pf = mem_props_.memoryTypes[i].propertyFlags;
        constexpr VkMemoryPropertyFlags kUmaFlags =
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if ((pf & kUmaFlags) == kUmaFlags) {
            info_.is_uma = true;
            break;
        }
    }

    // Keep chunk allocations cleanly below WDDM single-allocation caps.
    const uint64_t limit_bytes = best_props.limits.maxStorageBufferRange > 0
        ? static_cast<uint64_t>(best_props.limits.maxStorageBufferRange)
        : (128ull * 1024 * 1024);
    max_chunk_bytes_ = (std::min<uint64_t>)(64ull * 1024 * 1024, (std::max<uint64_t>)(4ull * 1024 * 1024, limit_bytes));
    const uint64_t quarter_vram = (info_.device_local_mb > 0)
        ? (info_.device_local_mb * 1024ull * 1024ull / 4ull)
        : (128ull * 1024 * 1024);
    max_w_cache_bytes_ = (std::min<uint64_t>)(256ull * 1024 * 1024, (std::max<uint64_t>)(64ull * 1024 * 1024, quarter_vram));

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo dqci{};
    dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    dqci.queueFamilyIndex = best_qf;
    dqci.queueCount = 1;
    dqci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;

    if (VkResult r = vkCreateDevice_(phys_dev_, &dci, nullptr, &device_); r != VK_SUCCESS || !device_) {
        shutdown();
        return fail(vk_err("vkCreateDevice", r));
    }

    auto load_dev = [&](const char* name) -> PFN_vkVoidFunction {
        return vkGetDeviceProcAddr_(device_, name);
    };
    vkDestroyDevice_ = reinterpret_cast<PFN_vkDestroyDevice>(load_dev("vkDestroyDevice"));
    vkGetDeviceQueue_ = reinterpret_cast<PFN_vkGetDeviceQueue>(load_dev("vkGetDeviceQueue"));
    vkCreateBuffer_ = reinterpret_cast<PFN_vkCreateBuffer>(load_dev("vkCreateBuffer"));
    vkDestroyBuffer_ = reinterpret_cast<PFN_vkDestroyBuffer>(load_dev("vkDestroyBuffer"));
    vkGetBufferMemoryRequirements_ = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(load_dev("vkGetBufferMemoryRequirements"));
    vkAllocateMemory_ = reinterpret_cast<PFN_vkAllocateMemory>(load_dev("vkAllocateMemory"));
    vkFreeMemory_ = reinterpret_cast<PFN_vkFreeMemory>(load_dev("vkFreeMemory"));
    vkBindBufferMemory_ = reinterpret_cast<PFN_vkBindBufferMemory>(load_dev("vkBindBufferMemory"));
    vkMapMemory_ = reinterpret_cast<PFN_vkMapMemory>(load_dev("vkMapMemory"));
    vkUnmapMemory_ = reinterpret_cast<PFN_vkUnmapMemory>(load_dev("vkUnmapMemory"));
    vkCreateShaderModule_ = reinterpret_cast<PFN_vkCreateShaderModule>(load_dev("vkCreateShaderModule"));
    vkDestroyShaderModule_ = reinterpret_cast<PFN_vkDestroyShaderModule>(load_dev("vkDestroyShaderModule"));
    vkCreateDescriptorSetLayout_ = reinterpret_cast<PFN_vkCreateDescriptorSetLayout>(load_dev("vkCreateDescriptorSetLayout"));
    vkDestroyDescriptorSetLayout_ = reinterpret_cast<PFN_vkDestroyDescriptorSetLayout>(load_dev("vkDestroyDescriptorSetLayout"));
    vkCreatePipelineLayout_ = reinterpret_cast<PFN_vkCreatePipelineLayout>(load_dev("vkCreatePipelineLayout"));
    vkDestroyPipelineLayout_ = reinterpret_cast<PFN_vkDestroyPipelineLayout>(load_dev("vkDestroyPipelineLayout"));
    vkCreateComputePipelines_ = reinterpret_cast<PFN_vkCreateComputePipelines>(load_dev("vkCreateComputePipelines"));
    vkDestroyPipeline_ = reinterpret_cast<PFN_vkDestroyPipeline>(load_dev("vkDestroyPipeline"));
    vkCreateDescriptorPool_ = reinterpret_cast<PFN_vkCreateDescriptorPool>(load_dev("vkCreateDescriptorPool"));
    vkDestroyDescriptorPool_ = reinterpret_cast<PFN_vkDestroyDescriptorPool>(load_dev("vkDestroyDescriptorPool"));
    vkAllocateDescriptorSets_ = reinterpret_cast<PFN_vkAllocateDescriptorSets>(load_dev("vkAllocateDescriptorSets"));
    vkUpdateDescriptorSets_ = reinterpret_cast<PFN_vkUpdateDescriptorSets>(load_dev("vkUpdateDescriptorSets"));
    vkCreateCommandPool_ = reinterpret_cast<PFN_vkCreateCommandPool>(load_dev("vkCreateCommandPool"));
    vkDestroyCommandPool_ = reinterpret_cast<PFN_vkDestroyCommandPool>(load_dev("vkDestroyCommandPool"));
    vkAllocateCommandBuffers_ = reinterpret_cast<PFN_vkAllocateCommandBuffers>(load_dev("vkAllocateCommandBuffers"));
    vkBeginCommandBuffer_ = reinterpret_cast<PFN_vkBeginCommandBuffer>(load_dev("vkBeginCommandBuffer"));
    vkEndCommandBuffer_ = reinterpret_cast<PFN_vkEndCommandBuffer>(load_dev("vkEndCommandBuffer"));
    vkResetCommandBuffer_ = reinterpret_cast<PFN_vkResetCommandBuffer>(load_dev("vkResetCommandBuffer"));
    vkCmdBindPipeline_ = reinterpret_cast<PFN_vkCmdBindPipeline>(load_dev("vkCmdBindPipeline"));
    vkCmdBindDescriptorSets_ = reinterpret_cast<PFN_vkCmdBindDescriptorSets>(load_dev("vkCmdBindDescriptorSets"));
    vkCmdPushConstants_ = reinterpret_cast<PFN_vkCmdPushConstants>(load_dev("vkCmdPushConstants"));
    vkCmdDispatch_ = reinterpret_cast<PFN_vkCmdDispatch>(load_dev("vkCmdDispatch"));
    vkCmdCopyBuffer_ = reinterpret_cast<PFN_vkCmdCopyBuffer>(load_dev("vkCmdCopyBuffer"));
    vkCmdPipelineBarrier_ = reinterpret_cast<PFN_vkCmdPipelineBarrier>(load_dev("vkCmdPipelineBarrier"));
    vkCreateFence_ = reinterpret_cast<PFN_vkCreateFence>(load_dev("vkCreateFence"));
    vkDestroyFence_ = reinterpret_cast<PFN_vkDestroyFence>(load_dev("vkDestroyFence"));
    vkResetFences_ = reinterpret_cast<PFN_vkResetFences>(load_dev("vkResetFences"));
    vkWaitForFences_ = reinterpret_cast<PFN_vkWaitForFences>(load_dev("vkWaitForFences"));
    vkQueueSubmit_ = reinterpret_cast<PFN_vkQueueSubmit>(load_dev("vkQueueSubmit"));

    if (!vkDestroyDevice_ || !vkGetDeviceQueue_ || !vkCreateBuffer_ || !vkDestroyBuffer_ ||
        !vkGetBufferMemoryRequirements_ || !vkAllocateMemory_ || !vkFreeMemory_ ||
        !vkBindBufferMemory_ || !vkMapMemory_ || !vkUnmapMemory_ ||
        !vkCreateShaderModule_ || !vkDestroyShaderModule_ ||
        !vkCreateDescriptorSetLayout_ || !vkDestroyDescriptorSetLayout_ ||
        !vkCreatePipelineLayout_ || !vkDestroyPipelineLayout_ ||
        !vkCreateComputePipelines_ || !vkDestroyPipeline_ ||
        !vkCreateDescriptorPool_ || !vkDestroyDescriptorPool_ ||
        !vkAllocateDescriptorSets_ || !vkUpdateDescriptorSets_ ||
        !vkCreateCommandPool_ || !vkDestroyCommandPool_ ||
        !vkAllocateCommandBuffers_ || !vkBeginCommandBuffer_ ||
        !vkEndCommandBuffer_ || !vkResetCommandBuffer_ ||
        !vkCmdBindPipeline_ || !vkCmdBindDescriptorSets_ || !vkCmdPushConstants_ ||
        !vkCmdDispatch_ || !vkCmdCopyBuffer_ || !vkCmdPipelineBarrier_ ||
        !vkCreateFence_ || !vkDestroyFence_ || !vkResetFences_ ||
        !vkWaitForFences_ || !vkQueueSubmit_) {
        shutdown();
        return fail("vulkan: incomplete device proc table");
    }

    vkGetDeviceQueue_(device_, best_qf, 0, &queue_);

    // Descriptor set layout: 3 SSBO bindings (0=X, 1=W, 2=Y)
    VkDescriptorSetLayoutBinding bindings[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = 3;
    dsl_ci.pBindings = bindings;
    if (VkResult r = vkCreateDescriptorSetLayout_(device_, &dsl_ci, nullptr, &dsl_); r != VK_SUCCESS) {
        shutdown();
        return fail(vk_err("vkCreateDescriptorSetLayout", r));
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = 12; // uint M, N, K_or_n_kb

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &dsl_;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pcr;
    if (VkResult r = vkCreatePipelineLayout_(device_, &pl_ci, nullptr, &pipe_layout_); r != VK_SUCCESS) {
        shutdown();
        return fail(vk_err("vkCreatePipelineLayout", r));
    }

    auto make_pipeline = [&](const std::vector<uint32_t>& spv, VkShaderModule& out_sm, VkPipeline& out_pipe, const char* tag) -> Result<void> {
        VkShaderModuleCreateInfo sm_ci{};
        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_ci.codeSize = spv.size() * sizeof(uint32_t);
        sm_ci.pCode = spv.data();
        if (VkResult r = vkCreateShaderModule_(device_, &sm_ci, nullptr, &out_sm); r != VK_SUCCESS) {
            return fail(vk_err(tag, r));
        }
        VkComputePipelineCreateInfo cp_ci{};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_ci.stage.module = out_sm;
        cp_ci.stage.pName = "main";
        cp_ci.layout = pipe_layout_;
        if (VkResult r = vkCreateComputePipelines_(device_, 0, 1, &cp_ci, nullptr, &out_pipe); r != VK_SUCCESS) {
            return fail(vk_err(tag, r));
        }
        return Result<void>();
    };

    if (auto r = make_pipeline(build_spv_matmul_f32(16, 16), sm_f32_, pipe_f32_, "pipeline_f32"); !r) {
        shutdown();
        return r;
    }
    if (auto r = make_pipeline(build_spv_matmul_q8_0_panel8(16, 4), sm_q8_, pipe_q8_, "pipeline_q8"); !r) {
        shutdown();
        return r;
    }

    VkDescriptorPoolSize dps{};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 12;
    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = 4;
    dp_ci.poolSizeCount = 1;
    dp_ci.pPoolSizes = &dps;
    if (VkResult r = vkCreateDescriptorPool_(device_, &dp_ci, nullptr, &desc_pool_); r != VK_SUCCESS) {
        shutdown();
        return fail(vk_err("vkCreateDescriptorPool", r));
    }

    VkDescriptorSetAllocateInfo ds_ai{};
    ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_ai.descriptorPool = desc_pool_;
    ds_ai.descriptorSetCount = 1;
    ds_ai.pSetLayouts = &dsl_;
    if (VkResult r = vkAllocateDescriptorSets_(device_, &ds_ai, &desc_set_); r != VK_SUCCESS) {
        shutdown();
        return fail(vk_err("vkAllocateDescriptorSets", r));
    }

    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_ci.queueFamilyIndex = best_qf;
    if (VkResult r = vkCreateCommandPool_(device_, &cp_ci, nullptr, &cmd_pool_); r != VK_SUCCESS) {
        shutdown();
        return fail(vk_err("vkCreateCommandPool", r));
    }

    VkCommandBufferAllocateInfo cb_ai{};
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = cmd_pool_;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 1;
    if (VkResult r = vkAllocateCommandBuffers_(device_, &cb_ai, &cmd_buf_); r != VK_SUCCESS) {
        shutdown();
        return fail(vk_err("vkAllocateCommandBuffers", r));
    }

    VkFenceCreateInfo f_ci{};
    f_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (VkResult r = vkCreateFence_(device_, &f_ci, nullptr, &fence_); r != VK_SUCCESS) {
        shutdown();
        return fail(vk_err("vkCreateFence", r));
    }

    ready_ = true;
    auto_q8_enabled_ = info_.is_discrete; // Default: auto ON for dGPUs; UMA calibrates explicitly
    return Result<void>();
}

void GpuVkBackend::shutdown() {
    ready_ = false;
    auto_q8_enabled_ = false;
    cuda_.reset();

    for (auto& kv : w_cache_) {
        free_buffer(kv.second.dev);
    }
    w_cache_.clear();
    w_fifo_.clear();
    cur_w_cache_bytes_ = 0;

    free_buffer(buf_x_);
    free_buffer(buf_y_);
    free_buffer(buf_w_scratch_);
    free_buffer(buf_stg_);

    if (device_) {
        if (fence_ && vkDestroyFence_) { vkDestroyFence_(device_, fence_, nullptr); fence_ = 0; }
        if (cmd_pool_ && vkDestroyCommandPool_) { vkDestroyCommandPool_(device_, cmd_pool_, nullptr); cmd_pool_ = 0; }
        cmd_buf_ = 0;
        if (desc_pool_ && vkDestroyDescriptorPool_) { vkDestroyDescriptorPool_(device_, desc_pool_, nullptr); desc_pool_ = 0; }
        desc_set_ = 0;
        if (pipe_f32_ && vkDestroyPipeline_) { vkDestroyPipeline_(device_, pipe_f32_, nullptr); pipe_f32_ = 0; }
        if (pipe_q8_ && vkDestroyPipeline_) { vkDestroyPipeline_(device_, pipe_q8_, nullptr); pipe_q8_ = 0; }
        if (sm_f32_ && vkDestroyShaderModule_) { vkDestroyShaderModule_(device_, sm_f32_, nullptr); sm_f32_ = 0; }
        if (sm_q8_ && vkDestroyShaderModule_) { vkDestroyShaderModule_(device_, sm_q8_, nullptr); sm_q8_ = 0; }
        if (pipe_layout_ && vkDestroyPipelineLayout_) { vkDestroyPipelineLayout_(device_, pipe_layout_, nullptr); pipe_layout_ = 0; }
        if (dsl_ && vkDestroyDescriptorSetLayout_) { vkDestroyDescriptorSetLayout_(device_, dsl_, nullptr); dsl_ = 0; }
        if (vkDestroyDevice_) vkDestroyDevice_(device_, nullptr);
        device_ = 0;
    }
    queue_ = 0;
    phys_dev_ = 0;

    if (instance_) {
        if (vkDestroyInstance_) vkDestroyInstance_(instance_, nullptr);
        instance_ = 0;
    }
    if (dll_) {
#ifdef _WIN32
        FreeLibrary(reinterpret_cast<HMODULE>(dll_));
#else
        dlclose(dll_);
#endif
        dll_ = nullptr;
    }
}

Result<GpuVkBackend::BufferSlot> GpuVkBackend::alloc_buffer(VkDeviceSize bytes,
                                                            VkBufferUsageFlags usage,
                                                            VkMemoryPropertyFlags req_mem,
                                                            VkMemoryPropertyFlags opt_mem,
                                                            bool map_it) {
    BufferSlot slot{};
    slot.size = (std::max)(VkDeviceSize(16), align_up(bytes, 16));

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = slot.size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (VkResult r = vkCreateBuffer_(device_, &bci, nullptr, &slot.buf); r != VK_SUCCESS) {
        return fail(vk_err("vkCreateBuffer", r));
    }

    VkMemoryRequirements reqs{};
    vkGetBufferMemoryRequirements_(device_, slot.buf, &reqs);

    int32_t mti = find_memory_type(reqs.memoryTypeBits, req_mem, opt_mem);
    if (mti < 0) {
        // Fallback: relax DEVICE_LOCAL requirement to HOST_VISIBLE | HOST_COHERENT
        mti = find_memory_type(reqs.memoryTypeBits,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                               opt_mem);
    }
    if (mti < 0) {
        free_buffer(slot);
        return fail("vulkan: no suitable memory type for buffer allocation");
    }
    slot.device_local = (mem_props_.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = reqs.size;
    mai.memoryTypeIndex = static_cast<uint32_t>(mti);

    if (VkResult r = vkAllocateMemory_(device_, &mai, nullptr, &slot.mem); r != VK_SUCCESS) {
        free_buffer(slot);
        return fail(vk_err("vkAllocateMemory", r));
    }

    if (VkResult r = vkBindBufferMemory_(device_, slot.buf, slot.mem, 0); r != VK_SUCCESS) {
        free_buffer(slot);
        return fail(vk_err("vkBindBufferMemory", r));
    }

    if (map_it) {
        void* ptr = nullptr;
        if (VkResult r = vkMapMemory_(device_, slot.mem, 0, VK_WHOLE_SIZE, 0, &ptr); r != VK_SUCCESS || !ptr) {
            free_buffer(slot);
            return fail(vk_err("vkMapMemory", r));
        }
        slot.mapped = ptr;
    }

    return slot;
}

void GpuVkBackend::free_buffer(BufferSlot& b) {
    if (!device_) {
        b = BufferSlot{};
        return;
    }
    if (b.mapped && b.mem && vkUnmapMemory_) {
        vkUnmapMemory_(device_, b.mem);
        b.mapped = nullptr;
    }
    if (b.buf && vkDestroyBuffer_) {
        vkDestroyBuffer_(device_, b.buf, nullptr);
        b.buf = 0;
    }
    if (b.mem && vkFreeMemory_) {
        vkFreeMemory_(device_, b.mem, nullptr);
        b.mem = 0;
    }
    b.size = 0;
    b.device_local = false;
}

Result<void> GpuVkBackend::ensure_io_buffer(BufferSlot& slot, VkDeviceSize min_bytes, bool host_readback) {
    const VkDeviceSize want = (std::max)(VkDeviceSize(4096), align_up(min_bytes, 4096));
    if (slot.buf && slot.size >= want) return Result<void>();

    free_buffer(slot);
    if (info_.is_uma) {
        const VkMemoryPropertyFlags req =
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkMemoryPropertyFlags opt = host_readback ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0;
        auto r = alloc_buffer(want,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              req, opt, true);
        if (!r) return r.error();
        slot = *r;
    } else {
        auto r = alloc_buffer(want,
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false);
        if (!r) return r.error();
        slot = *r;
    }
    return Result<void>();
}

Result<void> GpuVkBackend::upload_bytes(BufferSlot& dst_dev, const void* src,
                                        size_t copy_bytes, size_t zero_pad_to) {
    const size_t total = (std::max)(copy_bytes, zero_pad_to);
    if (dst_dev.mapped) {
        if (copy_bytes > 0) std::memcpy(dst_dev.mapped, src, copy_bytes);
        if (total > copy_bytes) {
            std::memset(static_cast<uint8_t*>(dst_dev.mapped) + copy_bytes, 0, total - copy_bytes);
        }
        return Result<void>();
    }

    // Discrete GPU: copy via host-visible staging buffer
    const VkDeviceSize need = (std::max)(VkDeviceSize(4096), align_up(total, 4096));
    if (!buf_stg_.buf || buf_stg_.size < need) {
        free_buffer(buf_stg_);
        auto r = alloc_buffer(need,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                              0, true);
        if (!r) return r.error();
        buf_stg_ = *r;
    }
    if (copy_bytes > 0) std::memcpy(buf_stg_.mapped, src, copy_bytes);
    if (total > copy_bytes) {
        std::memset(static_cast<uint8_t*>(buf_stg_.mapped) + copy_bytes, 0, total - copy_bytes);
    }

    vkResetCommandBuffer_(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (VkResult r = vkBeginCommandBuffer_(cmd_buf_, &cbbi); r != VK_SUCCESS) {
        return fail(vk_err("vkBeginCommandBuffer(upload)", r));
    }
    VkBufferCopy region{0, 0, total};
    vkCmdCopyBuffer_(cmd_buf_, buf_stg_.buf, dst_dev.buf, 1, &region);
    if (VkResult r = vkEndCommandBuffer_(cmd_buf_); r != VK_SUCCESS) {
        return fail(vk_err("vkEndCommandBuffer(upload)", r));
    }

    vkResetFences_(device_, 1, &fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_buf_;
    if (VkResult r = vkQueueSubmit_(queue_, 1, &si, fence_); r != VK_SUCCESS) {
        return fail(vk_err("vkQueueSubmit(upload)", r));
    }
    if (VkResult r = vkWaitForFences_(device_, 1, &fence_, 1, kFenceTimeoutNs); r != VK_SUCCESS) {
        return fail(vk_err("vkWaitForFences(upload)", r));
    }
    return Result<void>();
}

Result<void> GpuVkBackend::download_bytes(const BufferSlot& src_dev, void* dst, size_t bytes) {
    if (bytes == 0) return Result<void>();
    if (src_dev.mapped) {
        std::memcpy(dst, src_dev.mapped, bytes);
        return Result<void>();
    }

    const VkDeviceSize need = (std::max)(VkDeviceSize(4096), align_up(bytes, 4096));
    if (!buf_stg_.buf || buf_stg_.size < need) {
        free_buffer(buf_stg_);
        auto r = alloc_buffer(need,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                              VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
        if (!r) return r.error();
        buf_stg_ = *r;
    }

    vkResetCommandBuffer_(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (VkResult r = vkBeginCommandBuffer_(cmd_buf_, &cbbi); r != VK_SUCCESS) {
        return fail(vk_err("vkBeginCommandBuffer(download)", r));
    }
    VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer_(cmd_buf_, src_dev.buf, buf_stg_.buf, 1, &region);
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = kAccessTransferWriteBit;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier_(cmd_buf_, kStageTransferBit, kStageHostBit, 0, 1, &mb, 0, nullptr, 0, nullptr);
    if (VkResult r = vkEndCommandBuffer_(cmd_buf_); r != VK_SUCCESS) {
        return fail(vk_err("vkEndCommandBuffer(download)", r));
    }

    vkResetFences_(device_, 1, &fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_buf_;
    if (VkResult r = vkQueueSubmit_(queue_, 1, &si, fence_); r != VK_SUCCESS) {
        return fail(vk_err("vkQueueSubmit(download)", r));
    }
    if (VkResult r = vkWaitForFences_(device_, 1, &fence_, 1, kFenceTimeoutNs); r != VK_SUCCESS) {
        return fail(vk_err("vkWaitForFences(download)", r));
    }
    std::memcpy(dst, buf_stg_.mapped, bytes);
    return Result<void>();
}

Result<const GpuVkBackend::BufferSlot*> GpuVkBackend::get_or_upload_weight(const void* ptr,
                                                                           size_t raw_bytes,
                                                                           bool static_weight) {
    const size_t padded = (std::max)(size_t(16), static_cast<size_t>(align_up(raw_bytes, 16)));
    if (static_weight && padded <= max_w_cache_bytes_) {
        const WeightKey key{ptr, raw_bytes};
        auto it = w_cache_.find(key);
        if (it != w_cache_.end()) {
            return &it->second.dev;
        }

        while (!w_fifo_.empty() && cur_w_cache_bytes_ + padded > max_w_cache_bytes_) {
            const WeightKey oldk = w_fifo_.front();
            w_fifo_.pop_front();
            auto oit = w_cache_.find(oldk);
            if (oit != w_cache_.end()) {
                cur_w_cache_bytes_ -= oit->second.bytes;
                free_buffer(oit->second.dev);
                w_cache_.erase(oit);
            }
        }

        Result<BufferSlot> alloc_res = info_.is_uma
            ? alloc_buffer(padded,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                           0, true)
            : alloc_buffer(padded,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false);
        if (alloc_res) {
            auto ur = upload_bytes(*alloc_res, ptr, raw_bytes, padded);
            if (ur) {
                CachedWeight cw{std::move(*alloc_res), padded};
                auto [ins_it, ok] = w_cache_.emplace(key, std::move(cw));
                if (ok) {
                    w_fifo_.push_back(key);
                    cur_w_cache_bytes_ += padded;
                    return &ins_it->second.dev;
                }
            } else {
                free_buffer(*alloc_res);
            }
        }
        // Fall through to reusable scratch weight buffer if cache alloc fails
    }

    if (auto r = ensure_io_buffer(buf_w_scratch_, padded, false); !r) return r.error();
    if (auto r = upload_bytes(buf_w_scratch_, ptr, raw_bytes, padded); !r) return r.error();
    return &buf_w_scratch_;
}

Result<void> GpuVkBackend::dispatch_compute(VkPipeline pipe,
                                            const BufferSlot& bx, uint64_t x_bytes,
                                            const BufferSlot& bw, uint64_t w_bytes,
                                            const BufferSlot& by, uint64_t y_bytes,
                                            const uint32_t pc[3],
                                            uint32_t gx, uint32_t gy) {
    VkDescriptorBufferInfo dbi[3]{};
    dbi[0] = {bx.buf, 0, align_up((std::max)(uint64_t(4), x_bytes), 4)};
    dbi[1] = {bw.buf, 0, align_up((std::max)(uint64_t(4), w_bytes), 4)};
    dbi[2] = {by.buf, 0, align_up((std::max)(uint64_t(4), y_bytes), 4)};

    VkWriteDescriptorSet wds[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        wds[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[i].dstSet = desc_set_;
        wds[i].dstBinding = i;
        wds[i].descriptorCount = 1;
        wds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets_(device_, 3, wds, 0, nullptr);

    vkResetCommandBuffer_(cmd_buf_, 0);
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (VkResult r = vkBeginCommandBuffer_(cmd_buf_, &cbbi); r != VK_SUCCESS) {
        return fail(vk_err("vkBeginCommandBuffer", r));
    }

    vkCmdBindPipeline_(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets_(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &desc_set_, 0, nullptr);
    vkCmdPushConstants_(cmd_buf_, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pc);
    vkCmdDispatch_(cmd_buf_, gx, gy, 1);

    if (by.mapped) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier_(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kStageHostBit,
                              0, 1, &mb, 0, nullptr, 0, nullptr);
    } else {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = kAccessTransferReadBit;
        vkCmdPipelineBarrier_(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kStageTransferBit,
                              0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    if (VkResult r = vkEndCommandBuffer_(cmd_buf_); r != VK_SUCCESS) {
        return fail(vk_err("vkEndCommandBuffer", r));
    }

    vkResetFences_(device_, 1, &fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_buf_;
    if (VkResult r = vkQueueSubmit_(queue_, 1, &si, fence_); r != VK_SUCCESS) {
        return fail(vk_err("vkQueueSubmit", r));
    }
    if (VkResult r = vkWaitForFences_(device_, 1, &fence_, 1, kFenceTimeoutNs); r != VK_SUCCESS) {
        return fail(vk_err("vkWaitForFences", r));
    }
    ++dispatch_count_;
    return Result<void>();
}

Result<void> GpuVkBackend::matmul_f32(const float* X, const float* W, float* Y,
                                      uint32_t M, uint32_t N, uint32_t K,
                                      bool static_weight) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!ready_) return fail("vulkan: backend not initialized");
    if (M == 0 || N == 0 || K == 0) return Result<void>();
    if (cuda_) return cuda_->matmul_f32(X, W, Y, M, N, K, static_weight);

    const uint64_t x_bytes = uint64_t(M) * K * sizeof(float);
    if (auto r = ensure_io_buffer(buf_x_, x_bytes, false); !r) return r;
    if (auto r = upload_bytes(buf_x_, X, static_cast<size_t>(x_bytes), static_cast<size_t>(x_bytes)); !r) return r;

    const uint64_t row_bytes = uint64_t(K) * sizeof(float);
    const uint64_t total_w_bytes = uint64_t(N) * row_bytes;
    if (total_w_bytes <= max_chunk_bytes_) {
        const uint64_t y_bytes = uint64_t(M) * N * sizeof(float);
        if (auto r = ensure_io_buffer(buf_y_, y_bytes, true); !r) return r;
        auto bw = get_or_upload_weight(W, static_cast<size_t>(total_w_bytes), static_weight);
        if (!bw) return bw.error();

        const uint32_t pc[3] = {M, N, K};
        const uint32_t gx = (N + 15u) / 16u;
        const uint32_t gy = (M + 15u) / 16u;
        if (auto r = dispatch_compute(pipe_f32_, buf_x_, x_bytes, **bw, total_w_bytes, buf_y_, y_bytes, pc, gx, gy); !r) {
            return r;
        }
        return download_bytes(buf_y_, Y, static_cast<size_t>(y_bytes));
    }

    const uint32_t chunk_n = (std::max)(uint32_t(1), static_cast<uint32_t>(max_chunk_bytes_ / row_bytes));
    y_chunk_tmp_.resize(static_cast<size_t>(M) * chunk_n);
    for (uint32_t n0 = 0; n0 < N; n0 += chunk_n) {
        const uint32_t cn = (std::min)(chunk_n, N - n0);
        const uint64_t cw_bytes = uint64_t(cn) * row_bytes;
        const uint64_t cy_bytes = uint64_t(M) * cn * sizeof(float);
        if (auto r = ensure_io_buffer(buf_y_, cy_bytes, true); !r) return r;
        auto bw = get_or_upload_weight(W + uint64_t(n0) * K, static_cast<size_t>(cw_bytes), static_weight);
        if (!bw) return bw.error();

        const uint32_t pc[3] = {M, cn, K};
        const uint32_t gx = (cn + 15u) / 16u;
        const uint32_t gy = (M + 15u) / 16u;
        if (auto r = dispatch_compute(pipe_f32_, buf_x_, x_bytes, **bw, cw_bytes, buf_y_, cy_bytes, pc, gx, gy); !r) {
            return r;
        }
        if (auto r = download_bytes(buf_y_, y_chunk_tmp_.data(), static_cast<size_t>(cy_bytes)); !r) return r;
        for (uint32_t m = 0; m < M; ++m) {
            std::memcpy(Y + uint64_t(m) * N + n0,
                        y_chunk_tmp_.data() + uint64_t(m) * cn,
                        cn * sizeof(float));
        }
    }
    return Result<void>();
}

Result<void> GpuVkBackend::matmul_q8_0_panel8(const float* X, const uint8_t* W_panel8, float* Y,
                                              uint32_t M, uint32_t N, uint32_t K,
                                              bool static_weight) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!ready_) return fail("vulkan: backend not initialized");
    if ((K & 31u) != 0) return fail("vulkan: Q8_0 matmul requires K multiple of 32");
    if (M == 0 || N == 0 || K == 0) return Result<void>();
    if (cuda_) return cuda_->matmul_q8_0_panel8(X, W_panel8, Y, M, N, K, static_weight);

    const uint32_t n_kb = K / 32u;
    const uint64_t full_panel_bytes = uint64_t(n_kb) * 8ull * 34ull;
    const uint64_t total_w_bytes = uint64_t(N / 8u) * full_panel_bytes +
                                   uint64_t(N & 7u) * uint64_t(n_kb) * 34ull;
    const uint64_t x_bytes = uint64_t(M) * K * sizeof(float);

    if (auto r = ensure_io_buffer(buf_x_, x_bytes, false); !r) return r;
    if (auto r = upload_bytes(buf_x_, X, static_cast<size_t>(x_bytes), static_cast<size_t>(x_bytes)); !r) return r;

    if (total_w_bytes <= max_chunk_bytes_) {
        const uint64_t y_bytes = uint64_t(M) * N * sizeof(float);
        if (auto r = ensure_io_buffer(buf_y_, y_bytes, true); !r) return r;
        auto bw = get_or_upload_weight(W_panel8, static_cast<size_t>(total_w_bytes), static_weight);
        if (!bw) return bw.error();

        const uint32_t pc[3] = {M, N, n_kb};
        const uint32_t gx = (N + 15u) / 16u;
        const uint32_t gy = (M + 3u) / 4u;
        if (auto r = dispatch_compute(pipe_q8_, buf_x_, x_bytes, **bw, align_up(total_w_bytes, 4), buf_y_, y_bytes, pc, gx, gy); !r) {
            return r;
        }
        return download_bytes(buf_y_, Y, static_cast<size_t>(y_bytes));
    }

    // Split only on 8-row panel boundaries so each chunk remains exact P_ROWPANEL8 layout
    const uint32_t chunk_panels = (std::max)(uint32_t(1), static_cast<uint32_t>(max_chunk_bytes_ / full_panel_bytes));
    const uint32_t chunk_n = chunk_panels * 8u;
    y_chunk_tmp_.resize(static_cast<size_t>(M) * chunk_n);

    for (uint32_t n0 = 0; n0 < N; n0 += chunk_n) {
        const uint32_t cn = (std::min)(chunk_n, N - n0);
        const uint64_t cw_bytes = uint64_t(cn / 8u) * full_panel_bytes +
                                  uint64_t(cn & 7u) * uint64_t(n_kb) * 34ull;
        const uint64_t cy_bytes = uint64_t(M) * cn * sizeof(float);
        const uint8_t* w_sub = W_panel8 + uint64_t(n0 / 8u) * full_panel_bytes;

        if (auto r = ensure_io_buffer(buf_y_, cy_bytes, true); !r) return r;
        auto bw = get_or_upload_weight(w_sub, static_cast<size_t>(cw_bytes), static_weight);
        if (!bw) return bw.error();

        const uint32_t pc[3] = {M, cn, n_kb};
        const uint32_t gx = (cn + 15u) / 16u;
        const uint32_t gy = (M + 3u) / 4u;
        if (auto r = dispatch_compute(pipe_q8_, buf_x_, x_bytes, **bw, align_up(cw_bytes, 4), buf_y_, cy_bytes, pc, gx, gy); !r) {
            return r;
        }
        if (auto r = download_bytes(buf_y_, y_chunk_tmp_.data(), static_cast<size_t>(cy_bytes)); !r) return r;
        for (uint32_t m = 0; m < M; ++m) {
            std::memcpy(Y + uint64_t(m) * N + n0,
                        y_chunk_tmp_.data() + uint64_t(m) * cn,
                        cn * sizeof(float));
        }
    }
    return Result<void>();
}

uint64_t GpuVkBackend::dispatch_count() const {
    return cuda_ ? cuda_->dispatch_count() : dispatch_count_;
}

void GpuVkBackend::clear_weight_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    if (cuda_) cuda_->clear_weight_cache();
    for (auto& kv : w_cache_) {
        free_buffer(kv.second.dev);
    }
    w_cache_.clear();
    w_fifo_.clear();
    cur_w_cache_bytes_ = 0;
}

namespace {

void dequant_act_batch(const Q8ActBatch& act, size_t cols, std::vector<float>& out_f32) {
    const size_t M = act.n_tokens;
    const size_t n_kb = cols / 32;
    out_f32.resize(M * cols);
    for (size_t m = 0; m < M; ++m) {
        const int8_t* qp = act.qs.data() + m * cols;
        const float*  dp = act.dx.data() + m * n_kb;
        float*        yp = out_f32.data() + m * cols;
        for (size_t kb = 0; kb < n_kb; ++kb) {
            const float d = dp[kb];
            const int8_t* qk = qp + kb * 32;
            float*        yk = yp + kb * 32;
            for (size_t j = 0; j < 32; ++j) {
                yk[j] = static_cast<float>(qk[j]) * d;
            }
        }
    }
}

} // namespace

void matmul_q8_0_dispatch(GpuVkBackend* gpu, const JitKernels& jk, ComputePool& pool,
                          const uint8_t* packed_w, const Q8ActBatch& act,
                          float* out, size_t cols, size_t rows, bool static_weight) {
    if (gpu && gpu->should_dispatch_q8(act.n_tokens, rows, cols)) {
        thread_local std::vector<float> x_f32;
        dequant_act_batch(act, cols, x_f32);
        if (gpu->matmul_q8_0_panel8(x_f32.data(), packed_w, out,
                                    static_cast<uint32_t>(act.n_tokens),
                                    static_cast<uint32_t>(rows),
                                    static_cast<uint32_t>(cols), static_weight)) {
            return;
        }
    }
    matmul_q8_0_packed(jk, pool, packed_w, act, out, cols, rows);
}

void matmul_q8_0_multi_dispatch(GpuVkBackend* gpu, const JitKernels& jk, ComputePool& pool,
                                const Q8MatmulTarget* targets, size_t n_targets,
                                const Q8ActBatch& act, size_t cols, bool static_weight) {
    if (gpu && n_targets > 0) {
        bool all_ok = true;
        for (size_t i = 0; i < n_targets; ++i) {
            if (!gpu->should_dispatch_q8(act.n_tokens, targets[i].rows, cols)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            thread_local std::vector<float> x_f32;
            dequant_act_batch(act, cols, x_f32);
            bool ok = true;
            for (size_t i = 0; i < n_targets; ++i) {
                if (!gpu->matmul_q8_0_panel8(x_f32.data(), targets[i].packed_w, targets[i].out,
                                             static_cast<uint32_t>(act.n_tokens),
                                             static_cast<uint32_t>(targets[i].rows),
                                             static_cast<uint32_t>(cols), static_weight)) {
                    ok = false;
                    break;
                }
            }
            if (ok) return;
        }
    }
    matmul_q8_0_multi_packed(jk, pool, targets, n_targets, act, cols);
}

void ffn_swiglu_q8_0_dispatch(GpuVkBackend* gpu, const JitKernels& jk, ComputePool& pool,
                              const uint8_t* packed_gate, const uint8_t* packed_up,
                              const Q8ActBatch& act, float* out, size_t cols, size_t rows,
                              float* scratch_gate_up, bool static_weight) {
    if (gpu && gpu->should_dispatch_q8(act.n_tokens, rows, cols)) {
        const size_t total = act.n_tokens * rows;
        thread_local std::vector<float> x_f32;
        thread_local std::vector<float> up_tmp;
        float* up_ptr = scratch_gate_up;
        if (!up_ptr) {
            up_tmp.resize(total);
            up_ptr = up_tmp.data();
        }
        dequant_act_batch(act, cols, x_f32);
        const uint32_t M = static_cast<uint32_t>(act.n_tokens);
        const uint32_t N = static_cast<uint32_t>(rows);
        const uint32_t K = static_cast<uint32_t>(cols);
        if (gpu->matmul_q8_0_panel8(x_f32.data(), packed_gate, out, M, N, K, static_weight) &&
            gpu->matmul_q8_0_panel8(x_f32.data(), packed_up, up_ptr, M, N, K, static_weight)) {
            swiglu_f32_ref(out, up_ptr, out, total);
            return;
        }
    }
    ffn_swiglu_q8_0_packed(jk, pool, packed_gate, packed_up, act, out, cols, rows, scratch_gate_up);
}

bool calibrate_gpu_for_q8(GpuVkBackend& gpu, const JitKernels& jk, ComputePool& pool,
                          std::string* status_out) {
    if (!gpu.is_ready()) return false;
    const VkDeviceInfo& di = gpu.info();
    if (di.is_discrete) {
        gpu.set_auto_q8_enabled(true);
        if (status_out) {
            *status_out = di.device_name + (gpu.using_cuda() ? " (discrete, cuda prefill ON)" : " (discrete, vk prefill ON)");
        }
        return true;
    }

    // UMA / integrated GPU: quick microbench to ensure Vulkan beats CPU AVX-VNNI/AVX2
    const uint32_t M = 64, N = 1024, K = 1024;
    const uint32_t n_kb = K / 32;
    std::vector<float> X(size_t(M) * K, 0.25f);
    std::vector<BlockQ8_0> W_raw(size_t(N) * n_kb);
    for (auto& b : W_raw) {
        b.d = fp32_to_fp16(0.01f);
        for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>((i & 15) - 7);
    }
    std::vector<uint8_t> W_p8(static_cast<size_t>(rowpanel8_packed_bytes(GGMLType::Q8_0, K, N)));
    pack_rowpanel8(reinterpret_cast<const uint8_t*>(W_raw.data()), W_p8.data(), K, N, GGMLType::Q8_0);

    std::vector<float> Y_vk(size_t(M) * N), Y_cpu(size_t(M) * N);
    Q8ActBatch act;

    // Warmup both once
    if (!gpu.matmul_q8_0_panel8(X.data(), W_p8.data(), Y_vk.data(), M, N, K, false)) {
        gpu.set_auto_q8_enabled(false);
        return false;
    }
    prepare_q8_activations(X.data(), M, K, act, &pool);
    matmul_q8_0_packed(jk, pool, W_p8.data(), act, Y_cpu.data(), K, N);

    LARGE_INTEGER freq{}, t0{}, t1{};
    QueryPerformanceFrequency(&freq);
    auto ms = [&](LARGE_INTEGER a, LARGE_INTEGER b) {
        return (static_cast<double>(b.QuadPart - a.QuadPart) * 1000.0) / static_cast<double>(freq.QuadPart);
    };

    QueryPerformanceCounter(&t0);
    for (int i = 0; i < 2; ++i) {
        gpu.matmul_q8_0_panel8(X.data(), W_p8.data(), Y_vk.data(), M, N, K, false);
    }
    QueryPerformanceCounter(&t1);
    const double vk_ms = ms(t0, t1) * 0.5;

    QueryPerformanceCounter(&t0);
    for (int i = 0; i < 2; ++i) {
        prepare_q8_activations(X.data(), M, K, act, &pool);
        matmul_q8_0_packed(jk, pool, W_p8.data(), act, Y_cpu.data(), K, N);
    }
    QueryPerformanceCounter(&t1);
    const double cpu_ms = ms(t0, t1) * 0.5;

    const bool win = (vk_ms < cpu_ms * 0.90);
    gpu.set_auto_q8_enabled(win);
    if (status_out) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s (uma=1, vk=%.2fms cpu=%.2fms -> %s)",
                      di.device_name.c_str(), vk_ms, cpu_ms, win ? "vk ON" : "cpu faster");
        *status_out = buf;
    }
    return win;
}

Result<void> init_gpu_backend(std::unique_ptr<GpuVkBackend>& slot, GpuMode mode,
                              const JitKernels& jk, ComputePool& pool,
                              std::string* status_out) {
    if (mode == GpuMode::Off) {
        slot.reset();
        if (status_out) *status_out = "off";
        return Result<void>();
    }
    if (!slot) slot = std::make_unique<GpuVkBackend>();
    slot->set_mode(mode);
    if (!slot->is_ready()) {
        auto r = slot->init();
        if (!r) {
            slot.reset();
            if (status_out) *status_out = "unavailable (" + r.error().message + ")";
            return r;
        }
    }
    if (mode == GpuMode::Vk || mode == GpuMode::Cuda) {
        slot->set_auto_q8_enabled(true);
        if (status_out) {
            *status_out = slot->info().device_name + (mode == GpuMode::Cuda ? " (cuda forced)" : " (vk forced)");
        }
    } else {
        if (!calibrate_gpu_for_q8(*slot, jk, pool, status_out)) {
            slot.reset();
        }
    }
    return Result<void>();
}

} // namespace winfer::vk
