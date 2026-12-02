#pragma once

#include "core/types.hpp"
#include "gpu_vk/vk_defs.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace winfer::cuda {
class CudaBackend;
} // namespace winfer::cuda

namespace winfer {
class ComputePool;
struct JitKernels;
struct Q8ActBatch;
struct Q8MatmulTarget;
} // namespace winfer

namespace winfer::vk {

enum class GpuMode {
    Auto = 0, // Use GPU only when discrete or calibrated faster than CPU for prefill
    Vk   = 1, // Force Vulkan compute backend when available
    Off  = 2, // Pure CPU execution (never loads vulkan-1.dll / CUDA)
    Cuda = 3, // Force the CUDA backend (NVIDIA); Auto tries CUDA first, then Vulkan
};

inline const char* gpu_mode_name(GpuMode m) {
    switch (m) {
    case GpuMode::Auto: return "auto";
    case GpuMode::Vk:   return "vk";
    case GpuMode::Off:  return "off";
    case GpuMode::Cuda: return "cuda";
    }
    return "auto";
}

inline bool parse_gpu_mode(std::string_view s, GpuMode& out) {
    if (s == "auto") { out = GpuMode::Auto; return true; }
    if (s == "vk" || s == "vulkan") { out = GpuMode::Vk; return true; }
    if (s == "off" || s == "cpu" || s == "none") { out = GpuMode::Off; return true; }
    if (s == "cuda" || s == "nvidia") { out = GpuMode::Cuda; return true; }
    return false;
}

struct VkDeviceInfo {
    std::string device_name;
    uint32_t    vendor_id = 0;
    uint32_t    device_id = 0;
    uint32_t    api_version = 0;
    uint32_t    driver_version = 0;
    VkPhysicalDeviceType device_type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
    bool        is_discrete = false;
    bool        is_uma = false;
    uint64_t    device_local_mb = 0;
    uint64_t    max_storage_mb = 0;
    uint32_t    compute_queue_family = 0;
    uint32_t    subgroup_or_shared_kb = 0;
};

// Zero-SDK Vulkan compute backend (dynamically loads vulkan-1.dll, emits in-memory SPIR-V).
class GpuVkBackend {
public:
    GpuVkBackend();
    ~GpuVkBackend();

    GpuVkBackend(const GpuVkBackend&) = delete;
    GpuVkBackend& operator=(const GpuVkBackend&) = delete;

    // Initializes vulkan-1.dll, selects best compute GPU, and compiles SPIR-V pipelines.
    // Returns Result error cleanly (never throws/crashes) if Vulkan driver/GPU is unavailable.
    Result<void> init();
    void shutdown();

    bool is_ready() const { return ready_; }
    const VkDeviceInfo& info() const { return info_; }

    void set_mode(GpuMode m) { mode_ = m; }
    GpuMode mode() const { return mode_; }

    void set_auto_q8_enabled(bool en) { auto_q8_enabled_ = en; }
    bool auto_q8_enabled() const { return auto_q8_enabled_; }

    // True when current mode should dispatch prefill GEMM of batch M on Vulkan.
    bool should_dispatch_q8(size_t M, size_t N, size_t K) const {
        if (!ready_ || mode_ == GpuMode::Off) return false;
        if ((K & 31) != 0 || M == 0 || N == 0 || K == 0) return false;
        if (mode_ == GpuMode::Vk || mode_ == GpuMode::Cuda) return M >= 16;
        // Auto: only offload meaningful prefill batches when discrete or calibrated faster
        return auto_q8_enabled_ && M >= 32;
    }

    // Y[M, N] = X[M, K] * W[N, K]^T (all row-major F32).
    // Set static_weight=true only when W points to immutable packed/model memory.
    Result<void> matmul_f32(const float* X, const float* W, float* Y,
                            uint32_t M, uint32_t N, uint32_t K,
                            bool static_weight = false);

    // Y[M, N] = X[M, K] * W_q8_panel8^T (W in winfer P_ROWPANEL8 Q8_0 layout, K multiple of 32).
    // Set static_weight=true only when W points to immutable packed/model memory.
    Result<void> matmul_q8_0_panel8(const float* X, const uint8_t* W_panel8, float* Y,
                                    uint32_t M, uint32_t N, uint32_t K,
                                    bool static_weight = false);

    // Clears cached device weight buffers (e.g. if model weights are unloaded/reused).
    void clear_weight_cache();

    uint64_t dispatch_count() const;

    // True when matmuls run on the CUDA backend (NVIDIA) instead of Vulkan.
    bool using_cuda() const { return cuda_ != nullptr; }
    cuda::CudaBackend* cuda() { return cuda_.get(); }

private:
    struct BufferSlot {
        VkBuffer       buf = 0;
        VkDeviceMemory mem = 0;
        VkDeviceSize   size = 0;
        void*          mapped = nullptr;
        bool           device_local = false;
    };

    struct CachedWeight {
        BufferSlot  dev;
        uint64_t    bytes = 0;
    };

    struct WeightKey {
        const void* ptr = nullptr;
        uint64_t    bytes = 0;
        bool operator==(const WeightKey& o) const { return ptr == o.ptr && bytes == o.bytes; }
    };

    struct WeightKeyHash {
        size_t operator()(const WeightKey& k) const {
            size_t h1 = std::hash<const void*>{}(k.ptr);
            size_t h2 = std::hash<uint64_t>{}(k.bytes);
            return h1 ^ (h2 * 0x9e3779b97f4a7c15ull + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
        }
    };

    bool load_vulkan_procs();
    int32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags opt) const;

    Result<BufferSlot> alloc_buffer(VkDeviceSize bytes, VkBufferUsageFlags usage,
                                    VkMemoryPropertyFlags req_mem, VkMemoryPropertyFlags opt_mem,
                                    bool map_it);
    void free_buffer(BufferSlot& b);

    Result<void> ensure_io_buffer(BufferSlot& slot, VkDeviceSize min_bytes, bool host_readback);
    Result<void> upload_bytes(BufferSlot& dst_dev, const void* src, size_t copy_bytes, size_t zero_pad_to);
    Result<void> download_bytes(const BufferSlot& src_dev, void* dst, size_t bytes);

    Result<const BufferSlot*> get_or_upload_weight(const void* ptr, size_t raw_bytes, bool static_weight);
    Result<void> dispatch_compute(VkPipeline pipe,
                                  const BufferSlot& bx, uint64_t x_bytes,
                                  const BufferSlot& bw, uint64_t w_bytes,
                                  const BufferSlot& by, uint64_t y_bytes,
                                  const uint32_t pc[3],
                                  uint32_t gx, uint32_t gy);

    void* dll_ = nullptr; // HMODULE
    std::unique_ptr<cuda::CudaBackend> cuda_; // set when an NVIDIA GPU took over (GpuMode Auto/Cuda)
    bool ready_ = false;
    GpuMode mode_ = GpuMode::Auto;
    bool auto_q8_enabled_ = false;
    VkDeviceInfo info_{};

    VkPhysicalDeviceMemoryProperties mem_props_{};
    uint64_t max_chunk_bytes_ = 64ull * 1024 * 1024;
    uint64_t max_w_cache_bytes_ = 256ull * 1024 * 1024;
    uint64_t cur_w_cache_bytes_ = 0;
    uint64_t dispatch_count_ = 0;

    VkInstance            instance_ = 0;
    VkPhysicalDevice      phys_dev_ = 0;
    VkDevice              device_ = 0;
    VkQueue               queue_ = 0;
    VkCommandPool         cmd_pool_ = 0;
    VkCommandBuffer       cmd_buf_ = 0;
    VkFence               fence_ = 0;
    VkDescriptorSetLayout dsl_ = 0;
    VkPipelineLayout      pipe_layout_ = 0;
    VkDescriptorPool      desc_pool_ = 0;
    VkDescriptorSet       desc_set_ = 0;
    VkShaderModule        sm_f32_ = 0;
    VkShaderModule        sm_q8_ = 0;
    VkPipeline            pipe_f32_ = 0;
    VkPipeline            pipe_q8_ = 0;

    BufferSlot buf_x_{};
    BufferSlot buf_y_{};
    BufferSlot buf_w_scratch_{};
    BufferSlot buf_stg_{};
    std::vector<float> y_chunk_tmp_;

    std::unordered_map<WeightKey, CachedWeight, WeightKeyHash> w_cache_;
    std::deque<WeightKey> w_fifo_;
    std::mutex mu_;

    // Vulkan function pointers (loaded dynamically)
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr_ = nullptr;
    PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr_ = nullptr;
    PFN_vkCreateInstance vkCreateInstance_ = nullptr;
    PFN_vkDestroyInstance vkDestroyInstance_ = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices_ = nullptr;
    PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties_ = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties_ = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties_ = nullptr;
    PFN_vkCreateDevice vkCreateDevice_ = nullptr;
    PFN_vkDestroyDevice vkDestroyDevice_ = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue_ = nullptr;
    PFN_vkCreateBuffer vkCreateBuffer_ = nullptr;
    PFN_vkDestroyBuffer vkDestroyBuffer_ = nullptr;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements_ = nullptr;
    PFN_vkAllocateMemory vkAllocateMemory_ = nullptr;
    PFN_vkFreeMemory vkFreeMemory_ = nullptr;
    PFN_vkBindBufferMemory vkBindBufferMemory_ = nullptr;
    PFN_vkMapMemory vkMapMemory_ = nullptr;
    PFN_vkUnmapMemory vkUnmapMemory_ = nullptr;
    PFN_vkCreateShaderModule vkCreateShaderModule_ = nullptr;
    PFN_vkDestroyShaderModule vkDestroyShaderModule_ = nullptr;
    PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout_ = nullptr;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout_ = nullptr;
    PFN_vkCreatePipelineLayout vkCreatePipelineLayout_ = nullptr;
    PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout_ = nullptr;
    PFN_vkCreateComputePipelines vkCreateComputePipelines_ = nullptr;
    PFN_vkDestroyPipeline vkDestroyPipeline_ = nullptr;
    PFN_vkCreateDescriptorPool vkCreateDescriptorPool_ = nullptr;
    PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool_ = nullptr;
    PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets_ = nullptr;
    PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets_ = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool_ = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool_ = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers_ = nullptr;
    PFN_vkBeginCommandBuffer vkBeginCommandBuffer_ = nullptr;
    PFN_vkEndCommandBuffer vkEndCommandBuffer_ = nullptr;
    PFN_vkResetCommandBuffer vkResetCommandBuffer_ = nullptr;
    PFN_vkCmdBindPipeline vkCmdBindPipeline_ = nullptr;
    PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets_ = nullptr;
    PFN_vkCmdPushConstants vkCmdPushConstants_ = nullptr;
    PFN_vkCmdDispatch vkCmdDispatch_ = nullptr;
    PFN_vkCmdCopyBuffer vkCmdCopyBuffer_ = nullptr;
    PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier_ = nullptr;
    PFN_vkCreateFence vkCreateFence_ = nullptr;
    PFN_vkDestroyFence vkDestroyFence_ = nullptr;
    PFN_vkResetFences vkResetFences_ = nullptr;
    PFN_vkWaitForFences vkWaitForFences_ = nullptr;
    PFN_vkQueueSubmit vkQueueSubmit_ = nullptr;
};

// Shared model integration helpers (fallback cleanly to CPU AVX-VNNI/AVX2 when inactive).
void matmul_q8_0_dispatch(GpuVkBackend* gpu, const JitKernels& jk, ComputePool& pool,
                          const uint8_t* packed_w, const Q8ActBatch& act,
                          float* out, size_t cols, size_t rows, bool static_weight = true);

void matmul_q8_0_multi_dispatch(GpuVkBackend* gpu, const JitKernels& jk, ComputePool& pool,
                                const Q8MatmulTarget* targets, size_t n_targets,
                                const Q8ActBatch& act, size_t cols, bool static_weight = true);

void ffn_swiglu_q8_0_dispatch(GpuVkBackend* gpu, const JitKernels& jk, ComputePool& pool,
                              const uint8_t* packed_gate, const uint8_t* packed_up,
                              const Q8ActBatch& act, float* out, size_t cols, size_t rows,
                              float* scratch_gate_up = nullptr, bool static_weight = true);

// Benchmarks Vulkan Q8_0 vs CPU JitKernels on UMA devices and sets auto_q8_enabled_.
bool calibrate_gpu_for_q8(GpuVkBackend& gpu, const JitKernels& jk, ComputePool& pool,
                          std::string* status_out = nullptr);

// Initializes and configures GpuVkBackend according to GpuMode (Off skips vulkan-1.dll entirely).
Result<void> init_gpu_backend(std::unique_ptr<GpuVkBackend>& slot, GpuMode mode,
                              const JitKernels& jk, ComputePool& pool,
                              std::string* status_out = nullptr);

} // namespace winfer::vk
