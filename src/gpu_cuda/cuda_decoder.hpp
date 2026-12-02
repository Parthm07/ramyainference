#pragma once

// Device-resident single-token decode for dense Qwen3-style transformers (Q8_0 P_ROWPANEL8 weights).
//
// Every weight, the BF16 KV cache and all activations live in VRAM; a decode step uploads one embedding row and
// downloads the logits. The ~10 kernels per layer are captured once into a CUDA graph (the position is read from
// device memory), so a step costs one graph launch instead of ~300 kernel launches.
//
// The KV layout matches the CPU engine ([layer][kv_head][max_ctx][head_dim] BF16), so the model can hand
// prefix ranges back and forth between the CPU (prefill, speculative verify) and the GPU (decode).
#include "core/types.hpp"
#include "gpu_cuda/cuda_backend.hpp"

#include <cstdint>
#include <vector>

namespace winfer::cuda {

struct DenseDecoderDesc {
    struct Layer {
        const float* attn_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* ffn_norm = nullptr;
        const uint8_t* q = nullptr; // Q8_0 P_ROWPANEL8 [n_head*hd, n_embd]
        const uint8_t* k = nullptr; // [n_kv*hd, n_embd]
        const uint8_t* v = nullptr; // [n_kv*hd, n_embd]
        const uint8_t* o = nullptr; // [n_embd, n_head*hd]
        const uint8_t* gate = nullptr; // [n_ff, n_embd]
        const uint8_t* up = nullptr;   // [n_ff, n_embd]
        const uint8_t* down = nullptr; // [n_embd, n_ff]
    };
    uint32_t n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_kv = 0, head_dim = 0, vocab = 0, max_ctx = 0;
    float rms_eps = 1e-6f;
    const float* rope_inv_freq = nullptr; // [head_dim / 2]
    const float* output_norm = nullptr;
    const uint8_t* lm_head = nullptr;     // Q8_0 P_ROWPANEL8 [vocab, n_embd]
    std::vector<Layer> layers;
};

class CudaDenseDecoder {
public:
    static constexpr uint32_t kMaxBatch = 8;
    static constexpr uint32_t kArgmaxBlocks = 128;
    static constexpr uint32_t kAttnSplits = 5;
    static constexpr uint32_t kLongCtxThresh = 1024;
    CudaDenseDecoder() = default;
    ~CudaDenseDecoder();
    CudaDenseDecoder(const CudaDenseDecoder&) = delete;
    CudaDenseDecoder& operator=(const CudaDenseDecoder&) = delete;

    // Shapes this decoder supports (head_dim 64/128/256, dims multiples of 32/8).
    static Result<void> supports(const DenseDecoderDesc& d);
    // VRAM the decoder allocates for this model (weights + KV cache + activations).
    static uint64_t vram_bytes(const DenseDecoderDesc& d);

    // Uploads everything. Fails cleanly (nothing left allocated) when the model does not fit in free VRAM.
    Result<void> init(CudaBackend& be, const DenseDecoderDesc& d);
    void shutdown();
    bool ready() const { return ready_; }

    // One decode step: x = embedding row [n_embd] of the token at position pos (writes K/V at pos, attends over
    // [0, pos]). When logits != nullptr, writes [vocab] logits there.
    Result<void> step(const float* x, uint32_t pos, float* logits);
    // Multi-token decode/verify step (1 <= n_tokens <= kMaxBatch).
    // If logits != nullptr, downloads [vocab] (last token) or [n_tokens * vocab] (all_token_logits).
    // If logits == nullptr && out_argmax != nullptr, computes greedy argmax on GPU and downloads only 1..M ints,
    // leaving last/all logits in VRAM for optional lazy download_logits().
    Result<void> step_batch(const float* x, uint32_t n_tokens, uint32_t pos0, float* logits,
                            bool all_token_logits = false, uint32_t* out_argmax = nullptr);
    Result<void> download_logits(float* dst, uint32_t row = 0) const;

    // Copy KV cache positions [p0, p1) between host (same layout, max_ctx rows per head) and device.
    Result<void> upload_kv(const uint16_t* k_host, const uint16_t* v_host, uint32_t p0, uint32_t p1);
    Result<void> download_kv(uint16_t* k_host, uint16_t* v_host, uint32_t p0, uint32_t p1);

    bool using_graph() const { return graph_ok_; }
    uint64_t allocated_bytes() const { return alloc_bytes_; }

private:
    struct DevLayer {
        CUdeviceptr attn_norm = 0, q_norm = 0, k_norm = 0, ffn_norm = 0;
        CUdeviceptr qkv = 0, o = 0, gate_up = 0, down = 0;
    };

    Result<CUdeviceptr> alloc(size_t bytes);
    Result<CUdeviceptr> upload(const void* host, size_t bytes);
    Result<void> launch(CUfunction f, unsigned grid_x, unsigned grid_y, unsigned block, void** args,
                        unsigned grid_z = 1);
    Result<void> gemv(CUdeviceptr x, CUdeviceptr w, CUdeviceptr y, uint32_t m, uint32_t n, uint32_t k);
    Result<void> enqueue_step(uint32_t m, uint32_t logits_mode, bool long_ctx);
    Result<void> check(CUresult r, const char* what) const;
    void destroy_graphs();

    CudaBackend* be_ = nullptr;
    const DriverApi* api_ = nullptr;
    DenseDecoderDesc d_{};
    bool ready_ = false;
    std::vector<CUdeviceptr> allocs_;
    uint64_t alloc_bytes_ = 0;

    std::vector<DevLayer> layers_;
    CUdeviceptr out_norm_ = 0, lm_head_ = 0, inv_freq_ = 0;
    CUdeviceptr k_cache_ = 0, v_cache_ = 0;
    CUdeviceptr hidden_ = 0, xn_ = 0, qkv_ = 0, attn_ = 0, attn_split_ = 0, proj_ = 0, gu_ = 0, mid_ = 0, logits_ = 0, pos_ = 0;
    CUdeviceptr argmax_val_ = 0, argmax_idx_ = 0, argmax_out_ = 0;
    size_t kv_layer_elems_ = 0;

    // Pinned host staging: [pos u32 | pad | x (n_embd f32) | logits (vocab f32)]
    void* host_ = nullptr;
    uint32_t* host_pos_ = nullptr;
    uint32_t* host_argmax_ = nullptr;
    float* host_x_ = nullptr;
    float* host_logits_ = nullptr;

    CUfunction f_gemv_ = nullptr, f_gemv_coop1_ = nullptr, f_gemv_coop4_ = nullptr, f_rms_ = nullptr, f_add_rms_ = nullptr, f_qk_ = nullptr, f_attn_ = nullptr,
               f_attn_split_ = nullptr, f_attn_comb_ = nullptr,
               f_swiglu_ = nullptr, f_argmax1_ = nullptr, f_argmax2_ = nullptr;

    bool has_gqa_split_ = false;
    bool graph_ok_ = false;
    static constexpr uint32_t kGraphSlots = kMaxBatch * 10;
    bool graph_tried_[kGraphSlots]{};
    CUgraph graph_[kGraphSlots]{};
    CUgraphExec exec_[kGraphSlots]{};

    // Optional per-kernel-class profiling behind RI_CUDA_PROFILE=1
    bool prof_enabled_ = false;
    uint32_t prof_steps_ = 0;
    struct ProfAccum {
        double h2d_ms = 0, rms_ms = 0, qkv_ms = 0, qk_rope_ms = 0, attn_ms = 0;
        double o_ms = 0, gu_ms = 0, swiglu_ms = 0, down_ms = 0, lm_ms = 0, d2h_ms = 0, wall_ms = 0;
    } prof_{};
    std::vector<CUevent> prof_evs_;
    void print_profile() const;
};

} // namespace winfer::cuda
