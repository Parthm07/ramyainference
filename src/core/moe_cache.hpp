#pragma once

#include "core/types.hpp"
#include "memory_gov/memory_gov.hpp"
#include "win32_io/io_engine.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace winfer {

struct MoELayerSpec {
    uint64_t off[3]{};
    uint64_t stride[3]{};
    uint32_t access_weight = 1;
};

struct MoECacheConfig {
    uint32_t n_layers = 0;
    uint32_t n_experts = 0;
    uint32_t n_expert_used = 8;
    uint32_t n_pieces = 3;      // 3 (gate/up/down) or 2 (gate_up/down)
    uint32_t cache_mb = 0;      // 0 = Auto (MemoryGovernor)
    uint32_t cache_slots = 0;   // 0 = Auto
    uint64_t reserved_hot_bytes = 0;
    uint64_t dense_bytes = 0;
    // Elastic (auto mode only): give cache memory back with shrink() when Windows runs low on available RAM.
    bool     elastic = true;
};

struct MoERunCallbacks {
    void (*compute)(void* ctx, const size_t* grp_idx, size_t n_idx, const uint8_t* const* exp_ptrs_flat) = nullptr;
    void (*overlap)(void* ctx) = nullptr;
    void* ctx = nullptr;
};

// Strata++ Frequency-Protected SLRU (75% Protected / 25% Probation + Ghost TinyLFU) +
// P2 speculative prefetch + IoRing overlapped staging-wave MoE expert cache.
class MoEExpertCache {
public:
    Result<void> init(MemoryGovernor& gov, const MoECacheConfig& cfg,
                      std::vector<MoELayerSpec> layer_specs,
                      Arena& out_arena, uint32_t& out_cache_slots);
    void shutdown(MemoryGovernor& gov, IoEngine& io, Arena& arena);

    bool enabled() const { return enabled_; }
    bool elastic() const { return elastic_; }

    // Releases about `bytes` of cache memory to Windows (decommit): unused capacity first, then the coldest
    // slots (probation, then protected tails), never below a minimum working set. Call between tokens only.
    // Returns the bytes released.
    uint64_t shrink(uint64_t bytes);
    uint64_t live_bytes() const;
    bool has_spec_pending() const { return spec_pending_layer_ >= 0; }
    int32_t spec_pending_layer() const { return spec_pending_layer_; }

    Result<void> finish_spec(IoEngine& io, uint32_t cur_il,
                             const std::vector<uint8_t>* active_mask, uint64_t& spec_hits);

    void issue_spec(IoEngine& io, int io_fd, uint32_t next_il,
                    const uint32_t* top_experts, size_t n_candidates, uint64_t& spec_issued);

    // Resolves active expert groups for `il` (`grp_experts[0..n_grps-1]`), runs hit compute overlapped
    // with miss unbuffered IoRing DMA + `cb.overlap`, and executes miss subsets as they land.
    Result<void> dispatch_layer(IoEngine& io, int io_fd, uint32_t il, size_t M,
                                const uint32_t* grp_experts, size_t n_grps,
                                const MoERunCallbacks& cb, bool profile, uint64_t qpf,
                                uint64_t& hits, uint64_t& misses, double& io_ms);

private:
    struct LayerRuntime : MoELayerSpec {
        uint8_t cls = 0;
    };
    struct PoolSLRU {
        size_t  slot_begin = 0;
        size_t  slot_count = 0;
        size_t  slot_bytes = 0;
        size_t  piece_off[3]{};
        size_t  free_cursor = 0;
        size_t  cap_prob = 0;
        size_t  cap_prot = 0;
        size_t  size_prob = 0;
        size_t  size_prot = 0;
        size_t  retired = 0;
        int32_t prob_head = -1;
        int32_t prob_tail = -1;
        int32_t prot_head = -1;
        int32_t prot_tail = -1;
    };
    struct Slot {
        uint32_t expert_id = UINT32_MAX;
        uint8_t* base = nullptr;
        uint64_t in_use_gen = 0;
        int32_t  prev = -1;
        int32_t  next = -1;
        uint8_t  tier = 0; // 0=free/staging, 1=probation, 2=protected
        uint8_t  freq = 0;
        uint8_t  cls = 0;
        uint16_t head_pad[3]{};
    };
    struct SpecReq {
        uint32_t eid = 0;
        int32_t  slot_idx = -1;
    };

    bool     enabled_ = false;
    bool     elastic_ = false;
    size_t   min_live_slots_ = 0;
    uint32_t n_pieces_ = 3;
    uint32_t n_classes_ = 1;
    size_t   n_layers_ = 0;
    size_t   n_experts_ = 0;
    size_t   total_experts_ = 0;
    size_t   n_cache_slots_ = 0;
    size_t   n_staging_slots_ = 0;
    size_t   staging_slot_bytes_ = 0;
    PoolSLRU pools_[2]{};
    uint64_t cur_gen_ = 0;
    uint64_t access_count_ = 0;
    std::vector<LayerRuntime>   layers_;
    std::vector<Slot>           slots_;
    std::vector<int32_t>        expert_to_slot_;
    std::vector<uint8_t>        ghost_freq_;
    AsyncReadBatch              miss_batch_;
    AsyncReadBatch              spec_batch_;
    int32_t                     spec_pending_layer_ = -1;
    std::vector<SpecReq>        spec_pending_;
    std::vector<const uint8_t*> exp_ptrs_buf_;

    void unlink_slot(int32_t idx);
    void push_front(int32_t idx, uint8_t tier);
    void trim_prot(uint8_t cls);
    void touch_slot(int32_t idx);
    int32_t alloc_slot(uint8_t cls, uint32_t eid, uint64_t pin_gen);
    void build_reqs(uint32_t il, uint32_t e, size_t gi, Slot& s,
                    IoPriority prio, std::vector<IoReadRequest>& reqs, const uint8_t** ptrs_row);
};

} // namespace winfer
