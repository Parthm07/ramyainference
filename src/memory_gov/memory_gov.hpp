#pragma once

#include "core/types.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace winfer {

enum class GovState {
    Probe,
    Plan,
    Load,
    Steady,
    Tight,
    Shed,
    Emergency,
    Recover,
    IdleTrim,
};

const char* gov_state_name(GovState s);

enum class ArenaKind {
    HotLargePages,
    Hot4KHardMin,
    CacheOfferable,
    StreamingOnly,
};

const char* arena_kind_name(ArenaKind k);

struct MemorySnapshot {
    uint64_t total_phys = 0;
    uint64_t avail_phys = 0;
    uint64_t commit_total = 0;
    uint64_t commit_limit = 0;
    uint64_t own_working_set = 0;
    uint64_t own_private_bytes = 0;
    uint64_t headroom_ram = 0;
    uint64_t budget_ram = 0;
    uint64_t hysteresis = 0;
    bool low_mem_signal = false;
    bool high_mem_signal = false;

    bool has_dxgi_gpu = false;
    std::wstring gpu_name;
    uint64_t dedicated_vram = 0;
    uint64_t dxgi_budget = 0;
    uint64_t dxgi_usage = 0;
    uint64_t headroom_vram = 0;
    uint64_t budget_vram = 0;
    bool vram_display_attached = true;
    bool large_page_privilege = false;
    size_t large_page_min = 0;
};

struct Arena {
    void* base = nullptr;
    size_t size = 0;
    ArenaKind kind = ArenaKind::Hot4KHardMin;
    bool offered = false;
};

class MemoryGovernor {
public:
    MemoryGovernor() = default;
    ~MemoryGovernor();
    MemoryGovernor(const MemoryGovernor&) = delete;
    MemoryGovernor& operator=(const MemoryGovernor&) = delete;

    Result<MemorySnapshot> init(uint64_t desktop_headroom_override = 0);
    void shutdown();

    MemorySnapshot sample();
    GovState state() const { return state_; }
    GovState evaluate_transition(const MemorySnapshot& snap, uint64_t steady_high_seconds = 0);

    // Allocates hot arena following ARCHITECTURE §4.3 fallback ladder:
    // 1. MEM_LARGE_PAGES (single attempt if privilege present)
    // 2. 4 KiB pages + SetProcessWorkingSetSizeEx(HARDWS_MIN) + page touch
    // Fails cleanly only if system commit limit would be breached.
    Result<Arena> alloc_hot_arena(size_t bytes, bool try_large_pages = true);

    // Allocates an offerable cache arena (VirtualAlloc + OfferVirtualMemory/ReclaimVirtualMemory).
    Result<Arena> alloc_cache_arena(size_t bytes);
    void free_arena(Arena& a);

    // Offers/reclaims cache arena pages to OS under idle or memory pressure.
    bool offer_cache(Arena& a);
    // Returns true if memory contents are intact, false if OS discarded pages (cache miss).
    bool reclaim_cache(Arena& a);

    // Tests commit safety rule: CommitTotal + planned <= CommitLimit - 1 GiB
    bool check_commit_safe(const MemorySnapshot& snap, uint64_t planned_bytes) const;

    // Optional fault-injection callback for Slice 1 gate verification
    void set_shed_callback(std::function<void(GovState)> cb) { shed_cb_ = std::move(cb); }

private:
    GovState state_ = GovState::Probe;
    uint64_t avail_start_ = 0;
    uint64_t own_start_ = 0;
    uint64_t headroom_override_ = 0;
    void* low_notify_ = nullptr;
    void* high_notify_ = nullptr;
    std::vector<Arena*> tracked_;
    std::function<void(GovState)> shed_cb_;
};

} // namespace winfer
