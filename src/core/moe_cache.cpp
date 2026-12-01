#include "core/moe_cache.hpp"

#include "platform/os.hpp"
#include <algorithm>
#include <cstdio>

namespace winfer {

namespace {

inline uint64_t align_up_4k(uint64_t v) {
    return (v + 4095ull) & ~4095ull;
}

inline double qpc_now_ms(uint64_t qpf) {
    LARGE_INTEGER lc{};
    QueryPerformanceCounter(&lc);
    return (1000.0 * static_cast<double>(lc.QuadPart)) / static_cast<double>(qpf);
}

} // namespace

Result<void> MoEExpertCache::init(MemoryGovernor& gov, const MoECacheConfig& cfg,
                                  std::vector<MoELayerSpec> layer_specs,
                                  Arena& out_arena, uint32_t& out_cache_slots) {
    enabled_ = false;
    out_cache_slots = 0;
    n_classes_ = 1;
    n_pieces_ = (std::min)(uint32_t(3), (std::max)(uint32_t(1), cfg.n_pieces));
    n_layers_ = cfg.n_layers;
    n_experts_ = cfg.n_experts;
    total_experts_ = n_layers_ * n_experts_;
    if (n_layers_ == 0 || n_experts_ == 0 || layer_specs.size() < n_layers_) return {};

    layers_.resize(n_layers_);
    uint64_t min_lb = UINT64_MAX;
    uint64_t max_lb = 0;
    for (uint32_t il = 0; il < n_layers_; ++il) {
        static_cast<MoELayerSpec&>(layers_[il]) = layer_specs[il];
        uint64_t lb = 0;
        for (uint32_t p = 0; p < n_pieces_; ++p) lb += layers_[il].stride[p];
        if (lb > 0) {
            min_lb = (std::min)(min_lb, lb);
            max_lb = (std::max)(max_lb, lb);
        }
    }
    if (max_lb == 0) return {};

    const bool use_two_classes = (cfg.cache_slots == 0 && min_lb < max_lb && max_lb * 4 > min_lb * 5);
    n_classes_ = use_two_classes ? 2u : 1u;
    const uint64_t split_thresh = (min_lb + max_lb) / 2;

    uint64_t max_bytes[2][3]{};
    uint64_t class_weight[2]{};
    size_t class_max_experts[2]{};
    for (uint32_t il = 0; il < n_layers_; ++il) {
        uint64_t lb = 0;
        for (uint32_t p = 0; p < n_pieces_; ++p) lb += layers_[il].stride[p];
        if (lb == 0) {
            layers_[il].cls = 0;
            continue;
        }
        const uint8_t cls = (n_classes_ == 2 && lb > split_thresh) ? 1u : 0u;
        layers_[il].cls = cls;
        class_weight[cls] += (std::max)(1u, layers_[il].access_weight);
        class_max_experts[cls] += n_experts_;
        for (uint32_t p = 0; p < n_pieces_; ++p) {
            max_bytes[cls][p] = (std::max)(max_bytes[cls][p], layers_[il].stride[p]);
        }
    }
    for (uint32_t c = 0; c < n_classes_; ++c) {
        pools_[c] = PoolSLRU{};
        for (uint32_t p = 0; p < n_pieces_; ++p) {
            if (max_bytes[c][p] == 0) return {};
            pools_[c].piece_off[p] = pools_[c].slot_bytes;
            pools_[c].slot_bytes += static_cast<size_t>(align_up_4k(max_bytes[c][p] + 4096ull));
        }
    }
    staging_slot_bytes_ = (n_classes_ == 2)
        ? (std::max)(pools_[0].slot_bytes, pools_[1].slot_bytes)
        : pools_[0].slot_bytes;
    n_staging_slots_ = (std::min)(size_t(16), (std::max)(size_t(4), static_cast<size_t>(cfg.n_expert_used) * 2));
    const uint64_t staging_b = static_cast<uint64_t>(n_staging_slots_) * staging_slot_bytes_;
    const size_t min_slots = (std::min)(total_experts_, (std::max)(size_t(4), static_cast<size_t>(cfg.n_expert_used)));

    auto plan_counts = [&](uint64_t budget_cache_bytes, size_t out_cnt[2]) {
        if (n_classes_ == 1) {
            const size_t cap = static_cast<size_t>(budget_cache_bytes / pools_[0].slot_bytes);
            out_cnt[0] = (std::min)(total_experts_, (std::max)(min_slots, cap));
            out_cnt[1] = 0;
            return;
        }
        const uint64_t wsum = class_weight[0] + class_weight[1];
        uint64_t b1 = (wsum > 0) ? (budget_cache_bytes * class_weight[1] / wsum) : 0;
        const size_t min_c1 = (std::min)(class_max_experts[1], (std::max)(size_t(8), static_cast<size_t>(cfg.n_expert_used) * 2));
        const uint64_t min_b1 = static_cast<uint64_t>(min_c1) * pools_[1].slot_bytes;
        if (b1 < min_b1 && budget_cache_bytes > min_b1 * 3) b1 = min_b1;
        out_cnt[1] = (std::min)(class_max_experts[1], static_cast<size_t>(b1 / pools_[1].slot_bytes));
        const uint64_t used_b1 = static_cast<uint64_t>(out_cnt[1]) * pools_[1].slot_bytes;
        const uint64_t b0 = (budget_cache_bytes > used_b1) ? (budget_cache_bytes - used_b1) : 0;
        out_cnt[0] = (std::min)(class_max_experts[0], static_cast<size_t>(b0 / pools_[0].slot_bytes));
    };

    size_t cnt[2]{};
    if (cfg.cache_slots > 0) {
        cnt[0] = (std::min)(total_experts_, (std::max)(min_slots, static_cast<size_t>(cfg.cache_slots)));
    } else if (cfg.cache_mb > 0) {
        const uint64_t target_b = static_cast<uint64_t>(cfg.cache_mb) << 20;
        if (target_b <= static_cast<uint64_t>(min_slots) * pools_[0].slot_bytes) {
            cnt[0] = min_slots;
            if (n_classes_ == 2) n_classes_ = 1;
        } else {
            plan_counts(target_b, cnt);
        }
    } else {
        // Keep the full desktop headroom: a smaller reserve was measured to push Windows into memory pressure
        // (slower attention, less standby cache for buffered misses). Under real pressure shrink() gives memory back.
        auto budget_of = [](const MemorySnapshot& s3) -> uint64_t {
            const uint64_t reserve = s3.headroom_ram;
            const uint64_t avail_room = (s3.avail_phys > reserve + (256ull << 20))
                ? (s3.avail_phys - reserve - (256ull << 20)) : 0;
            const uint64_t commit_room = (s3.commit_limit > s3.commit_total + (256ull << 20))
                ? (s3.commit_limit - s3.commit_total - (256ull << 20)) : 0;
            return (std::min)(avail_room, commit_room);
        };
        uint64_t budget = budget_of(gov.sample());
        // Memory of a process that just exited (e.g. the previous run of this model) returns to Windows over a
        // second or two; sizing inside that window silently shrank or even disabled the cache (decode ~4x slower).
        // Re-sample while availability is still rising (one 200 ms check when settled, at most ~3 s).
        for (int i = 0; i < 15; ++i) {
            Sleep(200);
            const uint64_t b2 = budget_of(gov.sample());
            if (b2 <= budget + (64ull << 20)) break;
            budget = b2;
        }
        const uint64_t min_need = staging_b + static_cast<uint64_t>(min_slots) * staging_slot_bytes_;
        if (budget <= min_need) {
            std::fprintf(stderr, "[moe cache] DISABLED: only %.0f MiB of RAM budget available (need > %.0f MiB); "
                                 "experts will be read through the file mapping (much slower)\n",
                         budget / 1048576.0, min_need / 1048576.0);
            return {};
        }
        plan_counts(budget - staging_b, cnt);
    }

    auto arena_bytes_for = [&](const size_t c[2]) -> uint64_t {
        uint64_t b = staging_b;
        for (uint32_t k = 0; k < n_classes_; ++k) b += static_cast<uint64_t>(c[k]) * pools_[k].slot_bytes;
        return b;
    };

    Result<Arena> ca_r = gov.alloc_cache_arena(static_cast<size_t>(arena_bytes_for(cnt)));
    if (!ca_r && cfg.cache_slots == 0 && cfg.cache_mb == 0) {
        for (int attempt = 0; attempt < 6 && !ca_r; ++attempt) {
            size_t next_cnt[2] = { (cnt[0] * 7) / 8, (cnt[1] * 7) / 8 };
            if (next_cnt[0] + next_cnt[1] < min_slots) break;
            cnt[0] = next_cnt[0];
            cnt[1] = next_cnt[1];
            if (n_classes_ == 2 && cnt[1] < (std::max)(size_t(4), static_cast<size_t>(cfg.n_expert_used))) break;
            ca_r = gov.alloc_cache_arena(static_cast<size_t>(arena_bytes_for(cnt)));
        }
    }
    if (!ca_r) {
        std::fprintf(stderr, "[moe cache] DISABLED: cache arena allocation failed (%s); experts will be read through "
                             "the file mapping (much slower)\n", ca_r.error().message.c_str());
        return {};
    }

    out_arena = *ca_r;
    uint8_t* ptr = static_cast<uint8_t*>(out_arena.base);
    n_cache_slots_ = cnt[0] + cnt[1];
    const size_t total_slots = n_cache_slots_ + n_staging_slots_;
    slots_.assign(total_slots, Slot{});

    size_t cursor = 0;
    for (uint32_t c = 0; c < n_classes_; ++c) {
        PoolSLRU& P = pools_[c];
        P.slot_begin = cursor;
        P.slot_count = cnt[c];
        P.free_cursor = 0;
        P.cap_prot = (P.slot_count > 0) ? (std::max)(size_t(1), (P.slot_count * 3) / 4) : 0;
        P.cap_prob = P.slot_count - P.cap_prot;
        if (P.cap_prob == 0 && P.slot_count > 1) {
            P.cap_prob = 1;
            P.cap_prot = P.slot_count - 1;
        }
        P.size_prob = 0;
        P.size_prot = 0;
        P.prob_head = P.prob_tail = -1;
        P.prot_head = P.prot_tail = -1;
        for (size_t i = 0; i < P.slot_count; ++i) {
            slots_[cursor].base = ptr;
            slots_[cursor].cls = static_cast<uint8_t>(c);
            ptr += P.slot_bytes;
            ++cursor;
        }
    }
    for (size_t s = 0; s < n_staging_slots_; ++s) {
        slots_[cursor].base = ptr;
        slots_[cursor].cls = 0;
        ptr += staging_slot_bytes_;
        ++cursor;
    }

    cur_gen_ = 0;
    access_count_ = 0;
    spec_pending_layer_ = -1;
    spec_pending_.clear();
    expert_to_slot_.assign(total_experts_, -1);
    ghost_freq_.assign(total_experts_, 0);
    enabled_ = true;
    elastic_ = cfg.elastic && cfg.cache_mb == 0 && cfg.cache_slots == 0;
    min_live_slots_ = (std::max)(size_t(2) * cfg.n_expert_used, size_t(8));
    out_cache_slots = static_cast<uint32_t>(n_cache_slots_);
    return {};
}

void MoEExpertCache::shutdown(MemoryGovernor& gov, IoEngine& io, Arena& arena) {
    if (spec_batch_.active) (void)io.finish_read_batch(spec_batch_);
    if (miss_batch_.active) (void)io.finish_read_batch(miss_batch_);
    enabled_ = false;
    layers_.clear();
    slots_.clear();
    expert_to_slot_.clear();
    ghost_freq_.clear();
    spec_pending_.clear();
    spec_pending_layer_ = -1;
    exp_ptrs_buf_.clear();
    gov.free_arena(arena);
}

void MoEExpertCache::unlink_slot(int32_t idx) {
    auto& s = slots_[static_cast<size_t>(idx)];
    if (s.tier == 0) return;
    PoolSLRU& P = pools_[s.cls];
    int32_t& hd = (s.tier == 1) ? P.prob_head : P.prot_head;
    int32_t& tl = (s.tier == 1) ? P.prob_tail : P.prot_tail;
    size_t&  sz = (s.tier == 1) ? P.size_prob : P.size_prot;
    if (s.prev >= 0) slots_[static_cast<size_t>(s.prev)].next = s.next;
    else hd = s.next;
    if (s.next >= 0) slots_[static_cast<size_t>(s.next)].prev = s.prev;
    else tl = s.prev;
    s.prev = s.next = -1;
    s.tier = 0;
    if (sz > 0) --sz;
}

void MoEExpertCache::push_front(int32_t idx, uint8_t tier) {
    auto& s = slots_[static_cast<size_t>(idx)];
    PoolSLRU& P = pools_[s.cls];
    int32_t& hd = (tier == 1) ? P.prob_head : P.prot_head;
    int32_t& tl = (tier == 1) ? P.prob_tail : P.prot_tail;
    size_t&  sz = (tier == 1) ? P.size_prob : P.size_prot;
    s.prev = -1;
    s.next = hd;
    if (hd >= 0) slots_[static_cast<size_t>(hd)].prev = idx;
    else tl = idx;
    hd = idx;
    s.tier = tier;
    ++sz;
}

void MoEExpertCache::trim_prot(uint8_t cls) {
    PoolSLRU& P = pools_[cls];
    while (P.size_prot > P.cap_prot && P.prot_tail >= 0) {
        const int32_t vict = P.prot_tail;
        unlink_slot(vict);
        slots_[static_cast<size_t>(vict)].freq >>= 1;
        push_front(vict, 1);
    }
}

void MoEExpertCache::touch_slot(int32_t idx) {
    auto& s = slots_[static_cast<size_t>(idx)];
    PoolSLRU& P = pools_[s.cls];
    if (s.tier == 1) {
        unlink_slot(idx);
        s.freq = 1;
        push_front(idx, 2);
        trim_prot(s.cls);
    } else if (s.tier == 2) {
        if (s.freq < 255) ++s.freq;
        if (P.prot_head != idx) {
            unlink_slot(idx);
            push_front(idx, 2);
        }
    }
}

int32_t MoEExpertCache::alloc_slot(uint8_t cls, uint32_t eid, uint64_t pin_gen) {
    PoolSLRU& P = pools_[cls];
    int32_t idx = -1;
    if (P.free_cursor < P.slot_count) {
        idx = static_cast<int32_t>(P.slot_begin + P.free_cursor++);
    } else {
        for (int32_t cur = P.prob_tail; cur >= 0; cur = slots_[static_cast<size_t>(cur)].prev) {
            if (slots_[static_cast<size_t>(cur)].in_use_gen != pin_gen) { idx = cur; break; }
        }
        if (idx < 0) {
            for (int32_t cur = P.prot_tail; cur >= 0; cur = slots_[static_cast<size_t>(cur)].prev) {
                if (slots_[static_cast<size_t>(cur)].in_use_gen != pin_gen) { idx = cur; break; }
            }
        }
        if (idx < 0) return -1;
        auto& vs = slots_[static_cast<size_t>(idx)];
        if (vs.expert_id != UINT32_MAX && expert_to_slot_[vs.expert_id] == idx) {
            expert_to_slot_[vs.expert_id] = -1;
        }
        unlink_slot(idx);
    }
    auto& s = slots_[static_cast<size_t>(idx)];
    s.expert_id = eid;
    s.in_use_gen = pin_gen;
    s.freq = 0;
    s.cls = cls;
    return idx;
}

void MoEExpertCache::build_reqs(uint32_t il, uint32_t e, size_t, Slot& s,
                                IoPriority prio, std::vector<IoReadRequest>& reqs, const uint8_t** ptrs_row) {
    const auto& ml = layers_[il];
    const PoolSLRU& P = pools_[ml.cls];
    for (uint32_t p = 0; p < n_pieces_; ++p) {
        const uint64_t raw_off = ml.off[p] + static_cast<uint64_t>(e) * ml.stride[p];
        const uint64_t aligned_off = raw_off & ~4095ull;
        const uint32_t head_pad = static_cast<uint32_t>(raw_off - aligned_off);
        const uint32_t aligned_bytes = static_cast<uint32_t>(align_up_4k(head_pad + ml.stride[p]));
        s.head_pad[p] = static_cast<uint16_t>(head_pad);
        reqs.push_back(IoReadRequest{s.base + P.piece_off[p], aligned_off, aligned_bytes, prio, e});
        if (ptrs_row) ptrs_row[p] = s.base + P.piece_off[p] + head_pad;
    }
}

Result<void> MoEExpertCache::finish_spec(IoEngine& io, uint32_t cur_il,
                                         const std::vector<uint8_t>* active_mask, uint64_t& spec_hits) {
    if (spec_pending_layer_ < 0) return {};
    if (auto r = io.finish_read_batch(spec_batch_); !r) return r.error();
    const bool track_hit = active_mask && (static_cast<int32_t>(cur_il) == spec_pending_layer_);
    for (const auto& sr : spec_pending_) {
        auto& s = slots_[static_cast<size_t>(sr.slot_idx)];
        const PoolSLRU& P = pools_[s.cls];
        s.expert_id = sr.eid;
        expert_to_slot_[sr.eid] = sr.slot_idx;
        const uint8_t admit_tier = (ghost_freq_[sr.eid] >= 4 && P.cap_prot > 0) ? 2 : 1;
        push_front(sr.slot_idx, admit_tier);
        if (admit_tier == 2) trim_prot(s.cls);
        if (track_hit) {
            const uint32_t loc_e = sr.eid % static_cast<uint32_t>(n_experts_);
            if (loc_e < active_mask->size() && (*active_mask)[loc_e]) ++spec_hits;
        }
    }
    spec_pending_.clear();
    spec_pending_layer_ = -1;
    return {};
}

void MoEExpertCache::issue_spec(IoEngine& io, int io_fd, uint32_t next_il,
                                const uint32_t* top_experts, size_t n_candidates, uint64_t& spec_issued) {
    if (!enabled_ || next_il >= n_layers_ || spec_pending_layer_ >= 0) return;
    const uint8_t cls = layers_[next_il].cls;
    const uint64_t spec_gen = ++cur_gen_;
    std::vector<IoReadRequest> reqs;
    spec_pending_.clear();
    for (size_t k = 0; k < n_candidates && spec_pending_.size() < 2; ++k) {
        const uint32_t e = top_experts[k];
        const uint32_t eid = next_il * static_cast<uint32_t>(n_experts_) + e;
        if (expert_to_slot_[eid] >= 0) continue;
        const int32_t slot_idx = alloc_slot(cls, eid, spec_gen);
        if (slot_idx < 0) break;
        build_reqs(next_il, e, 0, slots_[static_cast<size_t>(slot_idx)],
                   IoPriority::P2_Speculative, reqs, nullptr);
        spec_pending_.push_back({eid, slot_idx});
        ++spec_issued;
    }
    if (!reqs.empty()) {
        if (io.begin_read_batch(io_fd, reqs, spec_batch_, 16)) {
            spec_pending_layer_ = static_cast<int32_t>(next_il);
        } else {
            for (const auto& sr : spec_pending_) {
                slots_[static_cast<size_t>(sr.slot_idx)].expert_id = UINT32_MAX;
            }
            spec_pending_.clear();
        }
    }
}

Result<void> MoEExpertCache::dispatch_layer(IoEngine& io, int io_fd, uint32_t il, size_t M,
                                            const uint32_t* grp_experts, size_t n_grps,
                                            const MoERunCallbacks& cb, bool profile, uint64_t qpf,
                                            uint64_t& hits, uint64_t& misses, double& io_ms) {
    exp_ptrs_buf_.resize(n_grps * 3);
    const uint64_t pin_gen = ++cur_gen_;
    access_count_ += n_grps;
    if (access_count_ >= 1024) {
        access_count_ = 0;
        for (uint8_t& gf : ghost_freq_) gf >>= 1;
    }

    const uint8_t cls = layers_[il].cls;
    const PoolSLRU& P = pools_[cls];

    std::vector<size_t> hit_idx, miss_idx;
    hit_idx.reserve(n_grps);
    miss_idx.reserve(n_grps);
    for (size_t gi = 0; gi < n_grps; ++gi) {
        const uint32_t eid = static_cast<uint32_t>(il * n_experts_ + grp_experts[gi]);
        uint8_t& gf = ghost_freq_[eid];
        gf = (gf <= 251) ? static_cast<uint8_t>(gf + 4) : 255;
        const int32_t slot_idx = expert_to_slot_[eid];
        if (slot_idx >= 0) {
            auto& s = slots_[static_cast<size_t>(slot_idx)];
            const PoolSLRU& SP = pools_[s.cls];
            s.in_use_gen = pin_gen;
            touch_slot(slot_idx);
            for (uint32_t p = 0; p < n_pieces_; ++p) {
                exp_ptrs_buf_[gi * 3 + p] = s.base + SP.piece_off[p] + s.head_pad[p];
            }
            hit_idx.push_back(gi);
            ++hits;
        } else {
            miss_idx.push_back(gi);
            ++misses;
        }
    }

    const size_t free_avail = (P.free_cursor < P.slot_count) ? (P.slot_count - P.free_cursor) : 0;
    const size_t unlocked_avail = (P.slot_count > hit_idx.size()) ? (P.slot_count - hit_idx.size()) : 0;
    const bool use_cached_insert = (!miss_idx.empty()) &&
        (miss_idx.size() <= unlocked_avail) &&
        (M <= 8 || miss_idx.size() <= free_avail);

    if (miss_idx.empty()) {
        if (!hit_idx.empty()) cb.compute(cb.ctx, hit_idx.data(), hit_idx.size(), exp_ptrs_buf_.data());
        if (cb.overlap) cb.overlap(cb.ctx);
        return {};
    }

    if (use_cached_insert) {
        std::vector<int32_t> alloc_slots;
        alloc_slots.reserve(miss_idx.size());
        std::vector<IoReadRequest> reqs;
        reqs.reserve(miss_idx.size() * n_pieces_);
        for (size_t gi : miss_idx) {
            const uint32_t e = grp_experts[gi];
            const uint32_t eid = static_cast<uint32_t>(il * n_experts_ + e);
            const int32_t s_idx = alloc_slot(cls, eid, pin_gen);
            alloc_slots.push_back(s_idx);
            build_reqs(il, e, gi, slots_[static_cast<size_t>(s_idx)], IoPriority::P0_Demand,
                       reqs, exp_ptrs_buf_.data() + gi * 3);
        }
        if (auto r = io.begin_read_batch(io_fd, reqs, miss_batch_, 32); !r) return r.error();
        if (!hit_idx.empty()) cb.compute(cb.ctx, hit_idx.data(), hit_idx.size(), exp_ptrs_buf_.data());
        if (cb.overlap) cb.overlap(cb.ctx);
        const double tio0 = profile ? qpc_now_ms(qpf) : 0.0;
        if (auto r = io.finish_read_batch(miss_batch_); !r) return r.error();
        if (profile) io_ms += qpc_now_ms(qpf) - tio0;
        for (size_t k = 0; k < miss_idx.size(); ++k) {
            const uint32_t eid = static_cast<uint32_t>(il * n_experts_ + grp_experts[miss_idx[k]]);
            const int32_t s_idx = alloc_slots[k];
            expert_to_slot_[eid] = s_idx;
            const uint8_t admit_tier = (ghost_freq_[eid] >= 6 && P.cap_prot > 0) ? 2 : 1;
            push_front(s_idx, admit_tier);
            if (admit_tier == 2) trim_prot(cls);
        }
        cb.compute(cb.ctx, miss_idx.data(), miss_idx.size(), exp_ptrs_buf_.data());
        return {};
    }

    const size_t wave_cap = (std::max)(size_t(1), n_staging_slots_ / 2);
    const size_t n_waves = (miss_idx.size() + wave_cap - 1) / wave_cap;
    auto kick_wave = [&](size_t w, std::vector<size_t>& wave_gi) -> Result<void> {
        wave_gi.clear();
        const size_t b = w * wave_cap;
        const size_t e_end = (std::min)(miss_idx.size(), b + wave_cap);
        const size_t stg_base = n_cache_slots_ + (w & 1) * wave_cap;
        std::vector<IoReadRequest> reqs;
        reqs.reserve((e_end - b) * n_pieces_);
        for (size_t k = b; k < e_end; ++k) {
            const size_t gi = miss_idx[k];
            wave_gi.push_back(gi);
            build_reqs(il, grp_experts[gi], gi, slots_[stg_base + (k - b)], IoPriority::P0_Demand,
                       reqs, exp_ptrs_buf_.data() + gi * 3);
        }
        return io.begin_read_batch(io_fd, reqs, miss_batch_, 32);
    };

    std::vector<size_t> cur_wave, next_wave;
    if (auto r = kick_wave(0, cur_wave); !r) return r.error();
    if (!hit_idx.empty()) cb.compute(cb.ctx, hit_idx.data(), hit_idx.size(), exp_ptrs_buf_.data());
    if (cb.overlap) cb.overlap(cb.ctx);
    for (size_t w = 0; w < n_waves; ++w) {
        const double tio0 = profile ? qpc_now_ms(qpf) : 0.0;
        if (auto r = io.finish_read_batch(miss_batch_); !r) return r.error();
        if (profile) io_ms += qpc_now_ms(qpf) - tio0;
        std::vector<size_t> run_wave = std::move(cur_wave);
        if (w + 1 < n_waves) {
            if (auto r = kick_wave(w + 1, next_wave); !r) return r.error();
            cur_wave = std::move(next_wave);
        }
        cb.compute(cb.ctx, run_wave.data(), run_wave.size(), exp_ptrs_buf_.data());
    }
    return {};
}

uint64_t MoEExpertCache::live_bytes() const {
    uint64_t b = 0;
    for (uint32_t c = 0; c < n_classes_; ++c) b += static_cast<uint64_t>(pools_[c].slot_count - pools_[c].retired) * pools_[c].slot_bytes;
    return b;
}

uint64_t MoEExpertCache::shrink(uint64_t bytes) {
    if (!enabled_ || bytes == 0 || spec_pending_layer_ >= 0) return 0;
    uint64_t released = 0;
    auto decommit = [&](uint8_t* base, size_t len) {
        if (VirtualFree(base, len, MEM_DECOMMIT)) released += len;
    };
    // 1. never-used capacity at the end of each pool
    for (uint32_t c = 0; c < n_classes_ && released < bytes; ++c) {
        PoolSLRU& P = pools_[c];
        while (P.slot_count > P.free_cursor && released < bytes &&
               (P.slot_count - P.retired) > min_live_slots_) {
            --P.slot_count;
            decommit(slots_[P.slot_begin + P.slot_count].base, P.slot_bytes);
        }
    }
    // 2. coldest cached slots, taken from the pool with the most live slots
    while (released < bytes) {
        int best = -1;
        size_t best_live = 0;
        for (uint32_t c = 0; c < n_classes_; ++c) {
            const size_t live = pools_[c].slot_count - pools_[c].retired;
            if (live > min_live_slots_ && live > best_live) { best = static_cast<int>(c); best_live = live; }
        }
        if (best < 0) break;
        PoolSLRU& P = pools_[best];
        int32_t idx = (P.prob_tail >= 0) ? P.prob_tail : P.prot_tail;
        if (idx < 0) break; // nothing resident to drop in this pool
        Slot& sl = slots_[static_cast<size_t>(idx)];
        if (sl.expert_id != UINT32_MAX && expert_to_slot_[sl.expert_id] == idx) expert_to_slot_[sl.expert_id] = -1;
        unlink_slot(idx);
        sl.expert_id = UINT32_MAX;
        sl.tier = 3; // retired: in no list, never handed out again
        ++P.retired;
        decommit(sl.base, P.slot_bytes);
    }
    // keep the protected/probation split proportional to the remaining live slots
    for (uint32_t c = 0; c < n_classes_; ++c) {
        PoolSLRU& P = pools_[c];
        const size_t live = P.slot_count - P.retired;
        P.cap_prot = (live > 1) ? (std::max)(size_t(1), (live * 3) / 4) : live;
        P.cap_prob = live - P.cap_prot;
        trim_prot(static_cast<uint8_t>(c));
    }
    return released;
}

} // namespace winfer
