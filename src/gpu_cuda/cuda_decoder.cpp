#include "gpu_cuda/cuda_decoder.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace winfer::cuda {

namespace {
size_t q8p8_bytes(uint32_t rows, uint32_t cols) { return size_t(rows) * (cols / 32) * 34; }
} // namespace

CudaDenseDecoder::~CudaDenseDecoder() {
    shutdown();
}

Result<void> CudaDenseDecoder::check(CUresult r, const char* what) const {
    if (r == CUDA_SUCCESS) return {};
    return fail(std::string("cuda decode: ") + what + " failed: " + error_string(*api_, r));
}

Result<void> CudaDenseDecoder::supports(const DenseDecoderDesc& d) {
    if (d.n_layer == 0 || d.layers.size() != d.n_layer) return fail("cuda decode: bad layer count");
    if (d.head_dim != 64 && d.head_dim != 128 && d.head_dim != 256) return fail("cuda decode: head_dim must be 64/128/256");
    if (d.n_kv == 0 || d.n_head % d.n_kv != 0) return fail("cuda decode: n_head must be a multiple of n_kv");
    if (d.n_embd % 32 || d.n_ff % 32 || (d.n_head * d.head_dim) % 32) return fail("cuda decode: dims must be multiples of 32");
    if (!d.rope_inv_freq || !d.output_norm || !d.lm_head) return fail("cuda decode: missing tensors");
    if (d.max_ctx == 0) return fail("cuda decode: max_ctx is 0");
    return {};
}

uint64_t CudaDenseDecoder::vram_bytes(const DenseDecoderDesc& d) {
    const uint64_t q_dim = uint64_t(d.n_head) * d.head_dim, kv_dim = uint64_t(d.n_kv) * d.head_dim;
    uint64_t per_layer = q8p8_bytes(uint32_t(q_dim + 2 * kv_dim), d.n_embd) + q8p8_bytes(d.n_embd, uint32_t(q_dim)) +
                         q8p8_bytes(2 * d.n_ff, d.n_embd) + q8p8_bytes(d.n_embd, d.n_ff) +
                         (2ull * d.n_embd + 2ull * d.head_dim) * 4;
    per_layer += 2ull * kv_dim * d.max_ctx * 2; // BF16 K + V
    const uint64_t split_floats = uint64_t(kAttnSplits) * d.n_head * (d.head_dim + 2ull);
    const uint64_t acts = ((3ull * d.n_embd + q_dim + 2 * kv_dim + q_dim + split_floats + 3ull * d.n_ff + d.vocab + kArgmaxBlocks * 2ull + 1ull) * kMaxBatch + d.head_dim) * 4 + 4096;
    return per_layer * d.n_layer + q8p8_bytes(d.vocab, d.n_embd) + d.n_embd * 4ull + acts;
}

Result<CUdeviceptr> CudaDenseDecoder::alloc(size_t bytes) {
    CUdeviceptr p = 0;
    if (auto r = check(api_->cuMemAlloc(&p, bytes), "cuMemAlloc"); !r) return r.error();
    allocs_.push_back(p);
    alloc_bytes_ += bytes;
    return p;
}

Result<CUdeviceptr> CudaDenseDecoder::upload(const void* host, size_t bytes) {
    auto p = alloc(bytes);
    if (!p) return p;
    if (auto r = check(api_->cuMemcpyHtoDAsync(*p, host, bytes, be_->stream()), "upload"); !r) return r.error();
    return p;
}

Result<void> CudaDenseDecoder::init(CudaBackend& be, const DenseDecoderDesc& d) {
    shutdown();
    if (auto r = supports(d); !r) return r;
    if (!be.is_ready()) return fail("cuda decode: backend not ready");
    be_ = &be;
    api_ = be.api();
    d_ = d;
    if (auto r = be.make_current(); !r) return r;

    // Room check against VRAM that is free once the prefill weight cache is dropped.
    be.recompute_cache_budget();
    size_t free_b = 0, total_b = 0;
    api_->cuMemGetInfo(&free_b, &total_b);
    const uint64_t need = vram_bytes(d);
    const uint64_t reserve = 256ull << 20;
    if (need + reserve > free_b) {
        return fail("cuda decode: model needs " + std::to_string(need >> 20) + " MiB of VRAM, " +
                    std::to_string(free_b >> 20) + " MiB free");
    }

    auto ok = [&]() -> Result<void> {
        for (const char* nm : {"q8p8_gemv", "q8p8_gemv_coop1", "q8p8_gemv_coop4", "rmsnorm_f32", "add_rmsnorm_f32", "qk_norm_rope_kv", "attn_combine", "swiglu_f32", "argmax_stage1", "argmax_stage2"}) {
            auto f = be.function(nm);
            if (!f) return f.error();
            CUfunction fn = *f;
            if (!std::strcmp(nm, "q8p8_gemv")) f_gemv_ = fn;
            else if (!std::strcmp(nm, "q8p8_gemv_coop1")) f_gemv_coop1_ = fn;
            else if (!std::strcmp(nm, "q8p8_gemv_coop4")) f_gemv_coop4_ = fn;
            else if (!std::strcmp(nm, "rmsnorm_f32")) f_rms_ = fn;
            else if (!std::strcmp(nm, "add_rmsnorm_f32")) f_add_rms_ = fn;
            else if (!std::strcmp(nm, "qk_norm_rope_kv")) f_qk_ = fn;
            else if (!std::strcmp(nm, "attn_combine")) f_attn_comb_ = fn;
            else if (!std::strcmp(nm, "swiglu_f32")) f_swiglu_ = fn;
            else if (!std::strcmp(nm, "argmax_stage1")) f_argmax1_ = fn;
            else f_argmax2_ = fn;
        }
        const char* attn_name = d.head_dim == 64 ? "attn_decode_hd64" : d.head_dim == 128 ? "attn_decode_hd128" : "attn_decode_hd256";
        auto fa = be.function(attn_name);
        if (!fa) return fa.error();
        f_attn_ = *fa;
        const uint32_t gqa = d.n_head / d.n_kv;
        has_gqa_split_ = (gqa == 2u || gqa == 4u);
        if (has_gqa_split_) {
            const char* sname = (gqa == 2u)
                ? (d.head_dim == 64 ? "attn_gqa2_split_hd64" : d.head_dim == 128 ? "attn_gqa2_split_hd128" : "attn_gqa2_split_hd256")
                : (d.head_dim == 64 ? "attn_gqa4_split_hd64" : d.head_dim == 128 ? "attn_gqa4_split_hd128" : "attn_gqa4_split_hd256");
            auto fs = be.function(sname);
            if (!fs) return fs.error();
            f_attn_split_ = *fs;
        }

        const uint32_t E = d.n_embd, F = d.n_ff, hd = d.head_dim;
        const uint32_t q_dim = d.n_head * hd, kv_dim = d.n_kv * hd;
        const size_t qb = q8p8_bytes(q_dim, E), kb = q8p8_bytes(kv_dim, E), gb = q8p8_bytes(F, E);
        layers_.resize(d.n_layer);
        for (uint32_t l = 0; l < d.n_layer; ++l) {
            const auto& hl = d.layers[l];
            DevLayer& dl = layers_[l];
            auto a = upload(hl.attn_norm, E * 4); if (!a) return a.error(); dl.attn_norm = *a;
            a = upload(hl.ffn_norm, E * 4); if (!a) return a.error(); dl.ffn_norm = *a;
            a = upload(hl.q_norm, hd * 4); if (!a) return a.error(); dl.q_norm = *a;
            a = upload(hl.k_norm, hd * 4); if (!a) return a.error(); dl.k_norm = *a;
            // Q|K|V and gate|up are concatenated row-wise (all panels full: dims are multiples of 8), so each
            // pair/triple is one GEMV; the panel-8 layout makes the concatenation a plain byte append.
            a = alloc(qb + 2 * kb); if (!a) return a.error(); dl.qkv = *a;
            CUstream st = be.stream();
            if (auto r = check(api_->cuMemcpyHtoDAsync(dl.qkv, hl.q, qb, st), "upload q"); !r) return r;
            if (auto r = check(api_->cuMemcpyHtoDAsync(dl.qkv + qb, hl.k, kb, st), "upload k"); !r) return r;
            if (auto r = check(api_->cuMemcpyHtoDAsync(dl.qkv + qb + kb, hl.v, kb, st), "upload v"); !r) return r;
            a = upload(hl.o, q8p8_bytes(E, q_dim)); if (!a) return a.error(); dl.o = *a;
            a = alloc(2 * gb); if (!a) return a.error(); dl.gate_up = *a;
            if (auto r = check(api_->cuMemcpyHtoDAsync(dl.gate_up, hl.gate, gb, st), "upload gate"); !r) return r;
            if (auto r = check(api_->cuMemcpyHtoDAsync(dl.gate_up + gb, hl.up, gb, st), "upload up"); !r) return r;
            a = upload(hl.down, q8p8_bytes(E, F)); if (!a) return a.error(); dl.down = *a;
            // Synchronize per layer: source pages may be memory-mapped and pageable copies are staged anyway.
            if (auto r = check(api_->cuStreamSynchronize(st), "sync"); !r) return r;
        }
        auto a = upload(d.output_norm, E * 4); if (!a) return a.error(); out_norm_ = *a;
        a = upload(d.lm_head, q8p8_bytes(d.vocab, E)); if (!a) return a.error(); lm_head_ = *a;
        a = upload(d.rope_inv_freq, hd / 2 * 4); if (!a) return a.error(); inv_freq_ = *a;

        kv_layer_elems_ = size_t(d.n_kv) * d.max_ctx * hd;
        const size_t kv_bytes = kv_layer_elems_ * d.n_layer * 2;
        a = alloc(kv_bytes); if (!a) return a.error(); k_cache_ = *a;
        a = alloc(kv_bytes); if (!a) return a.error(); v_cache_ = *a;
        if (auto r = check(api_->cuMemsetD8Async(k_cache_, 0, kv_bytes, be.stream()), "memset k"); !r) return r;
        if (auto r = check(api_->cuMemsetD8Async(v_cache_, 0, kv_bytes, be.stream()), "memset v"); !r) return r;

        const std::pair<CUdeviceptr*, size_t> bufs[] = {
            {&hidden_, size_t(kMaxBatch) * E}, {&xn_, size_t(kMaxBatch) * E}, {&qkv_, size_t(kMaxBatch) * (size_t(q_dim) + 2 * kv_dim)},
            {&attn_, size_t(kMaxBatch) * q_dim}, {&attn_split_, size_t(kMaxBatch) * kAttnSplits * d.n_head * (hd + 2)}, {&proj_, size_t(kMaxBatch) * E},
            {&gu_, size_t(kMaxBatch) * 2 * size_t(F)}, {&mid_, size_t(kMaxBatch) * F}, {&logits_, size_t(kMaxBatch) * d.vocab},
            {&argmax_val_, size_t(kMaxBatch) * kArgmaxBlocks}, {&argmax_idx_, size_t(kMaxBatch) * kArgmaxBlocks},
            {&argmax_out_, size_t(kMaxBatch)}, {&pos_, 4}};
        for (const auto& [dst, n] : bufs) {
            a = alloc(n * 4); if (!a) return a.error(); *dst = *a;
        }
        if (auto r = check(api_->cuMemAllocHost(&host_, 64 + size_t(kMaxBatch) * (size_t(E) + d.vocab) * 4), "cuMemAllocHost"); !r) return r;
        host_pos_ = static_cast<uint32_t*>(host_);
        host_argmax_ = host_pos_ + 1;
        host_x_ = reinterpret_cast<float*>(static_cast<char*>(host_) + 64);
        host_logits_ = host_x_ + size_t(kMaxBatch) * E;
        if (auto r = check(api_->cuStreamSynchronize(be.stream()), "sync"); !r) return r;

        // Prefill matmuls (CudaBackend::matmul_q8_0_panel8) reuse these copies instead of caching their own.
        for (uint32_t l = 0; l < d.n_layer; ++l) {
            const auto& hl = d.layers[l];
            const DevLayer& dl = layers_[l];
            be.register_external_weight(hl.q, dl.qkv, qb);
            be.register_external_weight(hl.k, dl.qkv + qb, kb);
            be.register_external_weight(hl.v, dl.qkv + qb + kb, kb);
            be.register_external_weight(hl.o, dl.o, q8p8_bytes(E, q_dim));
            be.register_external_weight(hl.gate, dl.gate_up, gb);
            be.register_external_weight(hl.up, dl.gate_up + gb, gb);
            be.register_external_weight(hl.down, dl.down, q8p8_bytes(E, F));
        }
        be.register_external_weight(d.lm_head, lm_head_, q8p8_bytes(d.vocab, E));
        return {};
    }();
    if (!ok) {
        shutdown();
        return ok;
    }
    be.recompute_cache_budget(); // whatever VRAM is left serves the prefill weight cache
    const char* penv = std::getenv("RI_CUDA_PROFILE");
    prof_enabled_ = (penv && penv[0] == '1');
    prof_steps_ = 0;
    prof_ = ProfAccum{};
    if (prof_enabled_) {
        const size_t need_ev = 4 + size_t(d.n_layer) * 9 + 4;
        prof_evs_.resize(need_ev, nullptr);
        for (auto& e : prof_evs_) {
            if (auto r = check(api_->cuEventCreate(&e, 0), "prof event"); !r) {
                shutdown();
                return r;
            }
        }
    }
    ready_ = true;
    return {};
}

void CudaDenseDecoder::destroy_graphs() {
    for (uint32_t i = 0; i < kGraphSlots; ++i) {
        if (exec_[i] && api_->cuGraphExecDestroy) api_->cuGraphExecDestroy(exec_[i]);
        if (graph_[i] && api_->cuGraphDestroy) api_->cuGraphDestroy(graph_[i]);
        exec_[i] = nullptr;
        graph_[i] = nullptr;
        graph_tried_[i] = false;
    }
    graph_ok_ = false;
}

void CudaDenseDecoder::print_profile() const {
    if (!prof_enabled_ || prof_steps_ == 0) return;
    const double n = static_cast<double>(prof_steps_);
    const double kern_sum = (prof_.rms_ms + prof_.qkv_ms + prof_.qk_rope_ms + prof_.attn_ms +
                             prof_.o_ms + prof_.gu_ms + prof_.swiglu_ms + prof_.down_ms + prof_.lm_ms) / n;
    const double xfer_sum = (prof_.h2d_ms + prof_.d2h_ms) / n;
    const double wall = prof_.wall_ms / n;
    std::fprintf(stderr,
        "[cuda_dec prof, %u steps] wall=%.3f ms (%.1f t/s) | kernels=%.3f ms | xfer=%.3f ms (h2d=%.3f d2h=%.3f) | gap=%.3f ms\n"
        "  qkv=%.3f | qk_rope=%.3f | attn=%.3f | o=%.3f | gu=%.3f | swiglu=%.3f | down=%.3f | rms=%.3f | lm=%.3f ms\n",
        prof_steps_, wall, 1000.0 / wall, kern_sum, xfer_sum, prof_.h2d_ms / n, prof_.d2h_ms / n,
        wall - kern_sum - xfer_sum,
        prof_.qkv_ms / n, prof_.qk_rope_ms / n, prof_.attn_ms / n, prof_.o_ms / n,
        prof_.gu_ms / n, prof_.swiglu_ms / n, prof_.down_ms / n, prof_.rms_ms / n, prof_.lm_ms / n);
}

void CudaDenseDecoder::shutdown() {
    if (!api_) return;
    (void)be_->make_current();
    print_profile();
    destroy_graphs();
    for (CUevent e : prof_evs_) if (e) api_->cuEventDestroy(e);
    prof_evs_.clear();
    prof_enabled_ = false;
    prof_steps_ = 0;
    if (be_ && ready_) be_->drop_external_weights();
    for (CUdeviceptr p : allocs_) api_->cuMemFree(p);
    allocs_.clear();
    alloc_bytes_ = 0;
    if (host_) api_->cuMemFreeHost(host_);
    host_ = nullptr;
    host_pos_ = nullptr;
    host_argmax_ = nullptr;
    host_x_ = host_logits_ = nullptr;
    layers_.clear();
    ready_ = false;
}

Result<void> CudaDenseDecoder::launch(CUfunction f, unsigned grid_x, unsigned grid_y, unsigned block, void** args,
                                      unsigned grid_z) {
    return check(api_->cuLaunchKernel(f, grid_x, grid_y, grid_z, block, 1, 1, 0, be_->stream(), args, nullptr), "launch");
}

Result<void> CudaDenseDecoder::gemv(CUdeviceptr x, CUdeviceptr w, CUdeviceptr y, uint32_t m, uint32_t n, uint32_t k) {
    const unsigned panels = (n + 7) / 8;
    if (panels <= 2048u && k >= 128u && f_gemv_coop1_ && f_gemv_coop4_) {
        if (m == 1u) {
            void* args[] = {&x, &w, &y, &n, &k};
            return launch(f_gemv_coop1_, panels, 1, 128, args);
        }
        for (uint32_t m0 = 0; m0 < m; m0 += 4) {
            uint32_t mc = (m - m0 < 4u) ? (m - m0) : 4u;
            CUdeviceptr xm = x + size_t(m0) * k * 4;
            CUdeviceptr ym = y + size_t(m0) * n * 4;
            void* args[] = {&xm, &w, &ym, &mc, &n, &k};
            if (auto r = launch(f_gemv_coop4_, panels, 1, 128, args); !r) return r;
        }
        return {};
    }
    const unsigned blocks = (panels + 3) / 4;
    for (uint32_t m0 = 0; m0 < m; m0 += 4) {
        uint32_t mc = (m - m0 < 4u) ? (m - m0) : 4u;
        CUdeviceptr xm = x + size_t(m0) * k * 4;
        CUdeviceptr ym = y + size_t(m0) * n * 4;
        void* args[] = {&xm, &w, &ym, &mc, &n, &k};
        if (auto r = launch(f_gemv_, blocks, 1, 128, args); !r) return r;
    }
    return {};
}

Result<void> CudaDenseDecoder::enqueue_step(uint32_t m, uint32_t logits_mode, bool long_ctx) {
    CUstream st = be_->stream();
    uint32_t E = d_.n_embd, F = d_.n_ff, hd = d_.head_dim, n_head = d_.n_head, n_kv = d_.n_kv, max_ctx = d_.max_ctx;
    const uint32_t q_dim = n_head * hd, kv_dim = n_kv * hd;
    float eps = d_.rms_eps;
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const uint32_t gi = ((long_ctx ? kMaxBatch : 0u) + (m - 1u)) * 5u + logits_mode;
    size_t ei = 0;
    auto rec = [&]() { if (prof_enabled_ && m == 1u && !exec_[gi] && ei < prof_evs_.size()) api_->cuEventRecord(prof_evs_[ei++], st); };
    rec();
    if (auto r = check(api_->cuMemcpyHtoDAsync(pos_, host_pos_, 4, st), "upload pos"); !r) return r;
    if (auto r = check(api_->cuMemcpyHtoDAsync(hidden_, host_x_, size_t(m) * E * 4, st), "upload x"); !r) return r;
    rec();
    const unsigned norm_threads = ((E & 3u) == 0u) ? ((E >= 1024u) ? 256u : (((E >> 2) + 31u) / 32u) * 32u) : (E >= 1024u ? 1024u : ((E + 31u) / 32u) * 32u);
    {
        CUdeviceptr w = layers_[0].attn_norm;
        void* args[] = {&hidden_, &w, &xn_, &E, &eps};
        if (auto r = launch(f_rms_, 1, m, norm_threads, args); !r) return r;
        rec();
    }
    for (uint32_t l = 0; l < d_.n_layer; ++l) {
        const DevLayer& L = layers_[l];
        if (auto r = gemv(xn_, L.qkv, qkv_, m, q_dim + 2 * kv_dim, E); !r) return r;
        rec();
        {
            CUdeviceptr qn = L.q_norm, kn = L.k_norm;
            CUdeviceptr kc = k_cache_ + size_t(l) * kv_layer_elems_ * 2, vc = v_cache_ + size_t(l) * kv_layer_elems_ * 2;
            void* args[] = {&qkv_, &qn, &kn, &inv_freq_, &pos_, &kc, &vc, &n_head, &n_kv, &hd, &max_ctx, &eps};
            if (auto r = launch(f_qk_, n_head + 2 * n_kv, m, hd / 2, args); !r) return r;
            rec();
            if (long_ctx) {
                uint32_t ns = kAttnSplits;
                void* aargs[] = {&qkv_, &kc, &vc, &attn_, &attn_split_, &pos_, &n_head, &n_kv, &max_ctx, &scale, &ns};
                if (auto r = launch(f_attn_split_, n_kv, m, 256, aargs, ns); !r) return r;
                void* cargs[] = {&attn_split_, &attn_, &pos_, &n_head, &hd, &ns};
                if (auto r = launch(f_attn_comb_, n_head, m, hd, cargs); !r) return r;
            } else {
                void* aargs[] = {&qkv_, &kc, &vc, &attn_, &pos_, &n_head, &n_kv, &max_ctx, &scale};
                if (auto r = launch(f_attn_, n_head, m, 512, aargs); !r) return r;
            }
            rec();
        }
        if (auto r = gemv(attn_, L.o, proj_, m, E, q_dim); !r) return r;
        rec();
        {
            CUdeviceptr w = L.ffn_norm;
            void* args[] = {&hidden_, &proj_, &w, &xn_, &E, &eps};
            if (auto r = launch(f_add_rms_, 1, m, norm_threads, args); !r) return r;
            rec();
        }
        if (auto r = gemv(xn_, L.gate_up, gu_, m, 2 * F, E); !r) return r;
        rec();
        {
            void* args[] = {&gu_, &mid_, &F};
            if (auto r = launch(f_swiglu_, (F + 255) / 256, m, 256, args); !r) return r;
            rec();
        }
        if (auto r = gemv(mid_, L.down, proj_, m, E, F); !r) return r;
        rec();
        {
            CUdeviceptr w = (l + 1 < d_.n_layer) ? layers_[l + 1].attn_norm : out_norm_;
            void* args[] = {&hidden_, &proj_, &w, &xn_, &E, &eps};
            if (auto r = launch(f_add_rms_, 1, m, norm_threads, args); !r) return r;
            rec();
        }
    }
    if (logits_mode != 0u) {
        const bool want_all = (logits_mode == 2u || logits_mode == 4u) && m > 1u;
        const bool argmax_only = (logits_mode == 3u || logits_mode == 4u);
        const uint32_t lm_m = want_all ? m : 1u;
        const CUdeviceptr lm_x = want_all ? xn_ : (xn_ + size_t(m - 1u) * E * 4);
        if (auto r = gemv(lm_x, lm_head_, logits_, lm_m, d_.vocab, E); !r) return r;
        if (argmax_only) {
            uint32_t v = d_.vocab, nb = kArgmaxBlocks;
            void* a1[] = {&logits_, &argmax_val_, &argmax_idx_, &v, &nb};
            if (auto r = launch(f_argmax1_, nb, lm_m, 256, a1); !r) return r;
            void* a2[] = {&argmax_val_, &argmax_idx_, &argmax_out_, &nb};
            if (auto r = launch(f_argmax2_, 1, lm_m, 256, a2); !r) return r;
            rec();
            if (auto r = check(api_->cuMemcpyDtoHAsync(host_argmax_, argmax_out_, size_t(lm_m) * 4, st), "download argmax"); !r) return r;
            rec();
        } else {
            rec();
            if (auto r = check(api_->cuMemcpyDtoHAsync(host_logits_, logits_, size_t(lm_m) * d_.vocab * 4, st), "download logits"); !r) return r;
            rec();
        }
    }
    return {};
}

Result<void> CudaDenseDecoder::step(const float* x, uint32_t pos, float* logits) {
    return step_batch(x, 1, pos, logits, false, nullptr);
}

Result<void> CudaDenseDecoder::step_batch(const float* x, uint32_t n_tokens, uint32_t pos0, float* logits,
                                          bool all_token_logits, uint32_t* out_argmax) {
    if (n_tokens == 0) return {};
    if (!ready_) return fail("cuda decode: not initialized");
    if (n_tokens > kMaxBatch) return fail("cuda decode: batch size exceeds kMaxBatch");
    if (pos0 + n_tokens > d_.max_ctx) return fail("cuda decode: position beyond max_ctx");
    if (auto r = be_->make_current(); !r) return r;
    std::memcpy(host_x_, x, size_t(n_tokens) * d_.n_embd * 4);
    *host_pos_ = pos0;
    const bool want_all = all_token_logits && n_tokens > 1u;
    const uint32_t mode = logits ? (want_all ? 2u : 1u) : (out_argmax ? (want_all ? 4u : 3u) : 0u);
    const bool long_ctx = has_gqa_split_ && (pos0 + n_tokens >= kLongCtxThresh);
    const uint32_t gi = ((long_ctx ? kMaxBatch : 0u) + (n_tokens - 1u)) * 5u + mode;
    CUstream st = be_->stream();

    const char* env = std::getenv("RI_CUDA_GRAPH");
    const bool graphs_allowed = !prof_enabled_ && !(env && env[0] == '0') && api_->cuStreamBeginCapture && api_->cuStreamEndCapture &&
                                api_->cuGraphInstantiateWithFlags && api_->cuGraphLaunch;
    if (graphs_allowed && !graph_tried_[gi]) {
        graph_tried_[gi] = true;
        // Capture once; replays read the new position and embedding from the same pinned buffers.
        if (api_->cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
            auto er = enqueue_step(n_tokens, mode, long_ctx);
            CUgraph g = nullptr;
            const CUresult ec = api_->cuStreamEndCapture(st, &g);
            if (er && ec == CUDA_SUCCESS && g) {
                CUgraphExec ex = nullptr;
                if (api_->cuGraphInstantiateWithFlags(&ex, g, 0) == CUDA_SUCCESS && ex) {
                    graph_[gi] = g;
                    exec_[gi] = ex;
                    graph_ok_ = true;
                } else if (api_->cuGraphDestroy) {
                    api_->cuGraphDestroy(g);
                }
            } else if (g && api_->cuGraphDestroy) {
                api_->cuGraphDestroy(g);
            }
        }
    }
    const auto t0_wall = (prof_enabled_ && n_tokens == 1u) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (exec_[gi]) {
        if (auto r = check(api_->cuGraphLaunch(exec_[gi], st), "cuGraphLaunch"); !r) return r;
    } else {
        if (auto r = enqueue_step(n_tokens, mode, long_ctx); !r) return r;
    }
    if (auto r = check(api_->cuStreamSynchronize(st), "sync step"); !r) return r;
    if (prof_enabled_ && n_tokens == 1u && !exec_[gi]) {
        const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_wall).count();
        prof_.wall_ms += wms;
        auto dt = [&](size_t a, size_t b) {
            float ms = 0.0f;
            api_->cuEventElapsedTime(&ms, prof_evs_[a], prof_evs_[b]);
            return double(ms);
        };
        size_t ei = 0;
        prof_.h2d_ms += dt(ei, ei + 1); ei += 1;
        prof_.rms_ms += dt(ei, ei + 1); ei += 1;
        for (uint32_t l = 0; l < d_.n_layer; ++l) {
            prof_.qkv_ms += dt(ei, ei + 1); ei += 1;
            prof_.qk_rope_ms += dt(ei, ei + 1); ei += 1;
            prof_.attn_ms += dt(ei, ei + 1); ei += 1;
            prof_.o_ms += dt(ei, ei + 1); ei += 1;
            prof_.rms_ms += dt(ei, ei + 1); ei += 1;
            prof_.gu_ms += dt(ei, ei + 1); ei += 1;
            prof_.swiglu_ms += dt(ei, ei + 1); ei += 1;
            prof_.down_ms += dt(ei, ei + 1); ei += 1;
            prof_.rms_ms += dt(ei, ei + 1); ei += 1;
        }
        if (mode != 0u) {
            prof_.lm_ms += dt(ei, ei + 1); ei += 1;
            prof_.d2h_ms += dt(ei, ei + 1); ei += 1;
        }
        ++prof_steps_;
    }
    if (logits) {
        const size_t out_rows = want_all ? n_tokens : 1u;
        std::memcpy(logits, host_logits_, out_rows * d_.vocab * 4);
    } else if (out_argmax) {
        const size_t out_rows = want_all ? n_tokens : 1u;
        std::memcpy(out_argmax, host_argmax_, out_rows * sizeof(uint32_t));
    }
    return {};
}

Result<void> CudaDenseDecoder::download_logits(float* dst, uint32_t row) const {
    if (!ready_) return fail("cuda decode: not initialized");
    if (auto r = be_->make_current(); !r) return r;
    CUstream st = be_->stream();
    const size_t bytes = size_t(d_.vocab) * 4;
    if (auto r = check(api_->cuMemcpyDtoHAsync(host_logits_, logits_ + size_t(row) * bytes, bytes, st), "lazy download logits"); !r) return r;
    if (auto r = check(api_->cuStreamSynchronize(st), "sync lazy logits"); !r) return r;
    std::memcpy(dst, host_logits_, bytes);
    return {};
}

Result<void> CudaDenseDecoder::upload_kv(const uint16_t* k_host, const uint16_t* v_host, uint32_t p0, uint32_t p1) {
    if (!ready_ || p1 <= p0) return {};
    if (auto r = be_->make_current(); !r) return r;
    CUstream st = be_->stream();
    const size_t hd = d_.head_dim, bytes = size_t(p1 - p0) * hd * 2;
    for (uint32_t l = 0; l < d_.n_layer; ++l) {
        for (uint32_t h = 0; h < d_.n_kv; ++h) {
            const size_t off = (size_t(l) * kv_layer_elems_ + (size_t(h) * d_.max_ctx + p0) * hd);
            if (auto r = check(api_->cuMemcpyHtoDAsync(k_cache_ + off * 2, k_host + off, bytes, st), "upload k"); !r) return r;
            if (auto r = check(api_->cuMemcpyHtoDAsync(v_cache_ + off * 2, v_host + off, bytes, st), "upload v"); !r) return r;
        }
    }
    return check(api_->cuStreamSynchronize(st), "sync kv upload");
}

Result<void> CudaDenseDecoder::download_kv(uint16_t* k_host, uint16_t* v_host, uint32_t p0, uint32_t p1) {
    if (!ready_ || p1 <= p0) return {};
    if (auto r = be_->make_current(); !r) return r;
    CUstream st = be_->stream();
    const size_t hd = d_.head_dim, bytes = size_t(p1 - p0) * hd * 2;
    for (uint32_t l = 0; l < d_.n_layer; ++l) {
        for (uint32_t h = 0; h < d_.n_kv; ++h) {
            const size_t off = (size_t(l) * kv_layer_elems_ + (size_t(h) * d_.max_ctx + p0) * hd);
            if (auto r = check(api_->cuMemcpyDtoHAsync(k_host + off, k_cache_ + off * 2, bytes, st), "download k"); !r) return r;
            if (auto r = check(api_->cuMemcpyDtoHAsync(v_host + off, v_cache_ + off * 2, bytes, st), "download v"); !r) return r;
        }
    }
    return check(api_->cuStreamSynchronize(st), "sync kv download");
}

} // namespace winfer::cuda
