#include "models/looped_adapter.hpp"

#include "core/json_min.hpp"
#include "core/safetensors.hpp"
#include "core/thread_pool.hpp"
#include "platform/os.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

namespace winfer {


namespace {

// Fixed-order AVX2 dot product (4 accumulators, then a fixed reduction) -> thread-count independent results.
float dot(const float* a, const float* b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    float r = _mm_cvtss_f32(lo);
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
}

// MLX nn.RMSNorm (eps 1e-5): y = x * rsqrt(mean(x^2) + eps) * w
void rmsnorm_mlx(const float* x, const float* w, float* y, size_t n) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / double(n)) + 1e-5f);
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

float rms_of(const float* x, size_t n) {
    double ss = 0.0;
    for (size_t i = 0; i < n; ++i) ss += double(x[i]) * x[i];
    return std::sqrt(static_cast<float>(ss / double(n)) + 1e-6f);
}

// Parallel over rows [0, n) in fixed chunks (each row's arithmetic is independent of the split).
template <class Fn>
void per_row(ComputePool& pool, size_t n, size_t chunk, Fn&& fn) {
    if (n >= 2 * chunk && pool.num_threads() > 1) {
        pool.parallel_for_dynamic(n, chunk, [&](uint64_t b, uint64_t e, uint32_t) {
            for (uint64_t i = b; i < e; ++i) fn(static_cast<size_t>(i));
        }, true);
    } else {
        for (size_t i = 0; i < n; ++i) fn(i);
    }
}

// Parallel over tokens when there are enough of them, otherwise run inline (decode).
template <class Fn>
void per_token(ComputePool& pool, size_t M, Fn&& fn) {
    if (M >= 4 && pool.num_threads() > 1) {
        pool.parallel_for_dynamic(M, 1, [&](uint64_t b, uint64_t e, uint32_t) {
            for (uint64_t t = b; t < e; ++t) fn(static_cast<size_t>(t));
        }, true);
    } else {
        for (size_t t = 0; t < M; ++t) fn(t);
    }
}

// HF stores DeltaNet value heads grouped by key head ([k][rep]); the engine runs them tiled ([rep][k]).
// tiled index (r * nk + k) <- grouped index (k * rep + r), head_dim elements per head.
std::vector<uint32_t> grouped_to_tiled(uint32_t nk, uint32_t rep, uint32_t hd) {
    std::vector<uint32_t> src(static_cast<size_t>(nk) * rep * hd);
    for (uint32_t r = 0; r < rep; ++r)
        for (uint32_t k = 0; k < nk; ++k)
            for (uint32_t d = 0; d < hd; ++d) src[(size_t(r) * nk + k) * hd + d] = (k * rep + r) * hd + d;
    return src;
}

struct Loader {
    SafetensorsFile sf;
    std::map<std::string, const SafetensorInfo*, std::less<>> by_name;
    HANDLE h = INVALID_HANDLE_VALUE;
    uint64_t params = 0;

    ~Loader() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }

    bool has(const std::string& n) const { return by_name.count(n) != 0; }

    Result<std::vector<float>> get(const std::string& n, std::initializer_list<uint64_t> shape) {
        auto it = by_name.find(n);
        if (it == by_name.end()) return fail("loop adapter: missing tensor " + n);
        const SafetensorInfo& ti = *it->second;
        if (ti.dtype != "F32") return fail("loop adapter: " + n + " is " + ti.dtype + " (expected F32)");
        if (ti.shape.size() != shape.size() || !std::equal(shape.begin(), shape.end(), ti.shape.begin())) {
            std::string want, got;
            for (auto v : shape) want += std::to_string(v) + ",";
            for (auto v : ti.shape) got += std::to_string(v) + ",";
            return fail("loop adapter: " + n + " shape [" + got + "] != expected [" + want + "]");
        }
        uint64_t count = 1;
        for (auto v : shape) count *= v;
        if (ti.byte_size != count * 4) return fail("loop adapter: " + n + " byte size mismatch");
        std::vector<float> out(count);
        LARGE_INTEGER off{};
        off.QuadPart = static_cast<LONGLONG>(ti.data_offset);
        if (!SetFilePointerEx(h, off, nullptr, FILE_BEGIN)) return fail("loop adapter: seek failed");
        auto* dst = reinterpret_cast<uint8_t*>(out.data());
        uint64_t done = 0;
        while (done < ti.byte_size) {
            DWORD got = 0;
            const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(ti.byte_size - done, 64ull << 20));
            if (!ReadFile(h, dst + done, chunk, &got, nullptr) || got == 0) return fail("loop adapter: read failed");
            done += got;
        }
        params += count;
        return out;
    }
};

} // namespace

uint32_t LoopAdapter::slot(int32_t idx) const {
    int32_t cap = static_cast<int32_t>(slots_) - 1;
    if (cfg_.t_max >= 2) cap = std::min(cap, std::max(0, cfg_.t_max - 2));
    return static_cast<uint32_t>(std::max(0, std::min(idx, cap)));
}

Result<void> LoopAdapter::load(const std::wstring& path, uint32_t n_embd, uint32_t n_layer, uint32_t fai,
                               uint32_t n_hk, uint32_t v_rep, uint32_t head_dim) {
    // LoopConfig from the sibling JSON (ckpt_final.json / ckpt_200.json); defaults match the published v3/v3.1.
    {
        std::filesystem::path jp(path);
        jp.replace_extension(".json");
        std::ifstream jf(jp, std::ios::binary);
        if (jf) {
            std::stringstream ss;
            ss << jf.rdbuf();
            auto jv = parse_json(ss.str());
            if (!jv) return fail("loop adapter: bad JSON config: " + jv.error().message);
            const JsonValue* lc = jv->get("loop_config");
            const JsonValue& c = lc ? *lc : *jv;
            auto geti = [&](const char* k, auto& dst) { if (auto v = c.get(k)) if (auto i = v->as_int()) dst = static_cast<std::remove_reference_t<decltype(dst)>>(*i); };
            geti("core_start", cfg_.core_start);
            geti("core_end", cfg_.core_end);
            geti("lora_rank", cfg_.lora_rank);
            geti("coda_lora_layers", cfg_.coda_lora_layers);
            geti("max_passes", cfg_.max_passes);
            if (auto v = c.get("lora_alpha")) if (auto d = v->as_double()) cfg_.lora_alpha = static_cast<float>(*d);
            if (auto v = c.get("mode")) if (auto s = v->as_string()) if (*s != "gated_workspace") {
                return fail("loop adapter: only mode=gated_workspace is supported (got " + *s + ")");
            }
            if (auto v = c.get("lora_targets")) if (auto s = v->as_string()) if (*s != "routing_and_out") {
                return fail("loop adapter: only lora_targets=routing_and_out is supported (got " + *s + ")");
            }
            if (auto v = jv->get("T_max")) if (auto i = v->as_int()) cfg_.t_max = static_cast<int32_t>(*i);
            if (auto v = c.get("T_max")) if (auto i = v->as_int()) cfg_.t_max = static_cast<int32_t>(*i);
            if (auto v = c.get("t_max")) if (auto i = v->as_int()) cfg_.t_max = static_cast<int32_t>(*i);
        }
    }
    if (cfg_.core_start == 0 || cfg_.core_start >= cfg_.core_end || cfg_.core_end >= n_layer) {
        return fail("loop adapter: core range [" + std::to_string(cfg_.core_start) + ", " + std::to_string(cfg_.core_end) +
                    ") does not fit a " + std::to_string(n_layer) + "-layer model");
    }
    if (cfg_.core_start % fai || cfg_.core_end % fai) return fail("loop adapter: core range not aligned to full_attention_interval");
    E_ = n_embd;
    slots_ = cfg_.max_passes - 1;
    lora_scale_ = cfg_.lora_rank > 0 ? cfg_.lora_alpha / static_cast<float>(cfg_.lora_rank) : 1.0f;
    coda_count_ = std::min(cfg_.coda_lora_layers, n_layer - cfg_.core_end);

    Loader ld;
    auto sf = SafetensorsFile::open(path);
    if (!sf) return fail("loop adapter: " + sf.error().message);
    ld.sf = std::move(*sf);
    for (const auto& t : ld.sf.tensors) ld.by_name[t.name] = &t;
    ld.h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (ld.h == INVALID_HANDLE_VALUE) return fail("loop adapter: cannot open file");

    const uint64_t E = n_embd;
    const uint64_t S = slots_;
    // Value-head layout: Hv = n_hk * v_rep heads of head_dim; DeltaNet qkv = [q (nk*hd) | k (nk*hd) | v (Hv*hd)].
    const uint32_t Hv = n_hk * v_rep;
    const uint64_t key_dim = uint64_t(n_hk) * head_dim;
    const uint64_t val_dim = uint64_t(Hv) * head_dim;
    const auto perm_v = grouped_to_tiled(n_hk, v_rep, head_dim);
    const auto perm_h = grouped_to_tiled(n_hk, v_rep, 1);

    auto load_lora = [&](const std::string& pfx, LoopLora& l, bool gated) -> Result<void> {
        if (!ld.has(pfx + ".lora_a")) return {};
        auto it = ld.by_name.find(pfx + ".lora_a");
        const uint64_t r = it->second->shape[0], in = it->second->shape[1];
        auto ib = ld.by_name.find(pfx + ".lora_b");
        if (ib == ld.by_name.end()) return fail("loop adapter: missing " + pfx + ".lora_b");
        const uint64_t out = ib->second->shape[0];
        auto A = ld.get(pfx + ".lora_a", {r, in});
        if (!A) return A.error();
        auto B = ld.get(pfx + ".lora_b", {out, r});
        if (!B) return B.error();
        l.rank = static_cast<uint32_t>(r);
        l.in = static_cast<uint32_t>(in);
        l.out = static_cast<uint32_t>(out);
        l.A = std::move(*A);
        l.B = std::move(*B);
        if (gated) {
            auto pd = ld.get(pfx + ".pass_delta", {S, r});
            if (!pd) return pd.error();
            auto rd = ld.get(pfx + ".rem_delta", {S, r});
            if (!rd) return rd.error();
            l.pass_delta = std::move(*pd);
            l.rem_delta = std::move(*rd);
        }
        return {};
    };
    // Permute B rows (output) or A columns (input) from grouped to tiled V-head order.
    auto permute_rows = [&](LoopLora& l, uint64_t row0, const std::vector<uint32_t>& perm) {
        std::vector<float> src(l.B.begin() + row0 * l.rank, l.B.begin() + (row0 + perm.size()) * l.rank);
        for (size_t i = 0; i < perm.size(); ++i)
            std::memcpy(l.B.data() + (row0 + i) * l.rank, src.data() + size_t(perm[i]) * l.rank, l.rank * sizeof(float));
    };
    auto permute_cols = [&](LoopLora& l, const std::vector<uint32_t>& perm) {
        std::vector<float> src = l.A;
        for (uint32_t rr = 0; rr < l.rank; ++rr)
            for (size_t i = 0; i < perm.size(); ++i) l.A[size_t(rr) * l.in + i] = src[size_t(rr) * l.in + perm[i]];
    };

    auto load_layer = [&](const std::string& pfx, LoopLayerAdapter& la, bool core, bool is_linear) -> Result<void> {
        using T = LoopLoraTarget;
        auto& lo = la.lora;
        const std::string lp = pfx;
        if (is_linear) {
            if (auto r = load_lora(lp + ".linear_attn.in_proj_qkv", lo[size_t(T::Qkv)], core); !r) return r;
            if (auto r = load_lora(lp + ".linear_attn.in_proj_a", lo[size_t(T::Alpha)], core); !r) return r;
            if (auto r = load_lora(lp + ".linear_attn.in_proj_b", lo[size_t(T::Beta)], core); !r) return r;
            if (auto r = load_lora(lp + ".linear_attn.out_proj", lo[size_t(T::SsmOut)], core); !r) return r;
            auto& qkv = lo[size_t(T::Qkv)];
            if (qkv.present()) {
                if (qkv.in != E || qkv.out != 2 * key_dim + val_dim) return fail("loop adapter: " + lp + " in_proj_qkv dims do not match the model");
                permute_rows(qkv, 2 * key_dim, perm_v);
            }
            for (T t : {T::Alpha, T::Beta}) {
                auto& l = lo[size_t(t)];
                if (l.present()) {
                    if (l.in != E || l.out != Hv) return fail("loop adapter: " + lp + " in_proj_a/b dims do not match the model");
                    permute_rows(l, 0, perm_h);
                }
            }
            auto& so = lo[size_t(T::SsmOut)];
            if (so.present()) {
                if (so.in != val_dim || so.out != E) return fail("loop adapter: " + lp + " out_proj dims do not match the model");
                permute_cols(so, perm_v);
            }
        } else {
            if (auto r = load_lora(lp + ".self_attn.q_proj", lo[size_t(T::Q)], core); !r) return r;
            if (auto r = load_lora(lp + ".self_attn.k_proj", lo[size_t(T::K)], core); !r) return r;
            if (auto r = load_lora(lp + ".self_attn.v_proj", lo[size_t(T::V)], core); !r) return r;
            if (auto r = load_lora(lp + ".self_attn.o_proj", lo[size_t(T::O)], core); !r) return r;
        }
        if (auto r = load_lora(lp + ".mlp.up_proj", lo[size_t(T::Up)], core); !r) return r;
        if (auto r = load_lora(lp + ".mlp.down_proj", lo[size_t(T::Down)], core); !r) return r;
        return {};
    };

    core_.assign(core_count(), {});
    for (uint32_t i = 0; i < core_count(); ++i) {
        const uint32_t il = cfg_.core_start + i;
        const bool is_linear = ((il + 1) % fai) != 0;
        const std::string pfx = "core_steps." + std::to_string(i);
        if (auto r = load_layer(pfx + ".layer", core_[i], true, is_linear); !r) return r;
        auto& la = core_[i];
        const std::string mp = pfx + ".mixer";
        if (!ld.has(mp + ".mix_a")) return fail("loop adapter: missing " + mp + " (gated_workspace core step)");
        la.mix_rank = static_cast<uint32_t>(ld.by_name[mp + ".mix_a"]->shape[0]);
        const uint64_t mr = la.mix_rank;
        auto g = [&](const std::string& n, std::initializer_list<uint64_t> sh, std::vector<float>& dst) -> Result<void> {
            auto v = ld.get(n, sh);
            if (!v) return v.error();
            dst = std::move(*v);
            return {};
        };
        if (auto r = g(mp + ".norm.weight", {E}, la.mix_norm); !r) return r;
        if (auto r = g(mp + ".mix_a", {mr, E}, la.mix_a); !r) return r;
        if (auto r = g(mp + ".mix_b", {E, mr}, la.mix_b); !r) return r;
        if (auto r = g(mp + ".gamma", {E}, la.gamma); !r) return r;
        if (auto r = g(mp + ".delta_kappa", {E}, la.dkappa); !r) return r;
        if (auto r = g(mp + ".gamma_pass", {S, E}, la.gamma_pass); !r) return r;
        if (auto r = g(mp + ".gamma_rem", {S, E}, la.gamma_rem); !r) return r;
        if (auto r = g(mp + ".dkappa_pass", {S, E}, la.dkappa_pass); !r) return r;
        if (auto r = g(mp + ".dkappa_rem", {S, E}, la.dkappa_rem); !r) return r;
        la.has_mixer = true;
    }
    coda_.assign(coda_count_, {});
    for (uint32_t i = 0; i < coda_count_; ++i) {
        const uint32_t il = cfg_.core_end + i;
        const bool is_linear = ((il + 1) % fai) != 0;
        if (auto r = load_layer("coda." + std::to_string(i), coda_[i], false, is_linear); !r) return r;
    }

    // WorkspaceEntry
    {
        if (!ld.has("workspace_entry.entry_a")) return fail("loop adapter: missing workspace_entry (gated_workspace)");
        entry_rank_ = static_cast<uint32_t>(ld.by_name["workspace_entry.entry_a"]->shape[0]);
        const uint64_t er = entry_rank_;
        auto g = [&](const std::string& n, std::initializer_list<uint64_t> sh, std::vector<float>& dst) -> Result<void> {
            auto v = ld.get(n, sh);
            if (!v) return v.error();
            dst = std::move(*v);
            return {};
        };
        if (auto r = g("workspace_entry.norm_s.weight", {E}, norm_s_); !r) return r;
        if (auto r = g("workspace_entry.norm_a.weight", {E}, norm_a_); !r) return r;
        if (auto r = g("workspace_entry.entry_a", {er, 2 * E}, entry_a_); !r) return r;
        if (auto r = g("workspace_entry.entry_b", {E, er}, entry_b_); !r) return r;
        if (auto r = g("workspace_entry.g_state_base", {E}, gs_base_); !r) return r;
        if (auto r = g("workspace_entry.g_mix_base", {E}, gm_base_); !r) return r;
        if (auto r = g("workspace_entry.g_state_pass", {S, E}, gs_pass_); !r) return r;
        if (auto r = g("workspace_entry.g_state_rem", {S, E}, gs_rem_); !r) return r;
        if (auto r = g("workspace_entry.g_mix_pass", {S, E}, gm_pass_); !r) return r;
        if (auto r = g("workspace_entry.g_mix_rem", {S, E}, gm_rem_); !r) return r;
    }
    params_ = ld.params;
    if (params_ != 0 && ld.sf.tensors.size() != ld.by_name.size()) return fail("loop adapter: duplicate tensor names");
    return {};
}

void LoopAdapter::workspace_entry(ComputePool& pool, const float* anchor, const float* prev, float* out, size_t M,
                                  uint32_t p_idx, uint32_t rem_idx) const {
    const size_t E = E_;
    const uint32_t pi = slot(static_cast<int32_t>(p_idx)), ri = slot(static_cast<int32_t>(rem_idx));
    auto one = [&](size_t t, bool inner_par) {
        const float* a = anchor + t * E;
        const float* s = prev + t * E;
        float* o = out + t * E;
        std::vector<float> cat(2 * E), h(entry_rank_);
        rmsnorm_mlx(s, norm_s_.data(), cat.data(), E);     // ns
        rmsnorm_mlx(a, norm_a_.data(), cat.data() + E, E); // na
        const float ratio = rms_of(a, E) / rms_of(cat.data(), E);
        auto hr = [&](size_t r) { h[r] = dot(entry_a_.data() + r * 2 * E, cat.data(), 2 * E); };
        auto oi = [&](size_t i) {
            const float gs = gs_base_[i] + gs_pass_[pi * E + i] + gs_rem_[ri * E + i];
            const float gm = gm_base_[i] + gm_pass_[pi * E + i] + gm_rem_[ri * E + i];
            const float s_hat = cat[i] * ratio;
            const float delta = dot(entry_b_.data() + i * entry_rank_, h.data(), entry_rank_);
            o[i] = a[i] + std::tanh(gs) * (s_hat - a[i]) + gm * delta;
        };
        if (inner_par) { per_row(pool, entry_rank_, 8, hr); per_row(pool, E, 256, oi); }
        else { for (size_t r = 0; r < entry_rank_; ++r) hr(r); for (size_t i = 0; i < E; ++i) oi(i); }
    };
    if (M < 4) { for (size_t t = 0; t < M; ++t) one(t, true); }
    else per_token(pool, M, [&](size_t t) { one(t, false); });
}

void LoopAdapter::mixer(ComputePool& pool, const LoopLayerAdapter& L, float* x, const float* prev, size_t M,
                        uint32_t p_idx, uint32_t rem_idx) const {
    const size_t E = E_;
    const uint32_t pi = slot(static_cast<int32_t>(p_idx)), ri = slot(static_cast<int32_t>(rem_idx));
    auto one = [&](size_t t, bool inner_par) {
        std::vector<float> u(E), h(L.mix_rank);
        rmsnorm_mlx(prev + t * E, L.mix_norm.data(), u.data(), E);
        auto hr = [&](size_t r) { h[r] = dot(L.mix_a.data() + r * E, u.data(), E); };
        float* xt = x + t * E;
        auto oi = [&](size_t i) {
            const float g = L.gamma[i] + L.gamma_pass[pi * E + i] + L.gamma_rem[ri * E + i];
            const float dk = L.dkappa[i] + L.dkappa_pass[pi * E + i] + L.dkappa_rem[ri * E + i];
            const float delta = dot(L.mix_b.data() + i * L.mix_rank, h.data(), L.mix_rank);
            xt[i] = xt[i] + dk * xt[i] + g * delta;
        };
        if (inner_par) { per_row(pool, L.mix_rank, 8, hr); per_row(pool, E, 256, oi); }
        else { for (size_t r = 0; r < L.mix_rank; ++r) hr(r); for (size_t i = 0; i < E; ++i) oi(i); }
    };
    if (M < 4) { for (size_t t = 0; t < M; ++t) one(t, true); }
    else per_token(pool, M, [&](size_t t) { one(t, false); });
}

void LoopAdapter::lora_add(ComputePool& pool, const LoopLora& l, const float* x, size_t x_stride, float* y,
                           size_t y_stride, size_t M, bool gated, uint32_t p_idx, uint32_t rem_idx) const {
    if (!l.present()) return;
    const uint32_t r = l.rank;
    std::vector<float> gate(r, 1.0f);
    if (gated && !l.pass_delta.empty()) {
        const uint32_t pi = slot(static_cast<int32_t>(p_idx)), ri = slot(static_cast<int32_t>(rem_idx));
        for (uint32_t k = 0; k < r; ++k) gate[k] = 1.0f + l.pass_delta[pi * r + k] + l.rem_delta[ri * r + k];
    }
    // h[M, r] = scale * gate * (A x)
    std::vector<float> h(M * r);
    per_row(pool, M * r, 1, [&](size_t i) {
        const size_t t = i / r, k = i % r;
        h[i] = dot(l.A.data() + k * l.in, x + t * x_stride, l.in) * gate[k] * lora_scale_;
    });
    // y += B h: parallel over output rows (fixed per-output order, so results do not depend on threads)
    auto rows = [&](uint64_t ob, uint64_t oe, uint32_t) {
        for (uint64_t o = ob; o < oe; ++o) {
            const float* br = l.B.data() + o * r;
            for (size_t t = 0; t < M; ++t) y[t * y_stride + o] += dot(br, h.data() + t * r, r);
        }
    };
    if (l.out * M >= 4096 && pool.num_threads() > 1) pool.parallel_for_dynamic(l.out, 256, rows, true);
    else rows(0, l.out, 0);
}

void LoopAdapter::loop_cd(const float* final_h, const float* prev_h, float* out, size_t M, size_t E, float omega) {
    for (size_t t = 0; t < M; ++t) {
        const float* m = final_h + t * E;
        const float* r = prev_h + t * E;
        float* o = out + t * E;
        for (size_t i = 0; i < E; ++i) o[i] = m[i] + omega * (m[i] - r[i]);
        const float scale = rms_of(m, E) / rms_of(o, E);
        for (size_t i = 0; i < E; ++i) o[i] *= scale;
    }
}

} // namespace winfer
