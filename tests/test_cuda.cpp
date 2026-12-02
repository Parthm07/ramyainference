// CUDA backend correctness + roofline check. Skips (exit 0) on machines without an NVIDIA GPU.
//
//   test_cuda            correctness of every kernel vs a CPU reference over awkward shapes, then a
//                        weight-streaming benchmark reported as achieved GB/s vs the GPU's theoretical peak.
#include "core/packed_format.hpp"
#include "core/types.hpp"
#include "gpu_cuda/cuda_backend.hpp"
#include "models/qwen3.hpp"
#include "models/qwen35.hpp"
#include "kernels/kquant.hpp"
#include "kernels/ref_kernels.hpp"
#include "gpu_cuda/kernels/kquant_index.hpp"
#include "test_paths.hpp"

#include <algorithm>
#include <filesystem>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace winfer;

namespace {

int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); ++g_fail; } } while (0)

struct Q8Mat {
    std::vector<uint8_t> raw;    // GGUF Q8_0 rows
    std::vector<uint8_t> packed; // P_ROWPANEL8
    std::vector<float> deq;      // dequantized [N, K]
};

Q8Mat make_q8(std::mt19937& rng, uint32_t N, uint32_t K) {
    Q8Mat m;
    const uint32_t n_kb = K / 32;
    m.raw.resize(size_t(N) * n_kb * 34);
    m.deq.resize(size_t(N) * K);
    std::uniform_int_distribution<int> q(-127, 127);
    std::uniform_real_distribution<float> sc(0.001f, 0.05f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t kb = 0; kb < n_kb; ++kb) {
            uint8_t* blk = m.raw.data() + (size_t(n) * n_kb + kb) * 34;
            const uint16_t d = fp32_to_fp16(sc(rng));
            std::memcpy(blk, &d, 2);
            const float df = fp16_to_fp32(d);
            for (int i = 0; i < 32; ++i) {
                const int8_t v = static_cast<int8_t>(q(rng));
                blk[2 + i] = static_cast<uint8_t>(v);
                m.deq[size_t(n) * K + kb * 32 + i] = df * static_cast<float>(v);
            }
        }
    }
    m.packed.resize(rowpanel8_packed_bytes(GGMLType::Q8_0, K, N));
    pack_rowpanel8(m.raw.data(), m.packed.data(), K, N, GGMLType::Q8_0);
    return m;
}

void ref_matmul(const float* X, const float* W, float* Y, uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += double(X[size_t(m) * K + k]) * double(W[size_t(n) * K + k]);
            Y[size_t(m) * N + n] = static_cast<float>(acc);
        }
}

float rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        num = std::max(num, double(std::fabs(a[i] - b[i])));
        den = std::max(den, double(std::fabs(b[i])));
    }
    return static_cast<float>(num / (den > 0 ? den : 1.0));
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Emulate blocks, warps, four-lane rows, packed indexing and integer reductions on CPU first.
void test_kquant(cuda::CudaBackend* gpu = nullptr) {
    std::mt19937 random(725);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    struct Shape { uint32_t M, N, K; };
    const Shape shapes[] = {{1, 8, 256}, {2, 24, 512}, {3, 40, 768}, {7, 8, 1280},
                            {8, 72, 256}, {9, 24, 512}, {17, 40, 256}, {65, 8, 256}};
    for (GGMLType type : {GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K}) {
        const uint32_t qt = type == GGMLType::Q4_K ? 4 : type == GGMLType::Q5_K ? 5 : 6;
        for (const Shape sh : shapes) {
            const size_t nsb = sh.K / 256, rb = nsb * ggml_type_traits(type).block_bytes;
            std::vector<uint8_t> raw(sh.N * rb), packed(rowpanel8_packed_bytes(type, sh.K, sh.N));
            for (auto& byte : raw) byte = static_cast<uint8_t>(random());
            for (size_t r = 0; r < sh.N; ++r) for (size_t sb = 0; sb < nsb; ++sb) {
                const size_t off = r * rb + sb * ggml_type_traits(type).block_bytes;
                const uint16_t scale = fp32_to_fp16(0.002f + 0.001f * (random() % 20));
                std::memcpy(raw.data() + off + (qt == 6 ? 208 : 0), &scale, 2);
                if (qt != 6) std::memcpy(raw.data() + off + 2, &scale, 2);
            }
            pack_rowpanel8(raw.data(), packed.data(), sh.K, sh.N, type);
            std::vector<float> x(size_t(sh.M) * sh.K), reference(size_t(sh.M) * sh.N), emulated(reference.size());
            for (auto& value : x) value = dist(random);
            if (sh.M > 1) std::fill(x.begin(), x.begin() + sh.K, 0.0f);
            Q8ActBatch act;
            act.resize(sh.M, sh.K);
            prepare_q8k_activations(x.data(), sh.M, sh.K, act, nullptr);
            for (uint32_t t = 0; t < sh.M; ++t) gemv_kq_rowpanel8_ref(packed.data(), act, t, reference.data() + size_t(t) * sh.N, sh.K, sh.N, type);
            for (uint32_t block = 0; block < ((sh.N / 8) + 3) / 4; ++block) {
                for (uint32_t warp = 0; warp < 4; ++warp) {
                    const uint32_t panel = block * 4 + warp;
                    if (panel >= sh.N / 8) continue;
                    for (uint32_t t = 0; t < sh.M; ++t) for (uint32_t row = 0; row < 8; ++row) {
                        float sum = 0;
                        for (uint32_t sb = 0; sb < nsb; ++sb) {
                            const auto* b = packed.data() + (size_t(panel) * nsb + sb) * ri_kq::panel_bytes(qt);
                            int si[4]{}, mi[4]{};
                            for (uint32_t part = 0; part < 4; ++part) for (uint32_t group = part; group < 64; group += 4) {
                                const unsigned q = ri_kq::code4(b, row, group, qt);
                                int dot = 0, ax = 0; // CPU emulation of dp4a.u32.s32
                                for (unsigned byte = 0; byte < 4; ++byte) {
                                    const int a = act.kqs[size_t(t) * sh.K + sb * 256 + group * 4 + byte];
                                    dot += int((q >> (byte * 8)) & 255) * a;
                                    ax += a;
                                }
                                si[part] += ri_kq::scale(b, row, group * 4, qt) * (dot - (qt == 6 ? 32 * ax : 0));
                                if (qt != 6) mi[part] += int(b[96 + (group / 8) * 8 + row]) * ax;
                            }
                            const int S = (si[0] + si[2]) + (si[1] + si[3]);
                            const int T = (mi[0] + mi[2]) + (mi[1] + mi[3]);
                            uint16_t dh;
                            std::memcpy(&dh, b + 2 * row, 2);
                            const float dx = act.kd[size_t(t) * nsb + sb];
                            sum = std::fmaf(fp16_to_fp32(dh) * dx, float(S), sum);
                            if (qt != 6) {
                                std::memcpy(&dh, b + 16 + 2 * row, 2);
                                sum = std::fmaf(-(fp16_to_fp32(dh) * dx), float(T), sum);
                            }
                        }
                        emulated[size_t(t) * sh.N + panel * 8 + row] = sum;
                    }
                }
            }
            CHECK(std::memcmp(emulated.data(), reference.data(), reference.size() * sizeof(float)) == 0, "CPU CUDA-index emulation differs from independent K-quant reference");
            if (!gpu) continue;
            gpu->clear_weight_cache();
            std::vector<float> actual(reference.size(), -999.0f);
            for (bool cached : {false, true}) {
                auto result = gpu->matmul_kquant(act.kqs.data(), act.kd.data(), packed.data(), actual.data(), sh.M, sh.N, sh.K, type, cached);
                CHECK(static_cast<bool>(result), result ? "" : result.error().message.c_str());
                const float error = rel_err(actual, reference);
                std::printf("  KQ type=%u M=%u N=%u K=%u cached=%d relative_error=%.3g\n", qt, sh.M, sh.N, sh.K, cached, error);
                CHECK(std::memcmp(actual.data(), reference.data(), reference.size() * sizeof(float)) == 0, "CUDA K-quant differs from CPU reference (same integer arithmetic and FMA order)");
            }
            CHECK(!gpu->matmul_kquant(act.kqs.data(), act.kd.data(), packed.data(), actual.data(), sh.M, 13, sh.K, type, false), "Partial KQ panels must be rejected before GPU execution");
            CHECK(!gpu->matmul_kquant(act.kqs.data(), act.kd.data(), packed.data(), actual.data(), 0, sh.N, sh.K, type, false), "Empty KQ batch must be rejected");
            gpu->clear_weight_cache();
        }
    }
    std::printf(gpu ? "[KQ] GPU Q4_K/Q5_K/Q6_K: checked\n" : "[KQ] CPU emulation of CUDA indexing/reductions: checked\n");
}

void test_real_kquant_model() {
    const char* path = std::getenv("RI_QWEN3_KQUANT_MODEL");
    if (!path || !*path) {
        std::printf("[KQ model] SKIP (RI_QWEN3_KQUANT_MODEL not set)\n");
        return;
    }
    std::vector<int32_t> prompt(24), forced;
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t(100 + 37 * i);
    std::vector<std::vector<float>> reference;
    Qwen35RunConfig cfg;
    cfg.max_context = 128;
    cfg.threads = 6;
    cfg.prefill_chunk = 32;
    cfg.gpu_mode = vk::GpuMode::Off;
    cfg.mem_mode = Qwen35MemMode::StreamIoRing;
    {
        Qwen35Model cpu;
        auto loaded = cpu.load(std::filesystem::path(path).wstring(), cfg);
        CHECK(bool(loaded), loaded ? "" : loaded.error().message.c_str());
        if (!loaded) return;
        auto result = cpu.eval_tokens(prompt.data(), prompt.size(), 0, true);
        CHECK(bool(result), "CPU KQ prefill");
        if (!result) return;
        for (int step = 0; step < 5; ++step) {
            reference.emplace_back(cpu.logits(), cpu.logits() + cpu.config().vocab_size);
            const int32_t token = int32_t(cpu.sample_greedy());
            forced.push_back(token);
            if (step < 4) {
                result = cpu.eval_tokens(&token, 1, uint32_t(prompt.size() + step), true);
                CHECK(bool(result), "CPU KQ decode");
                if (!result) return;
            }
        }
        cpu.shutdown();
    }
    std::printf("[KQ model] CPU reference complete; loading CUDA placement\n");
    cfg.gpu_mode = vk::GpuMode::Cuda;
    cfg.mem_mode = Qwen35MemMode::HybridMap;
    Qwen35Model gpu;
    auto loaded = gpu.load(std::filesystem::path(path).wstring(), cfg);
    CHECK(bool(loaded), loaded ? "" : loaded.error().message.c_str());
    if (!loaded) return;
    auto result = gpu.eval_tokens(prompt.data(), prompt.size(), 0, true);
    CHECK(bool(result), "GPU KQ prefill");
    if (!result) return;
    double worst = 0;
    for (size_t step = 0; step < reference.size(); ++step) {
        const float* actual = gpu.logits();
        for (size_t i = 0; i < reference[step].size(); ++i) worst = std::max(worst, double(std::fabs(actual[i] - reference[step][i])));
        CHECK(std::memcmp(actual, reference[step].data(), reference[step].size() * sizeof(float)) == 0, "KQ model logits differ between CPU and partial CUDA placement");
        CHECK(int32_t(gpu.sample_greedy()) == forced[step], "KQ greedy disagreement");
        if (step + 1 < reference.size()) {
            const int32_t token = forced[step];
            result = gpu.eval_tokens(&token, 1, uint32_t(prompt.size() + step), true);
            CHECK(bool(result), "GPU KQ decode");
            if (!result) return;
        }
    }
    CHECK(gpu.cuda_dispatch_count() > 0, "Real KQ test must actually dispatch CUDA kernels");
    std::printf("[KQ model] 5 teacher-forced comparisons, max_abs_error=%.9g, CUDA dispatches=%llu, resident_weights=%llu MiB\n",
                worst, (unsigned long long)gpu.cuda_dispatch_count(), (unsigned long long)(gpu.cuda_cached_weight_bytes() >> 20));
    gpu.shutdown();
}

// [0b] CPU emulation of batched decode.cu index math (blockIdx.y = tok) against sequential single-token slices.
void test_decode_batch_index_emulation() {
    struct Cfg { uint32_t E, F, n_head, n_kv, hd, max_ctx, pos0, M; };
    for (const Cfg& c : {Cfg{1024, 3072, 16, 8, 128, 512, 17, 5}, Cfg{768, 1536, 12, 4, 64, 257, 19, 8}}) {
        const uint32_t q_dim = c.n_head * c.hd, kv_dim = c.n_kv * c.hd, qkv_stride = q_dim + 2 * kv_dim;
        const size_t kv_total = size_t(c.n_kv) * c.max_ctx * c.hd;
        std::vector<uint32_t> batch_k(kv_total, 0xffffffffu), ref_k(kv_total, 0xffffffffu);
        std::vector<uint32_t> batch_v(kv_total, 0xffffffffu), ref_v(kv_total, 0xffffffffu);
        std::vector<uint32_t> batch_qkv(size_t(c.M) * qkv_stride, 0), batch_attn(size_t(c.M) * q_dim, 0);
        std::vector<uint32_t> batch_mid(size_t(c.M) * c.F, 0);

        for (uint32_t tok = 0; tok < c.M; ++tok) {
            const uint32_t pos = c.pos0 + tok;
            const uint32_t n_ctx = c.pos0 + tok + 1u;
            CHECK(n_ctx == pos + 1u, "decode n_ctx mismatch");
            uint32_t* qkv = batch_qkv.data() + size_t(tok) * qkv_stride;
            for (uint32_t b = 0; b < c.n_head + 2 * c.n_kv; ++b) {
                for (uint32_t i = 0; i < c.hd / 2; ++i) {
                    if (b >= c.n_head + c.n_kv) {
                        const uint32_t kh = b - c.n_head - c.n_kv;
                        const size_t dst = (size_t(kh) * c.max_ctx + pos) * c.hd;
                        CHECK(batch_v[dst + i] == 0xffffffffu && batch_v[dst + i + c.hd / 2] == 0xffffffffu, "v_cache collision");
                        batch_v[dst + i] = tok * 100000u + kh * 1000u + i;
                        batch_v[dst + i + c.hd / 2] = tok * 100000u + kh * 1000u + i + c.hd / 2;
                    } else if (b < c.n_head) {
                        qkv[b * c.hd + i] = tok * 100000u + b * 1000u + i;
                        qkv[b * c.hd + i + c.hd / 2] = tok * 100000u + b * 1000u + i + c.hd / 2;
                    } else {
                        const uint32_t kh = b - c.n_head;
                        const size_t dst = (size_t(kh) * c.max_ctx + pos) * c.hd;
                        CHECK(batch_k[dst + i] == 0xffffffffu && batch_k[dst + i + c.hd / 2] == 0xffffffffu, "k_cache collision");
                        batch_k[dst + i] = tok * 100000u + kh * 1000u + i;
                        batch_k[dst + i + c.hd / 2] = tok * 100000u + kh * 1000u + i + c.hd / 2;
                    }
                }
            }
            for (uint32_t h = 0; h < c.n_head; ++h) {
                const uint32_t kh = h / (c.n_head / c.n_kv);
                uint32_t check_sum = 0;
                for (uint32_t p = 0; p < n_ctx; ++p) check_sum ^= (kh * c.max_ctx + p);
                batch_attn[size_t(tok) * q_dim + h * c.hd] = qkv[h * c.hd] ^ check_sum;
            }
            for (uint32_t i = 0; i < c.F; ++i) {
                batch_mid[size_t(tok) * c.F + i] = (tok * (2u * c.F) + i) ^ (tok * (2u * c.F) + c.F + i);
            }

            // Compare against scalar M=1 step at position pos.
            for (uint32_t kh = 0; kh < c.n_kv; ++kh) {
                const size_t dst = (size_t(kh) * c.max_ctx + pos) * c.hd;
                for (uint32_t d = 0; d < c.hd; ++d) {
                    ref_k[dst + d] = tok * 100000u + kh * 1000u + d;
                    ref_v[dst + d] = tok * 100000u + kh * 1000u + d;
                    CHECK(batch_k[dst + d] == ref_k[dst + d] && batch_v[dst + d] == ref_v[dst + d], "kv ref mismatch");
                }
            }
            for (uint32_t h = 0; h < c.n_head; ++h) {
                const uint32_t kh = h / (c.n_head / c.n_kv);
                uint32_t check_sum = 0;
                for (uint32_t p = 0; p <= pos; ++p) check_sum ^= (kh * c.max_ctx + p);
                CHECK(batch_attn[size_t(tok) * q_dim + h * c.hd] == ((tok * 100000u + h * 1000u) ^ check_sum), "attn ref mismatch");
            }
            for (uint32_t i = 0; i < c.F; ++i) {
                CHECK(batch_mid[size_t(tok) * c.F + i] == ((tok * 2u * c.F + i) ^ (tok * 2u * c.F + c.F + i)), "swiglu ref mismatch");
            }
        }
    }
    std::printf("[0b] decode.cu blockIdx.y batch index emulation: PASS\n");
    // [0c] CPU emulation of 2-stage GPU argmax tie-breaking & indexing against sample_argmax_f32.
    std::mt19937 arng(99);
    std::uniform_real_distribution<float> adist(-20.0f, 20.0f);
    for (uint32_t n : {7u, 256u, 1023u, 151936u}) {
        std::vector<float> v(n);
        for (float& x : v) x = adist(arng);
        v[n / 2] = 25.0f;
        if (n > 3) v[n - 2] = 25.0f; // tie: smallest index (n / 2) must win
        const uint32_t nb = 128u;
        std::vector<float> pv(nb, -std::numeric_limits<float>::infinity());
        std::vector<uint32_t> pi(nb, 0xffffffffu);
        for (uint32_t bx = 0; bx < nb; ++bx) {
            for (uint32_t tid = 0; tid < 256u; ++tid) {
                float bv = -std::numeric_limits<float>::infinity();
                uint32_t bi = 0xffffffffu;
                for (uint32_t i = bx * 256u + tid; i < n; i += nb * 256u) {
                    if (v[i] > bv || (v[i] == bv && i < bi)) { bv = v[i]; bi = i; }
                }
                if (bv > pv[bx] || (bv == pv[bx] && bi < pi[bx])) { pv[bx] = bv; pi[bx] = bi; }
            }
        }
        float bv = -std::numeric_limits<float>::infinity();
        uint32_t bi = 0xffffffffu;
        for (uint32_t b = 0; b < nb; ++b) {
            if (pv[b] > bv || (pv[b] == bv && pi[b] < bi)) { bv = pv[b]; bi = pi[b]; }
        }
        CHECK(bi == sample_argmax_f32(v.data(), n), "GPU argmax CPU emulation mismatch");
    }
    std::printf("[0c] GPU 2-stage argmax CPU emulation: PASS\n");
    // [0d] CPU emulation of 4-warp cooperative panel indexing (q8p8_gemv_coop1/coop4) across K-blocks.
    for (uint32_t N : {8u, 13u, 77u, 1024u}) {
        for (uint32_t K : {32u, 128u, 1024u}) {
            const uint32_t n_panels = (N + 7u) >> 3, full = N >> 3, n_kb = K >> 5;
            std::vector<uint8_t> vis(size_t(N) * K, 0);
            for (uint32_t p = 0; p < n_panels; ++p) {
                const uint32_t lanes = (p < full) ? 8u : (N & 7u);
                for (uint32_t wid = 0; wid < 4u; ++wid) {
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint32_t kb_off = lane >> 2, seg = lane & 3u;
                        for (uint32_t kb0 = wid * 8u; kb0 < n_kb; kb0 += 32u) {
                            const uint32_t kb = kb0 + kb_off;
                            if (kb >= n_kb) continue;
                            for (uint32_t r = 0; r < lanes; ++r) {
                                for (uint32_t i = 0; i < 8u; ++i) {
                                    const size_t idx = size_t(p * 8u + r) * K + kb * 32u + seg * 8u + i;
                                    CHECK(vis[idx] == 0, "q8p8_gemv_coop duplicate element");
                                    vis[idx] = 1;
                                }
                            }
                        }
                    }
                }
            }
            for (uint8_t v : vis) CHECK(v == 1, "q8p8_gemv_coop missed element");
        }
    }
    std::printf("[0d] q8p8_gemv_coop CPU index emulation: PASS\n");
    // [0e] CPU emulation of GQA-grouped Split-K attention head/split indexing & coverage.
    for (uint32_t gqa : {2u, 4u}) {
        const uint32_t n_kv = 4u, n_head = n_kv * gqa, ns = 5u;
        for (uint32_t n_ctx : {1u, 127u, 128u, 513u, 4200u}) {
            std::vector<uint32_t> cov(size_t(n_head) * n_ctx, 0);
            for (uint32_t kh = 0; kh < n_kv; ++kh) {
                for (uint32_t s = 0; s < ns; ++s) {
                    if (n_ctx < 128u && s > 0u) continue;
                    const uint32_t ps = (n_ctx < 128u) ? 0u : static_cast<uint32_t>((uint64_t(n_ctx) * s) / ns);
                    const uint32_t pe = (n_ctx < 128u) ? n_ctx : static_cast<uint32_t>((uint64_t(n_ctx) * (s + 1u)) / ns);
                    CHECK(pe > ps, "empty GQA split");
                    for (uint32_t g = 0; g < gqa; ++g) {
                        const uint32_t h = kh * gqa + g;
                        for (uint32_t p = ps; p < pe; ++p) cov[size_t(h) * n_ctx + p] += 1u;
                    }
                }
            }
            for (uint32_t c : cov) CHECK(c == 1u, "GQA split coverage error");
        }
    }
    std::printf("[0e] GQA Split-K CPU emulation: PASS\n");
    // [0f] CPU emulation of float4 RMSNorm/AddRMSNorm element coverage across E=333, 384, 1024, 4096.
    for (uint32_t te : {333u, 384u, 1024u, 4096u}) {
        const uint32_t bd = ((te & 3u) == 0u) ? ((te >= 1024u) ? 256u : (((te >> 2) + 31u) / 32u) * 32u) : (te >= 1024u ? 1024u : ((te + 31u) / 32u) * 32u);
        std::vector<uint8_t> cov(te, 0);
        if ((te & 3u) == 0u) {
            const uint32_t n4 = te >> 2;
            for (uint32_t tid = 0; tid < bd; ++tid) {
                for (uint32_t j = tid; j < n4; j += bd) {
                    for (uint32_t k = 0; k < 4u; ++k) {
                        CHECK(cov[j * 4u + k] == 0, "rmsnorm float4 overlap");
                        cov[j * 4u + k] = 1;
                    }
                }
            }
        } else {
            for (uint32_t tid = 0; tid < bd; ++tid)
                for (uint32_t i = tid; i < te; i += bd) { CHECK(cov[i] == 0, "rmsnorm scalar overlap"); cov[i] = 1; }
        }
        for (uint8_t v : cov) CHECK(v == 1u, "rmsnorm missed element");
    }
    std::printf("[0f] RMSNorm float4 coverage CPU emulation: PASS\n");
}

void test_decode_kernels(cuda::CudaBackend& cb) {
    const auto* api = cb.api();
    const cuda::CUstream st = cb.stream();
    auto fn = [&](const char* nm) {
        auto r = cb.function(nm);
        CHECK(static_cast<bool>(r), nm);
        return *r;
    };
    cuda::CUfunction f_rms = fn("rmsnorm_f32"), f_add = fn("add_rmsnorm_f32"), f_qk = fn("qk_norm_rope_kv");
    cuda::CUfunction f_attn = fn("attn_decode_hd128"), f_swig = fn("swiglu_f32"), f_gemv = fn("q8p8_gemv");

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto alloc = [&](size_t bytes) -> cuda::CUdeviceptr {
        cuda::CUdeviceptr p = 0;
        CHECK(api->cuMemAlloc(&p, bytes) == cuda::CUDA_SUCCESS, "cuMemAlloc decode test");
        return p;
    };
    auto up = [&](cuda::CUdeviceptr p, const void* h, size_t b) {
        CHECK(api->cuMemcpyHtoDAsync(p, h, b, st) == cuda::CUDA_SUCCESS, "up");
    };
    auto dn = [&](void* h, cuda::CUdeviceptr p, size_t b) {
        CHECK(api->cuMemcpyDtoHAsync(h, p, b, st) == cuda::CUDA_SUCCESS, "dn");
        CHECK(api->cuStreamSynchronize(st) == cuda::CUDA_SUCCESS, "sync");
    };

    const uint32_t M = 5, E = 384, F = 333, n_head = 16, n_kv = 8, hd = 128, max_ctx = 64, pos0 = 13;
    const uint32_t q_dim = n_head * hd, kv_dim = n_kv * hd, qkv_dim = q_dim + 2 * kv_dim;
    float eps = 1e-6f, scale = 1.0f / std::sqrt(float(hd));

    std::vector<float> hx(M * E), hr(M * E), hw(E), h_gu(M * 2 * F), h_qkv(M * qkv_dim);
    std::vector<float> h_qn(hd), h_kn(hd), h_inv(hd / 2);
    for (auto& v : hx) v = dist(rng);
    for (auto& v : hr) v = dist(rng);
    for (auto& v : hw) v = dist(rng);
    for (auto& v : h_gu) v = dist(rng);
    for (auto& v : h_qkv) v = dist(rng);
    for (auto& v : h_qn) v = dist(rng);
    for (auto& v : h_kn) v = dist(rng);
    for (uint32_t i = 0; i < hd / 2; ++i) h_inv[i] = std::pow(1e6f, -2.0f * float(i) / float(hd));

    // 1. rmsnorm_f32 M=5 vs 5x M=1 + CPU reference
    cuda::CUdeviceptr dx = alloc(M * E * 4), dr = alloc(M * E * 4), dw = alloc(E * 4), dy = alloc(M * E * 4);
    up(dx, hx.data(), M * E * 4); up(dr, hr.data(), M * E * 4); up(dw, hw.data(), E * 4);
    uint32_t n_arg = E;
    void* rms_args[] = {&dx, &dw, &dy, &n_arg, &eps};
    CHECK(api->cuLaunchKernel(f_rms, 1, M, 1, 384, 1, 1, 0, st, rms_args, nullptr) == cuda::CUDA_SUCCESS, "rms M=5");
    std::vector<float> y_bat(M * E), y_seq(M * E);
    dn(y_bat.data(), dy, M * E * 4);
    for (uint32_t t = 0; t < M; ++t) {
        cuda::CUdeviceptr tx = dx + t * E * 4, ty = dy + t * E * 4;
        void* a1[] = {&tx, &dw, &ty, &n_arg, &eps};
        CHECK(api->cuLaunchKernel(f_rms, 1, 1, 1, 384, 1, 1, 0, st, a1, nullptr) == cuda::CUDA_SUCCESS, "rms M=1");
    }
    dn(y_seq.data(), dy, M * E * 4);
    CHECK(std::memcmp(y_bat.data(), y_seq.data(), M * E * 4) == 0, "rmsnorm M=5 vs M=1 bit mismatch");

    // 2. add_rmsnorm_f32 M=5 vs 5x M=1
    cuda::CUdeviceptr dh_bat = alloc(M * E * 4), dh_seq = alloc(M * E * 4);
    up(dh_bat, hx.data(), M * E * 4); up(dh_seq, hx.data(), M * E * 4);
    void* add_args[] = {&dh_bat, &dr, &dw, &dy, &n_arg, &eps};
    CHECK(api->cuLaunchKernel(f_add, 1, M, 1, 384, 1, 1, 0, st, add_args, nullptr) == cuda::CUDA_SUCCESS, "add M=5");
    dn(y_bat.data(), dy, M * E * 4);
    for (uint32_t t = 0; t < M; ++t) {
        cuda::CUdeviceptr th = dh_seq + t * E * 4, tr = dr + t * E * 4, ty = dy + t * E * 4;
        void* a1[] = {&th, &tr, &dw, &ty, &n_arg, &eps};
        CHECK(api->cuLaunchKernel(f_add, 1, 1, 1, 384, 1, 1, 0, st, a1, nullptr) == cuda::CUDA_SUCCESS, "add M=1");
    }
    dn(y_seq.data(), dy, M * E * 4);
    CHECK(std::memcmp(y_bat.data(), y_seq.data(), M * E * 4) == 0, "add_rmsnorm M=5 vs M=1 bit mismatch");
    for (uint32_t te : {333u, 384u, 1024u, 4096u}) {
        std::vector<float> tx(te), tr(te), tw(te), ty(te), th(te), ref_y(te);
        for (float& v : tx) v = dist(rng);
        for (float& v : tr) v = dist(rng);
        for (float& v : tw) v = dist(rng);
        double ss = 0.0;
        for (uint32_t i = 0; i < te; ++i) { float h = tx[i] + tr[i]; th[i] = h; ss += double(h) * h; }
        double inv = 1.0 / std::sqrt(ss / double(te) + double(eps));
        for (uint32_t i = 0; i < te; ++i) ref_y[i] = float(double(th[i]) * inv * double(tw[i]));
        cuda::CUdeviceptr dtx = alloc(te * 4), dtr = alloc(te * 4), dtw = alloc(te * 4), dty = alloc(te * 4);
        up(dtx, tx.data(), te * 4); up(dtr, tr.data(), te * 4); up(dtw, tw.data(), te * 4);
        uint32_t nt = ((te & 3u) == 0u) ? ((te >= 1024u) ? 256u : (((te >> 2) + 31u) / 32u) * 32u) : (te >= 1024u ? 1024u : ((te + 31u) / 32u) * 32u);
        uint32_t un = te;
        void* aa[] = {&dtx, &dtr, &dtw, &dty, &un, &eps};
        CHECK(api->cuLaunchKernel(f_add, 1, 1, 1, nt, 1, 1, 0, st, aa, nullptr) == cuda::CUDA_SUCCESS, "add_rms ref");
        dn(ty.data(), dty, te * 4);
        float max_e = 0.0f;
        for (uint32_t i = 0; i < te; ++i) max_e = std::max(max_e, std::fabs(ty[i] - ref_y[i]));
        CHECK(max_e < 1e-4f, "add_rmsnorm_f32 float4 vs CPU ref");
        api->cuMemFree(dtx); api->cuMemFree(dtr); api->cuMemFree(dtw); api->cuMemFree(dty);
    }

    // 3. swiglu_f32 M=5 vs 5x M=1
    cuda::CUdeviceptr dgu = alloc(M * 2 * F * 4), dmid = alloc(M * F * 4);
    up(dgu, h_gu.data(), M * 2 * F * 4);
    uint32_t ff_arg = F;
    void* sw_args[] = {&dgu, &dmid, &ff_arg};
    CHECK(api->cuLaunchKernel(f_swig, (F + 255) / 256, M, 1, 256, 1, 1, 0, st, sw_args, nullptr) == cuda::CUDA_SUCCESS, "swig M=5");
    std::vector<float> sw_bat(M * F), sw_seq(M * F);
    dn(sw_bat.data(), dmid, M * F * 4);
    for (uint32_t t = 0; t < M; ++t) {
        cuda::CUdeviceptr tgu = dgu + t * 2 * F * 4, tmid = dmid + t * F * 4;
        void* a1[] = {&tgu, &tmid, &ff_arg};
        CHECK(api->cuLaunchKernel(f_swig, (F + 255) / 256, 1, 1, 256, 1, 1, 0, st, a1, nullptr) == cuda::CUDA_SUCCESS, "swig M=1");
    }
    dn(sw_seq.data(), dmid, M * F * 4);
    CHECK(std::memcmp(sw_bat.data(), sw_seq.data(), M * F * 4) == 0, "swiglu M=5 vs M=1 bit mismatch");

    // 4. qk_norm_rope_kv + attn_decode_hd128 M=5 vs 5x M=1
    const size_t kv_bytes = size_t(n_kv) * max_ctx * hd * 2;
    cuda::CUdeviceptr dqn = alloc(hd * 4), dkn = alloc(hd * 4), dinv = alloc(hd * 2), dpos = alloc(4);
    cuda::CUdeviceptr dqkv_b = alloc(M * qkv_dim * 4), dqkv_s = alloc(M * qkv_dim * 4);
    cuda::CUdeviceptr dk_b = alloc(kv_bytes), dv_b = alloc(kv_bytes), dk_s = alloc(kv_bytes), dv_s = alloc(kv_bytes);
    cuda::CUdeviceptr dao = alloc(M * q_dim * 4);
    up(dqn, h_qn.data(), hd * 4); up(dkn, h_kn.data(), hd * 4); up(dinv, h_inv.data(), hd * 2);
    up(dqkv_b, h_qkv.data(), M * qkv_dim * 4); up(dqkv_s, h_qkv.data(), M * qkv_dim * 4);
    api->cuMemsetD8Async(dk_b, 0, kv_bytes, st); api->cuMemsetD8Async(dv_b, 0, kv_bytes, st);
    api->cuMemsetD8Async(dk_s, 0, kv_bytes, st); api->cuMemsetD8Async(dv_s, 0, kv_bytes, st);
    uint32_t nh = n_head, nkv = n_kv, hda = hd, mctx = max_ctx, p0 = pos0;
    up(dpos, &p0, 4);
    void* qk_args[] = {&dqkv_b, &dqn, &dkn, &dinv, &dpos, &dk_b, &dv_b, &nh, &nkv, &hda, &mctx, &eps};
    CHECK(api->cuLaunchKernel(f_qk, n_head + 2 * n_kv, M, 1, hd / 2, 1, 1, 0, st, qk_args, nullptr) == cuda::CUDA_SUCCESS, "qk M=5");
    void* at_args[] = {&dqkv_b, &dk_b, &dv_b, &dao, &dpos, &nh, &nkv, &mctx, &scale};
    CHECK(api->cuLaunchKernel(f_attn, n_head, M, 1, 512, 1, 1, 0, st, at_args, nullptr) == cuda::CUDA_SUCCESS, "attn M=5");
    std::vector<float> ao_bat(M * q_dim), ao_seq(M * q_dim);
    dn(ao_bat.data(), dao, M * q_dim * 4);
    std::vector<float> qkv_bat(M * qkv_dim), qkv_seq(M * qkv_dim);
    dn(qkv_bat.data(), dqkv_b, M * qkv_dim * 4);
    std::vector<uint16_t> kb_bat(kv_bytes / 2), kb_seq(kv_bytes / 2);
    dn(kb_bat.data(), dk_b, kv_bytes);

    std::vector<uint32_t> pts(M);
    for (uint32_t t = 0; t < M; ++t) pts[t] = pos0 + t;
    for (uint32_t t = 0; t < M; ++t) {
        up(dpos, &pts[t], 4);
        cuda::CUdeviceptr tqkv = dqkv_s + t * qkv_dim * 4, tao = dao + t * q_dim * 4;
        void* qa1[] = {&tqkv, &dqn, &dkn, &dinv, &dpos, &dk_s, &dv_s, &nh, &nkv, &hda, &mctx, &eps};
        CHECK(api->cuLaunchKernel(f_qk, n_head + 2 * n_kv, 1, 1, hd / 2, 1, 1, 0, st, qa1, nullptr) == cuda::CUDA_SUCCESS, "qk M=1");
        void* aa1[] = {&tqkv, &dk_s, &dv_s, &tao, &dpos, &nh, &nkv, &mctx, &scale};
        CHECK(api->cuLaunchKernel(f_attn, n_head, 1, 1, 512, 1, 1, 0, st, aa1, nullptr) == cuda::CUDA_SUCCESS, "attn M=1");
    }
    dn(ao_seq.data(), dao, M * q_dim * 4);
    dn(qkv_seq.data(), dqkv_s, M * qkv_dim * 4);
    dn(kb_seq.data(), dk_s, kv_bytes);
    for (uint32_t t = 0; t < M; ++t) {
        CHECK(std::memcmp(qkv_bat.data() + t * qkv_dim, qkv_seq.data() + t * qkv_dim, qkv_dim * 4) == 0, "qk_norm_rope qkv mismatch");
    }
    CHECK(kb_bat == kb_seq, "qk_norm_rope k_cache M=5 vs M=1 mismatch");
    CHECK(std::memcmp(ao_bat.data(), ao_seq.data(), M * q_dim * 4) == 0, "qk_norm+attn M=5 vs M=1 bit mismatch");

    // 5. q8p8_gemv direct M=4 vs 4x M=1 bit-exactness
    Q8Mat w = make_q8(rng, 256, 128);
    std::vector<float> gx(4 * 128), gy_b(4 * 256), gy_s(4 * 256);
    for (auto& v : gx) v = dist(rng);
    cuda::CUdeviceptr dwq = alloc(w.packed.size()), dgx = alloc(4 * 128 * 4), dgy = alloc(4 * 256 * 4);
    up(dwq, w.packed.data(), w.packed.size()); up(dgx, gx.data(), 4 * 128 * 4);
    uint32_t gm4 = 4, gn = 256, gk = 128, gm1 = 1;
    void* ga4[] = {&dgx, &dwq, &dgy, &gm4, &gn, &gk};
    CHECK(api->cuLaunchKernel(f_gemv, ((gn + 7) / 8 + 3) / 4, 1, 1, 128, 1, 1, 0, st, ga4, nullptr) == cuda::CUDA_SUCCESS, "gemv M=4");
    dn(gy_b.data(), dgy, 4 * 256 * 4);
    for (uint32_t t = 0; t < 4; ++t) {
        cuda::CUdeviceptr tx = dgx + t * 128 * 4, ty = dgy + t * 256 * 4;
        void* ga1[] = {&tx, &dwq, &ty, &gm1, &gn, &gk};
        CHECK(api->cuLaunchKernel(f_gemv, ((gn + 7) / 8 + 3) / 4, 1, 1, 128, 1, 1, 0, st, ga1, nullptr) == cuda::CUDA_SUCCESS, "gemv M=1");
    }
    dn(gy_s.data(), dgy, 4 * 256 * 4);
    CHECK(std::memcmp(gy_b.data(), gy_s.data(), 4 * 256 * 4) == 0, "q8p8_gemv M=4 vs M=1 bit mismatch");

    // 6. argmax_stage1 + argmax_stage2 GPU check across odd sizes, negatives, exact ties, and M=5 batch
    cuda::CUfunction f_am1 = fn("argmax_stage1"), f_am2 = fn("argmax_stage2");
    for (uint32_t n : {7u, 13u, 1023u, 151936u}) {
        const uint32_t am = 5u, nb = 128u;
        std::vector<float> av(am * n);
        std::vector<uint32_t> aout(am, 0);
        for (float& x : av) x = dist(rng) - 5.0f;
        av[0 * n + 0] = -1.0f;
        if (n >= 5) { av[1 * n + 2] = 9.5f; av[1 * n + n - 1] = 9.5f; } // tie test
        cuda::CUdeviceptr dav = alloc(am * n * 4), dpv = alloc(am * nb * 4), dpi = alloc(am * nb * 4), dao2 = alloc(am * 4);
        up(dav, av.data(), am * n * 4);
        uint32_t un = n, unb = nb;
        void* am1a[] = {&dav, &dpv, &dpi, &un, &unb};
        CHECK(api->cuLaunchKernel(f_am1, nb, am, 1, 256, 1, 1, 0, st, am1a, nullptr) == cuda::CUDA_SUCCESS, "am1");
        void* am2a[] = {&dpv, &dpi, &dao2, &unb};
        CHECK(api->cuLaunchKernel(f_am2, 1, am, 1, 256, 1, 1, 0, st, am2a, nullptr) == cuda::CUDA_SUCCESS, "am2");
        dn(aout.data(), dao2, am * 4);
        for (uint32_t t = 0; t < am; ++t) {
            CHECK(aout[t] == sample_argmax_f32(av.data() + t * n, n), "GPU argmax mismatch vs CPU ref");
        }
        api->cuMemFree(dav); api->cuMemFree(dpv); api->cuMemFree(dpi); api->cuMemFree(dao2);
    }

    // 7. Cooperative 4-warp q8p8_gemv_coop1/coop4 vs CPU ref + M=4 == M=1 bit-exactness on awkward shapes
    cuda::CUfunction f_c1 = fn("q8p8_gemv_coop1"), f_c4 = fn("q8p8_gemv_coop4");
    for (auto [tn, tk] : {std::pair{8u, 32u}, {13u, 64u}, {77u, 128u}, {1024u, 2048u}, {4099u, 1024u}}) {
        Q8Mat wt = make_q8(rng, tn, tk);
        const uint32_t cm = 4u, np = (tn + 7u) >> 3;
        std::vector<float> tx(cm * tk), ty4(cm * tn), ty1(cm * tn), tref(cm * tn);
        for (float& v : tx) v = dist(rng);
        ref_matmul(tx.data(), wt.deq.data(), tref.data(), cm, tn, tk);
        cuda::CUdeviceptr dwt = alloc(wt.packed.size()), dtx = alloc(cm * tk * 4), dty = alloc(cm * tn * 4);
        up(dwt, wt.packed.data(), wt.packed.size()); up(dtx, tx.data(), cm * tk * 4);
        uint32_t m4 = cm, un = tn, uk = tk;
        void* a4[] = {&dtx, &dwt, &dty, &m4, &un, &uk};
        CHECK(api->cuLaunchKernel(f_c4, np, 1, 1, 128, 1, 1, 0, st, a4, nullptr) == cuda::CUDA_SUCCESS, "coop4");
        dn(ty4.data(), dty, cm * tn * 4);
        CHECK(rel_err(ty4, tref) < 2e-5f, "q8p8_gemv_coop4 vs CPU ref mismatch");
        for (uint32_t r = 0; r < cm; ++r) {
            cuda::CUdeviceptr rx = dtx + r * tk * 4, ry = dty + r * tn * 4;
            void* a1[] = {&rx, &dwt, &ry, &un, &uk};
            CHECK(api->cuLaunchKernel(f_c1, np, 1, 1, 128, 1, 1, 0, st, a1, nullptr) == cuda::CUDA_SUCCESS, "coop1");
        }
        dn(ty1.data(), dty, cm * tn * 4);
        CHECK(std::memcmp(ty4.data(), ty1.data(), cm * tn * 4) == 0, "q8p8_gemv_coop4 vs coop1 bit mismatch");
        api->cuMemFree(dwt); api->cuMemFree(dtx); api->cuMemFree(dty);
    }

    // 8. GQA-grouped Split-K attention across hd=64/128/256, G=2/4, n_ctx={1, 127, 128, 513, 4200}, and M=5 == M=1
    cuda::CUfunction f_comb = fn("attn_combine");
    for (uint32_t gqa : {2u, 4u}) {
        for (uint32_t thd : {64u, 128u, 256u}) {
            const char* sname = (gqa == 2)
                ? (thd == 64 ? "attn_gqa2_split_hd64" : thd == 128 ? "attn_gqa2_split_hd128" : "attn_gqa2_split_hd256")
                : (thd == 64 ? "attn_gqa4_split_hd64" : thd == 128 ? "attn_gqa4_split_hd128" : "attn_gqa4_split_hd256");
            const char* rname = (thd == 64) ? "attn_decode_hd64" : (thd == 128) ? "attn_decode_hd128" : "attn_decode_hd256";
            cuda::CUfunction f_sp = fn(sname), f_rf = fn(rname);
            uint32_t am = 5u, ankv = 4u, anh = ankv * gqa, amctx = 4256u, ns = 8u;
            const uint32_t aqdim = anh * thd, aqkvdim = aqdim + 2u * ankv * thd;
            const size_t akvb = size_t(ankv) * amctx * thd * 2;
            std::vector<float> hqkv(am * aqkvdim), out_sp(am * aqdim), out_rf(am * aqdim), out_seq(am * aqdim);
            std::vector<uint16_t> hkc(akvb / 2), hvc(akvb / 2);
            for (float& x : hqkv) x = dist(rng);
            for (size_t i = 0; i < hkc.size(); ++i) { hkc[i] = fp32_to_bf16(dist(rng)); hvc[i] = fp32_to_bf16(dist(rng)); }
            cuda::CUdeviceptr dq2 = alloc(am * aqkvdim * 4), dk2 = alloc(akvb), dv2 = alloc(akvb), do2 = alloc(am * aqdim * 4);
            cuda::CUdeviceptr dpart = alloc(size_t(am) * anh * ns * (thd + 2) * 4), dpos2 = alloc(4);
            up(dq2, hqkv.data(), am * aqkvdim * 4); up(dk2, hkc.data(), akvb); up(dv2, hvc.data(), akvb);
            float asc = 1.0f / std::sqrt(float(thd));
            std::vector<uint32_t> pts_vec(am);
            for (uint32_t p0t : {0u, 123u, 128u, 509u, 4195u}) {
                up(dpos2, &p0t, 4);
                void* sa[] = {&dq2, &dk2, &dv2, &do2, &dpart, &dpos2, &anh, &ankv, &amctx, &asc, &ns};
                CHECK(api->cuLaunchKernel(f_sp, ankv, am, ns, 256, 1, 1, 0, st, sa, nullptr) == cuda::CUDA_SUCCESS, "gqa split");
                void* ca[] = {&dpart, &do2, &dpos2, &anh, &thd, &ns};
                CHECK(api->cuLaunchKernel(f_comb, anh, am, 1, thd, 1, 1, 0, st, ca, nullptr) == cuda::CUDA_SUCCESS, "gqa comb");
                dn(out_sp.data(), do2, am * aqdim * 4);

                for (uint32_t t = 0; t < am; ++t) {
                    pts_vec[t] = p0t + t;
                    up(dpos2, &pts_vec[t], 4);
                    cuda::CUdeviceptr tq = dq2 + t * aqkvdim * 4, to = do2 + t * aqdim * 4;
                    void* ra[] = {&tq, &dk2, &dv2, &to, &dpos2, &anh, &ankv, &amctx, &asc};
                    CHECK(api->cuLaunchKernel(f_rf, anh, 1, 1, 512, 1, 1, 0, st, ra, nullptr) == cuda::CUDA_SUCCESS, "gqa ref");
                }
                dn(out_rf.data(), do2, am * aqdim * 4);
                CHECK(rel_err(out_sp, out_rf) < 1e-5f, "GQA Split-K attention vs ref mismatch");

                for (uint32_t t = 0; t < am; ++t) {
                    pts_vec[t] = p0t + t;
                    up(dpos2, &pts_vec[t], 4);
                    cuda::CUdeviceptr tq = dq2 + t * aqkvdim * 4, to = do2 + t * aqdim * 4;
                    void* sa1[] = {&tq, &dk2, &dv2, &to, &dpart, &dpos2, &anh, &ankv, &amctx, &asc, &ns};
                    CHECK(api->cuLaunchKernel(f_sp, ankv, 1, ns, 256, 1, 1, 0, st, sa1, nullptr) == cuda::CUDA_SUCCESS, "gqa sp1");
                    void* ca1[] = {&dpart, &to, &dpos2, &anh, &thd, &ns};
                    CHECK(api->cuLaunchKernel(f_comb, anh, 1, 1, thd, 1, 1, 0, st, ca1, nullptr) == cuda::CUDA_SUCCESS, "gqa cb1");
                }
                dn(out_seq.data(), do2, am * aqdim * 4);
                CHECK(std::memcmp(out_sp.data(), out_seq.data(), am * aqdim * 4) == 0, "GQA Split-K M=5 vs M=1 bit mismatch");
            }
            api->cuMemFree(dq2); api->cuMemFree(dk2); api->cuMemFree(dv2); api->cuMemFree(do2); api->cuMemFree(dpart); api->cuMemFree(dpos2);
        }
    }

    for (auto p : {dx, dr, dw, dy, dh_bat, dh_seq, dgu, dmid, dqn, dkn, dinv, dpos, dqkv_b, dqkv_s, dk_b, dv_b, dk_s, dv_s, dao, dwq, dgx, dgy})
        api->cuMemFree(p);
    std::printf("[2b] decode.cu + q8p8_gemv batched M=4/5 vs M=1: %s\n", g_fail ? "FAIL" : "PASS");
}

// [4] Whole-model GPU decode (weights + KV in VRAM) vs the CPU engine on real Qwen3-0.6B, teacher-forced on the
// CPU's greedy tokens. Also exercises the KV hand-off: GPU decode -> CPU batch (downloads KV) -> GPU decode
// (uploads KV). The engines differ in activation precision (CPU quantizes activations to Q8, the GPU keeps F32),
// so logits are compared with a tolerance and greedy-token agreement, not bit-exactly.
void test_qwen3_decode() {
    const wchar_t* path = model_file(L"Qwen3-0.6B-Q8_0.packed");
    if (!std::filesystem::exists(path)) {
        std::printf("[4] whole-model GPU decode: SKIP (Qwen3-0.6B-Q8_0.packed not found; run after the model cells)\n");
        return;
    }
    Qwen3RunConfig cc, gc;
    cc.gpu_mode = vk::GpuMode::Off;
    gc.gpu_mode = vk::GpuMode::Cuda;
    cc.max_context = gc.max_context = 512;
    Qwen3Model cpu, gpu;
    if (auto r = cpu.load(path, cc); !r) { CHECK(false, r.error().message.c_str()); return; }
    if (auto r = gpu.load(path, gc); !r) { CHECK(false, r.error().message.c_str()); return; }
    const uint32_t V = cpu.config().vocab_size;

    std::vector<int32_t> prompt(24);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>(100 + 37 * i);
    int n_cmp = 0, n_agree = 0;
    double worst = 0.0, sum_rel = 0.0;
    auto compare = [&](const char* what) {
        const float* a = cpu.logits();
        const float* b = gpu.logits();
        double num = 0.0, den = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            num = std::max(num, double(std::fabs(a[i] - b[i])));
            den = std::max(den, double(std::fabs(a[i])));
        }
        const double rel = num / (den > 0 ? den : 1.0);
        worst = std::max(worst, rel);
        sum_rel += rel;
        ++n_cmp;
        if (cpu.sample_greedy() == gpu.sample_greedy()) ++n_agree;
        if (!std::isfinite(rel)) std::fprintf(stderr, "  non-finite logits at %s\n", what);
    };
    auto both = [&](const int32_t* t, size_t n, uint32_t pos) -> bool {
        auto r1 = cpu.eval_tokens(t, n, pos, true);
        auto r2 = gpu.eval_tokens(t, n, pos, true);
        CHECK(static_cast<bool>(r1), r1 ? "" : r1.error().message.c_str());
        CHECK(static_cast<bool>(r2), r2 ? "" : r2.error().message.c_str());
        return r1 && r2;
    };
    if (!both(prompt.data(), prompt.size(), 0)) return;
    compare("prefill");
    uint32_t pos = static_cast<uint32_t>(prompt.size());
    for (int s = 0; s < 32; ++s, ++pos) { // GPU decode steps
        const int32_t tok = static_cast<int32_t>(cpu.sample_greedy());
        if (!both(&tok, 1, pos)) return;
        compare("decode");
    }
    std::printf("    gpu: %s\n", gpu.load_stats().gpu_info.c_str());
    {   // GPU batch (M=4) and CPU prefill batch (>=32, exercises KV download -> CPU -> KV upload).
        int32_t four[4];
        for (int i = 0; i < 4; ++i) four[i] = static_cast<int32_t>(500 + 11 * i);
        if (!both(four, 4, pos)) return;
        compare("gpu batch M=4");
        pos += 4;
        std::vector<int32_t> batch32(32);
        for (int i = 0; i < 32; ++i) batch32[i] = static_cast<int32_t>(700 + 7 * i);
        if (!both(batch32.data(), batch32.size(), pos)) return;
        compare("cpu batch32 after gpu decode");
        pos += 32;
    }
    for (int s = 0; s < 8; ++s, ++pos) { // GPU decode again: uploads KV [56, 60)
        const int32_t tok = static_cast<int32_t>(cpu.sample_greedy());
        if (!both(&tok, 1, pos)) return;
        compare("decode after cpu batch");
    }
    const double agree = double(n_agree) / n_cmp;
    std::printf("[4] whole-model GPU decode vs CPU engine (Qwen3-0.6B, %d steps): greedy agreement %.1f%%, logit rel err mean %.4f worst %.4f\n",
                n_cmp, 100.0 * agree, sum_rel / n_cmp, worst);
    CHECK(agree >= 0.9, "GPU decode greedy tokens disagree with the CPU engine too often");
    CHECK(worst < 0.1, "GPU decode logits too far from the CPU engine");

    // Speed: 128 GPU decode steps (logits downloaded every step, as in generation).
    const int steps = 128;
    int32_t tok = static_cast<int32_t>(gpu.sample_greedy());
    const double t0 = now_s();
    for (int s = 0; s < steps && pos < 512; ++s, ++pos) {
        if (auto r = gpu.eval_tokens(&tok, 1, pos, true); !r) { CHECK(false, r.error().message.c_str()); return; }
        tok = static_cast<int32_t>(gpu.sample_greedy());
    }
    const double dt = now_s() - t0;
    std::printf("    GPU decode speed: %.1f tok/s (%.3f ms/token, incl. embedding upload + logits download + argmax)\n",
                steps / dt, dt * 1e3 / steps);

    // Batched GPU verify bit-exactness (M=4 and M=5 > 4 two-launch gemv path) vs sequential M=1 GPU decode,
    // plus lossless SuffixDecoding speculate=ON === speculate=OFF on GPU.
    for (size_t m_batch : {size_t(4), size_t(5)}) {
        std::vector<int32_t> seq_toks(m_batch, 0);
        for (size_t i = 0; i < m_batch; ++i) seq_toks[i] = static_cast<int32_t>(900 + i * 17);
        gpu.reset_kv();
        CHECK(gpu.eval_tokens(prompt.data(), 12, 0, false).has_value(), "batch check prefix");
        std::vector<int32_t> seq_argmax(m_batch, 0);
        std::vector<float> seq_last_logits(V);
        for (size_t i = 0; i < m_batch; ++i) {
            CHECK(gpu.eval_tokens(&seq_toks[i], 1, uint32_t(12 + i), true).has_value(), "seq M=1 step");
            seq_argmax[i] = static_cast<int32_t>(gpu.sample_greedy());
            if (i + 1 == m_batch) std::memcpy(seq_last_logits.data(), gpu.logits(), size_t(V) * sizeof(float));
        }

        gpu.reset_kv();
        CHECK(gpu.eval_tokens(prompt.data(), 12, 0, false).has_value(), "batch check prefix 2");
        CHECK(gpu.eval_tokens(seq_toks.data(), m_batch, 12, true).has_value(), "batch eval_tokens");
        CHECK(std::memcmp(seq_last_logits.data(), gpu.logits(), size_t(V) * sizeof(float)) == 0,
              "Batched GPU decode logits NOT bit-identical to sequential M=1 GPU decode");

        gpu.reset_kv();
        CHECK(gpu.eval_tokens(prompt.data(), 12, 0, false).has_value(), "batch check prefix 3");
        std::vector<int32_t> bat_argmax;
        CHECK(gpu.eval_verify_tokens(seq_toks.data(), m_batch, 12, bat_argmax).has_value(), "batch verify");
        CHECK(bat_argmax == seq_argmax, "Batched GPU eval_verify_tokens argmax diverged from M=1");
    }
    auto g_off = gpu.generate_greedy(prompt, 48, false);
    auto g_on  = gpu.generate_greedy(prompt, 48, true);
    CHECK(g_off.has_value() && g_on.has_value() && g_off->tokens == g_on->tokens,
          "GPU SuffixDecoding speculate=ON diverged from speculate=OFF");
    std::printf("    GPU batched M=4/5 bit-exactness + SuffixDecoding invariance: PASS\n");
}

} // namespace

int main(int argc, char** argv) {
    test_kquant();
    test_decode_batch_index_emulation();
    if (g_fail) return 1;
    if (argc == 2 && std::strcmp(argv[1], "--kquant-model-only") == 0) {
        std::setvbuf(stdout, nullptr, _IONBF, 0);
        test_real_kquant_model();
        return g_fail ? 1 : 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--kquant-emulate-only") == 0) return 0;
    std::setvbuf(stdout, nullptr, _IONBF, 0); // live progress in notebooks / pipes
    std::printf("CUDA test: initializing driver + JIT-compiling kernels...\n");
    cuda::CudaBackend cb;
    if (auto r = cb.init(); !r) {
        std::printf("[SKIP] %s\n", r.error().message.c_str());
        return 0;
    }
    std::printf("Device: %s\n", cb.describe().c_str());
    test_kquant(&cb);
    if (g_fail) return 1;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);

    // 1) Q8_0 panel8: GEMV path (M = 1..8) and GEMM path, odd N (partial last panel), odd M.
    struct Shape { uint32_t M, N, K; };
    const Shape shapes[] = {{1, 8, 32},   {1, 13, 64},    {2, 77, 128},  {3, 1024, 256}, {5, 1000, 512},
                            {7, 9, 2048}, {8, 4099, 1024}, {9, 61, 96},   {16, 128, 256}, {33, 515, 768},
                            {64, 1024, 1024}, {130, 300, 4096}};
    for (const Shape& s : shapes) {
        Q8Mat w = make_q8(rng, s.N, s.K);
        std::vector<float> X(size_t(s.M) * s.K), Y(size_t(s.M) * s.N), R(size_t(s.M) * s.N);
        for (auto& v : X) v = xd(rng);
        ref_matmul(X.data(), w.deq.data(), R.data(), s.M, s.N, s.K);
        for (bool cached : {false, true}) {
            std::fill(Y.begin(), Y.end(), -999.0f);
            auto r = cb.matmul_q8_0_panel8(X.data(), w.packed.data(), Y.data(), s.M, s.N, s.K, cached);
            CHECK(static_cast<bool>(r), r ? "" : r.error().message.c_str());
            const float e = rel_err(Y, R);
            if (!(e < 2e-5f)) std::fprintf(stderr, "  q8 M=%u N=%u K=%u cached=%d rel_err=%.3g\n", s.M, s.N, s.K, cached, e);
            CHECK(e < 2e-5f, "q8p8 matmul mismatch vs CPU reference");
        }
        std::printf("  q8 M=%u N=%u K=%u checked\n", s.M, s.N, s.K);
    }
    std::printf("[1] q8_0 panel8 GEMV/GEMM vs reference: %s\n", g_fail ? "FAIL" : "PASS");

    // 2) F32 GEMM including K not a multiple of 32.
    const int fails_before = g_fail;
    for (const Shape& s : {Shape{1, 7, 5}, Shape{4, 33, 70}, Shape{17, 129, 300}, Shape{64, 256, 1024}}) {
        std::vector<float> X(size_t(s.M) * s.K), W(size_t(s.N) * s.K), Y(size_t(s.M) * s.N), R(size_t(s.M) * s.N);
        for (auto& v : X) v = xd(rng);
        for (auto& v : W) v = xd(rng);
        ref_matmul(X.data(), W.data(), R.data(), s.M, s.N, s.K);
        auto r = cb.matmul_f32(X.data(), W.data(), Y.data(), s.M, s.N, s.K, false);
        CHECK(static_cast<bool>(r), r ? "" : r.error().message.c_str());
        CHECK(rel_err(Y, R) < 2e-5f, "f32 matmul mismatch vs CPU reference");
    }
    std::printf("[2] f32 GEMM vs reference: %s\n", g_fail > fails_before ? "FAIL" : "PASS");
    test_decode_kernels(cb);

    // 3) Roofline: achievable VRAM bandwidth (read-only & copy), cached-weight GEMV, and prefill GEMM.
    {
        // 3a) Measure achievable DRAM bandwidth on a 128 MiB buffer (exceeds L2).
        const auto* api = cb.api();
        const cuda::CUstream st = cb.stream();
        auto f_read = cb.function("bw_read_u4");
        auto f_copy = cb.function("bw_copy_u4");
        CHECK(static_cast<bool>(f_read) && static_cast<bool>(f_copy), "bw_read_u4 / bw_copy_u4 lookup");
        if (f_read && f_copy) {
            const uint32_t n_u4 = 8u * 1024u * 1024u; // 128 MiB
            const size_t bytes_128m = size_t(n_u4) * 16;
            const unsigned blocks = 512;
            cuda::CUdeviceptr d_src = 0, d_dst = 0, d_sink = 0;
            cuda::CUevent e0 = nullptr, e1 = nullptr;
            CHECK(api->cuMemAlloc(&d_src, bytes_128m) == cuda::CUDA_SUCCESS, "alloc bw src");
            CHECK(api->cuMemAlloc(&d_dst, bytes_128m) == cuda::CUDA_SUCCESS, "alloc bw dst");
            CHECK(api->cuMemAlloc(&d_sink, blocks * 4ull) == cuda::CUDA_SUCCESS, "alloc bw sink");
            CHECK(api->cuMemsetD8Async(d_src, 0x5A, bytes_128m, st) == cuda::CUDA_SUCCESS, "init bw src");
            CHECK(api->cuEventCreate(&e0, 0) == cuda::CUDA_SUCCESS && api->cuEventCreate(&e1, 0) == cuda::CUDA_SUCCESS, "bw events");

            uint32_t count = n_u4;
            void* r_args[] = {&d_src, &d_sink, &count};
            void* c_args[] = {&d_src, &d_dst, &count};
            // Warmup + correctness check on bw_copy_u4 / bw_read_u4
            CHECK(api->cuLaunchKernel(*f_read, blocks, 1, 1, 256, 1, 1, 0, st, r_args, nullptr) == cuda::CUDA_SUCCESS, "bw_read warmup");
            CHECK(api->cuLaunchKernel(*f_copy, blocks, 1, 1, 256, 1, 1, 0, st, c_args, nullptr) == cuda::CUDA_SUCCESS, "bw_copy warmup");
            CHECK(api->cuStreamSynchronize(st) == cuda::CUDA_SUCCESS, "bw warmup sync");
            std::vector<uint32_t> tail(4, 0);
            CHECK(api->cuMemcpyDtoHAsync(tail.data(), d_dst + bytes_128m - 16, 16, st) == cuda::CUDA_SUCCESS, "bw_copy check");
            CHECK(api->cuStreamSynchronize(st) == cuda::CUDA_SUCCESS, "bw_copy check sync");
            CHECK(tail[0] == 0x5A5A5A5Au && tail[3] == 0x5A5A5A5Au, "bw_copy_u4 output mismatch");

            const int bw_reps = 20;
            api->cuEventRecord(e0, st);
            for (int i = 0; i < bw_reps; ++i) api->cuLaunchKernel(*f_read, blocks, 1, 1, 256, 1, 1, 0, st, r_args, nullptr);
            api->cuEventRecord(e1, st);
            api->cuEventSynchronize(e1);
            float read_ms = 0.0f;
            api->cuEventElapsedTime(&read_ms, e0, e1);
            read_ms /= bw_reps;

            api->cuEventRecord(e0, st);
            for (int i = 0; i < bw_reps; ++i) api->cuLaunchKernel(*f_copy, blocks, 1, 1, 256, 1, 1, 0, st, c_args, nullptr);
            api->cuEventRecord(e1, st);
            api->cuEventSynchronize(e1);
            float copy_ms = 0.0f;
            api->cuEventElapsedTime(&copy_ms, e0, e1);
            copy_ms /= bw_reps;

            const double peak = cb.info().peak_dram_gbps > 0 ? cb.info().peak_dram_gbps : 1.0;
            const double read_gbps = double(bytes_128m) / (read_ms * 1e-3) / 1e9;
            const double copy_gbps = 2.0 * double(bytes_128m) / (copy_ms * 1e-3) / 1e9;
            std::printf("[3] Achievable VRAM BW (128 MiB): read %.1f GB/s (%.0f%% of %.0f) | copy %.1f GB/s (%.0f%%)\n",
                        read_gbps, 100.0 * read_gbps / peak, peak, copy_gbps, 100.0 * copy_gbps / peak);

            api->cuEventDestroy(e0);
            api->cuEventDestroy(e1);
            api->cuMemFree(d_src);
            api->cuMemFree(d_dst);
            api->cuMemFree(d_sink);
        }

        const uint32_t N = 14336, K = 4096; // ~62 MiB of Q8_0, larger than any L2
        Q8Mat w = make_q8(rng, N, K);
        std::vector<float> X(size_t(64) * K), Y(size_t(64) * N);
        for (auto& v : X) v = xd(rng);
        (void)cb.matmul_q8_0_panel8(X.data(), w.packed.data(), Y.data(), 1, N, K, true); // upload + warm
        const double peak = cb.info().peak_dram_gbps > 0 ? cb.info().peak_dram_gbps : 1.0;
        const double bytes = double(w.packed.size());
        for (uint32_t M : {1u, 4u}) {
            const int reps = 50;
            double kms = 0.0;
            double t0 = now_s();
            for (int i = 0; i < reps; ++i) {
                (void)cb.matmul_q8_0_panel8(X.data(), w.packed.data(), Y.data(), M, N, K, true);
                kms += cb.last_kernel_ms();
            }
            const double wall_s = (now_s() - t0) / reps;
            kms /= reps;
            std::printf("[3] GEMV M=%u %ux%u Q8_0 (%.0f MiB): kernel %.3f ms -> %.0f GB/s = %.0f%% of ~%.0f GB/s peak | end-to-end %.3f ms (with PCIe X/Y + launch)\n",
                        M, N, K, bytes / 1048576.0, kms, bytes / (kms * 1e-3) / 1e9, 100.0 * bytes / (kms * 1e-3) / 1e9 / peak, peak, wall_s * 1e3);
        }
        double gk = 0.0;
        double t0 = now_s();
        for (int i = 0; i < 10; ++i) {
            (void)cb.matmul_q8_0_panel8(X.data(), w.packed.data(), Y.data(), 64, N, K, true);
            gk += cb.last_kernel_ms();
        }
        const double gemm_s = (now_s() - t0) / 10;
        gk /= 10;
        std::printf("    GEMM M=64: kernel %.3f ms -> %.2f TFLOP/s (fp32 FMA) | end-to-end %.3f ms\n", gk,
                    2.0 * 64 * N * double(K) / (gk * 1e-3) / 1e12, gemm_s * 1e3);
    }

    test_qwen3_decode();
    cb.shutdown(); // Free standalone fixtures before the optional large-model check.
    test_real_kquant_model();

    std::printf(g_fail ? "CUDA TESTS FAILED (%d)\n" : "ALL CUDA TESTS PASSED.\n", g_fail);
    return g_fail ? 1 : 0;
}
