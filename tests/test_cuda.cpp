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
#include "gpu_cuda/kernels/kquant_index.hpp"
#include "test_paths.hpp"

#include <algorithm>
#include <filesystem>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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
    {   // CPU batch after GPU decode: the GPU model must download KV [24, 56) first.
        int32_t four[4];
        for (int i = 0; i < 4; ++i) four[i] = static_cast<int32_t>(500 + 11 * i);
        if (!both(four, 4, pos)) return;
        compare("cpu batch after gpu decode");
        pos += 4;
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
}

} // namespace

int main(int argc, char** argv) {
    test_kquant();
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

    // 3) Roofline: cached-weight GEMV (decode-like, weights stream from VRAM) and a prefill-sized GEMM.
    {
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
