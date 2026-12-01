// CUDA backend correctness + roofline check. Skips (exit 0) on machines without an NVIDIA GPU.
//
//   test_cuda            correctness of every kernel vs a CPU reference over awkward shapes, then a
//                        weight-streaming benchmark reported as achieved GB/s vs the GPU's theoretical peak.
#include "core/packed_format.hpp"
#include "core/types.hpp"
#include "gpu_cuda/cuda_backend.hpp"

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

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0); // live progress in notebooks / pipes
    std::printf("CUDA test: initializing driver + JIT-compiling kernels...\n");
    cuda::CudaBackend cb;
    if (auto r = cb.init(); !r) {
        std::printf("[SKIP] %s\n", r.error().message.c_str());
        return 0;
    }
    std::printf("Device: %s\n", cb.describe().c_str());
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

    std::printf(g_fail ? "CUDA TESTS FAILED (%d)\n" : "ALL CUDA TESTS PASSED.\n", g_fail);
    return g_fail ? 1 : 0;
}
