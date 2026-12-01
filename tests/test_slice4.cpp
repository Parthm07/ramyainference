#include "core/packed_format.hpp"
#include "core/thread_pool.hpp"
#include "core/types.hpp"
#include "gpu_vk/vk_backend.hpp"
#include "jit_x86/cpu_probe.hpp"
#include "jit_x86/jit_arena.hpp"
#include "jit_x86/jit_kernels.hpp"
#include "kernels/ref_kernels.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "platform/os.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace winfer;
using namespace winfer::vk;

namespace {

double qpc_ms(LARGE_INTEGER freq, LARGE_INTEGER t0, LARGE_INTEGER t1) {
    return (static_cast<double>(t1.QuadPart - t0.QuadPart) * 1000.0) /
           static_cast<double>(freq.QuadPart);
}

bool check_close(const float* a, const float* b, size_t n, float tol, float& out_max_err) {
    out_max_err = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float err = std::fabs(a[i] - b[i]);
        if (std::isnan(err) || err > out_max_err) out_max_err = err;
    }
    return out_max_err <= tol;
}

void ref_matmul_f32(const float* X, const float* W, float* Y, uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t m = 0; m < M; ++m) {
        const float* xrow = X + uint64_t(m) * K;
        float* yrow = Y + uint64_t(m) * N;
        for (uint32_t n = 0; n < N; ++n) {
            const float* wrow = W + uint64_t(n) * K;
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(xrow[k]) * static_cast<double>(wrow[k]);
            }
            yrow[n] = static_cast<float>(acc);
        }
    }
}

void ref_matmul_q8_dequant(const float* X, const BlockQ8_0* W_raw, float* Y,
                           uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t n_kb = K / 32;
    std::vector<float> w_row_f32(K);
    for (uint32_t n = 0; n < N; ++n) {
        dequantize_row_q8_0_ref(W_raw + uint64_t(n) * n_kb, w_row_f32.data(), K);
        for (uint32_t m = 0; m < M; ++m) {
            const float* xrow = X + uint64_t(m) * K;
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(xrow[k]) * static_cast<double>(w_row_f32[k]);
            }
            Y[uint64_t(m) * N + n] = static_cast<float>(acc);
        }
    }
}

} // namespace

int main() {
    std::printf("[TEST] Slice 4 Zero-SDK Vulkan Compute Backend...\n");

    // 1. Mode parsing & Off gating
    {
        GpuMode m = GpuMode::Auto;
        if (!parse_gpu_mode("auto", m) || m != GpuMode::Auto) return 1;
        if (!parse_gpu_mode("vk", m) || m != GpuMode::Vk) return 1;
        if (!parse_gpu_mode("vulkan", m) || m != GpuMode::Vk) return 1;
        if (!parse_gpu_mode("off", m) || m != GpuMode::Off) return 1;
        if (parse_gpu_mode("invalid", m)) return 1;

        GpuVkBackend b;
        b.set_mode(GpuMode::Off);
        if (b.should_dispatch_q8(64, 512, 512)) {
            std::printf("FAIL: Off mode should never dispatch\n");
            return 1;
        }
    }

    // 2. Vulkan init
    GpuVkBackend vk;
    auto init_r = vk.init();
    if (!init_r) {
        std::printf("[WARN] Vulkan init returned clean error: %s\n", init_r.error().message.c_str());
        std::printf("PASS (graceful fallback on non-Vulkan environment)\n");
        return 0;
    }

    const VkDeviceInfo& di = vk.info();
    std::printf("[OK] Vulkan device: \"%s\" (vendor=0x%04x, dev=0x%04x, api=%u.%u.%u, type=%u, discrete=%d, uma=%d, vram=%llu MiB, max_ssbo=%llu MiB, qf=%u, shmem=%u KiB)\n",
                di.device_name.c_str(), di.vendor_id, di.device_id,
                (di.api_version >> 22) & 0x3FFu, (di.api_version >> 12) & 0x3FFu, di.api_version & 0xFFFu,
                static_cast<unsigned>(di.device_type), di.is_discrete ? 1 : 0, di.is_uma ? 1 : 0,
                static_cast<unsigned long long>(di.device_local_mb),
                static_cast<unsigned long long>(di.max_storage_mb),
                di.compute_queue_family, di.subgroup_or_shared_kb);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 3. F32 matmul parity across odd & power-of-two shapes
    struct Shape { uint32_t M, N, K; };
    const Shape f32_shapes[] = {
        {1, 8, 32},
        {7, 13, 64},
        {16, 128, 256},
        {64, 512, 1024},
    };
    for (const auto& s : f32_shapes) {
        std::vector<float> X(size_t(s.M) * s.K), W(size_t(s.N) * s.K);
        for (float& v : X) v = dist(rng);
        for (float& v : W) v = dist(rng);
        std::vector<float> Y_vk(size_t(s.M) * s.N, 0.0f);
        std::vector<float> Y_ref(size_t(s.M) * s.N, 0.0f);

        auto r = vk.matmul_f32(X.data(), W.data(), Y_vk.data(), s.M, s.N, s.K, false);
        if (!r) {
            std::printf("FAIL: matmul_f32(%u,%u,%u): %s\n", s.M, s.N, s.K, r.error().message.c_str());
            return 2;
        }
        ref_matmul_f32(X.data(), W.data(), Y_ref.data(), s.M, s.N, s.K);
        float max_err = 0.0f;
        if (!check_close(Y_vk.data(), Y_ref.data(), Y_vk.size(), 5e-4f, max_err)) {
            std::printf("FAIL: matmul_f32(%u,%u,%u) max_err=%.6e\n", s.M, s.N, s.K, max_err);
            return 2;
        }
        std::printf("[PASS] matmul_f32 M=%u N=%u K=%u max_err=%.2e\n", s.M, s.N, s.K, max_err);
    }

    // 4. Q8_0 P_ROWPANEL8 matmul parity (full panels + tail rows + static cache reuse)
    const Shape q8_shapes[] = {
        {1, 8, 64},
        {5, 13, 128},      // tail rows = 5
        {13, 137, 512},    // tail rows = 1, non-multiple-of-16 M & N
        {64, 520, 1024},
    };
    for (const auto& s : q8_shapes) {
        const uint32_t n_kb = s.K / 32;
        std::vector<float> X(size_t(s.M) * s.K), W_f32(size_t(s.N) * s.K);
        for (float& v : X) v = dist(rng);
        for (float& v : W_f32) v = dist(rng);

        std::vector<BlockQ8_0> W_raw(size_t(s.N) * n_kb);
        for (uint32_t n = 0; n < s.N; ++n) {
            quantize_row_q8_0_ref(W_f32.data() + size_t(n) * s.K, W_raw.data() + size_t(n) * n_kb, s.K);
        }
        std::vector<uint8_t> W_p8(static_cast<size_t>(rowpanel8_packed_bytes(GGMLType::Q8_0, s.K, s.N)));
        pack_rowpanel8(reinterpret_cast<const uint8_t*>(W_raw.data()), W_p8.data(), s.K, s.N, GGMLType::Q8_0);

        std::vector<float> Y_vk(size_t(s.M) * s.N, 0.0f);
        std::vector<float> Y_vk_cached(size_t(s.M) * s.N, 0.0f);
        std::vector<float> Y_ref(size_t(s.M) * s.N, 0.0f);

        auto r1 = vk.matmul_q8_0_panel8(X.data(), W_p8.data(), Y_vk.data(), s.M, s.N, s.K, true);
        if (!r1) {
            std::printf("FAIL: matmul_q8_0_panel8(%u,%u,%u): %s\n", s.M, s.N, s.K, r1.error().message.c_str());
            return 3;
        }
        // Second call hits weight cache with static_weight=true
        auto r2 = vk.matmul_q8_0_panel8(X.data(), W_p8.data(), Y_vk_cached.data(), s.M, s.N, s.K, true);
        if (!r2) {
            std::printf("FAIL: matmul_q8_0_panel8 cached(%u,%u,%u): %s\n", s.M, s.N, s.K, r2.error().message.c_str());
            return 3;
        }
        float cache_diff = 0.0f;
        if (!check_close(Y_vk.data(), Y_vk_cached.data(), Y_vk.size(), 0.0f, cache_diff)) {
            std::printf("FAIL: cached dispatch mismatch diff=%.6e\n", cache_diff);
            return 3;
        }

        ref_matmul_q8_dequant(X.data(), W_raw.data(), Y_ref.data(), s.M, s.N, s.K);
        float max_err = 0.0f;
        if (!check_close(Y_vk.data(), Y_ref.data(), Y_vk.size(), 5e-4f, max_err)) {
            std::printf("FAIL: matmul_q8_0_panel8(%u,%u,%u) vs FP32 dequant max_err=%.6e\n",
                        s.M, s.N, s.K, max_err);
            return 3;
        }
        std::printf("[PASS] matmul_q8_0_panel8 M=%u N=%u K=%u max_err=%.2e (cached exact)\n",
                    s.M, s.N, s.K, max_err);
    }
    vk.clear_weight_cache();

    // 5. Large chunked N-panel split parity test (>64 MiB Q8_0 weight tensor)
    {
        const uint32_t M = 2, N = 4099, K = 16384; // 4099*512*34 = ~71.35 MB (> 64 MiB chunk limit), tail=3
        const uint32_t n_kb = K / 32;
        std::vector<float> X(size_t(M) * K);
        for (float& v : X) v = dist(rng);

        std::vector<BlockQ8_0> W_raw(size_t(N) * n_kb);
        std::vector<float> row_f32(K);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t k = 0; k < K; ++k) row_f32[k] = dist(rng) * 0.25f;
            quantize_row_q8_0_ref(row_f32.data(), W_raw.data() + size_t(n) * n_kb, K);
        }
        std::vector<uint8_t> W_p8(static_cast<size_t>(rowpanel8_packed_bytes(GGMLType::Q8_0, K, N)));
        pack_rowpanel8(reinterpret_cast<const uint8_t*>(W_raw.data()), W_p8.data(), K, N, GGMLType::Q8_0);

        std::vector<float> Y_vk(size_t(M) * N, 0.0f), Y_ref(size_t(M) * N, 0.0f);
        auto r = vk.matmul_q8_0_panel8(X.data(), W_p8.data(), Y_vk.data(), M, N, K, false);
        if (!r) {
            std::printf("FAIL: chunked matmul_q8_0_panel8: %s\n", r.error().message.c_str());
            return 4;
        }
        ref_matmul_q8_dequant(X.data(), W_raw.data(), Y_ref.data(), M, N, K);
        float max_err = 0.0f;
        if (!check_close(Y_vk.data(), Y_ref.data(), Y_vk.size(), 1e-3f, max_err)) {
            std::printf("FAIL: chunked matmul_q8_0_panel8 max_err=%.6e\n", max_err);
            return 4;
        }
        std::printf("[PASS] chunked matmul_q8_0_panel8 M=%u N=%u K=%u (%.1f MiB) max_err=%.2e\n",
                    M, N, K, static_cast<double>(W_p8.size()) / (1024.0 * 1024.0), max_err);
    }

    // 6. Benchmark Q8_0 prefill: Vulkan GPU vs CPU AVX-VNNI/AVX2
    {
        CpuFeatures cpu = probe_cpu_features();
        JitCodeArena arena;
        JitKernels jk;
        ComputePool pool;
        if (arena.init() && jk.init(arena, cpu) && pool.init(0, PowerProfile::Performance, true)) {
            const uint32_t M = 64, N = 2048, K = 2048;
            const uint32_t n_kb = K / 32;
            std::vector<float> X(size_t(M) * K, 0.25f);
            std::vector<BlockQ8_0> W_raw(size_t(N) * n_kb);
            for (auto& b : W_raw) {
                b.d = fp32_to_fp16(0.01f);
                for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>((i & 15) - 7);
            }
            std::vector<uint8_t> W_p8(static_cast<size_t>(rowpanel8_packed_bytes(GGMLType::Q8_0, K, N)));
            pack_rowpanel8(reinterpret_cast<const uint8_t*>(W_raw.data()), W_p8.data(), K, N, GGMLType::Q8_0);

            std::vector<float> Y_vk(size_t(M) * N), Y_cpu(size_t(M) * N);
            Q8ActBatch act;

            // Warmup both
            if (!vk.matmul_q8_0_panel8(X.data(), W_p8.data(), Y_vk.data(), M, N, K, true)) {
                std::printf("FAIL: bench vk warmup\n");
                return 5;
            }
            prepare_q8_activations(X.data(), M, K, act, &pool);
            matmul_q8_0_packed(jk, pool, W_p8.data(), act, Y_cpu.data(), K, N);

            LARGE_INTEGER freq{}, t0{}, t1{};
            QueryPerformanceFrequency(&freq);

            constexpr int kIters = 8;
            QueryPerformanceCounter(&t0);
            for (int it = 0; it < kIters; ++it) {
                if (!vk.matmul_q8_0_panel8(X.data(), W_p8.data(), Y_vk.data(), M, N, K, true)) return 5;
            }
            QueryPerformanceCounter(&t1);
            const double vk_ms = qpc_ms(freq, t0, t1) / kIters;

            QueryPerformanceCounter(&t0);
            for (int it = 0; it < kIters; ++it) {
                prepare_q8_activations(X.data(), M, K, act, &pool);
                matmul_q8_0_packed(jk, pool, W_p8.data(), act, Y_cpu.data(), K, N);
            }
            QueryPerformanceCounter(&t1);
            const double cpu_ms = qpc_ms(freq, t0, t1) / kIters;

            const double gflops_vk = (2.0 * M * N * K) / (vk_ms * 1e6);
            const double gflops_cpu = (2.0 * M * N * K) / (cpu_ms * 1e6);
            std::printf("[BENCH] Q8_0 (M=%u, N=%u, K=%u): Vulkan=%.2f ms (%.1f GFLOP/s) vs CPU %s=%.2f ms (%.1f GFLOP/s)\n",
                        M, N, K, vk_ms, gflops_vk, isa_tier_name(jk.tier), cpu_ms, gflops_cpu);
        }
    }

    std::printf("[PASS] Slice 4 Zero-SDK Vulkan Compute Backend\n");
    return 0;
}
