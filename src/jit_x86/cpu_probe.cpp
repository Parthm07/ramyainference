#include "jit_x86/cpu_probe.hpp"

#ifdef _WIN32
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <cstring>

namespace winfer {

namespace {
void cpuid_ex(int leaf, int subleaf, int regs[4]) {
#ifdef _WIN32
    __cpuidex(regs, leaf, subleaf);
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(static_cast<unsigned>(leaf), static_cast<unsigned>(subleaf), a, b, c, d);
    regs[0] = static_cast<int>(a); regs[1] = static_cast<int>(b);
    regs[2] = static_cast<int>(c); regs[3] = static_cast<int>(d);
#endif
}
#ifndef _WIN32
uint64_t _xgetbv(unsigned idx) {
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(idx));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}
#endif
} // namespace

CpuFeatures probe_cpu_features() {
    CpuFeatures f;
    int r[4]{};
    cpuid_ex(0, 0, r);
    const int max_leaf = r[0];
    char vend[13]{};
    std::memcpy(vend + 0, &r[1], 4);
    std::memcpy(vend + 4, &r[3], 4);
    std::memcpy(vend + 8, &r[2], 4);
    f.vendor = vend;

    int ext[4]{};
    cpuid_ex(static_cast<int>(0x80000000u), 0, ext);
    const uint32_t max_ext = static_cast<uint32_t>(ext[0]);
    if (max_ext >= 0x80000004u) {
        char brand[49]{};
        for (int i = 0; i < 3; ++i) {
            cpuid_ex(static_cast<int>(0x80000002u + i), 0, r);
            std::memcpy(brand + i * 16, r, 16);
        }
        f.brand = brand;
        while (!f.brand.empty() && f.brand.front() == ' ') f.brand.erase(f.brand.begin());
    }

    if (max_leaf >= 1) {
        cpuid_ex(1, 0, r);
        f.sse42 = (r[2] & (1 << 20)) != 0;
        const bool osxsave = (r[2] & (1 << 27)) != 0;
        const bool avx_bit = (r[2] & (1 << 28)) != 0;
        const bool fma_bit = (r[2] & (1 << 12)) != 0;
        const bool f16_bit = (r[2] & (1 << 29)) != 0;

        uint64_t xcr0 = osxsave ? _xgetbv(0) : 0;
        const bool xmm_ymm_ok = (xcr0 & 0x6) == 0x6;
        const bool zmm_ok = (xcr0 & 0xE6) == 0xE6;

        f.avx = avx_bit && xmm_ymm_ok;
        f.fma = fma_bit && xmm_ymm_ok;
        f.f16c = f16_bit && xmm_ymm_ok;

        if (max_leaf >= 7 && xmm_ymm_ok) {
            int r7[4]{};
            cpuid_ex(7, 0, r7);
            f.avx2 = (r7[1] & (1 << 5)) != 0;
            f.waitpkg = (r7[2] & (1 << 5)) != 0;
            f.avx512_vbmi = zmm_ok && ((r7[2] & (1 << 1)) != 0);
            f.avx512_vnni = zmm_ok && ((r7[2] & (1 << 11)) != 0);
            f.avx512_f    = zmm_ok && ((r7[1] & (1 << 16)) != 0);
            f.avx512_bw   = zmm_ok && ((r7[1] & (1 << 30)) != 0);
            f.avx512_vl   = zmm_ok && ((r7[1] & (1 << 31)) != 0);

            int r7_1[4]{};
            cpuid_ex(7, 1, r7_1);
            f.avx_vnni = (r7_1[0] & (1 << 4)) != 0;
            f.avx512_bf16 = zmm_ok && ((r7_1[0] & (1 << 5)) != 0);
            f.avx_vnni_int8 = (r7_1[3] & (1 << 4)) != 0;
            const bool avx10_present = (r7_1[3] & (1 << 19)) != 0;
            if (avx10_present && max_leaf >= 0x24) {
                int r24[4]{};
                cpuid_ex(0x24, 0, r24);
                const int avx10_ver = r24[1] & 0xFF;
                f.avx10_2 = zmm_ok && (avx10_ver >= 2);
            }
        }
    }

    if (f.avx10_2) {
        f.best_tier = IsaTier::AVX10_2;
    } else if (f.avx512_f && f.avx512_bw && f.avx512_vl) {
        f.best_tier = IsaTier::AVX512;
    } else if (f.avx2 && f.fma && f.f16c && f.avx_vnni) {
        f.best_tier = IsaTier::AVX_VNNI;
    } else if (f.avx2 && f.fma && f.f16c) {
        f.best_tier = IsaTier::AVX2_FMA_F16C;
    } else {
        f.best_tier = IsaTier::Scalar;
    }
    return f;
}

const char* isa_tier_name(IsaTier t) {
    switch (t) {
        case IsaTier::AVX10_2:       return "AVX10.2";
        case IsaTier::AVX512:        return "AVX-512";
        case IsaTier::AVX_VNNI:      return "AVX-VNNI";
        case IsaTier::AVX2_FMA_F16C: return "AVX2+FMA+F16C";
        default:                     return "Scalar";
    }
}

} // namespace winfer
