#pragma once

#include <cstdint>
#include <string>

namespace winfer {

enum class IsaTier {
    Scalar = 0,
    AVX2_FMA_F16C,
    AVX_VNNI,
    AVX512,
    AVX10_2,
};

struct CpuFeatures {
    std::string vendor;
    std::string brand;
    bool sse42 = false;
    bool avx = false;
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
    bool avx_vnni = false;
    bool avx_vnni_int8 = false;
    bool avx512_f = false;
    bool avx512_bw = false;
    bool avx512_vl = false;
    bool avx512_vnni = false;
    bool avx512_vbmi = false;
    bool avx512_bf16 = false;
    bool avx10_2 = false;
    bool waitpkg = false;
    IsaTier best_tier = IsaTier::Scalar;
};

CpuFeatures probe_cpu_features();
const char* isa_tier_name(IsaTier t);

} // namespace winfer
