#include "kernels/kquant.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace winfer {

namespace {

constexpr size_t QK = 256;

// ---- raw GGUF block field access ------------------------------------------------------------------

void q4k_get_scale_min(const uint8_t* q /*scales[12]*/, int j, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m  = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void q4k_put_scales(uint8_t* q /*scales[12]*/, const uint8_t* sc, const uint8_t* m) {
    for (int i = 0; i < 4; ++i) {
        q[i]     = static_cast<uint8_t>(sc[i] | ((sc[i + 4] >> 4) << 6));
        q[i + 4] = static_cast<uint8_t>(m[i]  | ((m[i + 4]  >> 4) << 6));
        q[i + 8] = static_cast<uint8_t>((sc[i + 4] & 0xF) | ((m[i + 4] & 0xF) << 4));
    }
}

// Decoded superblock: codes (Q4_K 0..15, Q5_K 0..31, Q6_K 0..63), integer scales, fp16 d/dmin.
struct KqSb {
    uint8_t  code[QK];
    uint8_t  sc[16];   // Q4/5_K: 8 sub-block scales; Q6_K: 16 group scales (int8 bit pattern)
    uint8_t  m[8];     // Q4/5_K mins
    uint16_t d, dmin;
};

void decode_raw(const uint8_t* b, GGMLType t, KqSb& o) {
    if (t == GGMLType::Q4_K || t == GGMLType::Q5_K) {
        std::memcpy(&o.d, b, 2);
        std::memcpy(&o.dmin, b + 2, 2);
        const uint8_t* scales = b + 4;
        for (int j = 0; j < 8; ++j) q4k_get_scale_min(scales, j, o.sc[j], o.m[j]);
        const uint8_t* qh = (t == GGMLType::Q5_K) ? b + 16 : nullptr;
        const uint8_t* qs = b + ((t == GGMLType::Q5_K) ? 48 : 16);
        for (int e = 0; e < 256; ++e) {
            const int c = e / 64, l = e % 64;
            const uint8_t byte = qs[32 * c + (l % 32)];
            uint8_t code = (l < 32) ? (byte & 0xF) : (byte >> 4);
            if (qh) code = static_cast<uint8_t>(code | (((qh[l % 32] >> (2 * c + (l >= 32 ? 1 : 0))) & 1) << 4));
            o.code[e] = code;
        }
    } else { // Q6_K: ql[128] qh[64] scales[16] d
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        std::memcpy(o.sc, b + 192, 16);
        std::memcpy(&o.d, b + 208, 2);
        o.dmin = 0;
        for (int e = 0; e < 256; ++e) {
            const int n = e / 128, r = e % 128, quarter = r / 32, l = r % 32;
            const uint8_t lq = ql[64 * n + l + ((quarter & 1) ? 32 : 0)];
            const uint8_t lo = (quarter < 2) ? (lq & 0xF) : (lq >> 4);
            const uint8_t hi = (qh[32 * n + l] >> (2 * quarter)) & 3;
            o.code[e] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

void encode_raw(const KqSb& o, GGMLType t, uint8_t* b) {
    if (t == GGMLType::Q4_K || t == GGMLType::Q5_K) {
        std::memcpy(b, &o.d, 2);
        std::memcpy(b + 2, &o.dmin, 2);
        q4k_put_scales(b + 4, o.sc, o.m);
        uint8_t* qh = (t == GGMLType::Q5_K) ? b + 16 : nullptr;
        uint8_t* qs = b + ((t == GGMLType::Q5_K) ? 48 : 16);
        std::memset(qs, 0, 128);
        if (qh) std::memset(qh, 0, 32);
        for (int e = 0; e < 256; ++e) {
            const int c = e / 64, l = e % 64;
            uint8_t& byte = qs[32 * c + (l % 32)];
            const uint8_t lo = o.code[e] & 0xF;
            byte = static_cast<uint8_t>(byte | ((l < 32) ? lo : (lo << 4)));
            if (qh) qh[l % 32] = static_cast<uint8_t>(qh[l % 32] | (((o.code[e] >> 4) & 1) << (2 * c + (l >= 32 ? 1 : 0))));
        }
    } else {
        uint8_t* ql = b;
        uint8_t* qh = b + 128;
        std::memset(ql, 0, 128);
        std::memset(qh, 0, 64);
        for (int e = 0; e < 256; ++e) {
            const int n = e / 128, r = e % 128, quarter = r / 32, l = r % 32;
            uint8_t& lq = ql[64 * n + l + ((quarter & 1) ? 32 : 0)];
            const uint8_t lo = o.code[e] & 0xF;
            lq = static_cast<uint8_t>(lq | ((quarter < 2) ? lo : (lo << 4)));
            qh[32 * n + l] = static_cast<uint8_t>(qh[32 * n + l] | (((o.code[e] >> 4) & 3) << (2 * quarter)));
        }
        std::memcpy(b + 192, o.sc, 16);
        std::memcpy(b + 208, &o.d, 2);
    }
}

// ---- packed panel superblock field offsets --------------------------------------------------------

struct KqLayout {
    size_t d = 0, dmin = 16, sc, m, nib, hi, bytes;
};

KqLayout kq_layout(GGMLType t) {
    KqLayout L;
    if (t == GGMLType::Q6_K) {
        L.d = 0; L.dmin = 0; L.sc = 16; L.m = 0; L.nib = 144; L.hi = 1168; L.bytes = 1680;
    } else {
        L.sc = 32; L.m = 96; L.nib = 160; L.hi = 1184;
        L.bytes = (t == GGMLType::Q5_K) ? 1440 : 1184;
    }
    return L;
}

size_t raw_block_bytes(GGMLType t) { return ggml_type_traits(t).block_bytes; }

inline int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i;
    std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

void quantize_token_q8k(const float* x, size_t k, int8_t* qs, float* d, int32_t* bs16) {
    for (size_t i = 0; i < k / QK; ++i) {
        const float* xb = x + i * QK;
        float amax = 0.0f, mx = 0.0f;
        for (size_t j = 0; j < QK; ++j) {
            const float ax = std::fabs(xb[j]);
            if (ax > amax) { amax = ax; mx = xb[j]; }
        }
        int8_t* q = qs + i * QK;
        if (amax == 0.0f) {
            d[i] = 0.0f;
            std::memset(q, 0, QK);
            for (int g = 0; g < 16; ++g) bs16[i * 16 + g] = 0;
            continue;
        }
        const float iscale = -127.f / mx;
        for (size_t j = 0; j < QK; ++j) {
            const int v = nearest_int(iscale * xb[j]);
            q[j] = static_cast<int8_t>((std::min)(127, v));
        }
        for (int g = 0; g < 16; ++g) {
            int s = 0;
            for (int l = 0; l < 16; ++l) s += q[g * 16 + l];
            bs16[i * 16 + g] = s;
        }
        d[i] = 1.0f / iscale;
    }
}

// ---- fast panel kernel --------------------------------------------------------------------------

template <bool kVnni>
inline __m256i kq_dot(__m256i acc, __m256i w_u8, __m256i x_s8) {
    if constexpr (kVnni) {
        return _mm256_dpbusd_avx_epi32(acc, w_u8, x_s8);
    } else {
        // |u0*x0 + u1*x1| <= 63*128*2 < 32767: no int16 saturation.
        return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, x_s8), _mm256_set1_epi16(1)));
    }
}

inline __m256i bcast4(const int8_t* p) {
    int32_t v;
    std::memcpy(&v, p, 4);
    return _mm256_set1_epi32(v);
}

// Expands one packed panel superblock into 64 u8 tiles (tile g = columns 4g..4g+3, 8 rows).
inline void kq_expand_tiles(const uint8_t* bp, GGMLType t, const KqLayout& L, uint8_t* tiles /*64*32*/) {
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (int v = 0; v < 32; ++v) {
        const __m256i nv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + L.nib + v * 32));
        _mm256_store_si256(reinterpret_cast<__m256i*>(tiles + (2 * v) * 32), _mm256_and_si256(nv, m0f));
        _mm256_store_si256(reinterpret_cast<__m256i*>(tiles + (2 * v + 1) * 32),
                           _mm256_and_si256(_mm256_srli_epi16(nv, 4), m0f));
    }
    if (t == GGMLType::Q5_K) {
        const __m256i m01 = _mm256_set1_epi8(0x01);
        for (int h = 0; h < 8; ++h) {
            const __m256i hv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + L.hi + h * 32));
            for (int b = 0; b < 8; ++b) {
                __m256i* tp = reinterpret_cast<__m256i*>(tiles + (8 * h + b) * 32);
                const __m256i bit = _mm256_and_si256(_mm256_srl_epi16(hv, _mm_cvtsi32_si128(b)), m01);
                _mm256_store_si256(tp, _mm256_or_si256(_mm256_load_si256(tp), _mm256_slli_epi16(bit, 4)));
            }
        }
    } else if (t == GGMLType::Q6_K) {
        const __m256i m03 = _mm256_set1_epi8(0x03);
        for (int h = 0; h < 16; ++h) {
            const __m256i hv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + L.hi + h * 32));
            for (int c = 0; c < 4; ++c) {
                __m256i* tp = reinterpret_cast<__m256i*>(tiles + (4 * h + c) * 32);
                const __m256i two = _mm256_and_si256(_mm256_srl_epi16(hv, _mm_cvtsi32_si128(2 * c)), m03);
                _mm256_store_si256(tp, _mm256_or_si256(_mm256_load_si256(tp), _mm256_slli_epi16(two, 4)));
            }
        }
    }
}

template <bool kVnni>
void kq_panel_fast(const uint8_t* wp, size_t n_sb, GGMLType t, const Q8ActBatch& act,
                   float* out_panel /* + t*rows */, size_t rows) {
    const KqLayout L = kq_layout(t);
    const size_t K = act.k;
    const size_t nsb_tot = K / QK;
    alignas(32) uint8_t tiles[64 * 32];
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = wp + sb * L.bytes;
        kq_expand_tiles(bp, t, L, tiles);
        const __m256 dvec = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + L.d)));
        const __m256 mvec = (t == GGMLType::Q6_K) ? _mm256_setzero_ps()
                          : _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + L.dmin)));
        for (size_t tok = 0; tok < act.n_tokens; ++tok) {
            const int8_t* xq = act.kqs.data() + tok * K + sb * QK;
            const int32_t* bs = act.kbs16.data() + tok * (K / 16) + sb * 16;
            const float dK = act.kd[tok * nsb_tot + sb];
            float* o = out_panel + tok * rows;
            __m256i S = _mm256_setzero_si256();
            if (t == GGMLType::Q6_K) {
                for (int G = 0; G < 16; ++G) {
                    __m256i a0 = _mm256_set1_epi32(-32 * bs[G]);
                    __m256i a1 = _mm256_setzero_si256();
                    const uint8_t* tg = tiles + (4 * G) * 32;
                    const int8_t* xg = xq + 16 * G;
                    a0 = kq_dot<kVnni>(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(tg)),      bcast4(xg));
                    a1 = kq_dot<kVnni>(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(tg + 32)), bcast4(xg + 4));
                    a0 = kq_dot<kVnni>(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(tg + 64)), bcast4(xg + 8));
                    a1 = kq_dot<kVnni>(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(tg + 96)), bcast4(xg + 12));
                    const __m256i scv = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp + L.sc + 8 * G)));
                    S = _mm256_add_epi32(S, _mm256_mullo_epi32(_mm256_add_epi32(a0, a1), scv));
                }
                const __m256 dd = _mm256_mul_ps(dvec, _mm256_set1_ps(dK));
                const __m256 sum = (sb == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(o);
                _mm256_storeu_ps(o, _mm256_fmadd_ps(dd, _mm256_cvtepi32_ps(S), sum));
            } else {
                __m256i Mv = _mm256_setzero_si256();
                for (int j = 0; j < 8; ++j) {
                    __m256i a0 = _mm256_setzero_si256();
                    __m256i a1 = _mm256_setzero_si256();
                    const uint8_t* tg = tiles + (8 * j) * 32;
                    const int8_t* xg = xq + 32 * j;
                    for (int g = 0; g < 8; g += 2) {
                        a0 = kq_dot<kVnni>(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(tg + g * 32)),       bcast4(xg + 4 * g));
                        a1 = kq_dot<kVnni>(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(tg + (g + 1) * 32)), bcast4(xg + 4 * g + 4));
                    }
                    const __m256i scv = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp + L.sc + 8 * j)));
                    const __m256i mv  = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(bp + L.m + 8 * j)));
                    S  = _mm256_add_epi32(S,  _mm256_mullo_epi32(_mm256_add_epi32(a0, a1), scv));
                    Mv = _mm256_add_epi32(Mv, _mm256_mullo_epi32(mv, _mm256_set1_epi32(bs[2 * j] + bs[2 * j + 1])));
                }
                const __m256 dK8 = _mm256_set1_ps(dK);
                const __m256 dd = _mm256_mul_ps(dvec, dK8);
                const __m256 dm = _mm256_mul_ps(mvec, dK8);
                __m256 sum = (sb == 0) ? _mm256_setzero_ps() : _mm256_loadu_ps(o);
                sum = _mm256_fmadd_ps(dd, _mm256_cvtepi32_ps(S), sum);
                _mm256_storeu_ps(o, _mm256_fnmadd_ps(dm, _mm256_cvtepi32_ps(Mv), sum));
            }
        }
    }
}

// Scalar version of the same per-lane sequence (used for --isa scalar and as the test reference).
void kq_panel_scalar(const uint8_t* wp, size_t n_sb, GGMLType t, const Q8ActBatch& act, size_t tok,
                     float* o /* 8 lanes */) {
    const KqLayout L = kq_layout(t);
    const size_t K = act.k;
    for (int r = 0; r < 8; ++r) {
        float sum = 0.0f;
        for (size_t sb = 0; sb < n_sb; ++sb) {
            const uint8_t* bp = wp + sb * L.bytes;
            const int8_t* xq = act.kqs.data() + tok * K + sb * QK;
            const int32_t* bs = act.kbs16.data() + tok * (K / 16) + sb * 16;
            const float dK = act.kd[tok * (K / QK) + sb];
            auto code = [&](int col) -> int {
                const int g = col / 4, p = col % 4;
                const uint8_t nb = bp[L.nib + (g / 2) * 32 + r * 4 + p];
                int c = (g & 1) ? (nb >> 4) : (nb & 0xF);
                if (t == GGMLType::Q5_K) c |= ((bp[L.hi + (g / 8) * 32 + r * 4 + p] >> (g % 8)) & 1) << 4;
                if (t == GGMLType::Q6_K) c |= ((bp[L.hi + (g / 4) * 32 + r * 4 + p] >> (2 * (g % 4))) & 3) << 4;
                return c;
            };
            uint16_t dh;
            std::memcpy(&dh, bp + L.d + 2 * r, 2);
            const float dd = fp16_to_fp32(dh) * dK;
            if (t == GGMLType::Q6_K) {
                int32_t S = 0;
                for (int G = 0; G < 16; ++G) {
                    int32_t is = -32 * bs[G];
                    for (int c = 16 * G; c < 16 * G + 16; ++c) is += code(c) * xq[c];
                    S += is * static_cast<int8_t>(bp[L.sc + 8 * G + r]);
                }
                sum = std::fmaf(dd, static_cast<float>(S), sum);
            } else {
                int32_t S = 0, M = 0;
                for (int j = 0; j < 8; ++j) {
                    int32_t is = 0;
                    for (int c = 32 * j; c < 32 * j + 32; ++c) is += code(c) * xq[c];
                    S += is * bp[L.sc + 8 * j + r];
                    M += bp[L.m + 8 * j + r] * (bs[2 * j] + bs[2 * j + 1]);
                }
                std::memcpy(&dh, bp + L.dmin + 2 * r, 2);
                const float dm = fp16_to_fp32(dh) * dK;
                sum = std::fmaf(dd, static_cast<float>(S), sum);
                sum = std::fmaf(-dm, static_cast<float>(M), sum);
            }
        }
        o[r] = sum;
    }
}

} // namespace

size_t kq_panel_sb_bytes(GGMLType t) { return kq_layout(t).bytes; }

void kq_pack_panel(const uint8_t* raw_rows, size_t raw_row_bytes, uint8_t* panel, size_t n_sb, GGMLType t) {
    const KqLayout L = kq_layout(t);
    const size_t bb = raw_block_bytes(t);
    KqSb sbd;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        uint8_t* bp = panel + sb * L.bytes;
        std::memset(bp, 0, L.bytes);
        for (int r = 0; r < 8; ++r) {
            decode_raw(raw_rows + r * raw_row_bytes + sb * bb, t, sbd);
            std::memcpy(bp + L.d + 2 * r, &sbd.d, 2);
            if (t == GGMLType::Q6_K) {
                for (int G = 0; G < 16; ++G) bp[L.sc + 8 * G + r] = sbd.sc[G];
            } else {
                std::memcpy(bp + L.dmin + 2 * r, &sbd.dmin, 2);
                for (int j = 0; j < 8; ++j) { bp[L.sc + 8 * j + r] = sbd.sc[j]; bp[L.m + 8 * j + r] = sbd.m[j]; }
            }
            for (int col = 0; col < 256; ++col) {
                const int g = col / 4, p = col % 4;
                const uint8_t c = sbd.code[col];
                uint8_t& nb = bp[L.nib + (g / 2) * 32 + r * 4 + p];
                nb = static_cast<uint8_t>(nb | ((g & 1) ? ((c & 0xF) << 4) : (c & 0xF)));
                if (t == GGMLType::Q5_K) bp[L.hi + (g / 8) * 32 + r * 4 + p] |= static_cast<uint8_t>(((c >> 4) & 1) << (g % 8));
                if (t == GGMLType::Q6_K) bp[L.hi + (g / 4) * 32 + r * 4 + p] |= static_cast<uint8_t>(((c >> 4) & 3) << (2 * (g % 4)));
            }
        }
    }
}

void kq_unpack_panel(const uint8_t* panel, uint8_t* raw_rows, size_t raw_row_bytes, size_t n_sb, GGMLType t) {
    const KqLayout L = kq_layout(t);
    const size_t bb = raw_block_bytes(t);
    KqSb sbd;
    for (size_t sb = 0; sb < n_sb; ++sb) {
        const uint8_t* bp = panel + sb * L.bytes;
        for (int r = 0; r < 8; ++r) {
            std::memcpy(&sbd.d, bp + L.d + 2 * r, 2);
            if (t == GGMLType::Q6_K) {
                sbd.dmin = 0;
                for (int G = 0; G < 16; ++G) sbd.sc[G] = bp[L.sc + 8 * G + r];
            } else {
                std::memcpy(&sbd.dmin, bp + L.dmin + 2 * r, 2);
                for (int j = 0; j < 8; ++j) { sbd.sc[j] = bp[L.sc + 8 * j + r]; sbd.m[j] = bp[L.m + 8 * j + r]; }
            }
            for (int col = 0; col < 256; ++col) {
                const int g = col / 4, p = col % 4;
                const uint8_t nb = bp[L.nib + (g / 2) * 32 + r * 4 + p];
                uint8_t c = static_cast<uint8_t>((g & 1) ? (nb >> 4) : (nb & 0xF));
                if (t == GGMLType::Q5_K) c = static_cast<uint8_t>(c | (((bp[L.hi + (g / 8) * 32 + r * 4 + p] >> (g % 8)) & 1) << 4));
                if (t == GGMLType::Q6_K) c = static_cast<uint8_t>(c | (((bp[L.hi + (g / 4) * 32 + r * 4 + p] >> (2 * (g % 4))) & 3) << 4));
                sbd.code[col] = c;
            }
            encode_raw(sbd, t, raw_rows + r * raw_row_bytes + sb * bb);
        }
    }
}

void dequantize_row_kq_ref(const uint8_t* raw_row, float* y, size_t k, GGMLType t) {
    const size_t bb = raw_block_bytes(t);
    KqSb s;
    for (size_t sb = 0; sb < k / QK; ++sb) {
        decode_raw(raw_row + sb * bb, t, s);
        const float d = fp16_to_fp32(s.d);
        float* o = y + sb * QK;
        if (t == GGMLType::Q6_K) {
            for (int e = 0; e < 256; ++e) o[e] = d * static_cast<float>(static_cast<int8_t>(s.sc[e / 16])) * static_cast<float>(s.code[e] - 32);
        } else {
            const float dmin = fp16_to_fp32(s.dmin);
            for (int e = 0; e < 256; ++e) {
                const float d1 = d * s.sc[e / 32];
                const float m1 = dmin * s.m[e / 32];
                o[e] = d1 * static_cast<float>(s.code[e]) - m1;
            }
        }
    }
}

void prepare_q8k_activations(const float* x, size_t n_tokens, size_t k, Q8ActBatch& act, ComputePool* pool) {
    act.k_tokens = n_tokens;
    act.kqs.resize(n_tokens * k);
    act.kd.resize(n_tokens * (k / QK));
    act.kbs16.resize(n_tokens * (k / 16));
    auto work = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t t = b; t < e; ++t) {
            quantize_token_q8k(x + t * k, k, act.kqs.data() + t * k, act.kd.data() + t * (k / QK),
                               act.kbs16.data() + t * (k / 16));
        }
    };
    if (pool && n_tokens >= 4 && pool->num_threads() > 1) pool->parallel_for_range(n_tokens, 1, work);
    else work(0, n_tokens, 0);
}

void gemv_kq_rowpanel8_ref(const uint8_t* packed_w, const Q8ActBatch& act, size_t token,
                           float* out, size_t cols, size_t rows, GGMLType t) {
    const size_t n_sb = cols / QK;
    const size_t pb = n_sb * kq_layout(t).bytes;
    for (size_t p = 0; p < rows / 8; ++p) kq_panel_scalar(packed_w + p * pb, n_sb, t, act, token, out + p * 8);
}

void matmul_kq_packed(ComputePool& pool, int isa, const uint8_t* packed_w, const Q8ActBatch& act,
                      float* out, size_t cols, size_t rows, GGMLType t) {
    const size_t n_sb = cols / QK;
    const size_t panels = rows / 8;
    const size_t pb = n_sb * kq_layout(t).bytes;
    auto work = [&](uint64_t gb, uint64_t ge, uint32_t) {
        for (uint64_t p = gb; p < ge; ++p) {
            const uint8_t* wp = packed_w + p * pb;
            float* op = out + p * 8;
            if (isa == 2)      kq_panel_fast<true>(wp, n_sb, t, act, op, rows);
            else if (isa == 1) kq_panel_fast<false>(wp, n_sb, t, act, op, rows);
            else for (size_t tok = 0; tok < act.n_tokens; ++tok) kq_panel_scalar(wp, n_sb, t, act, tok, op + tok * rows);
        }
    };
    if (panels >= 64 && pool.num_threads() > 1) pool.parallel_for_dynamic(panels, 8, work, true, 2, 32);
    else pool.parallel_for_range(panels, 1, work);
}

} // namespace winfer
