#include "jit_x86/jit_kernels.hpp"
#include "kernels/ref_kernels.hpp"

#include <xbyak.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

namespace winfer {

void Q8ActBatch::resize(size_t tokens, size_t cols) {
    n_tokens = tokens;
    k = cols;
    n_kb = cols / 32;
    qs.resize(tokens * cols);
    dx.resize(tokens * n_kb);
    xsum128.resize(tokens * n_kb);
}

namespace {

// K1: Xbyak AVX-VNNI 8-row panel x 1 token GEMV
// Windows x64:
//   rcx = w_panel ([n_kb][uint16 d[8], uint8 qs[8][32] ^ 0x80], stride 272 B)
//   rdx = x_qs (32 B/kb)
//   r8  = x_dx (4 B/kb)
//   r9  = x_sum128 (4 B/kb)
//   [rsp+40] = float* out8
//   [rsp+48] = size_t n_kb
// Parameterized K1 / K1_multi generator for P_ROWPANEL8 weights:
// - use_vnni=true:  VEX vpdpbusd + x_sum128 subtraction
// - use_vnni=false: pure AVX2+FMA+F16C (vpxor 0x80 -> vpabsb + vpsignb -> vpmaddubsw + vpmaddwd)
// - multi=true:     loops n_panels consecutive panels in 1 call (zero per-panel XMM spills)
struct GenGemvPanel8Gen : Xbyak::CodeGenerator {
    GenGemvPanel8Gen(bool use_vnni, bool multi) : Xbyak::CodeGenerator(12288) {
        using namespace Xbyak;
        if (use_vnni) setDefaultEncoding(VexEncoding);

        mov(r10, ptr[rsp + 40]); // out
        mov(r11, ptr[rsp + 48]); // n_kb
        if (multi) mov(rax, ptr[rsp + 56]); // n_panels

        if (multi) {
            push(rbx);
            push(rsi);
            push(rdi);
            push(r12);
            push(r13);
        }
        sub(rsp, 168);
        for (int i = 6; i <= 15; ++i) {
            vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));
        }

        test(r11, r11);
        jz("done_all", T_NEAR);
        if (multi) {
            test(rax, rax);
            jz("done_all", T_NEAR);
            mov(rbx, rdx); // x_qs base
            mov(rsi, r8);  // x_dx base
            mov(rdi, r9);  // x_sum128 base
            mov(r12, r11); // n_kb
            mov(r13, rax); // n_panels
        } else {
            vxorps(ymm15, ymm15, ymm15);
        }

        if (!use_vnni) {
            mov(eax, 0x80808080);
            vmovd(xmm13, eax);
            vpbroadcastd(ymm13, xmm13);
            mov(eax, 0x00010001);
            vmovd(xmm14, eax);
            vpbroadcastd(ymm14, xmm14);
        }

        if (multi) {
            L("panel_loop");
            mov(rdx, rbx);
            mov(r8,  rsi);
            mov(r9,  rdi);
            mov(r11, r12);
            vxorps(ymm15, ymm15, ymm15);
        }

        L("kb_loop");
        prefetcht0(ptr[rcx + 1088]);

        if (use_vnni) {
            vmovdqu(ymm8, ptr[rdx]);
            for (int lane = 0; lane < 8; ++lane) {
                vxorps(Ymm(lane), Ymm(lane), Ymm(lane));
            }
            for (int lane = 0; lane < 8; lane += 2) {
                vmovdqu(ymm9,  ptr[rcx + 16 + (lane + 0) * 32]);
                vmovdqu(ymm10, ptr[rcx + 16 + (lane + 1) * 32]);
                vpdpbusd(Ymm(lane + 0), ymm9,  ymm8);
                vpdpbusd(Ymm(lane + 1), ymm10, ymm8);
            }
        } else {
            vmovdqu(ymm12, ptr[rdx]);
            for (int lane = 0; lane < 8; ++lane) {
                vpxor(ymm9, ymm13, ptr[rcx + 16 + lane * 32]);
                vpabsb(ymm10, ymm9);
                vpsignb(ymm11, ymm12, ymm9);
                vpmaddubsw(ymm10, ymm10, ymm11);
                vpmaddwd(Ymm(lane), ymm10, ymm14);
            }
        }

        vphaddd(ymm0, ymm0, ymm1);
        vphaddd(ymm2, ymm2, ymm3);
        vphaddd(ymm4, ymm4, ymm5);
        vphaddd(ymm6, ymm6, ymm7);
        vphaddd(ymm0, ymm0, ymm2);
        vphaddd(ymm4, ymm4, ymm6);
        vperm2i128(ymm1, ymm0, ymm4, 0x20);
        vperm2i128(ymm2, ymm0, ymm4, 0x31);
        vpaddd(ymm0, ymm1, ymm2);

        if (use_vnni) {
            vpbroadcastd(ymm1, ptr[r9]);
            vpsubd(ymm0, ymm0, ymm1);
        }
        vcvtdq2ps(ymm0, ymm0);
        vcvtph2ps(ymm1, ptr[rcx]);
        vbroadcastss(ymm2, ptr[r8]);
        vmulps(ymm1, ymm1, ymm2);
        vfmadd231ps(ymm15, ymm0, ymm1);

        add(rcx, 272);
        add(rdx, 32);
        add(r8, 4);
        if (use_vnni) add(r9, 4);
        dec(r11);
        jnz("kb_loop", T_NEAR);

        vmovups(ptr[r10], ymm15);
        if (multi) {
            add(r10, 32);
            dec(r13);
            jnz("panel_loop", T_NEAR);
        }

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) {
            vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        }
        add(rsp, 168);
        if (multi) {
            pop(r13);
            pop(r12);
            pop(rdi);
            pop(rsi);
            pop(rbx);
        }
        ret();
    }
};

// K2/K3: Xbyak AVX-VNNI 4 rows (half of 8-row panel) x 3 tokens micro-kernel.
// Exact same kb=0..n_kb-1 float accumulation order as K1 (bit-identical).
// Signature:
//   rcx = w_panel_base
//   rdx = const int8_t* const* x_qs3   (3 pointers)
//   r8  = const float*  const* x_dx3   (3 pointers)
//   r9  = const int32_t* const* x_sum3 (3 pointers)
//   [rsp+40] = float* const* out4_3    (3 pointers, each holds 4 floats)
//   [rsp+48] = size_t n_kb
//   [rsp+56] = size_t half_idx (0 for lanes 0..3, 1 for lanes 4..7)
struct GenGemmPanel4x3Vnni : Xbyak::CodeGenerator {
    GenGemmPanel4x3Vnni() : Xbyak::CodeGenerator(12288) {
        using namespace Xbyak;
        setDefaultEncoding(VexEncoding);

        // Read 5th..7th args before stack adjustments
        mov(r10, ptr[rsp + 40]); // out4_3
        mov(r11, ptr[rsp + 48]); // n_kb
        mov(rax, ptr[rsp + 56]); // half_idx

        push(rbx);
        push(rsi);
        push(rdi);
        push(r12);
        push(r13);
        push(r14);
        push(r15);
        sub(rsp, 168); // 7*8 + 168 = 224 + 8 ret = 232 (8 mod 16 fine since no stack calls)
        for (int i = 6; i <= 15; ++i) {
            vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));
        }

        // Load 3 token pointers into callee-saved GPRs:
        // x_qs pointers -> rbx, rsi, rdi
        mov(rbx, ptr[rdx + 0]);
        mov(rsi, ptr[rdx + 8]);
        mov(rdi, ptr[rdx + 16]);
        // x_dx pointers -> r12, r13, r14
        mov(r12, ptr[r8 + 0]);
        mov(r13, ptr[r8 + 8]);
        mov(r14, ptr[r8 + 16]);
        // Save x_sum3 and out4_3 pointers on stack slots [rsp+160] (free 8 bytes? Wait: 10*16=160, [rsp+160..167])
        // Better: compute scale_off in rdx, data_off in r8, keep r9 = x_sum3, r10 = out4_3, r15 = kb_idx!
        xor_(r15, r15); // kb byte offset for 4-byte arrays (x_dx, x_sum128) = kb * 4
        // rdx = scale offset in w_panel (0 or 8), r8 = q offset in w_panel (16 or 144)
        test(rax, rax);
        jz("half0");
        mov(rdx, 8);
        mov(r8, 16 + 128);
        jmp("init_acc");
        L("half0");
        xor_(rdx, rdx);
        mov(r8, 16);

        L("init_acc");
        vxorps(xmm12, xmm12, xmm12); // token 0 float[4]
        vxorps(xmm13, xmm13, xmm13); // token 1 float[4]
        vxorps(xmm14, xmm14, xmm14); // token 2 float[4]

        test(r11, r11);
        jz("done", T_NEAR);

        L("kb_loop");
        prefetchnta(ptr[rcx + 544]);

        // Zero 12 int32 accumulators:
        // token 0: ymm0..3, token 1: ymm4..7, token 2: ymm8..11
        for (int i = 0; i < 12; ++i) {
            vxorps(Ymm(i), Ymm(i), Ymm(i));
        }

        // Load each of the 4 weight rows once and reuse across all 3 tokens (memory operands!)
        for (int r = 0; r < 4; ++r) {
            vmovdqu(ymm15, ptr[rcx + r8 + r * 32]);
            vpdpbusd(Ymm(0 + r), ymm15, ptr[rbx]);
            vpdpbusd(Ymm(4 + r), ymm15, ptr[rsi]);
            vpdpbusd(Ymm(8 + r), ymm15, ptr[rdi]);
        }

        // Load 4 fp16 weight scales for these 4 rows into xmm15
        vmovq(xmm15, ptr[rcx + rdx]);
        vcvtph2ps(xmm15, xmm15); // [dw0, dw1, dw2, dw3]

        // Token 0 horizontal 4x8 -> xmm0
        vphaddd(ymm0, ymm0, ymm1);
        vphaddd(ymm2, ymm2, ymm3);
        vphaddd(ymm0, ymm0, ymm2);
        vextracti128(xmm1, ymm0, 1);
        vpaddd(xmm0, xmm0, xmm1);
        mov(rax, ptr[r9 + 0]);
        vpbroadcastd(xmm1, ptr[rax + r15]);
        vpsubd(xmm0, xmm0, xmm1);
        vcvtdq2ps(xmm0, xmm0);
        vbroadcastss(xmm1, ptr[r12 + r15]);
        vmulps(xmm1, xmm1, xmm15);
        vfmadd231ps(xmm12, xmm0, xmm1);

        // Token 1 horizontal 4x8 -> xmm4
        vphaddd(ymm4, ymm4, ymm5);
        vphaddd(ymm6, ymm6, ymm7);
        vphaddd(ymm4, ymm4, ymm6);
        vextracti128(xmm5, ymm4, 1);
        vpaddd(xmm4, xmm4, xmm5);
        mov(rax, ptr[r9 + 8]);
        vpbroadcastd(xmm5, ptr[rax + r15]);
        vpsubd(xmm4, xmm4, xmm5);
        vcvtdq2ps(xmm4, xmm4);
        vbroadcastss(xmm5, ptr[r13 + r15]);
        vmulps(xmm5, xmm5, xmm15);
        vfmadd231ps(xmm13, xmm4, xmm5);

        // Token 2 horizontal 4x8 -> xmm8
        vphaddd(ymm8, ymm8, ymm9);
        vphaddd(ymm10, ymm10, ymm11);
        vphaddd(ymm8, ymm8, ymm10);
        vextracti128(xmm9, ymm8, 1);
        vpaddd(xmm8, xmm8, xmm9);
        mov(rax, ptr[r9 + 16]);
        vpbroadcastd(xmm9, ptr[rax + r15]);
        vpsubd(xmm8, xmm8, xmm9);
        vcvtdq2ps(xmm8, xmm8);
        vbroadcastss(xmm9, ptr[r14 + r15]);
        vmulps(xmm9, xmm9, xmm15);
        vfmadd231ps(xmm14, xmm8, xmm9);

        add(rcx, 272);
        add(rbx, 32);
        add(rsi, 32);
        add(rdi, 32);
        add(r15, 4);
        dec(r11);
        jnz("kb_loop", T_NEAR);

        L("done");
        mov(rax, ptr[r10 + 0]);  vmovups(ptr[rax], xmm12);
        mov(rax, ptr[r10 + 8]);  vmovups(ptr[rax], xmm13);
        mov(rax, ptr[r10 + 16]); vmovups(ptr[rax], xmm14);
        vzeroupper();
        for (int i = 6; i <= 15; ++i) {
            vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        }
        add(rsp, 168);
        pop(r15);
        pop(r14);
        pop(r13);
        pop(r12);
        pop(rdi);
        pop(rsi);
        pop(rbx);
        ret();
    }
};

// High-throughput L1/register-tiled 4x3xN_triplets VNNI kernel:
// 1. Loops all n_triplets inside 1 call (eliminating ~12M prologue/epilogue spills per prefill)
// 2. Loads x0,x1,x2 ONCE per kb into ymm12..14 (7 L1 loads instead of 16)
// 3. Uses 1-uop vpunpckldq/hdq+vpaddd instead of 2-cycle vphaddd
// 4. Preserves bit-exact FMA rounding via vfmadd213ps into [rsp+160..207]
struct GenGemmTile4x3Gen : Xbyak::CodeGenerator {
    explicit GenGemmTile4x3Gen(bool use_vnni) : Xbyak::CodeGenerator(16384) {
        using namespace Xbyak;
        if (use_vnni) setDefaultEncoding(VexEncoding);

        push(rbx);
        push(rsi);
        push(rdi);
        push(rbp);
        push(r12);
        push(r13);
        push(r14);
        push(r15);
        sub(rsp, 248); // 8*8 + 248 + 8 ret = 320 (16B aligned for [rsp+160..207])
        for (int i = 6; i <= 15; ++i) {
            vmovdqu(ptr[rsp + (i - 6) * 16], Xmm(i));
        }

        mov(rbp, rcx); // const GemmBatchArgs* args
        mov(rax, ptr[rbp + 40]); // n_kb
        test(rax, rax);
        jz("done_all", T_NEAR);
        mov(rax, ptr[rbp + 56]); // n_triplets
        test(rax, rax);
        jz("done_all", T_NEAR);
        mov(ptr[rsp + 216], rax);

        if (!use_vnni) {
            mov(dword[rsp + 224], 0x80808080);
            mov(dword[rsp + 228], 0x00010001);
        }

        mov(rax, ptr[rbp + 32]); // out base
        mov(ptr[rsp + 208], rax);

        // half_idx -> r8 (data_off = 16 or 144), r9 (scale_off = 0 or 8)
        mov(rax, ptr[rbp + 48]);
        test(rax, rax);
        jz("tile_half0");
        mov(r9, 8);
        mov(r8, 16 + 128);
        jmp("tile_half_ready");
        L("tile_half0");
        xor_(r9, r9);
        mov(r8, 16);
        L("tile_half_ready");

        mov(rbx, ptr[rbp + 8]);  // x_qs base
        mov(r12, ptr[rbp + 16]); // x_dx base
        mov(r10, ptr[rbp + 24]); // x_sum128 base

        L("triplet_loop");
        mov(rcx, ptr[rbp + 0]);  // w_panel
        mov(rax, ptr[rbp + 64]); // qs_tok_bytes
        lea(rsi, ptr[rbx + rax]);
        lea(rdi, ptr[rsi + rax]);
        mov(rax, ptr[rbp + 72]); // dx_tok_bytes
        lea(r13, ptr[r12 + rax]);
        lea(r14, ptr[r13 + rax]);
        lea(r11, ptr[r10 + rax]);
        lea(r15, ptr[r11 + rax]);
        mov(rax, ptr[rbp + 40]); // n_kb

        vxorps(xmm0, xmm0, xmm0);
        vmovaps(ptr[rsp + 160], xmm0);
        vmovaps(ptr[rsp + 176], xmm0);
        vmovaps(ptr[rsp + 192], xmm0);

        L("kb_loop");
        prefetcht0(ptr[rcx + 544]);

        if (use_vnni) {
            for (int i = 0; i < 12; ++i) {
                vxorps(Ymm(i), Ymm(i), Ymm(i));
            }
            vmovdqu(ymm12, ptr[rbx]);
            vmovdqu(ymm13, ptr[rsi]);
            vmovdqu(ymm14, ptr[rdi]);
            for (int r = 0; r < 4; ++r) {
                vmovdqu(ymm15, ptr[rcx + r8 + r * 32]);
                vpdpbusd(Ymm(0 + r), ymm15, ymm12);
                vpdpbusd(Ymm(4 + r), ymm15, ymm13);
                vpdpbusd(Ymm(8 + r), ymm15, ymm14);
            }
        } else {
            vpbroadcastd(ymm13, ptr[rsp + 228]); // 0x00010001
            for (int r = 0; r < 4; ++r) {
                vpbroadcastd(ymm15, ptr[rsp + 224]); // 0x80808080
                vpxor(ymm14, ymm15, ptr[rcx + r8 + r * 32]); // signed w_r
                vpabsb(ymm15, ymm14);                        // |w_r|
                const Reg64 tok_regs[3]{rbx, rsi, rdi};
                for (int t = 0; t < 3; ++t) {
                    vmovdqu(ymm12, ptr[tok_regs[t]]);
                    vpsignb(ymm12, ymm12, ymm14);
                    vpmaddubsw(ymm12, ymm15, ymm12);
                    vpmaddwd(Ymm(t * 4 + r), ymm12, ymm13);
                }
            }
        }

        vmovq(xmm15, ptr[rcx + r9]);
        vcvtph2ps(xmm15, xmm15);

        auto reduce_acc = [&](int ybase, const Reg64& r_sum, const Reg64& r_dx, int stack_off) {
            vpunpckldq(ymm12, Ymm(ybase + 0), Ymm(ybase + 1));
            vpunpckhdq(ymm13, Ymm(ybase + 0), Ymm(ybase + 1));
            vpaddd(Ymm(ybase + 0), ymm12, ymm13);

            vpunpckldq(ymm12, Ymm(ybase + 2), Ymm(ybase + 3));
            vpunpckhdq(ymm13, Ymm(ybase + 2), Ymm(ybase + 3));
            vpaddd(Ymm(ybase + 2), ymm12, ymm13);

            vpunpcklqdq(ymm12, Ymm(ybase + 0), Ymm(ybase + 2));
            vpunpckhqdq(ymm13, Ymm(ybase + 0), Ymm(ybase + 2));
            vpaddd(ymm12, ymm12, ymm13);

            vextracti128(xmm13, ymm12, 1);
            vpaddd(xmm12, xmm12, xmm13);

            if (use_vnni) {
                vpbroadcastd(xmm13, ptr[r_sum]);
                vpsubd(xmm12, xmm12, xmm13);
            }
            vcvtdq2ps(xmm12, xmm12);
            vbroadcastss(xmm13, ptr[r_dx]);
            vmulps(xmm13, xmm13, xmm15);
            vfmadd213ps(xmm12, xmm13, ptr[rsp + stack_off]);
            vmovaps(ptr[rsp + stack_off], xmm12);
        };
        reduce_acc(0, r10, r12, 160);
        reduce_acc(4, r11, r13, 176);
        reduce_acc(8, r15, r14, 192);

        add(rcx, 272);
        add(rbx, 32);
        add(rsi, 32);
        add(rdi, 32);
        add(r12, 4);
        add(r13, 4);
        add(r14, 4);
        add(r10, 4);
        add(r11, 4);
        add(r15, 4);
        dec(rax);
        jnz("kb_loop", T_NEAR);

        mov(rax, ptr[rsp + 208]);
        mov(rdx, ptr[rbp + 80]); // out_tok_bytes
        vmovaps(xmm0, ptr[rsp + 160]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        vmovaps(xmm0, ptr[rsp + 176]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        vmovaps(xmm0, ptr[rsp + 192]); vmovups(ptr[rax], xmm0); add(rax, rdx);
        mov(ptr[rsp + 208], rax);

        mov(rbx, rdi);
        mov(r12, r14);
        mov(r10, r15);

        mov(rdx, ptr[rsp + 216]);
        dec(rdx);
        mov(ptr[rsp + 216], rdx);
        jnz("triplet_loop", T_NEAR);

        L("done_all");
        vzeroupper();
        for (int i = 6; i <= 15; ++i) {
            vmovdqu(Xmm(i), ptr[rsp + (i - 6) * 16]);
        }
        add(rsp, 248);
        pop(r15);
        pop(r14);
        pop(r13);
        pop(r12);
        pop(rbp);
        pop(rdi);
        pop(rsi);
        pop(rbx);
        ret();
    }
};

void gemv_q8_0_tail_lanes(const uint8_t* kp_base, size_t lanes, size_t n_kb,
                          const int8_t* x_qs, const float* x_dx, const int32_t* x_sum128,
                          float* out) {
    const size_t kb_stride = lanes * 34;
    for (size_t lane = 0; lane < lanes; ++lane) {
        float sum = 0.0f;
        for (size_t kb = 0; kb < n_kb; ++kb) {
            const uint8_t* kp = kp_base + kb * kb_stride;
            const uint16_t* ds = reinterpret_cast<const uint16_t*>(kp);
            const float dw = fp16_to_fp32(ds[lane]);
            const uint8_t* wq = kp + lanes * 2 + lane * 32;
            int32_t idot = 0;
            for (size_t j = 0; j < 32; ++j) {
                int32_t uw = static_cast<int32_t>(wq[j]);
                idot += uw * static_cast<int32_t>(x_qs[kb * 32 + j]);
            }
            idot -= x_sum128[kb];
            sum = std::fmaf(static_cast<float>(idot), dw * x_dx[kb], sum);
        }
        out[lane] = sum;
    }
}

inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

inline float hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehdup_ps(m));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(m);
}

inline __m256 load_bf16_to_f32(const uint16_t* p) {
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m256i i = _mm256_cvtepu16_epi32(b);
    return _mm256_castsi256_ps(_mm256_slli_epi32(i, 16));
}

// Fast Cephes/Cody-Waite AVX2+FMA exp(x), ~1 ULP accuracy, flushes x < -88 (-inf) cleanly to 0.
inline __m256 vexp8_ps(__m256 x) {
    const __m256 exp_hi    = _mm256_set1_ps(88.3762626647949f);
    const __m256 exp_lo    = _mm256_set1_ps(-87.3365447504044f);
    const __m256 log2ef    = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1        = _mm256_set1_ps(0.693359375f);
    const __m256 c2        = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 p0        = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 p1        = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 p2        = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 p3        = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 p4        = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 p5        = _mm256_set1_ps(5.0000001201e-1f);
    const __m256 v_one     = _mm256_set1_ps(1.0f);
    const __m256 v_half    = _mm256_set1_ps(0.5f);
    const __m256 v_under   = _mm256_set1_ps(-88.0f);

    __m256 zero_mask = _mm256_cmp_ps(x, v_under, _CMP_LT_OQ);
    __m256 clamped = _mm256_min_ps(_mm256_max_ps(x, exp_lo), exp_hi);
    __m256 fx = _mm256_round_ps(_mm256_fmadd_ps(clamped, log2ef, v_half), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    __m256 z  = _mm256_fnmadd_ps(fx, c1, clamped);
    z         = _mm256_fnmadd_ps(fx, c2, z);
    __m256 z2 = _mm256_mul_ps(z, z);

    __m256 y = _mm256_fmadd_ps(p0, z, p1);
    y = _mm256_fmadd_ps(y, z, p2);
    y = _mm256_fmadd_ps(y, z, p3);
    y = _mm256_fmadd_ps(y, z, p4);
    y = _mm256_fmadd_ps(y, z, p5);
    y = _mm256_fmadd_ps(y, z2, z);
    y = _mm256_add_ps(y, v_one);

    __m256i emm0 = _mm256_cvtps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(0x7f));
    emm0 = _mm256_slli_epi32(emm0, 23);
    __m256 pow2n = _mm256_castsi256_ps(emm0);
    return _mm256_andnot_ps(zero_mask, _mm256_mul_ps(y, pow2n));
}

inline void quantize_block32_regs(__m256 v0, __m256 v1, __m256 v2, __m256 v3,
                                    int8_t* out_qs, float* out_dx, int32_t* out_sum128) {
    const __m256 abs_mask  = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256 v_half    = _mm256_set1_ps(0.5f);
    const __m256 v_one     = _mm256_set1_ps(1.0f);
    const __m256 v_maxq    = _mm256_set1_ps(127.0f);
    const __m256 v_minq    = _mm256_set1_ps(-127.0f);
    const __m256i v_ones16 = _mm256_set1_epi16(1);

    __m256 m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
    __m256 m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
    const float amax = hmax256_ps(_mm256_max_ps(m01, m23));

    const uint16_t d_fp16 = fp32_to_fp16(amax / 127.0f);
    const float d = fp16_to_fp32(d_fp16);
    const float raw_d = amax / 127.0f;
    const float id = (raw_d != 0.0f) ? (1.0f / raw_d) : 0.0f;
    *out_dx = d;

    const __m256 vid = _mm256_set1_ps(id);
    auto q8_vec = [&](__m256 v) {
        __m256 s = _mm256_mul_ps(v, vid);
        __m256 trunc_s = _mm256_round_ps(s, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        __m256 frac = _mm256_and_ps(_mm256_sub_ps(s, trunc_s), abs_mask);
        __m256 cmp = _mm256_cmp_ps(frac, v_half, _CMP_GE_OQ);
        __m256 sgn_one = _mm256_or_ps(_mm256_and_ps(s, sign_mask), v_one);
        __m256 r = _mm256_add_ps(trunc_s, _mm256_and_ps(cmp, sgn_one));
        r = _mm256_min_ps(_mm256_max_ps(r, v_minq), v_maxq);
        return _mm256_cvttps_epi32(r);
    };
    __m256i q0 = q8_vec(v0), q1 = q8_vec(v1), q2 = q8_vec(v2), q3 = q8_vec(v3);

    __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
    __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
    __m256i p   = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_qs), p);

    __m256i s32 = _mm256_madd_epi16(_mm256_add_epi16(p01, p23), v_ones16);
    __m128i tot = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
    tot = _mm_hadd_epi32(tot, tot);
    tot = _mm_hadd_epi32(tot, tot);
    *out_sum128 = _mm_cvtsi128_si32(tot) * 128;
}

void quantize_token_q8(const float* x, size_t k, int8_t* out_qs, float* out_dx, int32_t* out_sum128) {
    const size_t n_kb = k / 32;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const float* xb = x + kb * 32;
        quantize_block32_regs(_mm256_loadu_ps(xb + 0), _mm256_loadu_ps(xb + 8),
                              _mm256_loadu_ps(xb + 16), _mm256_loadu_ps(xb + 24),
                              out_qs + kb * 32, out_dx + kb, out_sum128 + kb);
    }
}

void rmsnorm_quantize_token_q8(const float* x, const float* w, size_t k, float eps,
                               int8_t* out_qs, float* out_dx, int32_t* out_sum128) {
    __m256 vss = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= k; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vss = _mm256_fmadd_ps(vx, vx, vss);
    }
    double ss = static_cast<double>(hsum256_ps(vss));
    for (; i < k; ++i) {
        double v = x[i];
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(k)) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    const size_t n_kb = k / 32;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const float* xb = x + kb * 32;
        const float* wb = w + kb * 32;
        __m256 v0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 0),  vinv), _mm256_loadu_ps(wb + 0));
        __m256 v1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 8),  vinv), _mm256_loadu_ps(wb + 8));
        __m256 v2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 16), vinv), _mm256_loadu_ps(wb + 16));
        __m256 v3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 24), vinv), _mm256_loadu_ps(wb + 24));
        quantize_block32_regs(v0, v1, v2, v3, out_qs + kb * 32, out_dx + kb, out_sum128 + kb);
    }
}

void add_rmsnorm_quantize_token_q8(float* dst, const float* add_src, const float* w, size_t k, float eps,
                                   int8_t* out_qs, float* out_dx, int32_t* out_sum128) {
    __m256 vss = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= k; i += 8) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 vs = _mm256_loadu_ps(add_src + i);
        __m256 nh = _mm256_add_ps(vd, vs);
        _mm256_storeu_ps(dst + i, nh);
        vss = _mm256_fmadd_ps(nh, nh, vss);
    }
    double ss = static_cast<double>(hsum256_ps(vss));
    for (; i < k; ++i) {
        const float nv = dst[i] + add_src[i];
        dst[i] = nv;
        double v = nv;
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(k)) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    const size_t n_kb = k / 32;
    for (size_t kb = 0; kb < n_kb; ++kb) {
        const float* xb = dst + kb * 32;
        const float* wb = w + kb * 32;
        __m256 v0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 0),  vinv), _mm256_loadu_ps(wb + 0));
        __m256 v1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 8),  vinv), _mm256_loadu_ps(wb + 8));
        __m256 v2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 16), vinv), _mm256_loadu_ps(wb + 16));
        __m256 v3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 24), vinv), _mm256_loadu_ps(wb + 24));
        quantize_block32_regs(v0, v1, v2, v3, out_qs + kb * 32, out_dx + kb, out_sum128 + kb);
    }
}

} // namespace

Result<void> JitKernels::init(JitCodeArena& arena, const CpuFeatures& cpu, IsaTier max_tier) {
    const int cap = (std::min)(static_cast<int>(cpu.best_tier), static_cast<int>(max_tier));
    const bool use_vnni = (cap >= static_cast<int>(IsaTier::AVX_VNNI)) &&
                          cpu.avx_vnni && cpu.avx2 && cpu.fma && cpu.f16c;
    const bool use_avx2 = (cap >= static_cast<int>(IsaTier::AVX2_FMA_F16C)) &&
                          cpu.avx2 && cpu.fma && cpu.f16c;

    if (use_vnni || use_avx2) {
        tier = use_vnni ? static_cast<IsaTier>(cap) : IsaTier::AVX2_FMA_F16C;

        GenGemvPanel8Gen g1(use_vnni, false);
        auto r1 = arena.finalize_code(g1.getCode(), g1.getSize());
        if (!r1) return r1.error();
        gemv_panel8 = reinterpret_cast<GemvPanel8Fn>(*r1);

        GenGemvPanel8Gen gm(use_vnni, true);
        auto rm = arena.finalize_code(gm.getCode(), gm.getSize());
        if (!rm) return rm.error();
        gemv_panel8_multi = reinterpret_cast<GemvPanel8MultiFn>(*rm);

        if (use_vnni) {
            GenGemmPanel4x3Vnni g3;
            auto r3 = arena.finalize_code(g3.getCode(), g3.getSize());
            if (!r3) return r3.error();
            gemm_panel4x3 = reinterpret_cast<GemmPanel4x3Fn>(*r3);
        } else {
            gemm_panel4x3 = nullptr;
        }

        GenGemmTile4x3Gen gt(use_vnni);
        auto rt = arena.finalize_code(gt.getCode(), gt.getSize());
        if (!rt) return rt.error();
        gemm_tile4x3 = reinterpret_cast<GemmTile4x3Fn>(*rt);
    } else {
        tier = IsaTier::Scalar;
        gemv_panel8 = nullptr;
        gemv_panel8_multi = nullptr;
        gemm_panel4x3 = nullptr;
        gemm_tile4x3 = nullptr;
    }
    return {};
}

void prepare_q8_activations(const float* x, size_t n_tokens, size_t k, Q8ActBatch& out, ComputePool* pool) {
    out.resize(n_tokens, k);
    if (n_tokens == 0) return;
    if (n_tokens == 1 || pool == nullptr || pool->num_threads() <= 1) {
        for (size_t t = 0; t < n_tokens; ++t) {
            quantize_token_q8(x + t * k, k, out.qs.data() + t * k,
                              out.dx.data() + t * out.n_kb, out.xsum128.data() + t * out.n_kb);
        }
        return;
    }
    auto quant_range = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t t = b; t < e; ++t) {
            quantize_token_q8(x + t * k, k, out.qs.data() + t * k,
                              out.dx.data() + t * out.n_kb, out.xsum128.data() + t * out.n_kb);
        }
    };
    if (n_tokens >= 16) {
        pool->parallel_for_dynamic(n_tokens, 8, quant_range, true);
    } else {
        pool->parallel_for_range(n_tokens, 1, quant_range);
    }
}

namespace {

void eval_panel_range_batched(const JitKernels& jk, const uint8_t* packed_w,
                              const Q8ActBatch& act, float* out,
                              size_t cols, size_t rows,
                              uint64_t gb, uint64_t ge) {
    const size_t n_kb = cols / 32;
    const size_t panel_bytes = n_kb * 8 * 34;
    const size_t full_panels = rows / 8;
    const size_t tail_rows = rows % 8;
    const size_t M = act.n_tokens;
    const size_t t_blk = (std::min)(size_t(24), (std::max)(size_t(3), ((36 * 1024) / cols / 3) * 3));
    const size_t qs_stride = cols;
    const size_t dx_stride = n_kb * sizeof(float);
    const size_t out_stride = rows * sizeof(float);
    constexpr uint64_t kPanelBlk = 16;

    for (uint64_t g0 = gb; g0 < ge; g0 += kPanelBlk) {
        const uint64_t g1 = (std::min)(ge, g0 + kPanelBlk);
        for (size_t tb = 0; tb < M; tb += t_blk) {
            const size_t te = (std::min)(M, tb + t_blk);
            const size_t tn = te - tb;
            const size_t n_tri = tn / 3;
            const size_t t_rem_start = tb + n_tri * 3;
            for (uint64_t g = g0; g < g1; ++g) {
                const uint8_t* wp = packed_w + g * panel_bytes;
                if (g < full_panels && jk.gemm_tile4x3 && n_tri > 0) {
                    GemmBatchArgs args0{
                        wp,
                        act.qs.data() + tb * cols,
                        act.dx.data() + tb * n_kb,
                        act.xsum128.data() + tb * n_kb,
                        out + tb * rows + g * 8,
                        n_kb, 0, n_tri, qs_stride, dx_stride, out_stride
                    };
                    jk.gemm_tile4x3(&args0);
                    GemmBatchArgs args1 = args0;
                    args1.out += 4;
                    args1.half_idx = 1;
                    jk.gemm_tile4x3(&args1);
                    for (size_t t = t_rem_start; t < te; ++t) {
                        jk.gemv_panel8(wp, act.qs.data() + t * cols, act.dx.data() + t * n_kb,
                                       act.xsum128.data() + t * n_kb, out + t * rows + g * 8, n_kb);
                    }
                } else if (g < full_panels && jk.gemm_panel4x3) {
                    size_t t = tb;
                    for (; t + 3 <= te; t += 3) {
                        const int8_t*  q3[3]{act.qs.data() + (t + 0) * cols, act.qs.data() + (t + 1) * cols, act.qs.data() + (t + 2) * cols};
                        const float*   d3[3]{act.dx.data() + (t + 0) * n_kb, act.dx.data() + (t + 1) * n_kb, act.dx.data() + (t + 2) * n_kb};
                        const int32_t* s3[3]{act.xsum128.data() + (t + 0) * n_kb, act.xsum128.data() + (t + 1) * n_kb, act.xsum128.data() + (t + 2) * n_kb};
                        float* o0_3[3]{out + (t + 0) * rows + g * 8, out + (t + 1) * rows + g * 8, out + (t + 2) * rows + g * 8};
                        float* o4_3[3]{o0_3[0] + 4, o0_3[1] + 4, o0_3[2] + 4};
                        jk.gemm_panel4x3(wp, q3, d3, s3, o0_3, n_kb, 0);
                        jk.gemm_panel4x3(wp, q3, d3, s3, o4_3, n_kb, 1);
                    }
                    for (; t < te; ++t) {
                        jk.gemv_panel8(wp, act.qs.data() + t * cols, act.dx.data() + t * n_kb,
                                       act.xsum128.data() + t * n_kb, out + t * rows + g * 8, n_kb);
                    }
                } else {
                    const size_t lanes = (g < full_panels) ? 8 : tail_rows;
                    for (size_t t = tb; t < te; ++t) {
                        if (g < full_panels && jk.gemv_panel8) {
                            jk.gemv_panel8(wp, act.qs.data() + t * cols, act.dx.data() + t * n_kb,
                                           act.xsum128.data() + t * n_kb, out + t * rows + g * 8, n_kb);
                        } else {
                            gemv_q8_0_tail_lanes(wp, lanes, n_kb, act.qs.data() + t * cols,
                                                 act.dx.data() + t * n_kb, act.xsum128.data() + t * n_kb,
                                                 out + t * rows + g * 8);
                        }
                    }
                }
            }
        }
    }
}

} // namespace

void matmul_q8_0_packed(const JitKernels& jk, ComputePool& pool,
                        const uint8_t* packed_w, const Q8ActBatch& act,
                        float* out, size_t cols, size_t rows) {
    const size_t n_kb = cols / 32;
    const size_t panel_bytes = n_kb * 8 * 34;
    const size_t full_panels = rows / 8;
    const size_t tail_rows = rows % 8;
    const size_t total_groups = full_panels + (tail_rows > 0 ? 1 : 0);
    const size_t M = act.n_tokens;

    if (M == 1) {
        auto gemv_work = [&](uint64_t gb, uint64_t ge, uint32_t) {
            const int8_t*  x_qs = act.qs.data();
            const float*   x_dx = act.dx.data();
            const int32_t* x_s  = act.xsum128.data();
            const uint64_t full_end = (std::min)(ge, static_cast<uint64_t>(full_panels));
            if (gb < full_end && jk.gemv_panel8_multi) {
                jk.gemv_panel8_multi(packed_w + gb * panel_bytes, x_qs, x_dx, x_s,
                                     out + gb * 8, n_kb, static_cast<size_t>(full_end - gb));
            } else if (gb < full_end && jk.gemv_panel8) {
                for (uint64_t g = gb; g < full_end; ++g) {
                    jk.gemv_panel8(packed_w + g * panel_bytes, x_qs, x_dx, x_s, out + g * 8, n_kb);
                }
            } else {
                for (uint64_t g = gb; g < full_end; ++g) {
                    gemv_q8_0_tail_lanes(packed_w + g * panel_bytes, 8, n_kb, x_qs, x_dx, x_s, out + g * 8);
                }
            }
            if (full_end < ge) {
                gemv_q8_0_tail_lanes(packed_w + full_end * panel_bytes, tail_rows, n_kb,
                                     x_qs, x_dx, x_s, out + full_end * 8);
            }
        };
        if (total_groups >= 256) {
            const uint64_t p_ch = (total_groups >= 4096) ? 32 : 16;
            const uint64_t e_ch = (total_groups >= 4096) ? 16 : 4;
            const uint64_t e_cut = (total_groups >= 4096) ? 128 : 32;
            pool.parallel_for_dynamic(total_groups, p_ch, gemv_work, true, e_ch, e_cut);
        } else {
            pool.parallel_for_range(total_groups, 1, gemv_work);
        }
        return;
    }

    if (M >= 16) {
        pool.parallel_for_dynamic(total_groups, 8, [&](uint64_t gb, uint64_t ge, uint32_t) {
            eval_panel_range_batched(jk, packed_w, act, out, cols, rows, gb, ge);
        }, true);
    } else {
        pool.parallel_for_range(total_groups, 1, [&](uint64_t gb, uint64_t ge, uint32_t) {
            eval_panel_range_batched(jk, packed_w, act, out, cols, rows, gb, ge);
        });
    }
}

void matmul_q8_0_multi_packed(const JitKernels& jk, ComputePool& pool,
                              const Q8MatmulTarget* targets, size_t n_targets,
                              const Q8ActBatch& act, size_t cols) {
    if (n_targets == 0 || act.n_tokens == 0) return;
    if (n_targets == 1) {
        matmul_q8_0_packed(jk, pool, targets[0].packed_w, act, targets[0].out, cols, targets[0].rows);
        return;
    }
    uint64_t prefix[16]{};
    uint64_t total_groups = 0;
    for (size_t i = 0; i < n_targets && i < 16; ++i) {
        prefix[i] = total_groups;
        total_groups += (targets[i].rows + 7) / 8;
    }

    auto dispatch = [&](uint64_t gb, uint64_t ge, uint32_t) {
        for (size_t i = 0; i < n_targets && i < 16; ++i) {
            const uint64_t g_cnt = (targets[i].rows + 7) / 8;
            const uint64_t lo = prefix[i];
            const uint64_t hi = lo + g_cnt;
            const uint64_t cb = (std::max)(gb, lo);
            const uint64_t ce = (std::min)(ge, hi);
            if (cb < ce) {
                if (act.n_tokens == 1 && (jk.gemv_panel8_multi || jk.gemv_panel8)) {
                    const size_t n_kb = cols / 32;
                    const size_t panel_bytes = n_kb * 8 * 34;
                    const size_t full = targets[i].rows / 8;
                    const uint64_t sb = cb - lo;
                    const uint64_t se = ce - lo;
                    const uint64_t full_end = (std::min)(se, static_cast<uint64_t>(full));
                    if (sb < full_end && jk.gemv_panel8_multi) {
                        jk.gemv_panel8_multi(targets[i].packed_w + sb * panel_bytes,
                                             act.qs.data(), act.dx.data(), act.xsum128.data(),
                                             targets[i].out + sb * 8, n_kb, static_cast<size_t>(full_end - sb));
                    } else {
                        for (uint64_t g = sb; g < full_end; ++g) {
                            jk.gemv_panel8(targets[i].packed_w + g * panel_bytes, act.qs.data(), act.dx.data(),
                                           act.xsum128.data(), targets[i].out + g * 8, n_kb);
                        }
                    }
                    if (full_end < se) {
                        gemv_q8_0_tail_lanes(targets[i].packed_w + full_end * panel_bytes, targets[i].rows % 8,
                                             n_kb, act.qs.data(), act.dx.data(), act.xsum128.data(),
                                             targets[i].out + full_end * 8);
                    }
                } else {
                    eval_panel_range_batched(jk, targets[i].packed_w, act, targets[i].out, cols, targets[i].rows, cb - lo, ce - lo);
                }
            }
        }
    };

    if (act.n_tokens >= 16) {
        pool.parallel_for_dynamic(total_groups, 8, dispatch, true);
    } else if (act.n_tokens == 1 && total_groups >= 64) {
        pool.parallel_for_dynamic(total_groups, 16, dispatch, true, 4, 32);
    } else {
        pool.parallel_for_range(total_groups, 1, dispatch);
    }
}

void rmsnorm_quantize_q8_f32_avx2(ComputePool& pool, const float* x, const float* w, Q8ActBatch& out,
                                  size_t n_tokens, size_t k, float eps) {
    out.resize(n_tokens, k);
    if (n_tokens == 0) return;
    if (n_tokens == 1 || pool.num_threads() <= 1) {
        for (size_t t = 0; t < n_tokens; ++t) {
            rmsnorm_quantize_token_q8(x + t * k, w, k, eps,
                                      out.qs.data() + t * k, out.dx.data() + t * out.n_kb, out.xsum128.data() + t * out.n_kb);
        }
        return;
    }
    auto rms_fn = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t t = b; t < e; ++t) {
            rmsnorm_quantize_token_q8(x + t * k, w, k, eps,
                                      out.qs.data() + t * k, out.dx.data() + t * out.n_kb, out.xsum128.data() + t * out.n_kb);
        }
    };
    if (n_tokens >= 16) {
        pool.parallel_for_dynamic(n_tokens, 8, rms_fn, true);
    } else {
        pool.parallel_for_range(n_tokens, 1, rms_fn);
    }
}

void add_rmsnorm_quantize_q8_f32_avx2(ComputePool& pool, float* dst, const float* add_src, const float* w,
                                      Q8ActBatch& out, size_t n_tokens, size_t k, float eps) {
    out.resize(n_tokens, k);
    if (n_tokens == 0) return;
    if (n_tokens == 1 || pool.num_threads() <= 1) {
        for (size_t t = 0; t < n_tokens; ++t) {
            add_rmsnorm_quantize_token_q8(dst + t * k, add_src + t * k, w, k, eps,
                                          out.qs.data() + t * k, out.dx.data() + t * out.n_kb, out.xsum128.data() + t * out.n_kb);
        }
        return;
    }
    auto fn = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t t = b; t < e; ++t) {
            add_rmsnorm_quantize_token_q8(dst + t * k, add_src + t * k, w, k, eps,
                                          out.qs.data() + t * k, out.dx.data() + t * out.n_kb, out.xsum128.data() + t * out.n_kb);
        }
    };
    if (n_tokens >= 16) {
        pool.parallel_for_dynamic(n_tokens, 8, fn, true);
    } else {
        pool.parallel_for_range(n_tokens, 1, fn);
    }
}

void ffn_swiglu_q8_0_packed_to_q8(const JitKernels& jk, ComputePool& pool,
                                  const uint8_t* packed_gate, const uint8_t* packed_up,
                                  const Q8ActBatch& act_in, Q8ActBatch& act_out,
                                  size_t cols, size_t rows) {
    act_out.resize(1, rows);
    const size_t n_kb = cols / 32;
    const size_t panel_bytes = n_kb * 8 * 34;
    const size_t full_panels = rows / 8;
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one  = _mm256_set1_ps(1.0f);

    auto work = [&](uint64_t gb, uint64_t ge, uint32_t) {
        const int8_t*  x_qs = act_in.qs.data();
        const float*   x_dx = act_in.dx.data();
        const int32_t* x_s  = act_in.xsum128.data();
        constexpr uint64_t kMaxBlkPanels = 128; // 128 * 8 = 1024 floats = 4 KiB stack per array (fits L1!)
        alignas(32) float gbuf[kMaxBlkPanels * 8];
        alignas(32) float ubuf[kMaxBlkPanels * 8];

        for (uint64_t b0 = gb; b0 < ge; b0 += kMaxBlkPanels) {
            const uint64_t cnt = (std::min)(ge - b0, kMaxBlkPanels);
            if (jk.gemv_panel8_multi) {
                jk.gemv_panel8_multi(packed_gate + b0 * panel_bytes, x_qs, x_dx, x_s, gbuf, n_kb, static_cast<size_t>(cnt));
                jk.gemv_panel8_multi(packed_up   + b0 * panel_bytes, x_qs, x_dx, x_s, ubuf, n_kb, static_cast<size_t>(cnt));
            } else {
                for (uint64_t j = 0; j < cnt; ++j) {
                    const uint8_t* wgp = packed_gate + (b0 + j) * panel_bytes;
                    const uint8_t* wup = packed_up   + (b0 + j) * panel_bytes;
                    if (jk.gemv_panel8) {
                        jk.gemv_panel8(wgp, x_qs, x_dx, x_s, gbuf + j * 8, n_kb);
                        jk.gemv_panel8(wup, x_qs, x_dx, x_s, ubuf + j * 8, n_kb);
                    } else {
                        gemv_q8_0_tail_lanes(wgp, 8, n_kb, x_qs, x_dx, x_s, gbuf + j * 8);
                        gemv_q8_0_tail_lanes(wup, 8, n_kb, x_qs, x_dx, x_s, ubuf + j * 8);
                    }
                }
            }
            for (uint64_t j = 0; j < cnt; j += 4) {
                __m256 out_v[4];
                for (size_t k = 0; k < 4; ++k) {
                    __m256 vg = _mm256_load_ps(gbuf + (j + k) * 8);
                    __m256 vu = _mm256_load_ps(ubuf + (j + k) * 8);
                    __m256 denom = _mm256_add_ps(v_one, vexp8_ps(_mm256_sub_ps(v_zero, vg)));
                    out_v[k] = _mm256_mul_ps(_mm256_div_ps(vg, denom), vu);
                }
                const size_t kb = static_cast<size_t>((b0 + j) / 4);
                quantize_block32_regs(out_v[0], out_v[1], out_v[2], out_v[3],
                                      act_out.qs.data() + kb * 32,
                                      act_out.dx.data() + kb,
                                      act_out.xsum128.data() + kb);
            }
        }
    };
    if (full_panels >= 64) {
        pool.parallel_for_dynamic(full_panels, 16, work, true, 4, 32);
    } else {
        pool.parallel_for_range(full_panels, 4, work);
    }
}

void ffn_swiglu_q8_0_packed(const JitKernels& jk, ComputePool& pool,
                            const uint8_t* packed_gate, const uint8_t* packed_up,
                            const Q8ActBatch& act, float* out, size_t cols, size_t rows,
                            float* /*scratch_gate_up*/) {
    const size_t n_kb = cols / 32;
    const size_t panel_bytes = n_kb * 8 * 34;
    const size_t full_panels = rows / 8;
    const size_t tail_rows = rows % 8;
    const size_t total_groups = full_panels + (tail_rows > 0 ? 1 : 0);
    const size_t M = act.n_tokens;

    if (M == 1) {
        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 v_one  = _mm256_set1_ps(1.0f);
        pool.parallel_for_range(total_groups, 1, [&](uint64_t gb, uint64_t ge, uint32_t) {
            const int8_t*  x_qs = act.qs.data();
            const float*   x_dx = act.dx.data();
            const int32_t* x_s  = act.xsum128.data();
            alignas(32) float gbuf[8]{};
            alignas(32) float ubuf[8]{};
            for (uint64_t g = gb; g < ge; ++g) {
                const uint8_t* wgp = packed_gate + g * panel_bytes;
                const uint8_t* wup = packed_up   + g * panel_bytes;
                if (g < full_panels && jk.gemv_panel8) {
                    jk.gemv_panel8(wgp, x_qs, x_dx, x_s, gbuf, n_kb);
                    jk.gemv_panel8(wup, x_qs, x_dx, x_s, ubuf, n_kb);
                    __m256 vg = _mm256_load_ps(gbuf);
                    __m256 vu = _mm256_load_ps(ubuf);
                    __m256 denom = _mm256_add_ps(v_one, vexp8_ps(_mm256_sub_ps(v_zero, vg)));
                    __m256 silu = _mm256_div_ps(vg, denom);
                    _mm256_storeu_ps(out + g * 8, _mm256_mul_ps(silu, vu));
                } else {
                    const size_t lanes = (g < full_panels) ? 8 : tail_rows;
                    gemv_q8_0_tail_lanes(wgp, lanes, n_kb, x_qs, x_dx, x_s, gbuf);
                    gemv_q8_0_tail_lanes(wup, lanes, n_kb, x_qs, x_dx, x_s, ubuf);
                    for (size_t i = 0; i < lanes; ++i) {
                        float gv = gbuf[i];
                        out[g * 8 + i] = (gv / (1.0f + std::exp(-gv))) * ubuf[i];
                    }
                }
            }
        });
        return;
    }

    const size_t t_blk = (std::min)(size_t(24), (std::max)(size_t(3), ((36 * 1024) / cols / 3) * 3));
    const size_t qs_stride = cols;
    const size_t dx_stride = n_kb * sizeof(float);
    constexpr uint64_t kPanelBlk = 8;
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one  = _mm256_set1_ps(1.0f);
    auto ffn_dispatch = [&](uint64_t gb, uint64_t ge, uint32_t) {
        alignas(32) float g_tile[24 * 8]{};
        alignas(32) float u_tile[24 * 8]{};
        for (uint64_t g0 = gb; g0 < ge; g0 += kPanelBlk) {
            const uint64_t g1 = (std::min)(ge, g0 + kPanelBlk);
            for (size_t tb = 0; tb < M; tb += t_blk) {
                const size_t te = (std::min)(M, tb + t_blk);
                const size_t tn = te - tb;
                const size_t n_tri = tn / 3;
                const size_t t_rem_start = n_tri * 3;
                for (uint64_t g = g0; g < g1; ++g) {
                    const uint8_t* wgp = packed_gate + g * panel_bytes;
                    const uint8_t* wup = packed_up   + g * panel_bytes;
                    if (g < full_panels && jk.gemm_tile4x3) {
                        if (n_tri > 0) {
                            GemmBatchArgs ga0{wgp, act.qs.data() + tb * cols, act.dx.data() + tb * n_kb,
                                              act.xsum128.data() + tb * n_kb, g_tile,
                                              n_kb, 0, n_tri, qs_stride, dx_stride, 8 * sizeof(float)};
                            jk.gemm_tile4x3(&ga0);
                            GemmBatchArgs ga1 = ga0; ga1.out += 4; ga1.half_idx = 1; jk.gemm_tile4x3(&ga1);

                            GemmBatchArgs ua0 = ga0; ua0.w_panel = wup; ua0.out = u_tile; jk.gemm_tile4x3(&ua0);
                            GemmBatchArgs ua1 = ua0; ua1.out += 4; ua1.half_idx = 1; jk.gemm_tile4x3(&ua1);
                        }
                        for (size_t ti = t_rem_start; ti < tn; ++ti) {
                            const size_t t = tb + ti;
                            jk.gemv_panel8(wgp, act.qs.data() + t * cols, act.dx.data() + t * n_kb,
                                           act.xsum128.data() + t * n_kb, g_tile + ti * 8, n_kb);
                            jk.gemv_panel8(wup, act.qs.data() + t * cols, act.dx.data() + t * n_kb,
                                           act.xsum128.data() + t * n_kb, u_tile + ti * 8, n_kb);
                        }
                        for (size_t i = 0; i < tn; ++i) {
                            __m256 vg = _mm256_load_ps(g_tile + i * 8);
                            __m256 vu = _mm256_load_ps(u_tile + i * 8);
                            __m256 denom = _mm256_add_ps(v_one, vexp8_ps(_mm256_sub_ps(v_zero, vg)));
                            _mm256_storeu_ps(out + (tb + i) * rows + g * 8, _mm256_mul_ps(_mm256_div_ps(vg, denom), vu));
                        }
                    } else {
                        const size_t lanes = (g < full_panels) ? 8 : tail_rows;
                        for (size_t i = 0; i < tn; ++i) {
                            const size_t t = tb + i;
                            if (g < full_panels && jk.gemv_panel8) {
                                jk.gemv_panel8(wgp, act.qs.data() + t * cols, act.dx.data() + t * n_kb,
                                               act.xsum128.data() + t * n_kb, g_tile + i * 8, n_kb);
                                jk.gemv_panel8(wup, act.qs.data() + t * cols, act.dx.data() + t * n_kb,
                                               act.xsum128.data() + t * n_kb, u_tile + i * 8, n_kb);
                            } else {
                                gemv_q8_0_tail_lanes(wgp, lanes, n_kb, act.qs.data() + t * cols,
                                                     act.dx.data() + t * n_kb, act.xsum128.data() + t * n_kb, g_tile + i * 8);
                                gemv_q8_0_tail_lanes(wup, lanes, n_kb, act.qs.data() + t * cols,
                                                     act.dx.data() + t * n_kb, act.xsum128.data() + t * n_kb, u_tile + i * 8);
                            }
                            for (size_t l = 0; l < lanes; ++l) {
                                float gv = g_tile[i * 8 + l];
                                out[t * rows + g * 8 + l] = (gv / (1.0f + std::exp(-gv))) * u_tile[i * 8 + l];
                            }
                        }
                    }
                }
            }
        }
    };
    if (M >= 16) {
        pool.parallel_for_dynamic(total_groups, 4, ffn_dispatch, true);
    } else {
        pool.parallel_for_range(total_groups, 1, ffn_dispatch);
    }
}

void rmsnorm_f32_avx2(const float* x, const float* w, float* y, size_t n, float eps) {
    __m256 vss = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vss = _mm256_fmadd_ps(vx, vx, vss);
    }
    double ss = static_cast<double>(hsum256_ps(vss));
    for (; i < n; ++i) {
        double v = x[i];
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
    for (; i < n; ++i) y[i] = x[i] * inv * w[i];
}

void rmsnorm_batch_f32(ComputePool& pool, const float* x, const float* w, float* y,
                       size_t n_tokens, size_t n, float eps) {
    if (n_tokens <= 1) {
        if (n_tokens == 1) rmsnorm_f32_avx2(x, w, y, n, eps);
        return;
    }
    pool.parallel_for_range(n_tokens, 1, [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t t = b; t < e; ++t) {
            rmsnorm_f32_avx2(x + t * n, w, y + t * n, n, eps);
        }
    });
}

void rope_neox_f32_avx2(float* qk, size_t n_heads, size_t head_dim, size_t rotary_dim,
                        uint32_t pos, float freq_base) {
    rope_neox_f32_ref(qk, n_heads, head_dim, rotary_dim, pos, freq_base);
}

// Reduces 4 __m256 vectors horizontally in exact bit-identical order to hsum256_ps.
inline __m128 hsum4_256_exact(__m256 d0, __m256 d1, __m256 d2, __m256 d3) {
    __m128 p0 = _mm_add_ps(_mm256_castps256_ps128(d0), _mm256_extractf128_ps(d0, 1));
    __m128 p1 = _mm_add_ps(_mm256_castps256_ps128(d1), _mm256_extractf128_ps(d1, 1));
    __m128 p2 = _mm_add_ps(_mm256_castps256_ps128(d2), _mm256_extractf128_ps(d2, 1));
    __m128 p3 = _mm_add_ps(_mm256_castps256_ps128(d3), _mm256_extractf128_ps(d3, 1));
    __m128 lo01 = _mm_shuffle_ps(p0, p1, _MM_SHUFFLE(2, 0, 2, 0));
    __m128 hi01 = _mm_shuffle_ps(p0, p1, _MM_SHUFFLE(3, 1, 3, 1));
    __m128 s01  = _mm_add_ps(lo01, hi01);
    __m128 lo23 = _mm_shuffle_ps(p2, p3, _MM_SHUFFLE(2, 0, 2, 0));
    __m128 hi23 = _mm_shuffle_ps(p2, p3, _MM_SHUFFLE(3, 1, 3, 1));
    __m128 s23  = _mm_add_ps(lo23, hi23);
    __m128 a = _mm_shuffle_ps(s01, s23, _MM_SHUFFLE(2, 0, 2, 0));
    __m128 b = _mm_shuffle_ps(s01, s23, _MM_SHUFFLE(3, 1, 3, 1));
    return _mm_add_ps(a, b);
}

namespace {

void attn_decode_gqa2_fast(ComputePool& pool, const float* q,
                           const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                           float* out, size_t n_kv_heads, size_t head_dim,
                           size_t max_seq, size_t seq_len, float scale,
                           Q8ActBatch* q8_out) {
    constexpr size_t kChunk = 256;
    const size_t n_chunks = (seq_len + kChunk - 1) / kChunk;
    const bool direct_q8 = (q8_out != nullptr && (head_dim % 32) == 0);

    pool.parallel_for_range(n_kv_heads, 1, [&](uint64_t kb_h, uint64_t ke_h, uint32_t) {
        alignas(32) float scores[2 * kChunk];

        if (n_chunks == 1) {
            for (uint64_t kvh = kb_h; kvh < ke_h; ++kvh) {
                const uint16_t* kc = k_cache_bf16 + kvh * max_seq * head_dim;
                const uint16_t* vc = v_cache_bf16 + kvh * max_seq * head_dim;
                const float* q0 = q + (kvh * 2 + 0) * head_dim;
                const float* q1 = q + (kvh * 2 + 1) * head_dim;
                float* s0 = scores;
                float* s1 = scores + kChunk;
                float m0 = -INFINITY, m1 = -INFINITY;

                for (size_t t = 0; t < seq_len; ++t) {
                    if (t + 4 < seq_len) {
                        _mm_prefetch(reinterpret_cast<const char*>(kc + (t + 4) * head_dim), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(kc + (t + 4) * head_dim + 32), _MM_HINT_T0);
                    }
                    const uint16_t* kt = kc + t * head_dim;
                    __m256 d0 = _mm256_setzero_ps();
                    __m256 d1 = _mm256_setzero_ps();
                    for (size_t d = 0; d < head_dim; d += 8) {
                        __m256 vk = load_bf16_to_f32(kt + d);
                        d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, d0);
                        d1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, d1);
                    }
                    const float v0 = hsum256_ps(d0) * scale;
                    const float v1 = hsum256_ps(d1) * scale;
                    s0[t] = v0;
                    s1[t] = v1;
                    if (v0 > m0) m0 = v0;
                    if (v1 > m1) m1 = v1;
                }

                auto softmax_row = [&](float* srow, float mval) -> float {
                    const __m256 vcm = _mm256_set1_ps(mval);
                    __m256 vsum = _mm256_setzero_ps();
                    size_t i = 0;
                    for (; i + 8 <= seq_len; i += 8) {
                        __m256 vw = vexp8_ps(_mm256_sub_ps(_mm256_loadu_ps(srow + i), vcm));
                        _mm256_storeu_ps(srow + i, vw);
                        vsum = _mm256_add_ps(vsum, vw);
                    }
                    float sum = hsum256_ps(vsum);
                    for (; i < seq_len; ++i) {
                        const float w = std::exp(srow[i] - mval);
                        srow[i] = w;
                        sum += w;
                    }
                    return sum > 0.0f ? (1.0f / sum) : 0.0f;
                };

                const __m256 vinv0 = _mm256_set1_ps(softmax_row(s0, m0));
                const __m256 vinv1 = _mm256_set1_ps(softmax_row(s1, m1));
                float* qo0 = out + (kvh * 2 + 0) * head_dim;
                float* qo1 = out + (kvh * 2 + 1) * head_dim;

                size_t d = 0;
                for (; d + 32 <= head_dim; d += 32) {
                    __m256 o0_0 = _mm256_setzero_ps(), o0_1 = _mm256_setzero_ps(), o0_2 = _mm256_setzero_ps(), o0_3 = _mm256_setzero_ps();
                    __m256 o1_0 = _mm256_setzero_ps(), o1_1 = _mm256_setzero_ps(), o1_2 = _mm256_setzero_ps(), o1_3 = _mm256_setzero_ps();
                    const uint16_t* vp = vc + d;
                    for (size_t ti = 0; ti < seq_len; ++ti) {
                        if (ti + 4 < seq_len) {
                            _mm_prefetch(reinterpret_cast<const char*>(vp + (ti + 4) * head_dim), _MM_HINT_T0);
                        }
                        const uint16_t* vr = vp + ti * head_dim;
                        const __m256 w0 = _mm256_set1_ps(s0[ti]);
                        const __m256 w1 = _mm256_set1_ps(s1[ti]);
                        __m256 v0 = load_bf16_to_f32(vr + 0);
                        __m256 v1 = load_bf16_to_f32(vr + 8);
                        __m256 v2 = load_bf16_to_f32(vr + 16);
                        __m256 v3 = load_bf16_to_f32(vr + 24);
                        o0_0 = _mm256_fmadd_ps(v0, w0, o0_0); o1_0 = _mm256_fmadd_ps(v0, w1, o1_0);
                        o0_1 = _mm256_fmadd_ps(v1, w0, o0_1); o1_1 = _mm256_fmadd_ps(v1, w1, o1_1);
                        o0_2 = _mm256_fmadd_ps(v2, w0, o0_2); o1_2 = _mm256_fmadd_ps(v2, w1, o1_2);
                        o0_3 = _mm256_fmadd_ps(v3, w0, o0_3); o1_3 = _mm256_fmadd_ps(v3, w1, o1_3);
                    }
                    if (direct_q8) {
                        const size_t kb0 = ((kvh * 2 + 0) * head_dim + d) / 32;
                        const size_t kb1 = ((kvh * 2 + 1) * head_dim + d) / 32;
                        quantize_block32_regs(_mm256_mul_ps(o0_0, vinv0), _mm256_mul_ps(o0_1, vinv0),
                                              _mm256_mul_ps(o0_2, vinv0), _mm256_mul_ps(o0_3, vinv0),
                                              q8_out->qs.data() + kb0 * 32, q8_out->dx.data() + kb0, q8_out->xsum128.data() + kb0);
                        quantize_block32_regs(_mm256_mul_ps(o1_0, vinv1), _mm256_mul_ps(o1_1, vinv1),
                                              _mm256_mul_ps(o1_2, vinv1), _mm256_mul_ps(o1_3, vinv1),
                                              q8_out->qs.data() + kb1 * 32, q8_out->dx.data() + kb1, q8_out->xsum128.data() + kb1);
                    } else {
                        _mm256_storeu_ps(qo0 + d + 0,  _mm256_mul_ps(o0_0, vinv0));
                        _mm256_storeu_ps(qo0 + d + 8,  _mm256_mul_ps(o0_1, vinv0));
                        _mm256_storeu_ps(qo0 + d + 16, _mm256_mul_ps(o0_2, vinv0));
                        _mm256_storeu_ps(qo0 + d + 24, _mm256_mul_ps(o0_3, vinv0));
                        _mm256_storeu_ps(qo1 + d + 0,  _mm256_mul_ps(o1_0, vinv1));
                        _mm256_storeu_ps(qo1 + d + 8,  _mm256_mul_ps(o1_1, vinv1));
                        _mm256_storeu_ps(qo1 + d + 16, _mm256_mul_ps(o1_2, vinv1));
                        _mm256_storeu_ps(qo1 + d + 24, _mm256_mul_ps(o1_3, vinv1));
                    }
                }
                for (; d < head_dim; d += 8) {
                    __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
                    const uint16_t* vp = vc + d;
                    for (size_t ti = 0; ti < seq_len; ++ti) {
                        __m256 vv = load_bf16_to_f32(vp + ti * head_dim);
                        o0 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s0[ti]), o0);
                        o1 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s1[ti]), o1);
                    }
                    _mm256_storeu_ps(qo0 + d, _mm256_mul_ps(o0, vinv0));
                    _mm256_storeu_ps(qo1 + d, _mm256_mul_ps(o1, vinv1));
                }
            }
            return;
        }

        alignas(32) float acc_o[2 * 256];
        for (uint64_t kvh = kb_h; kvh < ke_h; ++kvh) {
            const uint16_t* kc = k_cache_bf16 + kvh * max_seq * head_dim;
            const uint16_t* vc = v_cache_bf16 + kvh * max_seq * head_dim;
            const float* q0 = q + (kvh * 2 + 0) * head_dim;
            const float* q1 = q + (kvh * 2 + 1) * head_dim;
            float am0 = -INFINITY, am1 = -INFINITY, ad0 = 0.0f, ad1 = 0.0f;

            for (size_t c = 0; c < n_chunks; ++c) {
                const size_t t0 = c * kChunk;
                const size_t t1 = (std::min)(seq_len, t0 + kChunk);
                const size_t clen = t1 - t0;
                float* s0 = scores;
                float* s1 = scores + kChunk;
                float m0 = -INFINITY, m1 = -INFINITY;

                for (size_t t = t0; t < t1; ++t) {
                    if (t + 4 < t1) {
                        _mm_prefetch(reinterpret_cast<const char*>(kc + (t + 4) * head_dim), _MM_HINT_T0);
                    }
                    const uint16_t* kt = kc + t * head_dim;
                    __m256 d0 = _mm256_setzero_ps();
                    __m256 d1 = _mm256_setzero_ps();
                    for (size_t d = 0; d < head_dim; d += 8) {
                        __m256 vk = load_bf16_to_f32(kt + d);
                        d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, d0);
                        d1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, d1);
                    }
                    const float v0 = hsum256_ps(d0) * scale;
                    const float v1 = hsum256_ps(d1) * scale;
                    const size_t ti = t - t0;
                    s0[ti] = v0; s1[ti] = v1;
                    if (v0 > m0) m0 = v0;
                    if (v1 > m1) m1 = v1;
                }

                auto exp_sum = [&](float* srow, float mval) -> float {
                    const __m256 vcm = _mm256_set1_ps(mval);
                    __m256 vsum = _mm256_setzero_ps();
                    size_t i = 0;
                    for (; i + 8 <= clen; i += 8) {
                        __m256 vw = vexp8_ps(_mm256_sub_ps(_mm256_loadu_ps(srow + i), vcm));
                        _mm256_storeu_ps(srow + i, vw);
                        vsum = _mm256_add_ps(vsum, vw);
                    }
                    float sum = hsum256_ps(vsum);
                    for (; i < clen; ++i) {
                        const float w = std::exp(srow[i] - mval);
                        srow[i] = w;
                        sum += w;
                    }
                    return sum;
                };
                const float cd0 = exp_sum(s0, m0);
                const float cd1 = exp_sum(s1, m1);

                float a0 = 0.0f, b0 = 1.0f, a1 = 0.0f, b1 = 1.0f;
                if (c == 0) {
                    am0 = m0; ad0 = cd0; am1 = m1; ad1 = cd1;
                } else {
                    const float nm0 = (std::max)(am0, m0);
                    a0 = std::exp(am0 - nm0); b0 = std::exp(m0 - nm0);
                    ad0 = ad0 * a0 + cd0 * b0; am0 = nm0;
                    const float nm1 = (std::max)(am1, m1);
                    a1 = std::exp(am1 - nm1); b1 = std::exp(m1 - nm1);
                    ad1 = ad1 * a1 + cd1 * b1; am1 = nm1;
                }
                const __m256 va0 = _mm256_set1_ps(a0), vb0 = _mm256_set1_ps(b0);
                const __m256 va1 = _mm256_set1_ps(a1), vb1 = _mm256_set1_ps(b1);
                float* ao0 = acc_o;
                float* ao1 = acc_o + head_dim;
                size_t d = 0;
                for (; d + 32 <= head_dim; d += 32) {
                    __m256 o0_0 = _mm256_setzero_ps(), o0_1 = _mm256_setzero_ps(), o0_2 = _mm256_setzero_ps(), o0_3 = _mm256_setzero_ps();
                    __m256 o1_0 = _mm256_setzero_ps(), o1_1 = _mm256_setzero_ps(), o1_2 = _mm256_setzero_ps(), o1_3 = _mm256_setzero_ps();
                    const uint16_t* vp = vc + t0 * head_dim + d;
                    for (size_t ti = 0; ti < clen; ++ti) {
                        const uint16_t* vr = vp + ti * head_dim;
                        const __m256 w0 = _mm256_set1_ps(s0[ti]);
                        const __m256 w1 = _mm256_set1_ps(s1[ti]);
                        __m256 v0 = load_bf16_to_f32(vr + 0);
                        __m256 v1 = load_bf16_to_f32(vr + 8);
                        __m256 v2 = load_bf16_to_f32(vr + 16);
                        __m256 v3 = load_bf16_to_f32(vr + 24);
                        o0_0 = _mm256_fmadd_ps(v0, w0, o0_0); o1_0 = _mm256_fmadd_ps(v0, w1, o1_0);
                        o0_1 = _mm256_fmadd_ps(v1, w0, o0_1); o1_1 = _mm256_fmadd_ps(v1, w1, o1_1);
                        o0_2 = _mm256_fmadd_ps(v2, w0, o0_2); o1_2 = _mm256_fmadd_ps(v2, w1, o1_2);
                        o0_3 = _mm256_fmadd_ps(v3, w0, o0_3); o1_3 = _mm256_fmadd_ps(v3, w1, o1_3);
                    }
                    if (c == 0) {
                        _mm256_storeu_ps(ao0 + d + 0,  o0_0); _mm256_storeu_ps(ao0 + d + 8,  o0_1);
                        _mm256_storeu_ps(ao0 + d + 16, o0_2); _mm256_storeu_ps(ao0 + d + 24, o0_3);
                        _mm256_storeu_ps(ao1 + d + 0,  o1_0); _mm256_storeu_ps(ao1 + d + 8,  o1_1);
                        _mm256_storeu_ps(ao1 + d + 16, o1_2); _mm256_storeu_ps(ao1 + d + 24, o1_3);
                    } else {
                        auto mrg = [&](float* dst, __m256 o, __m256 va, __m256 vb, size_t off) {
                            _mm256_storeu_ps(dst + off, _mm256_fmadd_ps(o, vb, _mm256_mul_ps(_mm256_loadu_ps(dst + off), va)));
                        };
                        mrg(ao0, o0_0, va0, vb0, d + 0);  mrg(ao0, o0_1, va0, vb0, d + 8);
                        mrg(ao0, o0_2, va0, vb0, d + 16); mrg(ao0, o0_3, va0, vb0, d + 24);
                        mrg(ao1, o1_0, va1, vb1, d + 0);  mrg(ao1, o1_1, va1, vb1, d + 8);
                        mrg(ao1, o1_2, va1, vb1, d + 16); mrg(ao1, o1_3, va1, vb1, d + 24);
                    }
                }
                for (; d < head_dim; d += 8) {
                    __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
                    const uint16_t* vp = vc + t0 * head_dim + d;
                    for (size_t ti = 0; ti < clen; ++ti) {
                        __m256 vv = load_bf16_to_f32(vp + ti * head_dim);
                        o0 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s0[ti]), o0);
                        o1 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s1[ti]), o1);
                    }
                    if (c == 0) {
                        _mm256_storeu_ps(ao0 + d, o0); _mm256_storeu_ps(ao1 + d, o1);
                    } else {
                        _mm256_storeu_ps(ao0 + d, _mm256_fmadd_ps(o0, vb0, _mm256_mul_ps(_mm256_loadu_ps(ao0 + d), va0)));
                        _mm256_storeu_ps(ao1 + d, _mm256_fmadd_ps(o1, vb1, _mm256_mul_ps(_mm256_loadu_ps(ao1 + d), va1)));
                    }
                }
            }

            const __m256 vinv0 = _mm256_set1_ps(ad0 > 0.0f ? (1.0f / ad0) : 0.0f);
            const __m256 vinv1 = _mm256_set1_ps(ad1 > 0.0f ? (1.0f / ad1) : 0.0f);
            const float* ao0 = acc_o;
            const float* ao1 = acc_o + head_dim;
            float* qo0 = out + (kvh * 2 + 0) * head_dim;
            float* qo1 = out + (kvh * 2 + 1) * head_dim;
            if (direct_q8) {
                for (size_t d = 0; d + 32 <= head_dim; d += 32) {
                    const size_t kb0 = ((kvh * 2 + 0) * head_dim + d) / 32;
                    const size_t kb1 = ((kvh * 2 + 1) * head_dim + d) / 32;
                    quantize_block32_regs(_mm256_mul_ps(_mm256_loadu_ps(ao0 + d + 0),  vinv0),
                                          _mm256_mul_ps(_mm256_loadu_ps(ao0 + d + 8),  vinv0),
                                          _mm256_mul_ps(_mm256_loadu_ps(ao0 + d + 16), vinv0),
                                          _mm256_mul_ps(_mm256_loadu_ps(ao0 + d + 24), vinv0),
                                          q8_out->qs.data() + kb0 * 32, q8_out->dx.data() + kb0, q8_out->xsum128.data() + kb0);
                    quantize_block32_regs(_mm256_mul_ps(_mm256_loadu_ps(ao1 + d + 0),  vinv1),
                                          _mm256_mul_ps(_mm256_loadu_ps(ao1 + d + 8),  vinv1),
                                          _mm256_mul_ps(_mm256_loadu_ps(ao1 + d + 16), vinv1),
                                          _mm256_mul_ps(_mm256_loadu_ps(ao1 + d + 24), vinv1),
                                          q8_out->qs.data() + kb1 * 32, q8_out->dx.data() + kb1, q8_out->xsum128.data() + kb1);
                }
            } else {
                for (size_t d = 0; d < head_dim; d += 8) {
                    _mm256_storeu_ps(qo0 + d, _mm256_mul_ps(_mm256_loadu_ps(ao0 + d), vinv0));
                    _mm256_storeu_ps(qo1 + d, _mm256_mul_ps(_mm256_loadu_ps(ao1 + d), vinv1));
                }
            }
        }
    });
}

} // namespace

void attn_decode_chunked_avx2(ComputePool& pool, const float* q,
                              const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                              float* out, size_t n_q_heads, size_t n_kv_heads, size_t head_dim,
                              size_t max_seq, size_t seq_len, float scale,
                              Q8ActBatch* q8_out) {
    constexpr size_t kChunk = 256;
    const size_t gqa = n_q_heads / n_kv_heads;
    const size_t n_chunks = (seq_len + kChunk - 1) / kChunk;

    if (seq_len == 0) {
        std::memset(out, 0, n_q_heads * head_dim * sizeof(float));
        if (q8_out) prepare_q8_activations(out, 1, n_q_heads * head_dim, *q8_out, &pool);
        return;
    }

    if (gqa == 2 && head_dim <= 256) {
        attn_decode_gqa2_fast(pool, q, k_cache_bf16, v_cache_bf16, out, n_kv_heads, head_dim, max_seq, seq_len, scale, q8_out);
        return;
    }

    pool.parallel_for_range(n_kv_heads, 1, [&](uint64_t kb_h, uint64_t ke_h, uint32_t) {
        thread_local std::vector<float> tl_buf;
        const size_t n_acc_o = gqa * head_dim;
        const size_t n_scores = gqa * kChunk;
        const size_t need = 2 * n_acc_o + n_scores + 4 * gqa;
        if (tl_buf.size() < need) tl_buf.resize(need);

        float* acc_o   = tl_buf.data();
        float* chunk_o = acc_o + n_acc_o;
        float* scores  = chunk_o + n_acc_o;
        float* cm      = scores + n_scores;
        float* cd      = cm + gqa;
        float* acc_m   = cd + gqa;
        float* acc_d   = acc_m + gqa;

        for (uint64_t kvh = kb_h; kvh < ke_h; ++kvh) {
            const uint16_t* kc = k_cache_bf16 + kvh * max_seq * head_dim;
            const uint16_t* vc = v_cache_bf16 + kvh * max_seq * head_dim;
            const float* q_base = q + kvh * gqa * head_dim;
            std::fill_n(acc_m, gqa, -INFINITY);
            std::fill_n(acc_d, gqa, 0.0f);

            for (size_t c = 0; c < n_chunks; ++c) {
                const size_t t0 = c * kChunk;
                const size_t t1 = (std::min)(seq_len, t0 + kChunk);
                const size_t clen = t1 - t0;

                std::fill_n(cm, gqa, -INFINITY);
                for (size_t t = t0; t < t1; ++t) {
                    if (t + 4 < t1) {
                        _mm_prefetch(reinterpret_cast<const char*>(kc + (t + 4) * head_dim), _MM_HINT_T0);
                    }
                    const uint16_t* kt = kc + t * head_dim;
                    const size_t ti = t - t0;
                    for (size_t g = 0; g < gqa; ++g) {
                        const float* qv = q_base + g * head_dim;
                        __m256 vdot = _mm256_setzero_ps();
                        for (size_t d = 0; d < head_dim; d += 8) {
                            vdot = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), load_bf16_to_f32(kt + d), vdot);
                        }
                        const float s = hsum256_ps(vdot) * scale;
                        scores[g * kChunk + ti] = s;
                        if (s > cm[g]) cm[g] = s;
                    }
                }

                for (size_t g = 0; g < gqa; ++g) {
                    float* srow = scores + g * kChunk;
                    const __m256 vcm = _mm256_set1_ps(cm[g]);
                    __m256 vsum = _mm256_setzero_ps();
                    size_t i = 0;
                    for (; i + 8 <= clen; i += 8) {
                        __m256 vw = vexp8_ps(_mm256_sub_ps(_mm256_loadu_ps(srow + i), vcm));
                        _mm256_storeu_ps(srow + i, vw);
                        vsum = _mm256_add_ps(vsum, vw);
                    }
                    float sum = hsum256_ps(vsum);
                    for (; i < clen; ++i) {
                        const float w = std::exp(srow[i] - cm[g]);
                        srow[i] = w;
                        sum += w;
                    }
                    cd[g] = sum;
                }

                std::fill_n(chunk_o, gqa * head_dim, 0.0f);
                for (size_t t = t0; t < t1; ++t) {
                    if (t + 4 < t1) {
                        _mm_prefetch(reinterpret_cast<const char*>(vc + (t + 4) * head_dim), _MM_HINT_T0);
                    }
                    const uint16_t* vt = vc + t * head_dim;
                    const size_t ti = t - t0;
                    for (size_t g = 0; g < gqa; ++g) {
                        const __m256 vw = _mm256_set1_ps(scores[g * kChunk + ti]);
                        float* co = chunk_o + g * head_dim;
                        for (size_t d = 0; d < head_dim; d += 8) {
                            _mm256_storeu_ps(co + d, _mm256_fmadd_ps(load_bf16_to_f32(vt + d), vw, _mm256_loadu_ps(co + d)));
                        }
                    }
                }
                for (size_t g = 0; g < gqa; ++g) {
                    if (c == 0) {
                        acc_m[g] = cm[g]; acc_d[g] = cd[g];
                        std::memcpy(acc_o + g * head_dim, chunk_o + g * head_dim, head_dim * sizeof(float));
                    } else {
                        const float new_m = (std::max)(acc_m[g], cm[g]);
                        const float alpha = std::exp(acc_m[g] - new_m);
                        const float beta  = std::exp(cm[g] - new_m);
                        acc_d[g] = acc_d[g] * alpha + cd[g] * beta;
                        const __m256 va = _mm256_set1_ps(alpha), vb = _mm256_set1_ps(beta);
                        float* ao = acc_o + g * head_dim;
                        const float* co = chunk_o + g * head_dim;
                        for (size_t d = 0; d < head_dim; d += 8) {
                            _mm256_storeu_ps(ao + d, _mm256_fmadd_ps(_mm256_loadu_ps(co + d), vb, _mm256_mul_ps(_mm256_loadu_ps(ao + d), va)));
                        }
                        acc_m[g] = new_m;
                    }
                }
            }

            for (size_t g = 0; g < gqa; ++g) {
                const float inv_d = acc_d[g] > 0.0f ? (1.0f / acc_d[g]) : 0.0f;
                const __m256 vinv = _mm256_set1_ps(inv_d);
                const float* ao = acc_o + g * head_dim;
                float* qo = out + (kvh * gqa + g) * head_dim;
                if (q8_out && (head_dim % 32) == 0) {
                    for (size_t d = 0; d < head_dim; d += 32) {
                        const size_t kb = ((kvh * gqa + g) * head_dim + d) / 32;
                        quantize_block32_regs(_mm256_mul_ps(_mm256_loadu_ps(ao + d + 0),  vinv),
                                              _mm256_mul_ps(_mm256_loadu_ps(ao + d + 8),  vinv),
                                              _mm256_mul_ps(_mm256_loadu_ps(ao + d + 16), vinv),
                                              _mm256_mul_ps(_mm256_loadu_ps(ao + d + 24), vinv),
                                              q8_out->qs.data() + kb * 32, q8_out->dx.data() + kb, q8_out->xsum128.data() + kb);
                    }
                } else {
                    for (size_t d = 0; d < head_dim; d += 8) {
                        _mm256_storeu_ps(qo + d, _mm256_mul_ps(_mm256_loadu_ps(ao + d), vinv));
                    }
                }
            }
        }
    });
    if (q8_out && (head_dim % 32) != 0) {
        prepare_q8_activations(out, 1, n_q_heads * head_dim, *q8_out, &pool);
    }
}

void attn_prefill_avx2(ComputePool& pool, const float* q_all,
                       const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                       float* out_all, size_t n_tokens, size_t pos0,
                       size_t n_q_heads, size_t n_kv_heads, size_t head_dim,
                       size_t max_seq, float scale) {
    constexpr size_t kChunk = 256;
    const size_t gqa = n_q_heads / n_kv_heads;
    const size_t kBq = (std::max)(size_t(1), (std::min)(size_t(4), size_t(8) / gqa));
    const size_t q_stride = n_q_heads * head_dim;
    const size_t n_q_blocks = (n_tokens + kBq - 1) / kBq;
    const size_t total_work = n_q_blocks * n_kv_heads;

    struct PrefillScratch {
        std::vector<float> acc_o, chunk_o;
        std::vector<float> acc_m, acc_d, cm, cd;
        std::vector<float> scores;
    };

    pool.parallel_for_dynamic(total_work, 1, [&](uint64_t ib, uint64_t ie, uint32_t) {
        const size_t max_heads = kBq * gqa;
        thread_local PrefillScratch sc;
        if (sc.acc_o.size() < max_heads * head_dim) {
            sc.acc_o.resize(max_heads * head_dim);
            sc.chunk_o.resize(max_heads * head_dim);
        }
        if (sc.acc_m.size() < max_heads) {
            sc.acc_m.resize(max_heads); sc.acc_d.resize(max_heads);
            sc.cm.resize(max_heads);    sc.cd.resize(max_heads);
        }
        if (sc.scores.size() < max_heads * kChunk) sc.scores.resize(max_heads * kChunk);

        float* const acc_o   = sc.acc_o.data();
        float* const chunk_o = sc.chunk_o.data();
        float* const acc_m   = sc.acc_m.data();
        float* const acc_d   = sc.acc_d.data();
        float* const cm      = sc.cm.data();
        float* const cd      = sc.cd.data();
        float* const scores  = sc.scores.data();
        const __m128 vscale4 = _mm_set1_ps(scale);

        for (uint64_t idx = ib; idx < ie; ++idx) {

            const size_t rev_qb = static_cast<size_t>(idx / n_kv_heads);
            const size_t qb  = (n_q_blocks - 1) - rev_qb;
            const size_t kvh = static_cast<size_t>(idx % n_kv_heads);
            const size_t tok0 = qb * kBq;
            const size_t bn   = (std::min)(kBq, n_tokens - tok0);
            const size_t active_heads = bn * gqa;
            const size_t seq_max = pos0 + tok0 + bn;
            const size_t n_chunks = (seq_max + kChunk - 1) / kChunk;

            const uint16_t* kc = k_cache_bf16 + kvh * max_seq * head_dim;
            const uint16_t* vc = v_cache_bf16 + kvh * max_seq * head_dim;

            const float* qp[8]{};
            for (size_t r = 0; r < bn; ++r) {
                const float* qb_ptr = q_all + (tok0 + r) * q_stride + kvh * gqa * head_dim;
                for (size_t g = 0; g < gqa; ++g) {
                    qp[r * gqa + g] = qb_ptr + g * head_dim;
                }
            }

            std::fill_n(acc_m, active_heads, -INFINITY);
            std::fill_n(acc_d, active_heads, 0.0f);
            std::fill_n(acc_o, active_heads * head_dim, 0.0f);

            const bool fast8 = (active_heads == 8 && gqa == 2);

            for (size_t c = 0; c < n_chunks; ++c) {
                const size_t t0 = c * kChunk;
                const size_t t1 = (std::min)(seq_max, t0 + kChunk);
                const size_t clen = t1 - t0;

                std::fill_n(cm, active_heads, -INFINITY);
                std::fill_n(cd, active_heads, 0.0f);

                if (fast8) {
                    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
                    float m4 = -INFINITY, m5 = -INFINITY, m6 = -INFINITY, m7 = -INFINITY;
                    const float* q0 = qp[0], *q1 = qp[1], *q2 = qp[2], *q3 = qp[3];
                    const float* q4 = qp[4], *q5 = qp[5], *q6 = qp[6], *q7 = qp[7];
                    float* s0 = scores + 0 * kChunk, *s1 = scores + 1 * kChunk;
                    float* s2 = scores + 2 * kChunk, *s3 = scores + 3 * kChunk;
                    float* s4 = scores + 4 * kChunk, *s5 = scores + 5 * kChunk;
                    float* s6 = scores + 6 * kChunk, *s7 = scores + 7 * kChunk;

                    const size_t min_limit = pos0 + tok0 + 1;
                    const size_t full_clen = (min_limit > t0) ? (std::min)(clen, min_limit - t0) : 0;

                    for (size_t ti = 0; ti < clen; ++ti) {
                        const size_t t = t0 + ti;
                        const uint16_t* kt = kc + t * head_dim;
                        __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
                        __m256 d2 = _mm256_setzero_ps(), d3 = _mm256_setzero_ps();
                        __m256 d4 = _mm256_setzero_ps(), d5 = _mm256_setzero_ps();
                        __m256 d6 = _mm256_setzero_ps(), d7 = _mm256_setzero_ps();
                        for (size_t d = 0; d < head_dim; d += 8) {
                            __m256 vk = load_bf16_to_f32(kt + d);
                            d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, d0);
                            d1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, d1);
                            d2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), vk, d2);
                            d3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), vk, d3);
                            d4 = _mm256_fmadd_ps(_mm256_loadu_ps(q4 + d), vk, d4);
                            d5 = _mm256_fmadd_ps(_mm256_loadu_ps(q5 + d), vk, d5);
                            d6 = _mm256_fmadd_ps(_mm256_loadu_ps(q6 + d), vk, d6);
                            d7 = _mm256_fmadd_ps(_mm256_loadu_ps(q7 + d), vk, d7);
                        }
                        alignas(16) float sc03[4], sc47[4];
                        _mm_store_ps(sc03, _mm_mul_ps(hsum4_256_exact(d0, d1, d2, d3), vscale4));
                        _mm_store_ps(sc47, _mm_mul_ps(hsum4_256_exact(d4, d5, d6, d7), vscale4));

                        if (ti < full_clen) {
                            s0[ti] = sc03[0]; if (sc03[0] > m0) m0 = sc03[0];
                            s1[ti] = sc03[1]; if (sc03[1] > m1) m1 = sc03[1];
                            s2[ti] = sc03[2]; if (sc03[2] > m2) m2 = sc03[2];
                            s3[ti] = sc03[3]; if (sc03[3] > m3) m3 = sc03[3];
                            s4[ti] = sc47[0]; if (sc47[0] > m4) m4 = sc47[0];
                            s5[ti] = sc47[1]; if (sc47[1] > m5) m5 = sc47[1];
                            s6[ti] = sc47[2]; if (sc47[2] > m6) m6 = sc47[2];
                            s7[ti] = sc47[3]; if (sc47[3] > m7) m7 = sc47[3];
                        } else {
                            if (t <= pos0 + tok0 + 0) { s0[ti] = sc03[0]; if (sc03[0] > m0) m0 = sc03[0]; s1[ti] = sc03[1]; if (sc03[1] > m1) m1 = sc03[1]; }
                            if (t <= pos0 + tok0 + 1) { s2[ti] = sc03[2]; if (sc03[2] > m2) m2 = sc03[2]; s3[ti] = sc03[3]; if (sc03[3] > m3) m3 = sc03[3]; }
                            if (t <= pos0 + tok0 + 2) { s4[ti] = sc47[0]; if (sc47[0] > m4) m4 = sc47[0]; s5[ti] = sc47[1]; if (sc47[1] > m5) m5 = sc47[1]; }
                            if (t <= pos0 + tok0 + 3) { s6[ti] = sc47[2]; if (sc47[2] > m6) m6 = sc47[2]; s7[ti] = sc47[3]; if (sc47[3] > m7) m7 = sc47[3]; }
                        }
                    }
                    cm[0] = m0; cm[1] = m1; cm[2] = m2; cm[3] = m3;
                    cm[4] = m4; cm[5] = m5; cm[6] = m6; cm[7] = m7;
                } else {
                    for (size_t t = t0; t < t1; ++t) {
                        const uint16_t* kt = kc + t * head_dim;
                        const size_t ti = t - t0;
                        for (size_t qidx = 0; qidx < active_heads; ++qidx) {
                            const size_t r = qidx / gqa;
                            if (t > pos0 + tok0 + r) continue;
                            const float* qv = qp[qidx];
                            __m256 vdot = _mm256_setzero_ps();
                            for (size_t d = 0; d < head_dim; d += 8) {
                                vdot = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), load_bf16_to_f32(kt + d), vdot);
                            }
                            const float s = hsum256_ps(vdot) * scale;
                            scores[qidx * kChunk + ti] = s;
                            if (s > cm[qidx]) cm[qidx] = s;
                        }
                    }
                }

                for (size_t r = 0; r < bn; ++r) {
                    const size_t limit = pos0 + tok0 + r + 1;
                    const size_t rlen = (limit > t0) ? (std::min)(clen, limit - t0) : 0;
                    for (size_t g = 0; g < gqa; ++g) {
                        const size_t qidx = r * gqa + g;
                        float* srow = scores + qidx * kChunk;
                        if (rlen == 0) {
                            std::fill_n(srow, clen, 0.0f);
                            cd[qidx] = 0.0f;
                            continue;
                        }
                        const __m256 vcm = _mm256_set1_ps(cm[qidx]);
                        __m256 vsum = _mm256_setzero_ps();
                        size_t i = 0;
                        for (; i + 8 <= rlen; i += 8) {
                            __m256 vw = vexp8_ps(_mm256_sub_ps(_mm256_loadu_ps(srow + i), vcm));
                            _mm256_storeu_ps(srow + i, vw);
                            vsum = _mm256_add_ps(vsum, vw);
                        }
                        float sum = hsum256_ps(vsum);
                        for (; i < rlen; ++i) {
                            const float w = std::exp(srow[i] - cm[qidx]);
                            srow[i] = w;
                            sum += w;
                        }
                        if (rlen < clen) {
                            std::fill_n(srow + rlen, clen - rlen, 0.0f);
                        }
                        cd[qidx] = sum;
                    }
                }

                if (fast8) {
                    float alpha[8]{}, beta[8]{};
                    for (size_t qidx = 0; qidx < 8; ++qidx) {
                        if (c == 0) {
                            acc_m[qidx] = cm[qidx];
                            acc_d[qidx] = cd[qidx];
                            alpha[qidx] = 0.0f;
                            beta[qidx]  = 1.0f;
                        } else {
                            const size_t r = qidx / gqa;
                            if (pos0 + tok0 + r < t0) continue;
                            const float new_m = (std::max)(acc_m[qidx], cm[qidx]);
                            alpha[qidx] = std::exp(acc_m[qidx] - new_m);
                            beta[qidx]  = std::exp(cm[qidx] - new_m);
                            acc_d[qidx] = acc_d[qidx] * alpha[qidx] + cd[qidx] * beta[qidx];
                            acc_m[qidx] = new_m;
                        }
                    }

                    const float* s0 = scores + 0 * kChunk, *s1 = scores + 1 * kChunk;
                    const float* s2 = scores + 2 * kChunk, *s3 = scores + 3 * kChunk;
                    const float* s4 = scores + 4 * kChunk, *s5 = scores + 5 * kChunk;
                    const float* s6 = scores + 6 * kChunk, *s7 = scores + 7 * kChunk;
                    float* ao0 = acc_o + 0 * head_dim, *ao1 = acc_o + 1 * head_dim;
                    float* ao2 = acc_o + 2 * head_dim, *ao3 = acc_o + 3 * head_dim;
                    float* ao4 = acc_o + 4 * head_dim, *ao5 = acc_o + 5 * head_dim;
                    float* ao6 = acc_o + 6 * head_dim, *ao7 = acc_o + 7 * head_dim;

                    for (size_t d = 0; d < head_dim; d += 8) {
                        __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
                        __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
                        __m256 o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps();
                        __m256 o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();
                        const uint16_t* vp = vc + t0 * head_dim + d;
                        for (size_t ti = 0; ti < clen; ++ti) {
                            __m256 vv = load_bf16_to_f32(vp + ti * head_dim);
                            o0 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s0[ti]), o0);
                            o1 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s1[ti]), o1);
                            o2 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s2[ti]), o2);
                            o3 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s3[ti]), o3);
                            o4 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s4[ti]), o4);
                            o5 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s5[ti]), o5);
                            o6 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s6[ti]), o6);
                            o7 = _mm256_fmadd_ps(vv, _mm256_set1_ps(s7[ti]), o7);
                        }
                        if (c == 0) {
                            _mm256_storeu_ps(ao0 + d, o0); _mm256_storeu_ps(ao1 + d, o1);
                            _mm256_storeu_ps(ao2 + d, o2); _mm256_storeu_ps(ao3 + d, o3);
                            _mm256_storeu_ps(ao4 + d, o4); _mm256_storeu_ps(ao5 + d, o5);
                            _mm256_storeu_ps(ao6 + d, o6); _mm256_storeu_ps(ao7 + d, o7);
                        } else {
                            auto merge = [&](float* dst, __m256 co, size_t qi) {
                                _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(co, _mm256_set1_ps(beta[qi]),
                                                                         _mm256_mul_ps(_mm256_loadu_ps(dst + d), _mm256_set1_ps(alpha[qi]))));
                            };
                            merge(ao0, o0, 0); merge(ao1, o1, 1); merge(ao2, o2, 2); merge(ao3, o3, 3);
                            merge(ao4, o4, 4); merge(ao5, o5, 5); merge(ao6, o6, 6); merge(ao7, o7, 7);
                        }
                    }
                } else {
                    std::fill_n(chunk_o, active_heads * head_dim, 0.0f);
                    for (size_t t = t0; t < t1; ++t) {
                        const uint16_t* vt = vc + t * head_dim;
                        const size_t ti = t - t0;
                        for (size_t qidx = 0; qidx < active_heads; ++qidx) {
                            const float w = scores[qidx * kChunk + ti];
                            if (w == 0.0f) continue;
                            const __m256 vw = _mm256_set1_ps(w);
                            float* co = chunk_o + qidx * head_dim;
                            for (size_t d = 0; d < head_dim; d += 8) {
                                _mm256_storeu_ps(co + d, _mm256_fmadd_ps(load_bf16_to_f32(vt + d), vw, _mm256_loadu_ps(co + d)));
                            }
                        }
                    }
                    for (size_t qidx = 0; qidx < active_heads; ++qidx) {
                        const size_t r = qidx / gqa;
                        if (pos0 + tok0 + r < t0) continue;
                        if (c == 0) {
                            acc_m[qidx] = cm[qidx]; acc_d[qidx] = cd[qidx];
                            std::memcpy(acc_o + qidx * head_dim, chunk_o + qidx * head_dim, head_dim * sizeof(float));
                        } else {
                            const float new_m = (std::max)(acc_m[qidx], cm[qidx]);
                            const float alpha = std::exp(acc_m[qidx] - new_m);
                            const float beta  = std::exp(cm[qidx] - new_m);
                            acc_d[qidx] = acc_d[qidx] * alpha + cd[qidx] * beta;
                            const __m256 va = _mm256_set1_ps(alpha), vb = _mm256_set1_ps(beta);
                            float* ao = acc_o + qidx * head_dim;
                            const float* co = chunk_o + qidx * head_dim;
                            for (size_t d = 0; d < head_dim; d += 8) {
                                _mm256_storeu_ps(ao + d, _mm256_fmadd_ps(_mm256_loadu_ps(co + d), vb, _mm256_mul_ps(_mm256_loadu_ps(ao + d), va)));
                            }
                            acc_m[qidx] = new_m;
                        }
                    }
                }
            }

            for (size_t r = 0; r < bn; ++r) {
                float* out_base = out_all + (tok0 + r) * q_stride + kvh * gqa * head_dim;
                for (size_t g = 0; g < gqa; ++g) {
                    const size_t qidx = r * gqa + g;
                    const float inv_d = acc_d[qidx] > 0.0f ? (1.0f / acc_d[qidx]) : 0.0f;
                    const __m256 vinv = _mm256_set1_ps(inv_d);
                    const float* ao = acc_o + qidx * head_dim;
                    float* qo = out_base + g * head_dim;
                    for (size_t d = 0; d < head_dim; d += 8) {
                        _mm256_storeu_ps(qo + d, _mm256_mul_ps(_mm256_loadu_ps(ao + d), vinv));
                    }
                }
            }
        }
    }, (n_tokens >= 16));
}

} // namespace winfer
