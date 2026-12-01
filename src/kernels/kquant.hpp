#pragma once

// K-quant (Q4_K / Q5_K / Q6_K) support: lossless RowPanel8 re-layout, Q8_K activations, kernels.
//
// Packed panel (8 rows x one 256-column superblock), P_ROWPANEL8_KQ:
//   Q4_K (1184 B): d[8] fp16 | dmin[8] fp16 | sc[8 sub][8 rows] u8 | m[8][8] u8 | nib[32][32]
//   Q5_K (1440 B): Q4_K layout | hib[8][32]
//   Q6_K (1680 B): d[8] fp16 | sc[16 grp][8 rows] i8 | nib[32][32] | hi2[16][32]
// nib vector v: byte (row*4 + p) low nibble = code of column 4*(2v) + p, high nibble = column 4*(2v+1) + p.
// hib vector h: bit b of byte (row*4 + p) = bit 4 of the code of column 4*(8h + b) + p.
// hi2 vector h: bits 2c..2c+1 of byte (row*4 + p) = bits 4..5 of the code of column 4*(4h + c) + p.
// So each 32-byte "tile" (one 4-column group, 8 rows x 4 codes) is directly a vpdpbusd operand.
//
// Numerics (per row, per token; integer parts exact, float order fixed for every M and ISA):
//   Q4_K/Q5_K: S = sum_j sc_j * isum_j, M = sum_j m_j * bsum32_j
//              sum = fma(d*dK, float(S), sum); sum = fma(-(dmin*dK), float(M), sum)
//   Q6_K:      S = sum_G sc_G * (isum_G - 32 * bsum16_G);  sum = fma(d*dK, float(S), sum)
// with activations quantized to Q8_K exactly like llama.cpp's quantize_row_q8_K_ref.

#include "core/thread_pool.hpp"
#include "core/types.hpp"
#include "jit_x86/jit_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace winfer {

inline bool is_kquant(GGMLType t) {
    return t == GGMLType::Q4_K || t == GGMLType::Q5_K || t == GGMLType::Q6_K;
}

// Bytes of one packed 8-row x 256-column panel superblock.
size_t kq_panel_sb_bytes(GGMLType t);

// Raw GGUF block <-> packed panel (8 full rows). src/dst raw rows have raw_row_bytes stride.
void kq_pack_panel(const uint8_t* raw_rows, size_t raw_row_bytes, uint8_t* panel, size_t n_sb, GGMLType t);
void kq_unpack_panel(const uint8_t* panel, uint8_t* raw_rows, size_t raw_row_bytes, size_t n_sb, GGMLType t);

// Reference dequantization of raw GGUF rows.
void dequantize_row_kq_ref(const uint8_t* raw_row, float* y, size_t k, GGMLType t);

// Q8_K activations (llama.cpp quantize_row_q8_K_ref semantics) into act.kqs/kd/kbs16.
void prepare_q8k_activations(const float* x, size_t n_tokens, size_t k, Q8ActBatch& act, ComputePool* pool);

// Reference packed-panel GEMV for one token (defines the numerics the fast kernels reproduce bit-exactly).
void gemv_kq_rowpanel8_ref(const uint8_t* packed_w, const Q8ActBatch& act, size_t token,
                           float* out, size_t cols, size_t rows, GGMLType t);

// out[t * rows + r] for all Q8_K tokens. rows must be a multiple of 8. Uses jk.kq_tile JIT kernels
// (VNNI or AVX2 per jk.tier), or the scalar reference when JIT is unavailable.
void matmul_kq_packed(ComputePool& pool, const JitKernels& jk, const uint8_t* packed_w, const Q8ActBatch& act,
                      float* out, size_t cols, size_t rows, GGMLType t);

// Interleave Q8_K activations into NT-token tiles (idempotent for a given nt).
void ensure_kq_rl(ComputePool& pool, const Q8ActBatch& act, size_t nt);

// Build per-expert token-interleaved Q8_K batches from one shared quantized batch in ONE barrier.
// If tok_idx != nullptr, gathers src tokens tok_idx[0..n_tokens-1]; otherwise slices [src_off .. src_off+n_tokens).
struct KqGatherGroup {
    const int32_t* tok_idx = nullptr;
    size_t         src_off = 0;
    size_t         n_tokens = 0;
    Q8ActBatch*    dst = nullptr;
};
void gather_q8k_groups_rl(ComputePool& pool, const Q8ActBatch& src, size_t nt,
                          const KqGatherGroup* groups, size_t n_groups);

// Several K-quant matmuls (each with its own activations, shape and type) in ONE parallel dispatch over
// their concatenated panels; used for the routed experts of a MoE layer. Same kernels => same bits.
struct KqTarget {
    const uint8_t*    w;
    const Q8ActBatch* act;
    float*            out;
    size_t            cols, rows;
    GGMLType          type;
};
void matmul_kq_multi(ComputePool& pool, const JitKernels& jk, const KqTarget* targets, size_t n_targets);

} // namespace winfer
