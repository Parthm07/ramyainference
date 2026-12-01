#pragma once

#include "core/types.hpp"
#include "core/thread_pool.hpp"
#include "jit_x86/jit_kernels.hpp"
#include <cstddef>
#include <cstdint>

namespace winfer {

// 256-entry UE4M3 half-scale LUT matching ggml_ue4m3_to_fp32().
const float* nvfp4_ue4m3_half_lut();

// Reference dequantization of one raw NVFP4 row (k must be a multiple of 64).
void dequantize_row_nvfp4_ref(const uint8_t* raw_row, float* y, size_t k);

// Reference NVFP4 GEMV over P_ROWPANEL8-packed weights with Q8_0 activations (rows may be any multiple >= 1).
void gemv_nvfp4_rowpanel8_ref(const uint8_t* packed_w, const Q8ActBatch& act, size_t token,
                              float* out, size_t cols, size_t rows);

// out[t * rows + r] for all Q8_0 tokens in act. cols % 64 == 0.
void matmul_nvfp4_packed(ComputePool& pool, const JitKernels& jk, const uint8_t* packed_w,
                         const Q8ActBatch& act, float* out, size_t cols, size_t rows,
                         bool direct_rl = false);

struct Nvfp4Target {
    const uint8_t*    w = nullptr;
    const Q8ActBatch* act = nullptr;
    float*            out = nullptr;
    size_t            cols = 0;
    size_t            rows = 0;
    bool              direct_rl = false;
};
void matmul_nvfp4_multi(ComputePool& pool, const JitKernels& jk, const Nvfp4Target* targets, size_t n_targets);

} // namespace winfer
