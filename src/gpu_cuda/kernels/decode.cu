// Device-resident single-token decode kernels for dense Qwen3-style transformers (compiled to PTX by
// scripts/gen_cuda_ptx.py, no CUDA headers). Together with q8p8_gemv (matmul.cu) they run a whole decode step on
// the GPU: weights, KV cache and activations stay in VRAM; only the embedding row goes up and the logits come down.
//
// The token position is read from device memory (pos_p) instead of a kernel argument, so one captured CUDA graph
// replays every decode step unchanged.
//
// KV cache layout (same as the CPU engine, so ranges copy 1:1): [layer][kv_head][max_ctx][head_dim] of BF16.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Sum over the whole block (blockDim.x a multiple of 32, <= 1024). sh must hold 33 floats.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < nw) ? sh[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sh[32] = t;
    }
    __syncthreads();
    const float r = sh[32];
    __syncthreads(); // sh may be reused right after
    return r;
}

// Round-to-nearest-even F32 -> BF16, quiet NaNs (bit-identical to the CPU store_bf16_row_avx2).
__device__ __forceinline__ u16 f2bf(float f) {
    const u32 x = __float_as_uint(f);
    if ((x & 0x7fffffffu) > 0x7f800000u) return (u16)((x >> 16) | 0x40u);
    return (u16)((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float(((u32)h) << 16); }

// y = x / sqrt(mean(x^2) + eps) * w. One block.
extern "C" __global__ void __launch_bounds__(1024)
rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, u32 n, float eps) {
    const u32 tok = blockIdx.y; x += (u64)tok * n; y += (u64)tok * n;
    __shared__ float sh[33];
    float ss = 0.0f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    const float inv = 1.0f / sqrtf(block_sum(ss, sh) / (float)n + eps);
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * inv * w[i];
}

// hidden += r; y = rmsnorm(hidden) * w. One block.
extern "C" __global__ void __launch_bounds__(1024)
add_rmsnorm_f32(float* __restrict__ hidden, const float* __restrict__ r, const float* __restrict__ w,
                float* __restrict__ y, u32 n, float eps) {
    const u32 tok = blockIdx.y; hidden += (u64)tok * n; r += (u64)tok * n; y += (u64)tok * n;
    __shared__ float sh[33];
    float ss = 0.0f;
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
        const float h = hidden[i] + r[i];
        hidden[i] = h;
        ss = fmaf(h, h, ss);
    }
    const float inv = 1.0f / sqrtf(block_sum(ss, sh) / (float)n + eps);
    for (u32 i = threadIdx.x; i < n; i += blockDim.x) y[i] = hidden[i] * inv * w[i];
}

// Per-head Q/K RMSNorm + NeoX RoPE, K and V appended to the BF16 cache at position *pos_p.
// qkv = [q (n_head*hd) | k (n_kv*hd) | v (n_kv*hd)]. Grid: n_head + 2*n_kv blocks of hd/2 threads
// (blocks [0,n_head) = q heads, then k heads, then v heads). Thread i owns the rotary pair (i, i + hd/2).
extern "C" __global__ void __launch_bounds__(512)
qk_norm_rope_kv(float* __restrict__ qkv, const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                const float* __restrict__ inv_freq, const u32* __restrict__ pos_p, u16* __restrict__ k_cache,
                u16* __restrict__ v_cache, u32 n_head, u32 n_kv, u32 hd, u32 max_ctx, float eps) {
    __shared__ float sh[33];
    const u32 b = blockIdx.x, tok = blockIdx.y, i = threadIdx.x, half = hd >> 1;
    const u32 pos = *pos_p + tok;
    const u32 q_dim = n_head * hd, kv_dim = n_kv * hd;
    qkv += (u64)tok * (q_dim + 2u * kv_dim);
    if (b >= n_head + n_kv) { // V head: convert + append
        const u32 kh = b - n_head - n_kv;
        const float* v = qkv + q_dim + kv_dim + kh * hd;
        u16* dst = v_cache + ((u64)kh * max_ctx + pos) * hd;
        dst[i] = f2bf(v[i]);
        dst[i + half] = f2bf(v[i + half]);
        return;
    }
    const bool is_q = b < n_head;
    float* a = is_q ? (qkv + b * hd) : (qkv + q_dim + (b - n_head) * hd);
    const float* w = is_q ? q_norm : k_norm;
    float x0 = a[i], x1 = a[i + half];
    const float inv = 1.0f / sqrtf(block_sum(fmaf(x0, x0, x1 * x1), sh) / (float)hd + eps);
    x0 = x0 * inv * w[i];
    x1 = x1 * inv * w[i + half];
    float s, c;
    sincosf((float)pos * inv_freq[i], &s, &c);
    const float y0 = x0 * c - x1 * s;
    const float y1 = x0 * s + x1 * c;
    if (is_q) {
        a[i] = y0;
        a[i + half] = y1;
    } else {
        u16* dst = k_cache + ((u64)(b - n_head) * max_ctx + pos) * hd;
        dst[i] = f2bf(y0);
        dst[i + half] = f2bf(y1);
    }
}

// Single-query causal GQA attention over cache positions [0, *pos_p]. One 512-thread block per query head;
// each of the 16 warps streams every 16th position with an online softmax (lane owns D = hd/32 contiguous dims),
// then the warps' partial (max, sum, acc) are merged in shared memory.
#define ATTN_WARPS 16
template <int D>
__device__ __forceinline__ void attn_decode_impl(const float* __restrict__ q, const u16* __restrict__ k_cache,
                                                 const u16* __restrict__ v_cache, float* __restrict__ out,
                                                 const u32* __restrict__ pos_p, u32 n_head, u32 n_kv, u32 max_ctx,
                                                 float scale) {
    constexpr u32 hd = 32u * D;
    __shared__ float sm_m[ATTN_WARPS], sm_l[ATTN_WARPS];
    __shared__ float sm_acc[ATTN_WARPS][hd];
    const u32 h = blockIdx.x, tok = blockIdx.y, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const u32 kh = h / (n_head / n_kv);
    const u32 n_ctx = *pos_p + tok + 1u;
    q += (u64)tok * (n_head + 2u * n_kv) * hd;
    out += (u64)tok * n_head * hd;
    float qr[D], acc[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        qr[d] = q[h * hd + lane * D + d] * scale;
        acc[d] = 0.0f;
    }
    const u16* kb = k_cache + (u64)kh * max_ctx * hd + lane * D;
    const u16* vb = v_cache + (u64)kh * max_ctx * hd + lane * D;
    float m = NEG_INF, l = 0.0f;
    u32 p = warp;
    // Two positions per iteration so their K loads and shuffle reductions overlap.
    for (; p + ATTN_WARPS < n_ctx; p += 2 * ATTN_WARPS) {
        const u16* k0 = kb + (u64)p * hd;
        const u16* k1 = k0 + (u64)ATTN_WARPS * hd;
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            s0 = fmaf(qr[d], bf2f(k0[d]), s0);
            s1 = fmaf(qr[d], bf2f(k1[d]), s1);
        }
        s0 = warp_sum(s0);
        s1 = warp_sum(s1);
        const float mn = fmaxf(m, fmaxf(s0, s1));
        const float corr = __expf(m - mn), e0 = __expf(s0 - mn), e1 = __expf(s1 - mn);
        l = l * corr + e0 + e1;
        const u16* v0 = vb + (u64)p * hd;
        const u16* v1 = v0 + (u64)ATTN_WARPS * hd;
#pragma unroll
        for (int d = 0; d < D; ++d) acc[d] = fmaf(e1, bf2f(v1[d]), fmaf(e0, bf2f(v0[d]), acc[d] * corr));
        m = mn;
    }
    if (p < n_ctx) {
        const u16* k0 = kb + (u64)p * hd;
        float s0 = 0.0f;
#pragma unroll
        for (int d = 0; d < D; ++d) s0 = fmaf(qr[d], bf2f(k0[d]), s0);
        s0 = warp_sum(s0);
        const float mn = fmaxf(m, s0);
        const float corr = __expf(m - mn), e0 = __expf(s0 - mn);
        l = l * corr + e0;
        const u16* v0 = vb + (u64)p * hd;
#pragma unroll
        for (int d = 0; d < D; ++d) acc[d] = fmaf(e0, bf2f(v0[d]), acc[d] * corr);
        m = mn;
    }
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int d = 0; d < D; ++d) sm_acc[warp][lane * D + d] = acc[d];
    __syncthreads();
    for (u32 t = threadIdx.x; t < hd; t += blockDim.x) {
        float M = NEG_INF;
#pragma unroll
        for (int w = 0; w < ATTN_WARPS; ++w) M = fmaxf(M, sm_m[w]);
        float L = 0.0f, o = 0.0f;
#pragma unroll
        for (int w = 0; w < ATTN_WARPS; ++w) {
            if (sm_l[w] > 0.0f) {
                const float f = __expf(sm_m[w] - M);
                L = fmaf(sm_l[w], f, L);
                o = fmaf(sm_acc[w][t], f, o);
            }
        }
        out[h * hd + t] = o / L;
    }
}

extern "C" __global__ void __launch_bounds__(512)
attn_decode_hd64(const float* q, const u16* k, const u16* v, float* o, const u32* pos_p, u32 n_head, u32 n_kv,
                 u32 max_ctx, float scale) {
    attn_decode_impl<2>(q, k, v, o, pos_p, n_head, n_kv, max_ctx, scale);
}
extern "C" __global__ void __launch_bounds__(512)
attn_decode_hd128(const float* q, const u16* k, const u16* v, float* o, const u32* pos_p, u32 n_head, u32 n_kv,
                  u32 max_ctx, float scale) {
    attn_decode_impl<4>(q, k, v, o, pos_p, n_head, n_kv, max_ctx, scale);
}
extern "C" __global__ void __launch_bounds__(512)
attn_decode_hd256(const float* q, const u16* k, const u16* v, float* o, const u32* pos_p, u32 n_head, u32 n_kv,
                  u32 max_ctx, float scale) {
    attn_decode_impl<8>(q, k, v, o, pos_p, n_head, n_kv, max_ctx, scale);
}

// out[i] = silu(gu[i]) * gu[ff + i]  (gu = [gate | up] from one concatenated GEMV).
extern "C" __global__ void __launch_bounds__(256)
swiglu_f32(const float* __restrict__ gu, float* __restrict__ out, u32 ff) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    gu += (u64)tok * (2u * ff);
    out += (u64)tok * ff;
    if (i >= ff) return;
    const float g = gu[i];
    out[i] = g / (1.0f + expf(-g)) * gu[ff + i];
}
