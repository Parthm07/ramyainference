// ramyainference CUDA kernels (compiled to PTX by scripts/gen_cuda_ptx.py; the PTX is embedded in the binary and
// JIT-compiled by the installed NVIDIA driver for whatever GPU it finds). No CUDA headers are used, so NVRTC can
// compile this file stand-alone.
//
// Weight layout P_ROWPANEL8 / Q8_0 (see core/packed_format.cpp): rows are grouped in panels of 8 (the last panel
// may hold fewer "lanes"); within a panel, each 32-column K-block stores lanes x fp16 scales followed by
// lanes x 32 quants, each quant stored as (int8 ^ 0x80).
//
// All kernels compute Y[M, N] = X[M, K] * W[N, K]^T with row-major F32 X/Y.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// Byte offset of (row n, K-block kb) inside a P_ROWPANEL8 Q8_0 matrix. lanes = rows held by n's panel.
__device__ __forceinline__ u64 q8p8_block(u32 n, u32 kb, u32 n_kb, u32 N, u32* lane, u32* lanes) {
    const u32 p = n >> 3;
    const u32 full = N >> 3;
    *lane = n & 7u;
    *lanes = (p < full) ? 8u : (N & 7u);
    return (u64)p * (u64)n_kb * 8ull * 34ull + (u64)kb * (u64)(*lanes) * 34ull;
}

// ---------------------------------------------------------------------------------------------------------------
// Tiled GEMM for M >= 4: 64x64 output tile per 256-thread block, each thread 4x4, K step = one 32-col block.
// ---------------------------------------------------------------------------------------------------------------
#define TM 64
#define TN 64
#define TK 32

extern "C" __global__ void __launch_bounds__(256)
q8p8_gemm(const float* __restrict__ X, const u8* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    __shared__ float Xs[TK][TM + 4]; // k-major so the inner product reads contiguous m
    __shared__ float Ws[TK][TN + 4];
    const u32 tid = threadIdx.x;
    const u32 tx = tid & 15u, ty = tid >> 4;
    const u32 m0 = blockIdx.y * TM, n0 = blockIdx.x * TN;
    const u32 n_kb = K / 32u;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (u32 kb = 0; kb < n_kb; ++kb) {
        // X tile: 64 rows x 32 cols, 8 loads per thread, coalesced along k.
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const u32 idx = tid + 256u * r;
            const u32 mm = idx >> 5, kk = idx & 31u;
            const u32 gm = m0 + mm;
            Xs[kk][mm] = (gm < M) ? X[(u64)gm * K + (u64)kb * 32u + kk] : 0.0f;
        }
        // W tile: 64 rows x 32 quants, dequantized on load.
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const u32 idx = tid + 256u * r;
            const u32 nn = idx >> 5, kk = idx & 31u;
            const u32 gn = n0 + nn;
            float w = 0.0f;
            if (gn < N) {
                u32 lane, lanes;
                const u64 off = q8p8_block(gn, kb, n_kb, N, &lane, &lanes);
                const u8* blk = W + off;
                const u16 d = (u16)blk[lane * 2u] | ((u16)blk[lane * 2u + 1u] << 8);
                const signed char q = (signed char)(blk[lanes * 2u + lane * 32u + kk] ^ 0x80u);
                w = h2f(d) * (float)q;
            }
            Ws[kk][nn] = w;
        }
        __syncthreads();
#pragma unroll 8
        for (u32 kk = 0; kk < TK; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = Xs[kk][ty * 4u + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Ws[kk][tx * 4u + j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 gm = m0 + ty * 4u + i;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 gn = n0 + tx * 4u + j;
            if (gn < N) Y[(u64)gm * N + gn] = acc[i][j];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GEMV for small M (decode): one warp per 8-row panel, 4 warps per block. Lane = (row r = lane/4, segment seg =
// lane%4): per 32-col block each lane loads 8 quant bytes (the warp reads the panel's 256 contiguous bytes in one
// coalesced request) + its row's fp16 scale, and keeps up to 4 activation rows in flight. Quants are stored as
// q ^ 0x80 == byte - 128. Partial sums are reduced across the 4 segments of a row with shuffles.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float dot8(const u8* qb, const float* x) {
    const uint2 v = *reinterpret_cast<const uint2*>(qb);
    const float4 x0 = __ldg(reinterpret_cast<const float4*>(x));
    const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + 4));
    float s = (float)((int)(v.x & 0xFFu) - 128) * x0.x;
    s = fmaf((float)((int)((v.x >> 8) & 0xFFu) - 128), x0.y, s);
    s = fmaf((float)((int)((v.x >> 16) & 0xFFu) - 128), x0.z, s);
    s = fmaf((float)((int)(v.x >> 24) - 128), x0.w, s);
    s = fmaf((float)((int)(v.y & 0xFFu) - 128), x1.x, s);
    s = fmaf((float)((int)((v.y >> 8) & 0xFFu) - 128), x1.y, s);
    s = fmaf((float)((int)((v.y >> 16) & 0xFFu) - 128), x1.z, s);
    s = fmaf((float)((int)(v.y >> 24) - 128), x1.w, s);
    return s;
}

extern "C" __global__ void __launch_bounds__(128)
q8p8_gemv(const float* __restrict__ X, const u8* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    const u32 panel = blockIdx.x * 4u + (threadIdx.x >> 5);
    const u32 lane = threadIdx.x & 31u;
    const u32 n_panels = (N + 7u) >> 3;
    if (panel >= n_panels) return;
    const u32 n_kb = K >> 5;
    const u32 full = N >> 3;
    const u32 r = lane >> 2, seg = lane & 3u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (panel < full) {
        const u8* base = W + (u64)panel * n_kb * 272ull;
        const float* xs = X + seg * 8u;
#pragma unroll 4
        for (u32 kb = 0; kb < n_kb; ++kb) {
            const u8* blk = base + (u64)kb * 272ull;
            const float d = h2f(*reinterpret_cast<const u16*>(blk + r * 2u));
            const u8* qb = blk + 16u + r * 32u + seg * 8u;
            const u32 xo = kb * 32u;
#pragma unroll
            for (int m = 0; m < 4; ++m)
                if ((u32)m < M) acc[m] = fmaf(d, dot8(qb, xs + (u64)m * K + xo), acc[m]);
        }
    } else {
        // Partial last panel: lanes = N % 8 rows, unaligned layout -> byte loads.
        const u32 lanes = N & 7u;
        if (r < lanes) {
            const u8* base = W + (u64)full * n_kb * 272ull;
            for (u32 kb = 0; kb < n_kb; ++kb) {
                const u8* blk = base + (u64)kb * lanes * 34ull;
                const float d = h2f((u16)blk[r * 2u] | ((u16)blk[r * 2u + 1u] << 8));
                const u8* qb = blk + lanes * 2u + r * 32u + seg * 8u;
                for (int m = 0; m < 4; ++m) {
                    if ((u32)m >= M) break;
                    const float* x = X + (u64)m * K + kb * 32u + seg * 8u;
                    float sdot = 0.0f;
                    for (int i = 0; i < 8; ++i) sdot = fmaf((float)((int)qb[i] - 128), x[i], sdot);
                    acc[m] = fmaf(d, sdot, acc[m]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        const u32 n = panel * 8u + r;
        if (seg == 0 && (u32)m < M && n < N) Y[(u64)m * N + n] = v;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// F32 GEMM (Y = X * W^T, W row-major [N, K]); same tiling as q8p8_gemm, K need not be a multiple of 32.
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256)
f32_gemm(const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    __shared__ float Xs[TK][TM + 4];
    __shared__ float Ws[TK][TN + 4];
    const u32 tid = threadIdx.x;
    const u32 tx = tid & 15u, ty = tid >> 4;
    const u32 m0 = blockIdx.y * TM, n0 = blockIdx.x * TN;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (u32 k0 = 0; k0 < K; k0 += TK) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const u32 idx = tid + 256u * r;
            const u32 rr = idx >> 5, kk = idx & 31u;
            const u32 gk = k0 + kk;
            const u32 gm = m0 + rr, gn = n0 + rr;
            Xs[kk][rr] = (gm < M && gk < K) ? X[(u64)gm * K + gk] : 0.0f;
            Ws[kk][rr] = (gn < N && gk < K) ? W[(u64)gn * K + gk] : 0.0f;
        }
        __syncthreads();
#pragma unroll 8
        for (u32 kk = 0; kk < TK; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = Xs[kk][ty * 4u + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Ws[kk][tx * 4u + j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 gm = m0 + ty * 4u + i;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 gn = n0 + tx * 4u + j;
            if (gn < N) Y[(u64)gm * N + gn] = acc[i][j];
        }
    }
}
