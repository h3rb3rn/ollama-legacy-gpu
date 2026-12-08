// [maxwell-opt 023] Fused dequantize + FP32 GEMM for Q4_K / Q6_K on cc < 6.1 (Tesla M10/M60), prefill and MoE expert slices.
//
// Maxwell has no dp4a (emulated with four VMADs at 1/4 of the FMA rate), so the MMQ path (int8 x int8) is ALU bound, and the generic
// path (dequantize the whole matrix to F32 in global memory, then cuBLAS) pays ~8 bytes of extra traffic per weight. This kernel decodes the
// quants into F32 while loading each K tile into shared memory and runs register-blocked FMAs against the original F32 activations:
// no Q8_1 quantisation of the activations (more accurate than MMQ), no F32 copy of the weights. Same arithmetic class as the
// cuBLAS path (F32 weights x F32 activations, F32 accumulation); only the summation order differs.
//
// Opt-in: GGML_CUDA_KQ_GEMM=1 (min columns: GGML_CUDA_KQ_GEMM_MIN_NE11, default 8).
#pragma once

#include "common.cuh"
#include "mmid.cuh"

#include <cstdlib>

#define KQG_BK 32

static int ggml_cuda_kq_gemm_mode() {
    static const int v = [] { const char * s = getenv("GGML_CUDA_KQ_GEMM"); return s ? atoi(s) : 0; }();
    return v;
}
static int ggml_cuda_kq_gemm_min_ne11() {
    static const int v = [] { const char * s = getenv("GGML_CUDA_KQ_GEMM_MIN_NE11"); return s ? atoi(s) : 8; }();
    return v;
}

// raw bytes of 8 consecutive weights (k multiple of 8, within one 32-weight sub-block) of one row: loaded one K tile ahead, decoded after the barrier
struct kqg_raw { uint32_t a, b, c, d; uint32_t sc; uint32_t dm; };

template <ggml_type TYPE>
static __device__ __forceinline__ kqg_raw kqg_load8(const uint8_t * __restrict__ rowp, const int k) {
    kqg_raw r;
    if constexpr (TYPE == GGML_TYPE_Q4_K) {
        const block_q4_K * b = (const block_q4_K *) rowp + (k >> 8);
        const int j = k & 255, g = j >> 6, is = 2*g + ((j >> 5) & 1), l = j & 31;
        const uint2 q = *(const uint2 *) (b->qs + 32*g + l);
        r.a = q.x; r.b = q.y; r.c = 0; r.d = 0;
        const uint8_t * s = b->scales;
        r.sc = is < 4 ? ((uint32_t) s[is] | ((uint32_t) s[is + 4] << 8)) : ((uint32_t) s[is + 4] | ((uint32_t) s[is - 4] << 8) | ((uint32_t) s[is] << 16));
        r.dm = *(const uint32_t *) &b->dm;
    } else {
        const block_q6_K * b = (const block_q6_K *) rowp + (k >> 8);
        const int j = k & 255, h = j >> 7, rr = j & 127, qq = rr >> 5, l = rr & 31;
        const uint16_t * ql16 = (const uint16_t *) (b->ql + 64*h + l + 32*(qq & 1));
        const uint16_t * qh16 = (const uint16_t *) (b->qh + 32*h + l);
        r.a = (uint32_t) ql16[0] | ((uint32_t) ql16[1] << 16); r.b = (uint32_t) ql16[2] | ((uint32_t) ql16[3] << 16);
        r.c = (uint32_t) qh16[0] | ((uint32_t) qh16[1] << 16); r.d = (uint32_t) qh16[2] | ((uint32_t) qh16[3] << 16);
        r.sc = (uint32_t) (int) b->scales[8*h + (l >> 4) + 2*qq];
        r.dm = (uint32_t) __half_as_ushort(b->d);
    }
    return r;
}

template <ggml_type TYPE>
static __device__ __forceinline__ void kqg_dec8(const kqg_raw & r, const int k, float * __restrict__ wv) {
    if constexpr (TYPE == GGML_TYPE_Q4_K) {
        const int j = k & 255, g = j >> 6, hi = (j >> 5) & 1, is = 2*g + hi;
        uint32_t sc, m;
        if (is < 4) { sc = r.sc & 63; m = (r.sc >> 8) & 63; }
        else        { const uint32_t s4 = r.sc & 0xFF, sm4 = (r.sc >> 8) & 0xFF, s0 = (r.sc >> 16) & 0xFF;
                      sc = (s4 & 0xF) | ((sm4 >> 6) << 4); m = (s4 >> 4) | ((s0 >> 6) << 4); }
        const float2 dm = __half22float2(*(const half2 *) &r.dm);
        const float d1 = dm.x * (float) sc, m1 = dm.y * (float) m;
        const uint32_t w0 = hi ? (r.a >> 4) & 0x0F0F0F0F : r.a & 0x0F0F0F0F;
        const uint32_t w1 = hi ? (r.b >> 4) & 0x0F0F0F0F : r.b & 0x0F0F0F0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // byte -> float through the 2^23 magic number (PRMT + FADD instead of the quarter-rate I2F)
            const float f0 = __uint_as_float(__byte_perm(w0, 0x4B000000u, 0x7440 + i)) - 8388608.0f;
            const float f1 = __uint_as_float(__byte_perm(w1, 0x4B000000u, 0x7440 + i)) - 8388608.0f;
            wv[i]     = fmaf(d1, f0, -m1);
            wv[4 + i] = fmaf(d1, f1, -m1);
        }
    } else {
        const int j = k & 255, rr = j & 127, qq = rr >> 5;
        const int sh = 2*qq, nsh = (qq >> 1) * 4;
        const float d = __half2float(__ushort_as_half((unsigned short) r.dm)) * (float) (int) r.sc;
        const uint32_t p0 = ((r.a >> nsh) & 0x0F0F0F0Fu) | (((r.c >> sh) & 0x03030303u) << 4);
        const uint32_t p1 = ((r.b >> nsh) & 0x0F0F0F0Fu) | (((r.d >> sh) & 0x03030303u) << 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wv[i]     = d * (__uint_as_float(__byte_perm(p0, 0x4B000000u, 0x7440 + i)) - 8388640.0f);
            wv[4 + i] = d * (__uint_as_float(__byte_perm(p1, 0x4B000000u, 0x7440 + i)) - 8388640.0f);
        }
    }
}

// Tile BM x BN, 256 threads, each thread TM x 4 outputs. BN in {16, 32, 64}; BM = 64 for BN = 64 else 128.
template <ggml_type TYPE, int BN, bool GROUPED>
__global__ void __launch_bounds__(256) kqg_gemm(
        const char * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
        const int rows, const int K, int ncols, const size_t row_bytes, const int64_t x_stride, const int64_t y_stride,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tiles, const int32_t * __restrict__ ids_src1, const int32_t * __restrict__ ids_dst,
        const size_t expert_bytes) {
    constexpr int BM  = BN == 64 ? 64 : (BN == 32 ? 128 : 256);
    constexpr int TN  = BN == 16 ? 2 : 4;
    constexpr int NTX = BN / TN;
    constexpr int NTY = 256 / NTX;
    constexpr int TM  = BM / NTY;
    constexpr int WR  = BM / 64;                 // weight rows loaded per thread
    __shared__ __align__(16) float Ws[KQG_BK][BM + 4];
    __shared__ __align__(16) float Xs[KQG_BK][BN + 4];

    const int t = threadIdx.x;
    const int tx = t % NTX, ty = t / NTX;
    const int ld_row = t & 63, ld_k = (t >> 6) * 8;   // 32 consecutive lanes -> 32 consecutive rows/columns: conflict-free tile stores
    const int row_base = blockIdx.x * BM;
    int col_base = blockIdx.y * BN;
    int col_low = 0;
    if constexpr (GROUPED) {
        const ggml_cuda_mm_id_tile_spec ts = tiles[blockIdx.y];
        if (ts.col_low == ts.col_high) {
            return;
        }
        w += (size_t) ts.expert * expert_bytes;
        col_low  = ts.col_low;
        col_base = 0;
        ncols    = ts.col_high - ts.col_low;
    }

    const uint8_t * wp[WR]; bool wok[WR];
#pragma unroll
    for (int i = 0; i < WR; ++i) {
        const int wrow = row_base + ld_row + 64*i;
        wok[i] = wrow < rows;
        wp[i]  = (const uint8_t *) w + (size_t) (wok[i] ? wrow : 0) * row_bytes;
    }
    const bool xld = ld_row < BN;
    const int  xcol = col_base + ld_row;
    const bool xok = xld && xcol < ncols;
    const float * xp;
    if constexpr (GROUPED) {
        xp = x + (size_t) (xok ? ids_src1[col_low + xcol] : 0) * x_stride;
    } else {
        xp = x + (size_t) (xok ? xcol : 0) * x_stride;
    }

    float acc[TM][TN];
#pragma unroll
    for (int r = 0; r < TM; ++r) {
#pragma unroll
        for (int c = 0; c < TN; ++c) { acc[r][c] = 0.0f; }
    }

    // register prefetch of the next K tile (raw quants + activations) overlaps its global-memory latency with the FMAs of the current tile
    kqg_raw raw[WR];
    float4 xv0 = make_float4(0.f, 0.f, 0.f, 0.f), xv1 = xv0;
#pragma unroll
    for (int i = 0; i < WR; ++i) {
        if (wok[i]) { raw[i] = kqg_load8<TYPE>(wp[i], ld_k); } else { raw[i].a = raw[i].b = raw[i].c = raw[i].d = raw[i].sc = raw[i].dm = 0; }
    }
    if (xok) {
        xv0 = __ldg((const float4 *) (xp + ld_k));
        xv1 = __ldg((const float4 *) (xp + ld_k) + 1);
    }
    for (int k0 = 0; k0 < K; k0 += KQG_BK) {
        float wv[WR][8];
#pragma unroll
        for (int i = 0; i < WR; ++i) {
            if (wok[i]) { kqg_dec8<TYPE>(raw[i], k0 + ld_k, wv[i]); }
            else {
#pragma unroll
                for (int e = 0; e < 8; ++e) { wv[i][e] = 0.0f; }
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < WR; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { Ws[ld_k + e][ld_row + 64*i] = wv[i][e]; }
        }
        if (xld) {
            Xs[ld_k + 0][ld_row] = xv0.x; Xs[ld_k + 1][ld_row] = xv0.y; Xs[ld_k + 2][ld_row] = xv0.z; Xs[ld_k + 3][ld_row] = xv0.w;
            Xs[ld_k + 4][ld_row] = xv1.x; Xs[ld_k + 5][ld_row] = xv1.y; Xs[ld_k + 6][ld_row] = xv1.z; Xs[ld_k + 7][ld_row] = xv1.w;
        }
        __syncthreads();
        if (k0 + KQG_BK < K) {
#pragma unroll
            for (int i = 0; i < WR; ++i) {
                if (wok[i]) { raw[i] = kqg_load8<TYPE>(wp[i], k0 + KQG_BK + ld_k); }
            }
            if (xok) {
                xv0 = __ldg((const float4 *) (xp + k0 + KQG_BK + ld_k));
                xv1 = __ldg((const float4 *) (xp + k0 + KQG_BK + ld_k) + 1);
            }
        }
#pragma unroll
        for (int k = 0; k < KQG_BK; ++k) {
            float av[TM];
            if constexpr (TM % 4 == 0) {
#pragma unroll
                for (int r = 0; r < TM; r += 4) { const float4 a4 = *(const float4 *) &Ws[k][ty*TM + r]; av[r] = a4.x; av[r+1] = a4.y; av[r+2] = a4.z; av[r+3] = a4.w; }
            } else if constexpr (TM == 2) {
                const float2 a2 = *(const float2 *) &Ws[k][ty*TM]; av[0] = a2.x; av[1] = a2.y;
            } else {
                av[0] = Ws[k][ty*TM];
            }
            float bv[TN];
            if constexpr (TN == 4) { const float4 b = *(const float4 *) &Xs[k][tx*4]; bv[0] = b.x; bv[1] = b.y; bv[2] = b.z; bv[3] = b.w; }
            else                   { const float2 b = *(const float2 *) &Xs[k][tx*2]; bv[0] = b.x; bv[1] = b.y; }
#pragma unroll
            for (int r = 0; r < TM; ++r) {
#pragma unroll
                for (int c = 0; c < TN; ++c) { acc[r][c] = fmaf(av[r], bv[c], acc[r][c]); }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < TN; ++c) {
        const int col = col_base + tx*TN + c;
        if (col >= ncols) { continue; }
#pragma unroll
        for (int r = 0; r < TM; ++r) {
            const int row = row_base + ty*TM + r;
            if (row < rows) {
                if constexpr (GROUPED) { y[(size_t) ids_dst[col_low + col]*y_stride + row] = acc[r][c]; }
                else                   { y[(size_t) col*y_stride + row] = acc[r][c]; }
            }
        }
    }
}

// dense or per-expert slice: src0 (rows x K quantised, contiguous rows), src1 F32 (K x ncols), dst F32 (rows x ncols)
static bool ggml_cuda_kq_gemm_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (ggml_cuda_kq_gemm_mode() <= 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc >= GGML_CUDA_CC_DP4A || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q6_K)) {
        return false;
    }
    const int64_t ncols = src1->ne[1];
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ncols < ggml_cuda_kq_gemm_min_ne11() ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || src0->ne[0] % 256 != 0 ||
        !ggml_is_contiguous_rows(src0) || src1->nb[0] != sizeof(float) || src1->nb[1] % (4*sizeof(float)) != 0 ||
        ((uintptr_t) src1->data & 15) != 0 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    const int rows = (int) src0->ne[0 + 1], K = (int) src0->ne[0];
    const int64_t xs = src1->nb[1] / sizeof(float), ys = dst->nb[1] / sizeof(float);
    cudaStream_t stream = ctx.stream();
#define KQG_LAUNCH(T, BNV) { constexpr int BMV = (BNV) == 64 ? 64 : ((BNV) == 32 ? 128 : 256); \
        const dim3 grid((rows + BMV - 1)/BMV, ((int) ncols + (BNV) - 1)/(BNV)); \
        kqg_gemm<T, BNV, false><<<grid, 256, 0, stream>>>((const char *) src0->data, (const float *) src1->data, (float *) dst->data, rows, K, (int) ncols, src0->nb[1], xs, ys, nullptr, nullptr, nullptr, 0); }
    const int bn = ncols <= 16 ? 16 : (ncols <= 32 ? 32 : 64);
    if (src0->type == GGML_TYPE_Q4_K) {
        if (bn == 16) KQG_LAUNCH(GGML_TYPE_Q4_K, 16) else if (bn == 32) KQG_LAUNCH(GGML_TYPE_Q4_K, 32) else KQG_LAUNCH(GGML_TYPE_Q4_K, 64)
    } else {
        if (bn == 16) KQG_LAUNCH(GGML_TYPE_Q6_K, 16) else if (bn == 32) KQG_LAUNCH(GGML_TYPE_Q6_K, 32) else KQG_LAUNCH(GGML_TYPE_Q6_K, 64)
    }
#undef KQG_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// MUL_MAT_ID: all experts in one launch (tiles from the shared ids helper), activations gathered through ids_src1, results scattered through ids_dst.
static bool ggml_cuda_kq_gemm_mmid_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    if (ggml_cuda_kq_gemm_mode() <= 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc >= GGML_CUDA_CC_DP4A || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q6_K) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1];
    const int64_t n_used = ids->ne[0], n_rows = ne12 * n_used, n_exp = src0->ne[2];
    if (ne13 != 1 || src0->ne[3] != 1 || ne10 % 256 != 0 || ne1 != n_used || src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 ||
        ((uintptr_t) src1->data & 15) != 0 || dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0 || dst->nb[2] != n_used*dst->nb[1] ||
        src1->nb[2] % src1->nb[1] != 0 || ids->nb[0] != sizeof(int32_t) || n_rows < ggml_cuda_kq_gemm_min_ne11() ) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const double avg = (double) n_rows / (double) n_exp;
    static const int bn_env = [] { const char * e = getenv("GGML_CUDA_KQ_GEMM_BN"); return e ? atoi(e) : 0; }();
    const int bn = bn_env ? bn_env : (avg <= 12.0 ? 16 : (avg <= 24.0 ? 32 : 64));
    const int ntj = (int) ((n_rows + bn - 1) / bn + n_exp);
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_rows + bn);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
        (int) n_exp, (int) ne12, (int) n_used, (int) ne11, bn, (int) (ids->nb[1] / sizeof(int32_t)), (int) (src1->nb[2] / src1->nb[1]), false, stream);
    CUDA_CHECK(cudaGetLastError());
    const int rows = (int) src0->ne[1], K = (int) src0->ne[0];
    const int64_t xs = src1->nb[1] / sizeof(float), ys = dst->nb[1] / sizeof(float);
#define KQG_LAUNCH_ID(T, BNV) { constexpr int BMV = (BNV) == 64 ? 64 : ((BNV) == 32 ? 128 : 256); \
        const dim3 grid((rows + BMV - 1)/BMV, ntj); \
        kqg_gemm<T, BNV, true><<<grid, 256, 0, stream>>>((const char *) src0->data, (const float *) src1->data, (float *) dst->data, rows, K, 0, src0->nb[1], xs, ys, \
            tile_spec.get(), ids_src1.get(), ids_dst.get(), src0->nb[2]); }
    if (src0->type == GGML_TYPE_Q4_K) {
        if (bn == 16) KQG_LAUNCH_ID(GGML_TYPE_Q4_K, 16) else if (bn == 32) KQG_LAUNCH_ID(GGML_TYPE_Q4_K, 32) else KQG_LAUNCH_ID(GGML_TYPE_Q4_K, 64)
    } else {
        if (bn == 16) KQG_LAUNCH_ID(GGML_TYPE_Q6_K, 16) else if (bn == 32) KQG_LAUNCH_ID(GGML_TYPE_Q6_K, 32) else KQG_LAUNCH_ID(GGML_TYPE_Q6_K, 64)
    }
#undef KQG_LAUNCH_ID
    CUDA_CHECK(cudaGetLastError());
    return true;
}
