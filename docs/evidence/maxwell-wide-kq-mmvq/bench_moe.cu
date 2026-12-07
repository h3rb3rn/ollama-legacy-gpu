// Microbenchmark: MoE expert matvec (Q4_K, ncols=1, ids path, fused gate+up) on Maxwell.
// K0 = replica of ggml mul_mat_vec_q (generic geometry), K1.. = candidate kernels. All use ggml's own vec_dot for K0.
#include "common.cuh"
#include "vecdotq.cuh"
#include <cstdio>
#include <vector>
#include <cstdlib>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

static __device__ __forceinline__ float silu1(float x) { return x / (1.0f + expf(-x)); }
constexpr int ROWS = 512, K = 2048, NEXP = 256, NUSED = 8;
constexpr int BPR = K / QK_K;                // super-blocks per row = 8
constexpr size_t ROWBYTES = BPR * sizeof(block_q4_K);   // 1152

// ---- K0: replica of mul_mat_vec_q<Q4_K, 1, fusion> : nwarps=4, RPB rows per block, shared-mem reduction
template <int RPB, bool GATE>
__launch_bounds__(128, 1)
static __global__ void k0(const block_q4_K * up, const block_q4_K * gate, const block_q8_1 * y, const int32_t * ids, float * dst, int nrows = ROWS) {
    constexpr int qi = QI4_K, vdr = VDR_Q4_K_Q8_1_MMVQ, qk = QK_K, warp_size = 32, nwarps = 4;
    constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;
    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = RPB * blockIdx.x;
    const int e = ids ? ids[blockIdx.y] : 0;
    float tmp[RPB] = {0}, tmpg[RPB] = {0};
    const size_t kbx_offset = (size_t) e * nrows * BPR + (size_t) row0 * BPR;
    for (int kbx = tid / (qi / vdr); kbx < BPR; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
        for (int i = 0; i < RPB; ++i) {
            tmp[i] += vec_dot_q4_K_q8_1(up, &y[kby], (int)(kbx_offset + i * BPR + kbx), kqs);
            if (GATE) tmpg[i] += vec_dot_q4_K_q8_1(gate, &y[kby], (int)(kbx_offset + i * BPR + kbx), kqs);
        }
    }
    __shared__ float sh[3][RPB][32], shg[3][RPB][32];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) { sh[threadIdx.y - 1][i][threadIdx.x] = tmp[i]; if (GATE) shg[threadIdx.y - 1][i][threadIdx.x] = tmpg[i]; }
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < RPB; ++i) {
#pragma unroll
        for (int l = 0; l < 3; ++l) { tmp[i] += sh[l][i][threadIdx.x]; if (GATE) tmpg[i] += shg[l][i][threadIdx.x]; }
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
        if (GATE) tmpg[i] = warp_reduce_sum<32>(tmpg[i]);
    }
    if (threadIdx.x < RPB) {
        float r = tmp[threadIdx.x];
        if (GATE) r *= silu1(tmpg[threadIdx.x]);
        dst[blockIdx.y * nrows + row0 + threadIdx.x] = r;
    }
}

// ---- Experiment kernels: same memory pattern, no math (bandwidth/latency ceiling of the access pattern)
// X1: each thread loads the same 2x4B (+scales 3x2B) as vec_dot, sums raw ints, no dp4a
template <int RPB>
__launch_bounds__(128, 1)
static __global__ void x1(const block_q4_K * up, const block_q4_K * gate, const block_q8_1 * y, const int32_t * ids, float * dst) {
    const int tid = 32 * threadIdx.y + threadIdx.x;
    const int row0 = RPB * blockIdx.x;
    const int e = ids[blockIdx.y];
    const int kbx = tid / 16, kqs = 2 * (tid % 16);
    const int bq8 = 2 * ((kqs / 2) / 4);
    float acc[RPB] = {0};
#pragma unroll
    for (int i = 0; i < RPB; ++i) {
        const block_q4_K * b = up + (size_t) e * ROWS * BPR + (size_t)(row0 + i) * BPR + kbx;
        const int * q4 = (const int *)(b->qs + 16 * bq8 + 4 * ((kqs / 2) % 4));
        int a = q4[0] ^ q4[4];
        acc[i] += (float) a + (float) ((const uint16_t *) b->scales)[1];
    }
    __shared__ float sh[4][RPB];
    float v[RPB];
#pragma unroll
    for (int i = 0; i < RPB; ++i) { v[i] = warp_reduce_sum<32>(acc[i]); }
    if (threadIdx.x == 0) for (int i = 0; i < RPB; ++i) sh[threadIdx.y][i] = v[i];
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < RPB) dst[blockIdx.y * ROWS + row0 + threadIdx.x] = sh[0][threadIdx.x] + sh[1][threadIdx.x] + sh[2][threadIdx.x] + sh[3][threadIdx.x];
    (void) gate; (void) y;
}


// ---- V: wide-load kernel. One lane = one 32-byte qs group (64 weights) of one super-block; a warp covers one row (32 lanes = 8 sb x 4 groups).
// MODE 0: dp4a (VMAD emulation) on staged int8 activations; MODE 1: FP32 FMA with nibbles as denormal floats (exact integer arithmetic scaled by 2^-149);
// MODE 2: loads only (integer xor) - ceiling of this access pattern.
template <int MODE, int R, bool GATE>
__launch_bounds__(128, 4)
static __global__ void kv(const block_q4_K * up, const block_q4_K * gate, const block_q8_1 * y, const int32_t * ids, float * dst, int nrows = ROWS) {
    __shared__ int   ysi[2048 / 4];     // int8 activations as ints (MODE 0/2)
    __shared__ float ysf[MODE == 1 ? 2048 : 1];
    __shared__ float yd[64];
    __shared__ int   ysum[64];
    const int tid = threadIdx.x;
    // stage activations
    for (int b = tid; b < 64; b += 128) {
        const block_q8_1 & q = y[b];
        int s = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int v = ((const int *) q.qs)[j];
            if (MODE != 1) ysi[b * 8 + j] = v;
            else {
#pragma unroll
                for (int k = 0; k < 4; ++k) ysf[b * 32 + j * 4 + k] = (float)(int8_t)(v >> (8 * k));
            }
            s = ggml_cuda_dp4a(0x01010101, v, s);
        }
        ysum[b] = s;
        yd[b] = __low2float(q.ds);
    }
    __syncthreads();
    const int lane = tid & 31, warp = tid >> 5;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int e = ids ? ids[blockIdx.y] : 0;
    const int sb = lane >> 2, g = lane & 3;
    const int blk = sb * 8 + 2 * g;           // q8_1 block of the low nibbles; blk+1 = high nibbles
    const float d8lo = yd[blk], d8hi = yd[blk + 1];
    const int sumlo = ysum[blk], sumhi = ysum[blk + 1];
    float acc[R], accg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) { acc[r] = 0.f; accg[r] = 0.f; }
#pragma unroll
    for (int t = 0; t < (GATE ? 2 : 1); ++t) {
        const block_q4_K * W = t == 0 ? up : gate;
        uint4 hdr[R], qa[R], qb[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q4_K * b = W + (size_t) e * nrows * BPR + (size_t)(row0 + r) * BPR + sb;
            hdr[r] = __ldg((const uint4 *) b);
            qa[r]  = __ldg((const uint4 *) (b->qs + 32 * g));
            qb[r]  = __ldg((const uint4 *) (b->qs + 32 * g + 16));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t a = hdr[r].y, bb = hdr[r].z, c = hdr[r].w;
            const int k = (g & 1) * 2;
            uint32_t sc0, sc1, m0, m1;
            if (g < 2) {
                sc0 = (a >> (8 * k)) & 63;  sc1 = (a >> (8 * k + 8)) & 63;
                m0  = (bb >> (8 * k)) & 63; m1  = (bb >> (8 * k + 8)) & 63;
            } else {
                const uint32_t c0 = (c >> (8 * k)) & 0xFF, c1 = (c >> (8 * k + 8)) & 0xFF;
                const uint32_t a0 = (a >> (8 * k)) & 0xFF, a1 = (a >> (8 * k + 8)) & 0xFF;
                const uint32_t b0 = (bb >> (8 * k)) & 0xFF, b1 = (bb >> (8 * k + 8)) & 0xFF;
                sc0 = (c0 & 0xF) | ((a0 >> 6) << 4);  m0 = (c0 >> 4) | ((b0 >> 6) << 4);
                sc1 = (c1 & 0xF) | ((a1 >> 6) << 4);  m1 = (c1 >> 4) | ((b1 >> 6) << 4);
            }
            const uint32_t w[8] = { qa[r].x, qa[r].y, qa[r].z, qa[r].w, qb[r].x, qb[r].y, qb[r].z, qb[r].w };
            int dotlo, dothi;
            if (MODE == 0) {
                int dl = 0, dh = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dl = ggml_cuda_dp4a(w[j] & 0x0F0F0F0F, ysi[blk * 8 + j], dl);
                    dh = ggml_cuda_dp4a((w[j] >> 4) & 0x0F0F0F0F, ysi[(blk + 1) * 8 + j], dh);
                }
                dotlo = dl; dothi = dh;
            } else if (MODE == 1) {
                float l0 = 0, l1 = 0, l2 = 0, l3 = 0, h0 = 0, h1 = 0, h2 = 0, h3 = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t lo = w[j] & 0x0F0F0F0F, hi = (w[j] >> 4) & 0x0F0F0F0F;
                    const float4 yl = *(const float4 *) &ysf[blk * 32 + 4 * j];
                    const float4 yh = *(const float4 *) &ysf[(blk + 1) * 32 + 4 * j];
                    l0 = fmaf(yl.x, __int_as_float(__byte_perm(lo, 0, 0x4440)), l0);
                    l1 = fmaf(yl.y, __int_as_float(__byte_perm(lo, 0, 0x4441)), l1);
                    l2 = fmaf(yl.z, __int_as_float(__byte_perm(lo, 0, 0x4442)), l2);
                    l3 = fmaf(yl.w, __int_as_float(__byte_perm(lo, 0, 0x4443)), l3);
                    h0 = fmaf(yh.x, __int_as_float(__byte_perm(hi, 0, 0x4440)), h0);
                    h1 = fmaf(yh.y, __int_as_float(__byte_perm(hi, 0, 0x4441)), h1);
                    h2 = fmaf(yh.z, __int_as_float(__byte_perm(hi, 0, 0x4442)), h2);
                    h3 = fmaf(yh.w, __int_as_float(__byte_perm(hi, 0, 0x4443)), h3);
                }
                // the sums are exact integers scaled by 2^-149 (denormals): bit pattern = sign-magnitude integer
                auto cv = [](float f) { const int b = __float_as_int(f); const int m = b & 0x7fffffff; return b < 0 ? -m : m; };
                dotlo = cv(l0) + cv(l1) + cv(l2) + cv(l3);
                dothi = cv(h0) + cv(h1) + cv(h2) + cv(h3);
            } else {
                int dl = 0, dh = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) { dl += (w[j] & 0x0F0F0F0F) ^ ysi[blk * 8 + j]; dh += ((w[j] >> 4) & 0x0F0F0F0F) ^ ysi[(blk + 1) * 8 + j]; }
                dotlo = dl; dothi = dh;
            }
            const float2 dm = __half22float2(*(const half2 *) &hdr[r].x);
            const float sd = d8lo * (dotlo * (int) sc0) + d8hi * (dothi * (int) sc1);
            const float sm = d8lo * (sumlo * (int) m0) + d8hi * (sumhi * (int) m1);
            const float res = dm.x * sd - dm.y * sm;
            if (t == 0) acc[r] += res; else accg[r] += res;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = warp_reduce_sum<32>(acc[r]);
        if (GATE) { const float vg = warp_reduce_sum<32>(accg[r]); v *= silu1(vg); }
        if (lane == 0) dst[blockIdx.y * nrows + row0 + r] = v;
    }
}

template <typename F>
float timeit(F f, int iters = 200) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 10; ++i) f(i);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) f(i);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    return ms * 1000.f / iters;
}

int main() {
    size_t wbytes = (size_t) NEXP * ROWS * ROWBYTES;
    block_q4_K * up, * gate; block_q8_1 * y; int32_t * ids; float * dst, * dst2;
    CK(cudaMalloc(&up, wbytes)); CK(cudaMalloc(&gate, wbytes));
    CK(cudaMalloc(&y, K / QK8_1 * sizeof(block_q8_1))); CK(cudaMalloc(&ids, 64 * NUSED * 4));
    CK(cudaMalloc(&dst, NUSED * ROWS * 4)); CK(cudaMalloc(&dst2, NUSED * ROWS * 4));
    // deterministic pseudo-random fill
    std::vector<uint8_t> h(wbytes);
    srand(1); for (size_t i = 0; i < wbytes; ++i) h[i] = rand();
    // keep half2 dm sane: set d/dmin to small finite values
    for (size_t b = 0; b < wbytes / sizeof(block_q4_K); ++b) { half2 dm = __floats2half2_rn(0.01f, 0.02f); memcpy(&h[b * sizeof(block_q4_K)], &dm, 4); }
    CK(cudaMemcpy(up, h.data(), wbytes, cudaMemcpyHostToDevice));
    for (size_t i = 0; i < wbytes; ++i) h[i] = rand();
    for (size_t b = 0; b < wbytes / sizeof(block_q4_K); ++b) { half2 dm = __floats2half2_rn(0.015f, 0.01f); memcpy(&h[b * sizeof(block_q4_K)], &dm, 4); }
    CK(cudaMemcpy(gate, h.data(), wbytes, cudaMemcpyHostToDevice));
    std::vector<block_q8_1> hy(K / QK8_1);
    for (auto & b : hy) { b.ds = __floats2half2_rn(0.02f, 0.1f); for (int i = 0; i < 32; ++i) b.qs[i] = (int8_t)(rand() % 255 - 127); }
    CK(cudaMemcpy(y, hy.data(), hy.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
    std::vector<int32_t> hid(64 * NUSED);
    for (auto & v : hid) v = rand() % NEXP;
    CK(cudaMemcpy(ids, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice));

    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    printf("device %s  sm_%d%d  mem clock %d kHz bus %d bit -> peak %.1f GB/s\n", p.name, p.major, p.minor, p.memoryClockRate, p.memoryBusWidth, 2.0 * p.memoryClockRate * 1e3 * (p.memoryBusWidth / 8) / 1e9);
    const double bytes_gate = 2.0 * NUSED * ROWS * ROWBYTES, bytes_up = 1.0 * NUSED * ROWS * ROWBYTES;
    auto rep = [&](const char * n, float us, double bytes) { printf("%-34s %8.1f us  %7.1f GB/s\n", n, us, bytes / us * 1e-3); };

    rep("K0 rpb=1 up only", timeit([&](int i){ k0<1,false><<<dim3(ROWS, NUSED), dim3(32, 4)>>>(up, gate, y, ids + (i % 64) * NUSED % (64*NUSED - NUSED), dst); }), bytes_up);
    rep("K0 rpb=2 up only", timeit([&](int i){ k0<2,false><<<dim3(ROWS/2, NUSED), dim3(32, 4)>>>(up, gate, y, ids + (i % 63) * NUSED, dst); }), bytes_up);
    rep("K0 rpb=1 up+gate (swiglu)", timeit([&](int i){ k0<1,true><<<dim3(ROWS, NUSED), dim3(32, 4)>>>(up, gate, y, ids + (i % 63) * NUSED, dst); }), bytes_gate);
    rep("K0 rpb=2 up+gate (swiglu)", timeit([&](int i){ k0<2,true><<<dim3(ROWS/2, NUSED), dim3(32, 4)>>>(up, gate, y, ids + (i % 63) * NUSED, dst); }), bytes_gate);
    rep("X1 rpb=1 loads only (no dp4a)", timeit([&](int i){ x1<1><<<dim3(ROWS, NUSED), dim3(32, 4)>>>(up, gate, y, ids + (i % 63) * NUSED, dst); }), bytes_up);
    rep("X1 rpb=2 loads only (no dp4a)", timeit([&](int i){ x1<2><<<dim3(ROWS/2, NUSED), dim3(32, 4)>>>(up, gate, y, ids + (i % 63) * NUSED, dst); }), bytes_up);

    // ---- candidates
    auto cmp = [&](const char * n, float * ref, float * cand) {
        std::vector<float> a(NUSED * ROWS), b(NUSED * ROWS);
        CK(cudaMemcpy(a.data(), ref, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), cand, b.size() * 4, cudaMemcpyDeviceToHost));
        double md = 0, mr = 0; for (size_t i = 0; i < a.size(); ++i) { md = fmax(md, fabs(a[i] - b[i])); mr = fmax(mr, fabs(a[i])); }
        printf("   check %-22s max|diff| %.3e  max|ref| %.3e  rel %.2e\n", n, md, mr, md / (mr + 1e-30));
    };
    const int32_t * id0 = ids;
    k0<2,true><<<dim3(ROWS/2, NUSED), dim3(32, 4)>>>(up, gate, y, id0, dst);
    k0<2,false><<<dim3(ROWS/2, NUSED), dim3(32, 4)>>>(up, gate, y, id0, dst2);   // up-only reference into dst2
    CK(cudaDeviceSynchronize());
    float * dstg; CK(cudaMalloc(&dstg, NUSED * ROWS * 4));
#define RUNV(MODE, R, GATE, NAME, REF, BYTES) { \
    kv<MODE,R,GATE><<<dim3(ROWS/(4*R), NUSED), 128>>>(up, gate, y, id0, dstg); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); \
    if (MODE != 2) cmp(NAME, REF, dstg); \
    rep(NAME, timeit([&](int i){ kv<MODE,R,GATE><<<dim3(ROWS/(4*R), NUSED), 128>>>(up, gate, y, ids + (i % 63) * NUSED, dstg); }), BYTES); }
    printf("--- up only (reference K0 rpb=2)\n");
    RUNV(2, 1, false, "V loads-only R=1", dst2, bytes_up)
    RUNV(2, 2, false, "V loads-only R=2", dst2, bytes_up)
    RUNV(0, 1, false, "V dp4a R=1", dst2, bytes_up)
    RUNV(0, 2, false, "V dp4a R=2", dst2, bytes_up)
    RUNV(1, 1, false, "V fp32 R=1", dst2, bytes_up)
    RUNV(1, 2, false, "V fp32 R=2", dst2, bytes_up)
    printf("--- up+gate swiglu (reference K0 rpb=2)\n");
    RUNV(2, 1, true, "V loads-only R=1 gate", dst, bytes_gate)
    RUNV(0, 1, true, "V dp4a R=1 gate", dst, bytes_gate)
    RUNV(0, 2, true, "V dp4a R=2 gate", dst, bytes_gate)
    RUNV(1, 1, true, "V fp32 R=1 gate", dst, bytes_gate)
    RUNV(1, 2, true, "V fp32 R=2 gate", dst, bytes_gate)

    printf("--- up+gate swiglu, more rows per warp\n");
    RUNV(0, 4, true, "V dp4a R=4 gate", dst, bytes_gate)
    RUNV(0, 4, false, "V dp4a R=4 up", dst2, bytes_up)
    // ---- dense 12288 x 2048 Q4_K (GDN/attention projection), ncols=1, no ids
    {
        const int NR = 12288; const size_t db = (size_t) NR * ROWBYTES;
        float * dd, * dr; CK(cudaMalloc(&dd, NR * 4)); CK(cudaMalloc(&dr, NR * 4));
        printf("--- dense %d x %d Q4_K (%.1f MB)\n", NR, K, db / 1e6);
        k0<2,false><<<dim3(NR/2, 1), dim3(32, 4)>>>(up, gate, y, nullptr, dr, NR); CK(cudaDeviceSynchronize());
        rep("K0 rpb=1", timeit([&](int i){ k0<1,false><<<dim3(NR, 1), dim3(32, 4)>>>(up, gate, y, nullptr, dd, NR); }, 100), db);
        rep("K0 rpb=2", timeit([&](int i){ k0<2,false><<<dim3(NR/2, 1), dim3(32, 4)>>>(up, gate, y, nullptr, dd, NR); }, 100), db);
        rep("V dp4a R=1", timeit([&](int i){ kv<0,1,false><<<dim3(NR/4, 1), 128>>>(up, gate, y, nullptr, dd, NR); }, 100), db);
        { std::vector<float> a(NR), b(NR); CK(cudaMemcpy(a.data(), dr, NR*4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), dd, NR*4, cudaMemcpyDeviceToHost)); double md=0,mr=0; for (int i=0;i<NR;++i){md=fmax(md,fabs(a[i]-b[i]));mr=fmax(mr,fabs(a[i]));} printf("   check dense: rel %.2e\n", md/mr); }
        rep("V dp4a R=2", timeit([&](int i){ kv<0,2,false><<<dim3(NR/8, 1), 128>>>(up, gate, y, nullptr, dd, NR); }, 100), db);
        rep("V dp4a R=4", timeit([&](int i){ kv<0,4,false><<<dim3(NR/16, 1), 128>>>(up, gate, y, nullptr, dd, NR); }, 100), db);
    }
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    return 0;
}
