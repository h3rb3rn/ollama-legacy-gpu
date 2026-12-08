// Dense Q6_K matvec 248320 x 2048 (output.weight), ncols=1: generic (nwarps=4, RPB rows) vs candidate geometries.
#include "common.cuh"
#include "vecdotq.cuh"
#include <cstdio>
#include <vector>
#include <cstdlib>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)
constexpr int NR = 248320, K = 2048, BPR = K / QK_K, YB = K / QK8_1;

template <int RPB, int NW>
__launch_bounds__(NW*32, 1)
static __global__ void k0(const block_q6_K * W, const block_q8_1 * y, float * dst) {
    constexpr int qi = QI6_K, vdr = VDR_Q6_K_Q8_1_MMVQ, qk = QK_K, bpi = vdr * NW * 32 / qi;
    const int tid = 32 * threadIdx.y + threadIdx.x, row0 = RPB * blockIdx.x;
    float tmp[RPB] = {0};
    for (int kbx = tid / (qi / vdr); kbx < BPR; kbx += bpi) {
        const int kby = kbx * (qk / QK8_1), kqs = vdr * (tid % (qi / vdr));
#pragma unroll
        for (int i = 0; i < RPB; ++i) tmp[i] += vec_dot_q6_K_q8_1(W, &y[kby], row0 * BPR + i * BPR + kbx, kqs);
    }
    __shared__ float sh[NW > 1 ? NW - 1 : 1][RPB][32];
    if (threadIdx.y > 0) { for (int i = 0; i < RPB; ++i) sh[threadIdx.y - 1][i][threadIdx.x] = tmp[i]; }
    __syncthreads();
    if (threadIdx.y > 0) return;
    for (int i = 0; i < RPB; ++i) {
        for (int l = 0; l < NW - 1; ++l) tmp[i] += sh[l][i][threadIdx.x];
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
    }
    if (threadIdx.x < RPB && row0 + threadIdx.x < NR) dst[row0 + threadIdx.x] = tmp[threadIdx.x];
}

// W2: one warp per row-group, each lane takes a whole super-block half pair differently:
// lane = (sb in 0..7)*4 + q (q = quarter of the 128-wide half pair?) -> use "one lane = 32 weights x 2 halves": lane owns l-range of 4 within both halves of one sb, 8 sb per pass
template <int R>
__launch_bounds__(128, 4)
static __global__ void w2(const block_q6_K * W, const block_q8_1 * y, float * dst) {
    __shared__ int ysi[YB * 8]; __shared__ float yd[YB];
    for (int i = threadIdx.x; i < YB * 8; i += 128) ysi[i] = ((const int *) y[i >> 3].qs)[i & 7];
    if (threadIdx.x < YB) yd[threadIdx.x] = __low2float(y[threadIdx.x].ds);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row0 = (blockIdx.x * 4 + warp) * R;
    const int sb = lane >> 2, l8 = (lane & 3) * 2;          // lane covers l = 4*l8 .. +7 (two 4-wide chunks) in both halves
    float acc[R] = {0};
    for (int hh = 0; hh < 2; ++hh) {
        int u[2][4], sy[2][4]; float d8[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            d8[k] = yd[sb * 8 + 4 * hh + k];
#pragma unroll
            for (int c = 0; c < 2; ++c) { u[c][k] = ysi[(sb * 8 + 4 * hh + k) * 8 + l8 + c]; sy[c][k] = ggml_cuda_dp4a(0x01010101, u[c][k], 0); }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row >= NR) continue;
            const uint8_t * base = (const uint8_t *) (W + (size_t) row * BPR + sb);
            const uint16_t * p;
            float sd = 0.f;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                p = (const uint16_t *) (base + 64 * hh + 4 * (l8 + c));       const uint32_t A = p[0] | ((uint32_t) p[1] << 16);
                p = (const uint16_t *) (base + 64 * hh + 32 + 4 * (l8 + c));  const uint32_t B = p[0] | ((uint32_t) p[1] << 16);
                p = (const uint16_t *) (base + 128 + 32 * hh + 4 * (l8 + c)); const uint32_t H = p[0] | ((uint32_t) p[1] << 16);
                const int8_t * s = (const int8_t *) (base + 192 + 8 * hh + ((l8 + c) >> 2));
                const uint32_t q[4] = { (A & 0x0F0F0F0F) | ((H & 0x03030303) << 4), (B & 0x0F0F0F0F) | (((H >> 2) & 0x03030303) << 4),
                                        ((A >> 4) & 0x0F0F0F0F) | (((H >> 4) & 0x03030303) << 4), ((B >> 4) & 0x0F0F0F0F) | (((H >> 6) & 0x03030303) << 4) };
#pragma unroll
                for (int k = 0; k < 4; ++k) sd += d8[k] * (float) ((ggml_cuda_dp4a(q[k], u[c][k], 0) - 32 * sy[c][k]) * (int) s[2 * k]);
            }
            acc[r] += __half2float(*(const half *) (base + 208)) * sd;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) { const float v = warp_reduce_sum<32>(acc[r]); if (lane == 0 && row0 + r < NR) dst[row0 + r] = v; }
}

template <typename F> float timeit(F f, int it = 40) { cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); for (int i = 0; i < 3; ++i) f(); cudaEventRecord(a); for (int i = 0; i < it; ++i) f(); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); return ms * 1000.f / it; }

int main() {
    const size_t wb = (size_t) NR * BPR * sizeof(block_q6_K);
    block_q6_K * W; block_q8_1 * y; float * d0, * d1;
    CK(cudaMalloc(&W, wb)); CK(cudaMalloc(&y, YB * sizeof(block_q8_1))); CK(cudaMalloc(&d0, NR * 4)); CK(cudaMalloc(&d1, NR * 4));
    std::vector<uint8_t> h(wb); srand(3); for (auto & v : h) v = rand();
    for (size_t b = 0; b < wb / sizeof(block_q6_K); ++b) { half d = __float2half(0.01f); memcpy(&h[b * sizeof(block_q6_K) + 208], &d, 2); }
    CK(cudaMemcpy(W, h.data(), wb, cudaMemcpyHostToDevice));
    std::vector<block_q8_1> hy(YB); for (auto & b : hy) { b.ds = __floats2half2_rn(0.02f, 0.1f); for (int i = 0; i < 32; ++i) b.qs[i] = (int8_t) (rand() % 255 - 127); }
    CK(cudaMemcpy(y, hy.data(), YB * sizeof(block_q8_1), cudaMemcpyHostToDevice));
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("%s (%.1f MB)\n", p.name, wb / 1e6);
    auto rep = [&](const char * n, float us) { printf("%-24s %9.1f us %7.1f GB/s\n", n, us, wb / us * 1e-3); };
    auto cmp = [&]() { std::vector<float> a(NR), b(NR); cudaMemcpy(a.data(), d0, NR*4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), d1, NR*4, cudaMemcpyDeviceToHost); double md=0,mr=0; for (int i=0;i<NR;++i){md=fmax(md,fabs(a[i]-b[i]));mr=fmax(mr,fabs(a[i]));} printf("   rel %.2e\n", md/mr); };
    k0<2,4><<<NR/2, dim3(32,4)>>>(W, y, d0); CK(cudaDeviceSynchronize());
    rep("generic rpb=1 nw=4", timeit([&]{ k0<1,4><<<NR, dim3(32,4)>>>(W, y, d1); }));
    rep("generic rpb=2 nw=4", timeit([&]{ k0<2,4><<<NR/2, dim3(32,4)>>>(W, y, d1); }));
    rep("generic rpb=2 nw=2", timeit([&]{ k0<2,2><<<NR/2, dim3(32,2)>>>(W, y, d1); }));
    rep("generic rpb=4 nw=1", timeit([&]{ k0<4,1><<<NR/4, dim3(32,1)>>>(W, y, d1); }));
    w2<1><<<NR/4, 128>>>(W, y, d1); CK(cudaDeviceSynchronize()); cmp();
    rep("w2 R=1", timeit([&]{ w2<1><<<NR/4, 128>>>(W, y, d1); }));
    rep("w2 R=2", timeit([&]{ w2<2><<<NR/8, 128>>>(W, y, d1); }));
    rep("w2 R=4", timeit([&]{ w2<4><<<NR/16, 128>>>(W, y, d1); }));
    CK(cudaGetLastError()); return 0;
}
