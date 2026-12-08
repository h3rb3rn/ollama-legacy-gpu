// Microbenchmark: MoE down projection (Q6_K, 2048 rows, K=512, 8 experts with distinct activations), ncols=1 ids path, Maxwell.
#include "common.cuh"
#include "vecdotq.cuh"
#include <cstdio>
#include <vector>
#include <cstdlib>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)
constexpr int NROWS = 2048, K = 512, NEXP = 256, NUSED = 8, BPR = K / QK_K;   // 2 super-blocks per row
constexpr int YB = K / QK8_1;                                               // 16 q8_1 blocks per channel

// K0: replica of mul_mat_vec_q<Q6_K,1> generic geometry (nwarps=4, RPB rows per block)
template <int RPB>
__launch_bounds__(128, 1)
static __global__ void k0(const block_q6_K * W, const block_q8_1 * y, const int32_t * ids, float * dst) {
    constexpr int qi = QI6_K, vdr = VDR_Q6_K_Q8_1_MMVQ, qk = QK_K, blocks_per_iter = vdr * 4 * 32 / qi;
    const int tid = 32 * threadIdx.y + threadIdx.x, row0 = RPB * blockIdx.x, e = ids[blockIdx.y];
    const block_q8_1 * yy = y + blockIdx.y * YB;
    float tmp[RPB] = {0};
    const size_t off = (size_t) e * NROWS * BPR + (size_t) row0 * BPR;
    for (int kbx = tid / (qi / vdr); kbx < BPR; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1), kqs = vdr * (tid % (qi / vdr));
#pragma unroll
        for (int i = 0; i < RPB; ++i) tmp[i] += vec_dot_q6_K_q8_1(W, &yy[kby], (int)(off + i * BPR + kbx), kqs);
    }
    __shared__ float sh[3][RPB][32];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < RPB; ++i) sh[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < RPB; ++i) {
#pragma unroll
        for (int l = 0; l < 3; ++l) tmp[i] += sh[l][i][threadIdx.x];
        tmp[i] = warp_reduce_sum<32>(tmp[i]);
    }
    if (threadIdx.x < RPB) dst[blockIdx.y * NROWS + row0 + threadIdx.x] = tmp[threadIdx.x];
}

__device__ __forceinline__ uint32_t ld32h(const uint8_t * p) { const uint16_t * q = (const uint16_t *) p; return (uint32_t) q[0] | ((uint32_t) q[1] << 16); }

// V6: one warp = one row (K=512): lane = unit(sb,h)*8 + l8; each lane 16 weights (4 l x q1..q4), activations staged in smem, bias via exact sums
template <int R>
__launch_bounds__(128, 4)
static __global__ void kv6(const block_q6_K * W, const block_q8_1 * y, const int32_t * ids, float * dst) {
    __shared__ int ysi[YB * 8];
    __shared__ float yd[YB];
    const int tid = threadIdx.x;
    const block_q8_1 * yy = y + blockIdx.y * YB;
    for (int i = tid; i < YB * 8; i += 128) ysi[i] = ((const int *) yy[i >> 3].qs)[i & 7];
    if (tid < YB) yd[tid] = __low2float(yy[tid].ds);
    __syncthreads();
    const int lane = tid & 31, warp = tid >> 5, e = ids[blockIdx.y];
    const int unit = lane >> 3, l8 = lane & 7, sb = unit >> 1, h = unit & 1;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    int u[4], sy[4]; float d8[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        u[k] = ysi[(sb * 8 + 4 * h + k) * 8 + l8];
        d8[k] = yd[sb * 8 + 4 * h + k];
        sy[k] = ggml_cuda_dp4a(0x01010101, u[k], 0);
    }
    uint32_t A[R], B[R], H[R]; uint32_t sc[R]; float dd[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint8_t * base = (const uint8_t *) (W + ((size_t) e * NROWS + row0 + r) * BPR + sb);
        A[r] = ld32h(base + 64 * h + 4 * l8);
        B[r] = ld32h(base + 64 * h + 32 + 4 * l8);
        H[r] = ld32h(base + 128 + 32 * h + 4 * l8);
        const int8_t * s = (const int8_t *) (base + 192 + 8 * h + (l8 >> 2));
        sc[r] = 0;
        dd[r] = __half2float(*(const half *) (base + 208));
        // 4 scales at stride 2
        const int s0 = s[0], s1 = s[2], s2 = s[4], s3 = s[6];
        sc[r] = (uint32_t)(s0 & 0xFF) | ((uint32_t)(s1 & 0xFF) << 8) | ((uint32_t)(s2 & 0xFF) << 16) | ((uint32_t)(s3 & 0xFF) << 24);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t q[4] = {
            (A[r] & 0x0F0F0F0F) | ((H[r] & 0x03030303) << 4),
            (B[r] & 0x0F0F0F0F) | (((H[r] >> 2) & 0x03030303) << 4),
            ((A[r] >> 4) & 0x0F0F0F0F) | (((H[r] >> 4) & 0x03030303) << 4),
            ((B[r] >> 4) & 0x0F0F0F0F) | (((H[r] >> 6) & 0x03030303) << 4) };
        float sd = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int dot = ggml_cuda_dp4a(q[k], u[k], 0) - 32 * sy[k];
            const int sck = (int8_t)(sc[r] >> (8 * k));
            sd += d8[k] * (float)(dot * sck);
        }
        float v = dd[r] * sd;
        v = warp_reduce_sum<32>(v);
        if (lane == 0) dst[blockIdx.y * NROWS + row0 + r] = v;
    }
}

template <typename F> float timeit(F f, int iters = 200) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 10; ++i) f(i);
    cudaEventRecord(a); for (int i = 0; i < iters; ++i) f(i); cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b); return ms * 1000.f / iters;
}

int main() {
    const size_t wbytes = (size_t) NEXP * NROWS * BPR * sizeof(block_q6_K);
    block_q6_K * W; block_q8_1 * y; int32_t * ids; float * d0, * d1;
    CK(cudaMalloc(&W, wbytes)); CK(cudaMalloc(&y, NUSED * YB * sizeof(block_q8_1))); CK(cudaMalloc(&ids, 64 * NUSED * 4));
    CK(cudaMalloc(&d0, NUSED * NROWS * 4)); CK(cudaMalloc(&d1, NUSED * NROWS * 4));
    std::vector<uint8_t> h(wbytes); srand(2);
    for (size_t i = 0; i < wbytes; ++i) h[i] = rand();
    for (size_t b = 0; b < wbytes / sizeof(block_q6_K); ++b) { half d = __float2half(0.01f); memcpy(&h[b * sizeof(block_q6_K) + 208], &d, 2); }
    CK(cudaMemcpy(W, h.data(), wbytes, cudaMemcpyHostToDevice));
    std::vector<block_q8_1> hy(NUSED * YB);
    for (auto & b : hy) { b.ds = __floats2half2_rn(0.02f, 0.1f); for (int i = 0; i < 32; ++i) b.qs[i] = (int8_t)(rand() % 255 - 127); }
    CK(cudaMemcpy(y, hy.data(), hy.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
    std::vector<int32_t> hid(64 * NUSED); for (auto & v : hid) v = rand() % NEXP;
    CK(cudaMemcpy(ids, hid.data(), hid.size() * 4, cudaMemcpyHostToDevice));
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0); printf("device %s sm_%d%d\n", p.name, p.major, p.minor);
    const double bytes = (double) NUSED * NROWS * BPR * sizeof(block_q6_K);
    auto rep = [&](const char * n, float us) { printf("%-28s %8.1f us  %7.1f GB/s\n", n, us, bytes / us * 1e-3); };
    auto cmp = [&](const char * n) {
        std::vector<float> a(NUSED * NROWS), b(NUSED * NROWS);
        CK(cudaMemcpy(a.data(), d0, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), d1, b.size() * 4, cudaMemcpyDeviceToHost));
        double md = 0, mr = 0; for (size_t i = 0; i < a.size(); ++i) { md = fmax(md, fabs(a[i] - b[i])); mr = fmax(mr, fabs(a[i])); }
        printf("   check %-10s rel %.2e (max|ref| %.3e)\n", n, md / mr, mr);
    };
    k0<2><<<dim3(NROWS / 2, NUSED), dim3(32, 4)>>>(W, y, ids, d0); CK(cudaDeviceSynchronize());
    rep("K0 rpb=1", timeit([&](int i){ k0<1><<<dim3(NROWS, NUSED), dim3(32, 4)>>>(W, y, ids + (i % 63) * NUSED, d1); }));
    rep("K0 rpb=2", timeit([&](int i){ k0<2><<<dim3(NROWS / 2, NUSED), dim3(32, 4)>>>(W, y, ids + (i % 63) * NUSED, d1); }));
    kv6<1><<<dim3(NROWS / 4, NUSED), 128>>>(W, y, ids, d1); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); cmp("V6 R=1");
    rep("V6 R=1", timeit([&](int i){ kv6<1><<<dim3(NROWS / 4, NUSED), 128>>>(W, y, ids + (i % 63) * NUSED, d1); }));
    kv6<2><<<dim3(NROWS / 8, NUSED), 128>>>(W, y, ids, d1); CK(cudaDeviceSynchronize()); cmp("V6 R=2");
    rep("V6 R=2", timeit([&](int i){ kv6<2><<<dim3(NROWS / 8, NUSED), 128>>>(W, y, ids + (i % 63) * NUSED, d1); }));
    kv6<4><<<dim3(NROWS / 16, NUSED), 128>>>(W, y, ids, d1); CK(cudaDeviceSynchronize()); cmp("V6 R=4");
    rep("V6 R=4", timeit([&](int i){ kv6<4><<<dim3(NROWS / 16, NUSED), 128>>>(W, y, ids + (i % 63) * NUSED, d1); }));
    CK(cudaGetLastError());
    return 0;
}
