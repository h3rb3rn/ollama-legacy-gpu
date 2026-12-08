// Microbenchmark: PQ2_0 matrix-vector (decode) variants on Maxwell.
// Data: rows x K, 2-bit codes (value = code-1), one half scale per 128 elements, F32 activation vector.
//   V2: stock layout (34-byte blocks: half d + 32 qs), 16-bit loads (what a block-AoS kernel can do)
//   V1: planar layout (qs plane aligned 8-byte chunks + d plane), nibble LUT in shared memory, R rows per warp
// build: nvcc -O3 -arch=sm_52 -o pq2_gemv pq2_gemv.cu
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <cmath>
#include <cuda_fp16.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// ---- V2: stock AoS layout, 16-bit loads ----
template <int R>
__global__ void k_aos(const uint8_t * __restrict__ w, const float * __restrict__ x, float * __restrict__ y, int rows, int K) {
    __shared__ float2 lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = make_float2((float)(int)(threadIdx.x & 3) - 1.f, (float)(int)((threadIdx.x >> 2) & 3) - 1.f);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    if (row0 >= rows) return;
    const int nchunk = K / 32, nblk = K / 128;
    float acc[R] = {};
    for (int c = lane; c < nchunk; c += 32) {
        float xv[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 t = __ldg((const float4 *) (x + c * 32) + i);
            xv[4*i] = t.x; xv[4*i+1] = t.y; xv[4*i+2] = t.z; xv[4*i+3] = t.w;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, rows - 1);
            const uint8_t * blk = w + ((size_t) row * nblk + (c >> 2)) * 34;
            const float d = __half2float(*(const half *) blk);
            const uint16_t * q = (const uint16_t *) (blk + 2 + (c & 3) * 8);
            float p = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t v = q[j];                       // 2 bytes = 8 weights
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const uint32_t byte = (v >> (8 * b)) & 0xFF;
                    const float2 a = lut[byte & 15], bb = lut[byte >> 4];
                    const int e = (j * 2 + b) * 4;
                    p = fmaf(a.x, xv[e], p); p = fmaf(a.y, xv[e+1], p);
                    p = fmaf(bb.x, xv[e+2], p); p = fmaf(bb.y, xv[e+3], p);
                }
            }
            acc[r] = fmaf(d, p, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float s = warp_sum(acc[r]);
        if (lane == 0 && row0 + r < rows) y[row0 + r] = s;
    }
}

// ---- V1: planar layout, 8-byte aligned chunk loads ----
template <int R>
__global__ void k_planar(const uint8_t * __restrict__ qs, const half * __restrict__ dd, const float * __restrict__ x, float * __restrict__ y, int rows, int K) {
    __shared__ float2 lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = make_float2((float)(int)(threadIdx.x & 3) - 1.f, (float)(int)((threadIdx.x >> 2) & 3) - 1.f);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    if (row0 >= rows) return;
    const int nchunk = K / 32, nblk = K / 128;
    float acc[R] = {};
    for (int c = lane; c < nchunk; c += 32) {
        float xv[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 t = __ldg((const float4 *) (x + c * 32) + i);
            xv[4*i] = t.x; xv[4*i+1] = t.y; xv[4*i+2] = t.z; xv[4*i+3] = t.w;
        }
        uint2 wv[R]; float d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, rows - 1);
            wv[r] = __ldg((const uint2 *) (qs + (size_t) row * (K / 4)) + c);
            d[r]  = __half2float(__ldg(dd + (size_t) row * nblk + (c >> 2)));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float p = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t v = j < 4 ? wv[r].x : wv[r].y;
                const uint32_t byte = (v >> (8 * (j & 3))) & 0xFF;
                const float2 a = lut[byte & 15], bb = lut[byte >> 4];
                const int e = j * 4;
                p = fmaf(a.x, xv[e], p); p = fmaf(a.y, xv[e+1], p);
                p = fmaf(bb.x, xv[e+2], p); p = fmaf(bb.y, xv[e+3], p);
            }
            acc[r] = fmaf(d[r], p, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float s = warp_sum(acc[r]);
        if (lane == 0 && row0 + r < rows) y[row0 + r] = s;
    }
}


// ---- V3: planar layout, register-only decode: code bits -> float mantissa f = 1 + 0.25*c, w = 4f - 5 ----
template <int R>
__global__ void k_mant(const uint8_t * __restrict__ qs, const half * __restrict__ dd, const float * __restrict__ x, float * __restrict__ y, int rows, int K) {
    const int lane = threadIdx.x & 31;
    const int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    if (row0 >= rows) return;
    const int nchunk = K / 32, nblk = K / 128;
    float acc[R] = {};
    for (int c = lane; c < nchunk; c += 32) {
        float xv[32];
        float sx = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 t = __ldg((const float4 *) (x + c * 32) + i);
            xv[4*i] = t.x; xv[4*i+1] = t.y; xv[4*i+2] = t.z; xv[4*i+3] = t.w;
            sx += (t.x + t.y) + (t.z + t.w);
        }
        uint2 wv[R]; float d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, rows - 1);
            wv[r] = __ldg((const uint2 *) (qs + (size_t) row * (K / 4)) + c);
            d[r]  = __half2float(__ldg(dd + (size_t) row * nblk + (c >> 2)));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float p = 0.f;
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                const uint32_t v = k < 16 ? wv[r].x : wv[r].y;
                const int sh = 21 - 2 * (k & 15);
                const uint32_t m = (sh >= 0 ? (v << sh) : (v >> -sh)) & 0x00600000u;
                p = fmaf(__uint_as_float(m | 0x3F800000u), xv[k], p);
            }
            acc[r] = fmaf(d[r], fmaf(4.f, p, -5.f * sx), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float s = warp_sum(acc[r]);
        if (lane == 0 && row0 + r < rows) y[row0 + r] = s;
    }
}


// ---- V4: planar, mixed decode: first 16 codes via shared LUT, last 16 via mantissa trick (uses both pipelines) ----
template <int R>
__global__ void k_mixed(const uint8_t * __restrict__ qs, const half * __restrict__ dd, const float * __restrict__ x, float * __restrict__ y, int rows, int K) {
    __shared__ float2 lut[16];
    if (threadIdx.x < 16) lut[threadIdx.x] = make_float2((float)(int)(threadIdx.x & 3) - 1.f, (float)(int)((threadIdx.x >> 2) & 3) - 1.f);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * R;
    if (row0 >= rows) return;
    const int nchunk = K / 32, nblk = K / 128;
    float acc[R] = {};
    for (int c = lane; c < nchunk; c += 32) {
        float xv[32];
        float sx = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 t = __ldg((const float4 *) (x + c * 32) + i);
            xv[4*i] = t.x; xv[4*i+1] = t.y; xv[4*i+2] = t.z; xv[4*i+3] = t.w;
            if (i >= 4) sx += (t.x + t.y) + (t.z + t.w);
        }
        uint2 wv[R]; float d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, rows - 1);
            wv[r] = __ldg((const uint2 *) (qs + (size_t) row * (K / 4)) + c);
            d[r]  = __half2float(__ldg(dd + (size_t) row * nblk + (c >> 2)));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float p = 0.f, q = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {                      // LUT half: word x, 4 bytes = 16 codes
                const uint32_t byte = (wv[r].x >> (8 * j)) & 0xFF;
                const float2 a = lut[byte & 15], bb = lut[byte >> 4];
                p = fmaf(a.x, xv[4*j], p); p = fmaf(a.y, xv[4*j+1], p);
                p = fmaf(bb.x, xv[4*j+2], p); p = fmaf(bb.y, xv[4*j+3], p);
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) {                     // mantissa half: word y
                const int sh = 21 - 2 * k;
                const uint32_t m = (sh >= 0 ? (wv[r].y << sh) : (wv[r].y >> -sh)) & 0x00600000u;
                q = fmaf(__uint_as_float(m | 0x3F800000u), xv[16 + k], q);
            }
            acc[r] = fmaf(d[r], p + fmaf(4.f, q, -5.f * sx), acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float s = warp_sum(acc[r]);
        if (lane == 0 && row0 + r < rows) y[row0 + r] = s;
    }
}


// pure streaming read (sum of 16-byte loads) = achievable read bandwidth ceiling
__global__ void k_readsum(const uint4 * __restrict__ p, size_t n, float * out) {
    uint32_t s = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) { uint4 v = __ldg(p + i); s += v.x ^ v.y ^ v.z ^ v.w; }
    if (s == 0x12345678u) out[0] = 1.f;
}

template <typename F>
static float time_ms(F f, int iters) {
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 3; ++i) f();
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) f();
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    return ms / iters;
}

int main(int argc, char ** argv) {
    const int rows = argc > 1 ? atoi(argv[1]) : 17408;
    const int K    = argc > 2 ? atoi(argv[2]) : 5120;
    const int nblk = K / 128;
    // random weights in the stock block layout, plus the planar copy
    std::vector<uint8_t> aos((size_t) rows * nblk * 34), qs((size_t) rows * K / 4);
    std::vector<half> dd((size_t) rows * nblk);
    std::vector<float> x(K);
    srand(1);
    for (auto & v : x) v = (float) (rand() % 2001 - 1000) / 500.f;
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < nblk; ++b) {
            half d = __float2half(0.01f + 0.001f * (rand() % 16));
            uint8_t * blk = &aos[((size_t) r * nblk + b) * 34];
            *(half *) blk = d; dd[(size_t) r * nblk + b] = d;
            for (int i = 0; i < 32; ++i) { uint8_t v = rand() & 0xFF; blk[2 + i] = v; qs[(size_t) r * (K / 4) + b * 32 + i] = v; }
        }
    // host reference for a few rows
    auto ref_row = [&](int r) {
        double s = 0;
        for (int b = 0; b < nblk; ++b) {
            const uint8_t * blk = &aos[((size_t) r * nblk + b) * 34];
            float d = __half2float(*(const half *) blk);
            double p = 0;
            for (int i = 0; i < 128; ++i) { int c = (blk[2 + i / 4] >> (2 * (i % 4))) & 3; p += (c - 1) * (double) x[b * 128 + i]; }
            s += d * p;
        }
        return s;
    };
    uint8_t *d_aos, *d_qs; half * d_dd; float *d_x, *d_y;
    CK(cudaMalloc(&d_aos, aos.size())); CK(cudaMalloc(&d_qs, qs.size())); CK(cudaMalloc(&d_dd, dd.size() * 2));
    CK(cudaMalloc(&d_x, K * 4)); CK(cudaMalloc(&d_y, rows * 4));
    CK(cudaMemcpy(d_aos, aos.data(), aos.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qs, qs.data(), qs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dd, dd.data(), dd.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, x.data(), K * 4, cudaMemcpyHostToDevice));
    // pure copy bandwidth reference (read-only streaming over the weight bytes)
    float * d_big; CK(cudaMalloc(&d_big, 256 << 20)); CK(cudaMemset(d_big, 1, 256 << 20));
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    printf("device %s sm_%d%d, %d SM, rows=%d K=%d weights=%.1f MB\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount, rows, K, aos.size() / 1e6);

    const double bytes = (double) aos.size();
    auto report = [&](const char * name, float ms) {
        float h[8]; CK(cudaMemcpy(h, d_y, 8 * 4, cudaMemcpyDeviceToHost));
        double err = 0; for (int r = 0; r < 4; ++r) err = fmax(err, fabs(h[r] - ref_row(r)) / (fabs(ref_row(r)) + 1e-6));
        printf("%-22s %8.1f us  %6.1f GB/s  relerr %.1e\n", name, ms * 1000, bytes / (ms * 1e6), err);
    };
#define RUN(NAME, R, KERNEL, ...) { \
        const int wpb = 4; const int groups = (rows + R - 1) / R; const int blocks = (groups + wpb - 1) / wpb; \
        CK(cudaMemset(d_y, 0, rows * 4)); \
        float ms = time_ms([&] { KERNEL<R><<<blocks, wpb * 32>>>(__VA_ARGS__); }, 200); \
        CK(cudaGetLastError()); report(NAME, ms); }
    RUN("AoS  16-bit R=1", 1, k_aos, d_aos, d_x, d_y, rows, K)
    RUN("AoS  16-bit R=2", 2, k_aos, d_aos, d_x, d_y, rows, K)
    RUN("AoS  16-bit R=4", 4, k_aos, d_aos, d_x, d_y, rows, K)
    RUN("planar 8B   R=1", 1, k_planar, d_qs, d_dd, d_x, d_y, rows, K)
    RUN("planar 8B   R=2", 2, k_planar, d_qs, d_dd, d_x, d_y, rows, K)
    RUN("planar 8B   R=4", 4, k_planar, d_qs, d_dd, d_x, d_y, rows, K)
    RUN("planar 8B   R=8", 8, k_planar, d_qs, d_dd, d_x, d_y, rows, K)
    RUN("mantissa    R=2", 2, k_mant, d_qs, d_dd, d_x, d_y, rows, K)
    RUN("mantissa    R=4", 4, k_mant, d_qs, d_dd, d_x, d_y, rows, K)
    RUN("mantissa    R=8", 8, k_mant, d_qs, d_dd, d_x, d_y, rows, K)
    RUN("mixed       R=4", 4, k_mixed, d_qs, d_dd, d_x, d_y, rows, K)
    RUN("mixed       R=8", 8, k_mixed, d_qs, d_dd, d_x, d_y, rows, K)
    {
        const size_t n16 = aos.size() / 16;
        auto rd = [&] { k_readsum<<<pr.multiProcessorCount * 8, 256>>>((const uint4 *) d_aos, n16, d_y); };
        float ms = time_ms(rd, 200);
        printf("%-22s %8.1f us  %6.1f GB/s  <- read-only ceiling\n", "pure read (uint4)", ms * 1000, bytes / (ms * 1e6));
    }
    // streaming read ceiling over the same number of bytes
    {
        auto copy = [&] { cudaMemcpyAsync(d_big + (64 << 20) / 4, d_big, (size_t) (aos.size()) , cudaMemcpyDeviceToDevice); };
        float ms = time_ms(copy, 100);
        printf("%-22s %8.1f us  %6.1f GB/s (read+write counted once)\n", "d2d memcpy ceiling", ms * 1000, bytes / (ms * 1e6));
    }
    return 0;
}
