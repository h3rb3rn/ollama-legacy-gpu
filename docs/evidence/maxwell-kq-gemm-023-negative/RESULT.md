# Fused dequantize + FP32 GEMM for Q4_K / Q6_K on Maxwell (023) - negative result, not shipped

Idea: Maxwell has no dp4a (VMAD emulation at 1/4 FMA rate), so MMQ (int8) is ALU bound (M60: 1.2 TFLOPS = exactly the VMAD roofline). An FP32 kernel that decodes
the quants while loading the K tile into shared memory has 4x the arithmetic budget and uses the original F32 activations (no Q8_1 quantisation).

`kq-gemm-maxwell.cuh` (this directory, 3 variants tried: per-expert slices, one grouped launch over all experts via `ggml_cuda_launch_mm_ids_helper`,
2^23 magic-number byte->float conversion, conflict-free tile stores, 128x16 / 128x32 / 64x64 tiles, register prefetch of the next K tile).
Correct: test-backend-ops MUL_MAT 137 (q4_K) / 73 (q6_K), MUL_MAT_ID 92 / 7 cases, 0 FAIL.

Measured on Tesla M60 (sm_52, niced single core), `test-backend-ops perf MUL_MAT_ID q4_K n_mats=128 n_used=8 m=768 k=2048`, us/run:

| tokens n | MMQ (GGML_CUDA_MMQ_MOE_MAXWELL=1) | fused FP32 grouped (best variant) | cuBLAS fallback |
|---:|---:|---:|---:|
| 32 | 2.1 ms | 4.5 ms | 2.8 ms |
| 64 | 2.4 ms | 5.1 ms | 4.7 ms |
| 128 | 3.7 ms | 5.4 ms | 13.8 ms |
| 256 | 5.6 ms | 6.3 ms | 29.8 ms |
| 512 | 10.7 ms | 11.1 ms | 33.0 ms |

Dense (qwen3.5:9b Q4_K_M, M60, llama-bench pp512): ub128 107 -> 137 tok/s (+27 %), ub512 197 (cuBLAS) -> 142 (fused): cuBLAS FP32 already runs at 76 % of the
chip's FP32 peak, the fused kernel reaches 54 %. Production uses ub 512, so no gain there.

Result: the FP32 kernel does not beat MMQ for the MoE shapes (8-32 tokens per expert: decode cost per weight, small tiles, 6 SMs worth of work per expert slice
without grouping) and is slower than cuBLAS for dense ub >= 256. Not integrated into the patch series. The K-quant prefill on Maxwell stays: MMQ for MoE
(GGML_CUDA_MMQ_MOE_MAXWELL=1), dequantize + cuBLAS for dense.
