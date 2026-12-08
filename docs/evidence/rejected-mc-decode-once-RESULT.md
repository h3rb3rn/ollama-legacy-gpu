# Layer 017 attempt: decode-once multi-column MMVQ for PQ2_0 / PTQ1_0 on Maxwell (result: rejected, no patch)

Goal: verifying k = 2..4 columns at most 1.6x the time of one decode step on an M60, as the prerequisite for speculation / MTP on Maxwell.
Base: layers 001-016 (HEAD 4167e9bad), Bonsai 2.5 27B PTQ1_0, q4_0 KV, `llama-bench -p 1,2,3,4,6,8 -n 0 -r 5` in one process.

## What was built
`vec_dot_ptq1_0_q8_1_mc<NC>` and `vec_dot_pq2_0_q8_1_mc<NC>` (vecdotq.cuh): the trit walk / 2-bit code expansion of one block lane runs once, the integer
dot products (`ggml_cuda_dp4a`, VMAD-emulated on cc < 6.1) run against NC Q8_1 columns; the float expression per column is the one of the single-column functions
(bit-identical by construction). Hook in the generic `mul_mat_vec_q` column loop for ncols_dst >= 2, `__CUDA_ARCH__ < GGML_CUDA_CC_DP4A`, kill switch `GGML_CUDA_MWP_MC=0`
(a `__constant__` flag set once per device). The diff is `rejected-017-integer-mc.diff`.

## Result (1x M60, PTQ1_0, tok/s of the batch = k / time)
| k | layers 001-016 | with decode-once |
|---|---|---|
| 1 | 8.19 | 7.8 - 8.1 |
| 2 | 10.32 | 10.0 |
| 3 | 11.98 | 9.9 - 11.3 |
| 4 | 9.50 | 7.6 - 8.1 |
| 6 | 9.77 | 9.15 |
| 8 | 11.21 | 10.36 |

Throughput stays at about 10 tok/s for every k, i.e. k tokens cost about k decode steps (k = 4: 0.42-0.53 s against 0.12 s). The decode-once kernel is not faster, 0 to 20 % slower.
The M10 chips could not be used for scaling: the clock ramps up during the first seconds of each run and single runs scatter by a factor 10 (pp4 2.50 +/- 1.30).
Measurement caveat: the `GGML_CUDA_MWP_MC=0` series (pp1 1.93) ran while a second variant loop shared the chip and is not used.

## Why it does not help
nsys (`gpukernsum`, 3 repetitions), same model, M60:
* one column: the largest `mul_mat_vec_q<PTQ1_0>` call takes 315 us on average (227 us and 191 us for the other two shapes);
* four columns: 1.56 ms, 0.80 ms and 0.99 ms for the same three shapes, i.e. **4.9x, 3.5x and 5.2x**; `quantize_q8_1` adds 7 % of the total.
The time is the emulated integer dot product per column (about one VMAD sequence per weight and column), not the weight decode, so sharing the decode removes only the small part.
A one-column call is already ALU-co-bound (315 us against about 154 us for reading 19.5 MB at 127 GB/s).

## What would be needed
Move the multi-column dot to FP32 FMA on F32 activations (no Q8_1, no `dp4a` emulation): one decoded weight, k FMAs against k columns in registers. Ideal M60 cost: 27e9 weights x k FMA at about 2.4e12 FMA/s = 11 ms per column and token, i.e. 44 ms at k = 4 against 92-122 ms for a decode step.
A skinny kernel in the style of `k_mwp_gemm_blk` (layer 016) with a column tile of 8 instead of 64 should reach the 1.6x gate. Not built here. The results of the integer variant must not be mixed with it: the FP32 path changes the float summation order, so it needs the perplexity gate again.

## Not done
Golden checks (md5 98892485e754, ppl 4.1335) for the rejected kernel, M10 scaling, the `draft-simple` / `draft-mtp` re-test. A run with `GGML_CUDA_MWP_GEMM_MIN=2` (GEMM from two columns) produced no output in `llama-bench` and was not investigated.
