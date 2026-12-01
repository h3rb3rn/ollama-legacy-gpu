# Layer 016: fused prefill GEMM on the original block layout (Maxwell, cc < 6.1)

Worktree `~/bonsai-port/wt-gemm`, branch `wt/gemm`, commit `4167e9bad` on top of `29985fb82` (layer 015).
Patch: `016-maxwell-block-layout-gemm.patch` (plain `git diff`, 206 lines; files `maxwell-planar.cu`, `maxwell-planar.cuh`, `ggml-cuda.cu`).

## What changed

* New kernel `k_mwp_gemm_blk<PTQ>` in `maxwell-planar.cu`: same 64x64 tile, BK 32, 4x4 per thread and the same arithmetic order as the planar
  `k_mwp_gemm`, but the weight tile is loaded from `block_pq2_0` (34 B, 16-bit loads) and `block_ptq1_0` (28 B, 32-bit loads). The
  trit walk uses one multiplication by 3^t instead of a per-lane loop (t differs between the lanes of a warp, the loop diverged; on sm_50 this
  alone was the difference between 1.98 and 10.0 tok/s for PTQ1_0 prefill).
* `ggml_cuda_mwp_mul_mat_gemm_blk` plus a hook in `ggml_cuda_mul_mat` for non-planar PQ2_0/PTQ1_0 weights on cc < 6.1,
  `ne11` from 9 to 128. Up to 8 columns the generic multi-column MMVQ is faster (see table), so it keeps those.
  `GGML_CUDA_MWP_GEMM=0` switches the new GEMM off, `GGML_CUDA_MWP_GEMM_MIN=n` changes the smallest column count (default 9).
* Layout default for PQ2_0: planar on sm_50 (Tesla M10, decode +6.5 %), block layout on sm_52 (Tesla M60, decode +3.5 %,
  8 columns 3x faster). `GGML_CUDA_MWP_PQ2=0/1` overrides. PTQ1_0 stays on the block layout (layer 015). `OLLAMA_MAXWELL_OPT=0` still disables everything.

## Numbers (`llama-bench`, Bonsai 27B, q4_0 KV, flash attention; max of 3 to 4 samples, medians in brackets where they differ)

The M10 chips ramp their clocks up during the first repetitions, so single-run means on M10 are not usable (0.29 to 2.56 tok/s for the same kernel);
the table uses the maximum of the samples and 3 to 4 repetitions.

### PTQ1_0, 1x Tesla M60 chip (tok/s)

| Test | Layer 015 baseline | Layer 016 | Planar GEMM (reference, `GGML_CUDA_MWP_PTQ1=1`) |
|---|---|---|---|
| pp4 | 8.06 | 8.22 | 2.25 |
| pp8 | 11.10 | 11.27 | 4.48 |
| pp16 | 6.87 | 8.84 | 8.64 |
| pp64 | 22.11 | 33.41 | 30.48 |
| pp128 | 31.53 | 35.62 | 31.93 |
| tg32 | 8.04 | 8.09 | 5.68 |

### PTQ1_0, 1x Tesla M10 chip

| Test | Layer 015 baseline | Layer 016 |
|---|---|---|
| pp64 | 5.57 (median 1.21) | 10.00 (median 9.98) |
| tg16 | 2.56 | 2.56 |

### PQ2_0, 2x Tesla M60

| Test | Layer 015 (planar) | Layer 016 default (block layout) |
|---|---|---|
| pp8 | 5.0 | 20.1 |
| pp16 | 9.94 | 9.90 (9.17 in the later run) |
| pp64 | 34.2 | 34.7 |
| pp128 | 36.0 | 36.0 |
| tg32 | 10.43 | 10.87 |

### PQ2_0, 2x Tesla M10 (planar stays the default on sm_50)

| Test | Planar (default) | Block layout |
|---|---|---|
| pp64 | 10.01 | 10.07 |
| tg16 | 3.23 (final default run 3.45) | 3.02 |

Goal check: PTQ1_0 pp64 on M60 33.4 (goal >= 31), PQ2_0 pp64 34.7 (goal >= 34.7), decode at the generic level on M60 (8.09 / 10.87) and M10 (2.56 / 3.45).

## Correctness

* Greedy 80 tokens (`-c 512 -b 64 -ub 64 -fa on --temp 0 --seed 1`, prompt 'Erkläre in zwei Sätzen, was ein Hash ist.'): md5 `98892485e754` for PTQ1_0 on 1x M60, PQ2_0 on 2x M60 (planar, block, block with GEMM off, `OLLAMA_MAXWELL_OPT=0`) and PQ2_0 on 2x M10 (planar). The prompt has about 12 tokens, so the GEMM (`ne11` >= 9) is exercised.
* Perplexity (`-c 128 --chunks 6 -b 64 -ub 64`, `ppl.txt`): 4.1335 +/- 0.43376 for PTQ1_0 (layer 016, GEMM off) and PQ2_0 (block, planar), identical to the layer 015 reference.
* The decode path is unchanged by this layer (the GEMM only takes `ne11` >= 9), so the `-b 1` perplexity of layer 015 still holds.
* Not run: golden tests on non-Bonsai models (the new code is gated on `type in {PQ2_0, PTQ1_0}` and cc < 6.1); sm_61+ devices are untouched (`cc >= GGML_CUDA_CC_DP4A` returns early).

## What did not work / observations

* Starting the GEMM at 2 columns (first version) was a regression for 4 and 8 columns (pp8 4.8 against 13.9 with the generic multi-column MMVQ): the GEMM tile is mostly empty at small column counts.
* The first PTQ1_0 version of the kernel looped `for (s < t)` over the trit steps. On M60 it was fast (33 tok/s), on M10 it was 2x slower than the generic path (1.98 against 4.09). One multiplication by 3^t fixed it (10.0).
* On the M10 the planar PQ2_0 decode is 6.5 % faster than the block-layout decode, which is why sm_50 keeps the planar default for PQ2_0.
* A first decode comparison on the M60 (4.70 and 9.22 tok/s) was disturbed by other jobs on the host and discarded; the table uses repeated runs without competing GPU load.
* Not done: the M10 `tg` of PTQ1_0 with the planar layout (0.22, layer 015 finding) was not re-measured; the planar layout for PTQ1_0 stays opt-in.
