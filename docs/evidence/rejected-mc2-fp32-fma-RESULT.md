# Layer 017 attempt 2: FP32-FMA multi-column kernel for PQ2_0 / PTQ1_0 on cc < 6.1 (result: gate not reached, no patch)

Base: layers 001-016 (HEAD 4167e9bad), worktree `wt-mc2` (removed again). Test: 1 Tesla M60 chip (N02 GPU 4), Bonsai 2.5 27B, q4_0 KV, flash attention,
`llama-bench -p 1,2,3,4,6,8 -n 0 -r 4`, one process per variant, no other load on the chip. Diff: `rejected-017-fp32-mc.diff` (3 files, +271 lines).
Microbenchmark sources: `microbench/` (`bench.cu` plus the kernel iterations `kern*.cuh`, `go.sh` builds and runs on N02).
Nothing was pushed, no patch is delivered, the speculation end-to-end test was not run (gate not reached).

## What was built
`k_mwp_mc<PTQ, NC, R>` in `maxwell-planar.cu`, hook `ggml_cuda_mwp_mul_mat_mc` in `ggml_cuda_mul_mat` in front of the layer-016 GEMM hook:
only PQ2_0 / PTQ1_0 in the original block layout, cc < 6.1, `ne11` 2..8, F32 `src1`/`dst`, `GGML_CUDA_MWP_MC=0` switches it off, `ne11 == 1` never enters it.
One decoded weight, NC FMAs against F32 activation columns (no Q8_1, no dp4a emulation); weights are decoded through a shared-memory float table
(PQ2_0: byte -> 4 weights; PTQ1_0: byte -> 5 trits, built with the reference `(v*3)&0xFF` walk), `R` rows per warp reuse every activation load
(PQ2_0 R = 8/4/2, PTQ1_0 R = 3/2/1, chosen so that at least 48 blocks exist), block scale applied once per 8/20-weight unit, next block's weight bytes prefetched.
Warp lanes split K; PTQ1_0 keeps the qh tail in a separate loop (no divergent slot).

## Result (1x M60, ms per batch of k columns, x = ratio to k = 1; gate: k = 2..4 <= 1.6x)
| type | k | layer 016 generic MMVQ (`MC=0`) | FP32 kernel (`MC=1`) |
|---|---|---|---|
| PTQ1_0 | 1 | 125 | 125 (unchanged path) |
| PTQ1_0 | 2 | 196 (1.57x) | 174 (1.39x) |
| PTQ1_0 | 3 | 251 (2.0x) | 222 (1.78x) |
| PTQ1_0 | 4 | 358 (2.9x) | 254 (2.03x) |
| PTQ1_0 | 6 | 477 | 343 |
| PTQ1_0 | 8 | 589 | 634 |
| PQ2_0 | 1 | 98 | 98 |
| PQ2_0 | 2 | 129 (1.33x) | 178 (1.82x) |
| PQ2_0 | 3 | 176 | 219 (2.24x) |
| PQ2_0 | 4 | 220 (2.2x) | 229 (2.34x) |
| PQ2_0 | 8 | 421 | 450 |

(PQ2_0 `MC=0` ms from a run whose decimals were truncated by a locale slip, +-3 %; the others are from correct runs.)
Gate: PTQ1_0 k = 2 passes (it already did with the generic path), k = 3 / 4 fail (1.78x / 2.03x); PQ2_0 fails at k = 2..4 and is slower than the generic path.
The FP32 kernel helps PTQ1_0 for k = 3..6 (-12 % ... -29 %) and does not help PQ2_0 at all.

Correctness: perplexity `-c 128 --chunks 6 -b 4 -ub 4` (so the k = 4 path is the one used for every token): PTQ1_0 4.1335 +/- 0.43376, PQ2_0 4.1335 (reference 4.1335);
generic path with the same batching: 4.1351 / 4.1344. k = 1 untouched (same code path as layer 016, hook only for `ne11 >= 2`). Greedy md5 not re-run (kernel is not delivered).

## Why the gate is out of reach (measured, not assumed)
* **The M60 runs at 557 MHz.** `nvidia-smi` on N02: application clock 557 MHz (max 1177), P0, no throttle. A pure independent-FFMA loop (`fma.cu`) reaches
  **1.06 TFMA/s per chip**, not the 2.4 TFMA/s the earlier estimate assumed (2048 lanes x 1177 MHz).
* FMA floor at that rate: 27e9 weights x k / 1.06e12 = 25 ms x k, i.e. 51 / 76 / 102 ms for k = 2 / 3 / 4, before any decode, activation load or
  scale FMA. A decode step is 98 ms (PQ2_0) / 125 ms (PTQ1_0), so the gate (1.6x = 157 / 200 ms) leaves 55 / 98 ms for everything else at k = 4:
  at 1.06 TFMA/s that needs about 65 % (PQ2_0) / 51 % (PTQ1_0) of the FMA peak including decode and addressing.
* Best microbenchmark (17408 x 5120 weights, the FFN shape; baseline 1-column MMVQ 315 us, gate 504 us): PTQ1_0 496 / 695 / 824 us for k = 2 / 3 / 4;
  PQ2_0 (R = 8) 444 / 557 / 655 us (gate 512 us). The kernels issue about 420 (PQ2_0, k = 4) instructions per 2048 weights, 69 % of them FFMA/FMUL, and run at
  about 77 % of the issue limit; the rest is latency. With every overhead instruction removed the floor is about the gate, not below it.
* What I measured while iterating: decode (4 ALU ops per weight with the magic-number trick, or a table lookup) is not the bottleneck at k >= 3, the FMA volume is.
  Removing either the activation loads or the decode left the time unchanged; removing the FMA chain halved it. L1-bound activation loads were fixed by R = 8
  (R = 2: 868 us, R = 4: 768 us, R = 8: 650 us at k = 4, PQ2_0). Prefetching weight bytes and unrolling gave 5 %.
* PTQ1_0 packs 5 trits per byte in 28-byte blocks, so a lane task is 20 weights and 25 % of the lanes of a warp idle or work on the tail; the 6-slot layout
  with a separate tail loop (859 -> 496 us at k = 2) was the last significant gain.

## What would still be possible
* PTQ1_0: use the FP32 kernel for `ne11` 3..6 only (-12 % ... -29 % against the generic path); k = 2 is already inside the gate. That is a decode-speed
  improvement of verification batches, but it does not make k = 4 inside 1.6x, so it does not change the MTP/ngram economics (k = 4 costs 2.0x, accepted tokens
  per step must exceed 2.0).
* Higher clock: with the 1177 MHz maximum (application clock not set to 557) the FMA floor halves and k = 4 would probably fall into the gate for PTQ1_0 (not tested, the
  setting is a cluster policy, not touched).
* Packed low-precision math is not available (sm_52: no fp16 arithmetic, dp4a emulated), so there is no way to cut the FMA count per weight and column.

## Cleanup
Worktree `wt-mc2` and branch `wt/mc2` removed, build dir `devbuild-mc2` removed, N02 test data (`/opt/ollama/bonsai/mc2`: binaries, copy of the PTQ1_0 gguf, ppl.txt) removed.
`~/bonsai-port/repo` and `/opt/deployment/ollama/fork/repo` untouched.
