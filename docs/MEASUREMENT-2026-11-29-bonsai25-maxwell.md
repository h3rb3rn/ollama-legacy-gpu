# Bonsai 2.5 27B on Ollama v0.40.18: patch series and Maxwell (Tesla M10/M60) kernels

Date: 2026-11-29. Base: Ollama v0.40.18, llama.cpp b12651. Series: `patches/bonsai/llama/001..008-*.patch`
(applied by `scripts/patch-llama-bonsai.py`, fail closed, idempotent). Prism commit and merge base: `patches/bonsai/PROVENANCE.json`.

All numbers are single runs on the hardware named; decode = 150-token greedy generation or `llama-bench tg`, prefill =
2232-token prompt or `llama-bench pp`. KV cache Q4_0 / FA on unless stated.

## What each layer does

| Layer | Content | Scope |
|---|---|---|
| 001 types | ggml types PQ2_0 / PTQ1_0 / PQ1_0 / PQ2_0M, ftypes, quantize, loader | new types only |
| 002 cpu | CPU dot products and dispatch | new types only |
| 003 cuda | dequantize, get_rows, MMVQ registration | new types only |
| 004 mmq | MMQ prefill path (cc >= 6.1), four-lane PTQ1_0 dot | new types only |
| 005 maxwell-planar | row-planar PQ2_0 / PTQ1_0 layout and FP32 decode kernels for cc < 6.1 | new types, cc < 6.1 |
| 006 cublas-slabs | row-slab fallback when the F32 dequantization of a quantized matrix does not fit in free VRAM | only where stock aborts with out-of-memory |
| 008 ptq pair tables | PTQ1_0 Maxwell decode: two base-3 digits per shared-memory lookup (PTQ1_0 2x M60 5.06 -> 5.55 tok/s) | new types, cc < 6.1 |
| 007 dp4a + multicol | native `VMAD` dp4a emulation for sm_5x/sm_60 (bit-identical), PQ2_0 2-4 column kernel | all quantized models on cc < 7.0 (integer exact) |

`OLLAMA_MAXWELL_OPT=0` disables the planar layout and kernels at run time.

## Maxwell results (llama-bench / ollama, before -> after)

| Hardware | Model | Metric | Before | After |
|---|---|---|---|---|
| 2x M60 | Bonsai PQ2_0 | decode | 7.6 tok/s | 9.6 tok/s |
| 2x M60 | Bonsai PTQ1_0 | decode | 1.3 tok/s | 5.6 tok/s |
| 4x M10 | Bonsai PQ2_0 | decode | 1.87 tok/s | 2.84 tok/s |
| 2x M60 | qwen3.5:9b Q4_K_M (dp4a only) | decode | 15.5 tok/s | 16.6 tok/s |
| 4x M10 | qwen3.8:27b Q4_K_M (dp4a only) | decode | 1.25 tok/s | 1.27 tok/s |

Greedy output (`--temp 0`, same seed) is token-identical before and after for Bonsai PQ2_0, PTQ1_0, qwen3.5:9b and
qwen3.8:27b. Perplexity with the planar layout equals the stock layout bit for bit (PQ2_0, 3 chunks: 4.8130).

## Single- and multi-GPU matrix (llama-bench, Q4 KV cache, flash attention, N04-RTX)

pp128 / tg32 at the given depth, tok/s, before -> after (image `bonsai25-test4`). PQ2_0 single-chip runs use depth 1024.

| Setup | Quant | Depth | Prefill | Decode |
|---|---|---|---|---|
| 1x RTX 2060 (12 GB) | PQ2_0 | 4096 | 189 -> 378 | 20.6 -> 20.5 |
| 1x RTX 2060 | PTQ1_0 | 4096 | 162 -> 331 | 13.8 -> 15.4 |
| 1x M60 chip (8 GB) | PTQ1_0 | 4096 | 29.5 -> 33.0 | 1.27 -> 5.29 |
| 1x M60 chip | PQ2_0 | 1024 | out of memory (7 GB weights, ECC on), old and new | - |
| 1x M10 chip (8 GB) | PTQ1_0 | 4096 | 8.8 -> 12.1 | 0.44 -> 1.62 |
| 1x M10 chip | PQ2_0 | 1024 | 10.2 -> 11.5 | 2.13 -> 3.37 |
| 2x M60 | PQ2_0 | 4096 | 32.2 -> 33.8 | 6.99 -> 8.36 |
| 2x M60 | PTQ1_0 | 4096 | 29.2 -> 32.5 | 1.26 -> 5.26 |
| 4x M10 | PQ2_0 | 4096 | 4.3 -> 5.8 | 1.62 -> 2.48 |
| 4x M10 | PTQ1_0 | 4096 | 4.1 -> 5.4 | 0.32 -> 1.25 |

Observations: a single M10 chip running PTQ1_0 (1.62 tok/s) decodes faster than four M10 chips in a layer pipeline
(1.25 tok/s), so PTQ1_0 should run as one replica per chip. The RTX prefill gain comes from the MMQ path for the two
types; RTX decode is bandwidth bound and unchanged.

## Compatibility evidence for other models (stock behaviour is the top priority)

Greedy decoding (`--temp 0 --seed 1`, flash attention, 80 tokens) with the libraries of the previous image vs `bonsai25-test5`
gives byte-identical text:

| Model | Hardware | Result |
|---|---|---|
| qwen3.5:9b Q4_K_M | 2x M60 | identical |
| gpt-oss:20b | 2x M60 | identical |
| qwen3.8:27b Q4_K_M | 4x M10 | identical |
| qwen3.5:9b Q4_K_M, ~130-token prompt (MMQ path) | RTX 2060 (sm_75) | identical |
| qwen3.5:9b Q4_K_M, ~130-token prompt (MMQ path) | RTX 3060 (sm_86) | identical |
| qwen3.6:35b (hybrid MoE with NextN head) | 2x RTX 2060 (sm_75) | identical |

SASS comparison of `libggml-cuda.so`, stock build (`BONSAI=OFF`) vs `BONSAI=ON`, same flags and architectures
(per-function hash, `cuobjdump -sass`):

| Arch | Functions in stock | identical | different | only in patched build |
|---|---|---|---|---|
| sm_86 | 7584 | 6724 | 860 (all `mul_mat_q`) | 259 (Bonsai kernels) |
| sm_75 | 7557 | 6677 | 880 (860 `mul_mat_q`, 20 `mul_mat_f_ids`/`flash_attn_tile`) | 259 |

No stock function disappears. The 860 `mul_mat_q` kernels differ in one immediate only (`0x418` -> `0x434`): the instructions are the abort stub for unsupported type/arch combinations
(`GGML_ABORT`, `BPT.TRAP`) and the immediate is the `__LINE__` embedded in its message (patch 004 adds 28 lines above it in
`mmq.cuh`). Static shared memory (0 bytes) and the constant bank (556 bytes) are identical; no behaviour changes. The 20 sm_75 functions differ in register allocation. Greedy output
on sm_75 and sm_86 is identical (table above).

## Prefill GEMM and MTP on Maxwell (layer 009)

Layer 009 adds a fused decode-on-load prefill GEMM for planar PQ2_0/PTQ1_0 weights (64x64 tile, 4x4 per thread, FP32 FMA)
for 2..128 columns; larger batches stay on cuBLAS, where the one-time F32 dequantization is amortised. `GGML_CUDA_MWP_GEMM=0`
turns it off. `llama-bench`, Q4 KV cache, tok/s:

| Setup | Quant | ub | cuBLAS path | fused GEMM |
|---|---|---|---|---|
| 2x M60 | PQ2_0 | 64 | 26.4 | 34.5 (+31 %) |
| 2x M60 | PQ2_0 | 512 | 46.9 | 35.3 (not used above 128 columns) |
| 2x M60 | PTQ1_0 | 64 | 24.9 | 30.4 (+22 %) |
| 1x M10 | PQ2_0 | 64 | 8.6 | 10.4 (+21 %) |
| 1x M10 | PTQ1_0 | 64 | 8.6 | 8.7 |

Perplexity is bit-identical with and without the GEMM (3 chunks, 3.3252). PQ2_0 and PTQ1_0 encode the same ternary
weights, so their perplexity is identical as well.

MTP on Maxwell (Ollama on the 4x M60 pool, `draft_num_predict` per request, PQ2_0, 150 tokens, greedy): no Xid / CUDA
error any more. Decode 10.4 tok/s without MTP, 11.0 with draft 1 (acceptance 66 %), 9.7 with draft 2 (54 %), 7.9 with
draft 3 (41 %). Verifying C columns costs close to C times a single column because the FMA rate is the limit at four
columns, so only draft 1 pays off (+6 %). MTP stays off by default.

## Reference: PrismML build vs this fork on one RTX 2060 (sm_75)

Prism llama.cpp `prism-b12232-f702476` (CUDA 12.0.1, `75-real`) against this fork's libraries (`bonsai25-test5`), same host,
same GPU, `llama-bench -fa 1 -ctk q4_0 -ctv q4_0 -p 512 -n 128 -r 2`, tok/s:

| Quant | Build | pp512 | tg128 |
|---|---|---|---|
| PQ2_0 | Prism | 377.7 | 22.7 |
| PQ2_0 | fork | 451.8 (+20 %) | 21.4 (94 %) |
| PTQ1_0 | Prism | 375.1 | 30.9 |
| PTQ1_0 | fork | 388.9 (+4 %) | 16.2 (52 %) |

Prefill is on par or better (the fork's MMQ path). PQ2_0 decode is within 6 %. PTQ1_0 decode on cc >= 6.1 is the open gap:
Layer 010 (one warp per row for one column) gains 4 % (16.2 -> 16.9 tok/s) and layer 011 (balanced lanes: the old tail ran the region-2 and qh branches one after the other, now each lane takes 3 + 2 steps, no branch) brings 19.35 tok/s (63 % of Prism; perplexity 3.3247 vs 3.3252, only the order of the float terms changes); the kernels run at 40-50 % of the bandwidth (nsys: 277 us gate/up, 116 us down per layer), so the rest needs Prism's activation layout. Prism reaches 192 GB/s (57 % of 336 GB/s) with its planar-transposed activation layout (`mmvq-ptq1_0.cuh`, y_soa path in
`mmvq.cu`/`quantize.cu`), the fork 101 GB/s (30 %). Tesla M10/M60 are not affected (planar FP32 kernel).

Pool end to end (4x M60, `bonsai25-test6`, layers 001-009): Bonsai PQ2_0 decode 10.35, prefill 39.6 tok/s (before layer 009:
10.37 / 32.7); Qwen3.8:27b 5.88 / 27.4 (unchanged).

Layer 012 (four rows per MMVQ block for one column: an activation block is 144 B against 28 B of weights, so sharing it between rows
helps; 2 rows 24.25, 4 rows 25.8, 8 rows 22.6 tok/s) takes PTQ1_0 decode on the RTX 2060 to 25.8 tok/s (83 % of Prism);
perplexity 3.3247 and greedy output unchanged.

Image `bonsai25-test7` (layers 001-011) on one RTX 2060: PQ2_0 pp512 459.7 / tg128 21.8, PTQ1_0 pp512 398.5 / tg128 19.3 tok/s;
greedy output (120 tokens) is byte-identical to the previous libraries for both quantizations. Pool (4x M60): Bonsai PQ2_0
decode 10.36 / prefill 39.6 tok/s.

## Layer 013: two rows per MMVQ block on cc < 6.1 (all quantized models)

New parameter table `MMVQ_PARAMETERS_MAXWELL` (cc < 6.1 only, other devices keep their tables): one column is decoded with two rows
per block, so the activation loads are shared. Integer dot products are unchanged, so results are bit-identical. `llama-bench`
tg64, qwen3.5:9b Q4_K_M: 1x M10 4.35 -> 5.42 tok/s (+25 %), 2x M60 16.28 -> 17.53 (+8 %), 1x RTX 2060 40.38 -> 40.25 (unchanged,
not affected). Greedy output identical on M10 and M60.

## Roofline used for the decisions

Microbenchmark `scripts/microbench/pq2_gemv.cu` (23.7 MB PQ2_0 matrix, F32 activation): pure read ceiling 127 GB/s on a
Tesla M60 GPU and 74 GB/s on a Tesla M10 GPU; the planar FP32 kernel reaches 98 GB/s and 30 GB/s, the block-AoS kernel
70 GB/s and 24 GB/s. The stock PQ2_0 kernel measured 62 GB/s in the model (nsys).

## Things that did not help (kept out of the series)

- L2 prefetch (the existing GB10 mechanism) in the generic MMVQ loop on cc < 6.1: slower (M10 3.92 -> 3.52 tok/s,
  M60 15.2 -> 13.3 tok/s with `qwen3.5:9b`).
- Mantissa decode and mixed LUT/mantissa decode for PQ2_0 on M10 in the microbenchmark: no gain over the LUT.
- `-sm tensor` (all chips in parallel): `qwen3.5:9b` 2x M60 15.4 -> 23.3 tok/s and 4x M10 4.0 -> 5.5 tok/s, but the
  generated tokens differ from `-sm layer`, so it is not enabled. Bonsai aborts in `ggml-backend-meta.cpp`.
  Containers need `--shm-size` above Docker's 64 MB default for four GPUs.

## Final comparison, single RTX 2060 (12 GiB), 2026-11-30

Fork image: GitHub-built candidate of run 46429536843 (`cuda13-rtx`, layers 001-013). Stock: `ollama/ollama:latest` (v0.40.18).
Prism: PrismML `llama.cpp` build for sm_75. Identical settings: flash attention, q4_0 KV cache, greedy.

| Model | Stock Ollama | Prism (`llama-bench`, pp2232 / tg128) | Fork (`llama-bench`, pp2232 / tg128) | Fork via Ollama (2232-token prompt / 150 tokens) |
|---|---|---|---|---|
| Bonsai 2.5 27B PQ2_0 | cannot load (HTTP 500, GGUF metadata unreadable) | 367.9 / 22.6 | 418.6 / 21.3 | 331.7 / 21.7 |
| Bonsai 2.5 27B PTQ1_0 | cannot load | 366.4 / 30.9 | 363.8 / 25.2 | 294.0 / 25.1 |
| qwen3.5:9b Q4_K_M (parity check) | 903.1 / 35.41 | not loadable (rope sections) | - | 982.7 / 35.44 |

Reading: on prefill the fork matches or beats Prism (PQ2_0 +14 %, PTQ1_0 -1 %); decode is 94 % (PQ2_0) and 82 % (PTQ1_0) of Prism.
The remaining PTQ1_0 gap is Prism's SoA activation layout (see above). For models both Ollama builds can load, the fork equals stock
(decode 35.44 vs 35.41 tok/s; prefill 982.7 vs 903.1 tok/s, cause not isolated).

## Final comparison, 3-GPU RTX cluster (2x RTX 3060 + 1x RTX 2060), 2026-11-30

Environment of the production instance on N04 (batch 512, flash attention, q4_0 KV, `SCHED_SPREAD`), run in test containers on the
same three GPUs. Every request of `bench.py` sets `num_ctx` 8192, which overrides the 262144 of the environment: these runs used an
8192-token context. Decode 150 tokens, prefill 2232-token prompt, greedy.

| Model | Stock Ollama v0.40.18 (decode / prefill, load) | Fork (decode / prefill, load) |
|---|---|---|
| qwen3.6:35b Q4_K_M | 50.7 / 605 tok/s, 304 s | 56.9 / 937 tok/s, 120 s |
| qwen3.8:27b Q4_K_M | 17.2 / 23.9 tok/s, 260 s | 17.4 / 440 tok/s |

Stock placed part of `qwen3.8:27b` on the CPU at this context length (7.5 GiB on the middle GPU, prefill 23.9 tok/s); the fork
filled all three GPUs. The placement difference was observed in `nvidia-smi`, not analysed further. Prism was not measured on
the cluster: its loader rejects Ollama's blobs (`rope.dimension_sections` has 3 entries instead of 4).

### Prism on the 3-GPU cluster (added)

The earlier loader error was from the first Prism build; the rebuilt Prism (`75-real;86-real`) loads Ollama's blobs for both models unchanged.
Raw `llama-bench` on the same three GPUs (layer split, flash attention, q4_0 KV, batch 512, pp2232 / tg128):

| Model | Prism `llama-bench` (prefill / decode) | Fork through Ollama (from the table above) |
|---|---|---|
| qwen3.6:35b Q4_K_M | 1715 / 58.7 tok/s | 937 / 56.9 tok/s |
| qwen3.8:27b Q4_K_M | 711 / 16.7 tok/s | 440 / 17.4 tok/s |

Same method for the fork (`llama-bench` of the layer 014 build, sm_75/sm_86), same three GPUs:

| Model | Fork (prefill / decode) | Prism (prefill / decode) | Fork vs Prism |
|---|---|---|---|
| qwen3.6:35b Q4_K_M | 2419 / 63.7 tok/s | 1715 / 58.7 tok/s | +41 % / +8.6 % |
| qwen3.8:27b Q4_K_M | 768 / 16.5 tok/s | 711 / 16.7 tok/s | +8 % / -1 % |

The kernels are therefore on par or ahead of Prism on these models. The lower numbers through Ollama (table above) are a property of
the Ollama runner, see the next section. The earlier line "fork at 97 % of Prism" compared Ollama API figures with `llama-bench` figures and is superseded.

## Layer 014: planar-transposed activations for PTQ1_0 one-column decode (Turing, Ampere)

New header `mmvq-ptq1_0-pt.cuh`, hooked into `ggml_cuda_mul_mat_vec_q` ahead of the Q8_1 quantization: for PTQ1_0, one column, plain 2D,
cc 7.5 up to (not including) 8.9, the activation is quantized into a planar-transposed layout (eight 16-byte planes plus one
plane of `(d, exact int sum)` pairs, same bytes per row as `block_q8_1`) and a dedicated kernel with a mixed-sign `dp4a` and the
digit bias folded into one subtraction per 32-block reads it. Kernel design follows PrismML's planar kernel (the single column
case only). `GGML_CUDA_PTQ1_PT=0` switches it off. No other type and no other compute capability is touched.

RTX 2060 (sm_75), `llama-bench` PTQ1_0 q4_0 KV: tg128 25.80 -> 29.26 tok/s (+13 %; Prism 30.87, now 95 %), pp512 unchanged
(382.7 / 379.6). Perplexity at prefill 11.9484 both ways; at one token per batch (decode path, `-b 1 -ub 1`, 24 chunks of 64)
4.8007 -> 4.8029 (+0.05 %, gate 0.5 %). The float summation order differs from the generic kernel, so greedy text is not
bit-identical (a near-tie flips at byte 299 of a 120-token sample); this only concerns the new PTQ1_0 type, which stock Ollama cannot run.

### Why the Ollama runner prefills slower than `llama-bench` (qwen3.6:35b, two RTX 3060)

The Ollama runner (`llama-server`) put the model on the two RTX 3060 only (10.5 + 9.7 GiB) and left the RTX 2060 empty at an 8192
context; `llama-bench` on the same two GPUs with `-b 1024 -ub 1024` gives 2220 tok/s prefill and 67.5 tok/s decode, the runner 1131 and 56.9.
Driving `llama-server` directly with Ollama's arguments (pp = second request, 2220-token prompt):

| Variant | Prefill tok/s |
|---|---|
| Ollama's arguments (with `--mmproj`, verbosity 4) | 718 |
| without `--mmproj` | 855 |
| additionally verbosity 4 removed | 856 (no effect) |
| `--cache-ram 0` | 854 (no effect) |
| `--ctx-checkpoints 1`, `4`, or a larger `--checkpoint-min-step` | 855 (no effect) |
| `--ctx-checkpoints 0` | 1290 (+51 %) |

Context checkpoints cost about a third of the prefill of a hybrid (recurrent) model whatever their number, the vision projector about
10 %. They are also what lets a multi-turn conversation reuse the cached prefix, so the default stays. Both can be set per instance
without a code change: `LLAMA_ARG_CTX_CHECKPOINTS=0` (single-shot prompts, benchmark-style load) and dropping `--mmproj` (text-only models).
Stock Ollama has the same runner behaviour (605 tok/s in the cluster table).

### Layer 014 on the RTX 3060 (sm_86)

`llama-bench` PTQ1_0 q4_0 KV: tg128 27.76 -> 35.73 tok/s (+29 %), Prism 36.43 (98 %); pp512 477.7, Prism 512.5 (93 %).

## Layer 015: PTQ1_0 decodes through the generic path on cc < 6.1

Layers 010 to 013 made the generic MMVQ path faster than the planar FP32 decode kernel of layer 005 for PTQ1_0. 27B, q4_0 KV, `llama-bench`:

| Device | Planar (pp64 / tg32) | Generic (pp64 / tg32) |
|---|---|---|
| 1x M60 | 31.1 / 5.68 | 22.2 / 8.17 |
| 2x M60 | 30.6 / 5.67 | 22.0 / 8.28 |
| 1x M10 chip | 0.72 / 0.22 (pp32 / tg16) | 2.61 / 2.39 (pp32 / tg16) |

`mwp_eligible` therefore refuses PTQ1_0 unless `GGML_CUDA_MWP_PTQ1=1`; the planar prefill GEMM is lost for that type (M60 pp64 -29 %), decode gains 44 % (M60) and 11x (M10). Greedy output
(80 tokens) and perplexity (4.1335) are identical on the M60. PQ2_0 keeps the planar layout: its generic decode is only 4 % faster (10.87 vs 10.48 tok/s on 2x M60) while the planar prefill is 38 % faster.
Verified in the shipped image through Ollama on an M10 chip: Bonsai PTQ1_0 decode 2.56 tok/s.

## Rollout of the image with layers 001 to 015 (2026-12-01)

GitHub run 46520594930 (commit 7ffd0f8), `cuda12-maxwell` candidate `sha256:1b6163c66a5e2bebb6d356c172d24f84e6b7ad55d3a9869b1499340545ab064a`, now runs on the N02 pool and its eight single-GPU endpoints,
on N11-M10 and on the five N04 instances. N02 pool through Ollama (batch 512, `num_ctx` 8192): Bonsai PQ2_0 decode 10.31 / prefill 49.4 tok/s, qwen3.8:27b 6.75 / 48.9; no CUDA errors in the logs.
qwen3.6:35b on N04 (3 RTX GPUs, 28.06 GB in VRAM): 54.2 tok/s decode. N06-M10 has neither Docker nor Ollama.

## Rollout of the image with layers 001 to 016 (2026-12-01)

GitHub run 46557028300 (commit cf45122), `cuda12-maxwell` candidate `sha256:42e4e0af5643c094fc02cdb87d40a2df6802a3bf6fcb3a96bb1171b048cfe2f4`, runs on the N02 pool and its eight single-GPU endpoints, N11-M10 and the five N04 instances;
all healthy, no CUDA errors in the logs. N02 pool through Ollama (batch 512, `num_ctx` 8192): Bonsai PQ2_0 decode 11.11 (10.31 with layers 001-015) / prefill 47.2 (49.4) tok/s, qwen3.8:27b 6.69 / 48.9 (unchanged).
qwen3.6:35b on N04: 54.1 tok/s, 28.06 GB in VRAM. Layer 016 details: `docs/LAYER-016-BLOCK-LAYOUT-GEMM-2026-12-01.md`.
