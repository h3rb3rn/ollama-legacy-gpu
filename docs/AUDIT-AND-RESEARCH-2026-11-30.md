# Audit of the fork and literature review (2026-11-30)

Scope: every change, dead end and finding of the fork since the start of the performance campaign (Ollama v0.34 to v0.40.18, Bonsai 2.5 port,
Maxwell kernels), the claims that turned out wrong, and an evaluation of published techniques that could still raise performance.
Sources for the ledger are `PERFORMANCE-OPTIMIZATION-LOG.md`, `docs/FORK-VS-STOCK.md`, `docs/TUNING.md`, `CHANGELOG.md`,
`docs/MEASUREMENT-2026-11-29-bonsai25-maxwell.md`, the git history of both repositories and the measurements of this session.
Literature entries were found by web search and judged from abstracts and summaries; papers were not reproduced.

## 1. Ledger of changes

Status: **adopted** (default on), **opt-in** (switch, default off), **rejected** (tried, removed), **dead end** (cannot be done here).

### 1.1 Platform and operations (Ollama fork, September to November)

| Change | Status | Evidence / insight |
|---|---|---|
| Native CUBINs for CC 5.0 to 9.0 in one image | adopted | stock builds Maxwell only as PTX (JIT on first start); no JIT delay |
| Per-tier Flash Attention (`patch-ollama-fa.py`) | adopted | FA correct on Maxwell for single GPU (compute buffer 140 to 494 MiB instead of GiB); multi-GPU MoE failures were VMM peer mapping (below) and host RAM, not FA |
| VMM peer access limited to 8 devices | adopted | CUDA allows 8 peers per mapping; 12 GPUs failed with `peer mapping resources exhausted` |
| Tier fitting, greedy fill (`OLLAMA_FORCE_GPU_LAYERS`) | opt-in | optimal for single-stream latency (see 3.5); as a static env var it breaks large models (qwen3.8:27b OOM) |
| Dynamic GPU pool selection | adopted | small model on the fast pool, large model on all GPUs |
| Input layer (token embedding) in VRAM, nextn slot always counted in the fit | adopted | avoids 41/42 layers with an idle GPU |
| `LLAMA_PIPELINE_PARALLEL=0` | adopted on Maxwell pools | stock allocates fourfold host input buffers |
| CUDA graphs on legacy GPUs | opt-in | `GGML_CUDA_GRAPHS_LEGACY=1`; not re-measured this session |
| MTP draft denylist (`OLLAMA_DRAFT_NUM_PREDICT=0`) | adopted | racecheck found 256 hazards in cuBLAS `sgemm_32x32x32_NT_vec` (closed source, memcheck clean); cannot be fixed in the fork |
| `LLAMA_ARG_MMPROJ_OFFLOAD=false` on small GPUs | adopted | vision tower (5.4 GiB) otherwise pushed qwen3.5:4b to 0/34 layers |
| CLIP-margin patch | rejected | misdiagnosis, reverted |
| `ngram-simple` speculative decoding | dead end (see 3.2) | no gain on M60 with 12-token n-gram window |
| `--load-mode mlock` | rejected | no difference with enough RAM; N11-M10 has 15.5 GiB and thrashes |
| NUMA / ECC tuning | moot, later corrected | one NUMA node; ECC was in fact on for the N04 M60 (turned off with a reboot on 2026-11-30, 8192 MiB per chip) |
| `OLLAMA_MAX_BATCH_SIZE` patch | fixed | had silently not applied for a while; fail-closed anchors now |
| Batch 512 (N04 all, N02 pool) | adopted | qwen3.8:27b prefill 27.5 to 49.0 tok/s on the 4x M60 pool, decode unchanged |
| `OLLAMA_SCHED_SPREAD=false` | rejected | no effect on placement, llama.cpp fit spreads over all visible devices |
| Kolibri-1 architecture, `jev` decision type, `tojson` fix, NCCL guards | adopted | model support, no performance role |
| Rebase on v0.40.x, immutable candidate images, digest pinning, GitHub pipeline | adopted | every build tagged with its Ollama version |
| Fork image on RTX/GTX crashed every model (2026-09-16) | fixed later | cuda13-rtx variant; RTX instances run the GitHub image |
| Prefix-affinity router, quality gate, RPC pool | separate branch `feat/rpc-pool` | not in the main image; no `rpc-server` in the GitHub image |

### 1.2 Bonsai 2.5 port and Maxwell kernels (November)

| Layer | Content | Result |
|---|---|---|
| 001 to 003 | PQ2_0 / PTQ1_0 types, CPU and CUDA support on llama.cpp b12651 | Bonsai loads in Ollama; stock cannot |
| 004 | MMQ prefill path, PTQ1_0 four-lane vec_dot | cc >= 6.1 prefill |
| 005 | row-planar relayout + FP32 decode kernels (sm_5x) | PQ2_0 decode on 2x M60 7.6 to 9.6 tok/s at the time |
| 006 | cuBLAS row-slab fallback | the 248320x5120 output layer dequantized to 5 GiB F32 and OOM'd on 8 GiB cards |
| 007 | VMAD `dp4a` emulation, PQ2_0 multi-column kernel | cheaper integer dot on sm_5x, MTP verify cheaper |
| 008 | PTQ1_0 pair tables | decode ALU cut |
| 009 | fused prefill GEMM (`k_mwp_gemm`), ne11 2..128 | Bonsai prefill on the 4x M60 pool 29 to 39.6 tok/s (batch 64; +22 % from the SWAR decode); initial version was slower (per-element decode) |
| 010 to 012 | PTQ1_0 geometry: one warp, balanced vec_dot, four rows per block | RTX 2060 PTQ1_0 decode 16.2 to 25.9 tok/s; rows 2/4/8 = 24.25/25.8/22.6 |
| 013 | two rows per MMVQ block for cc < 6.1 (all quantized types) | qwen3.5:9b 1x M10 4.35 to 5.42, 2x M60 16.28 to 17.53, bit-identical |
| 014 | PTQ1_0 planar-transposed activations, one column, cc 7.5 to < 8.9 | RTX 2060 25.8 to 29.3, RTX 3060 27.8 to 35.7 tok/s (Prism 30.9 / 36.4) |
| 015 | PTQ1_0 decodes through the generic path on cc < 6.1 (planar opt-in) | M60 5.68 to 8.17, M10 0.22 to 2.56 tok/s; output and perplexity identical |

Dead ends and rejected experiments (kept out of the series):

| Experiment | Outcome |
|---|---|
| L2 prefetch in the generic MMVQ loop on cc < 6.1 | slower (M10 3.92 to 3.52, M60 15.2 to 13.3) |
| Mantissa decode / mixed LUT-mantissa decode for PQ2_0 on M10 | no gain over the LUT |
| `-sm tensor` | 2x M60 15.4 to 23.3 tok/s but different tokens than `-sm layer`; Bonsai aborts in `ggml-backend-meta.cpp`; needs `--shm-size` for 4 GPUs |
| MTP on Maxwell for Bonsai | no longer crashes (FP32 kernels avoid the cuBLAS race), but draft 1 gives +6 % only, stays off |
| Two warps per row (nwarps 2) for PTQ1_0 | slower than one |
| PT activation layout with emulated `dp4a` on cc < 6.1 (this session) | 6.7 +/- 3.1 tok/s on M60 against 8.17 generic, no gain; stays behind `GGML_CUDA_PTQ1_PT_MAXWELL=1` |
| Draft-model speculation (qwen3.5:0.8b for Bonsai PTQ1_0 on RTX 2060, this session) | acceptance about 60 %, but 1.3 to 2.1 tok/s against 11 to 21: the recurrent state must be restored and replayed after every rejection |
| `ngram-mod` (this session) | never drafted in 200 tokens (default minimum 48), no effect |

### 1.3 Claims that were wrong or incomplete (corrected)

1. **"PrismML's activation layout is a large port."** The SoA layout is only used on Ada and newer. On Turing and Ampere Prism uses the planar-transposed
   layout with a self-contained kernel; it is ported as layer 014. The gap had been mis-scoped.
2. **"Planar FP32 decode kernels are faster on Maxwell."** True when layer 005 was written; layers 010 to 013 improved the generic path so much that for PTQ1_0
   the planar decode is now 31 % (M60) and 91 % (M10) slower, for PQ2_0 on 2x M60 on par (10.48 vs 10.87). Only the planar prefill GEMM still wins (pp64 +38 %).
   Layer 015 acts on this; PQ2_0 keeps the planar layout because the GEMM needs it.
3. **"Ollama runs used a 262144 context."** `bench.py` sets `num_ctx` 8192 per request, which overrides the environment. Corrected in the measurement document.
4. **"Stock prefills qwen3.8:27b at 23.9 tok/s."** An artefact of the batch and fit variables of my test containers. With identical, minimal environments stock reaches 394 tok/s (fork 440 in the first run, fair rerun below).
5. **"Phase 7: speculative decoding does not fit bandwidth-bound GPUs."** The reasoning was backwards: a bandwidth-bound decode is the case where verifying k tokens costs about as much as one. The negative result stands for `ngram-simple` on those prompts, not for speculation in general (see 3.2).
6. **"Fork at 97 % of Prism."** Compared Ollama API numbers with `llama-bench` numbers; superseded by the like-for-like table.
7. **Layer 014 changes greedy output.** The summation order differs from the generic kernel; perplexity in the decode path moves by 0.05 %. Only PTQ1_0 on Turing/Ampere is affected.

### 1.4 Insights worth keeping

* Decode is bandwidth-bound on every GPU of the fleet; the Maxwell roofline (M60 127 GB/s read ceiling, M10 chip 74 GB/s) was reached to 77 % (M60) and 41 % (M10) by the best kernels.
* The Ollama runner (`llama-server`) loses a third of the prefill of hybrid models to context checkpoints and about 10 % to the vision projector; raw kernels are on par or ahead of Prism (like-for-like table in the measurement document).
* Stock Ollama and the fork equal each other on models both can run (qwen3.5:9b decode 35.41 vs 35.44); the fork wins on load time (309 s vs 119 s for qwen3.6:35b), prefill (+28 %) and decode (+8.6 %) through placement and batch settings.
* Placement decides more than kernels on the heterogeneous cluster: the stock runner and the fork pick different GPU shares (stock 7.3/6.7/6.4 GiB, fork 3.3/8.6/8.3 GiB on qwen3.6:35b).

## 2. Literature evaluated

Verdicts use: **apply** (worth building now), **prototype** (worth a measured experiment), **track** (needs engine work first), **skip** (does not fit this stack).

| Technique | Source | What it does | Fit for this stack | Verdict |
|---|---|---|---|---|
| Activation-side lookup tables for low-bit GEMV (T-MAC, bitnet.cpp TL1/TL2, LUT-GEMM) | [T-MAC](https://arxiv.org/abs/2407.00088), [bitnet.cpp](https://arxiv.org/html/2502.11880v1), [LUT-GEMM](https://arxiv.org/abs/2206.09557), [LUT Tensor Core](https://www.microsoft.com/en-us/research/publication/lut-tensor-core-lookup-table-enables-efficient-low-bit-llm-inference-acceleration/) | precompute partial sums of activations per weight bit pattern, replace multiply-add by lookup-add | M10 decode is ALU/LDS-bound (30 of 74 GB/s); PQ2_0/PTQ1_0 are exactly the formats these papers target; GPU version stores tables in shared memory | **prototype** in the microbenchmark (`scripts/microbench`) |
| Contextual / activation sparsity (TEAL) | [TEAL](https://arxiv.org/abs/2408.14690) | zero small activations, skip the matching weight channels; 1.5x at 40 % sparsity on Llama | needs column-wise weight access; ggml rows are row-major with 128-weight blocks; lossy and calibrated per model | **track** (opt-in, quality gate) |
| Speculative decoding with hybrid / recurrent targets | [SpecLA](https://arxiv.org/pdf/2607.16673), [TreeWY](https://arxiv.org/pdf/2608.20961), [HybridSpec](https://arxiv.org/pdf/2611.04055), [Multi-Future Drafting](https://arxiv.org/pdf/2611.13017), [ReplaySSM](https://tridao.me/blog/2026/replayssm/) | verify draft tokens read-only and commit only the accepted path instead of snapshotting state per token | explains the measured collapse (1.3 to 2.1 tok/s); qwen3.5/3.6/3.8 are Gated DeltaNet hybrids; this is the largest unrealised decode lever | **track**: needs a rollback-free verification in the GDN kernel |
| EAGLE-3 and trained draft heads | [EAGLE-3](https://arxiv.org/html/2503.01840v3) | draft head fed with multi-layer features | needs a trained head per target; the server already lists `draft-eagle3` | **skip** until a head exists for these models |
| Lookahead / prompt lookup / SSSD | [Lookahead](https://arxiv.org/abs/2402.02057), [SSSD](https://arxiv.org/html/2411.05894v2), [prompt lookup](https://www.github.com/apoorvumang/prompt-lookup-decoding) | draft from the context without a model | no gain on our prompts; hybrid state restore applies too | **skip** (measured) |
| Asynchronous pipelined speculation (PipeInfer) | [PipeInfer](https://arxiv.org/abs/2407.11798) | overlap draft and verify across pipeline stages, tolerate low acceptance | layer-split pools run one GPU at a time; the idea needs working speculation first | **track** |
| Heterogeneous GPU placement (Helix, HexGen, Mélange) | [Helix](https://arxiv.org/abs/2406.01566), [HexGen](https://arxiv.org/abs/2311.11514), [Mélange](https://arxiv.org/abs/2404.14527) | place layers by max-flow / MILP over GPU speed and links; mix GPU types by cost | for one stream the optimum is to fill the fastest GPUs first, which is what greedy fill does (3.5); for several concurrent streams a balanced split would raise throughput | **apply as documentation**, **prototype** balanced split for multi-stream pools |
| Prefill / decode disaggregation (Splitwise, DistServe, HexGen-2) | [DistServe](https://arxiv.org/html/2401.09670v3), [HexGen-2](https://arxiv.org/abs/2502.07903) | separate hardware for compute-bound prefill and bandwidth-bound decode | our fast GPUs are better at both; KV transfer over PCIe/1 GbE costs more than it saves for a single user | **skip** (prefix-affinity routing in `feat/rpc-pool` covers the multi-agent case) |
| Chunked prefill, stall-free scheduling | [Sarathi-Serve](https://arxiv.org/abs/2403.02310) | bound prefill tokens per iteration so decodes are not stalled | instances run one slot (`NUM_PARALLEL=1`) | **skip** until concurrent slots are used |
| KV cache compression | [KIVI](https://arxiv.org/abs/2402.02750) | 2-bit asymmetric keys/values | q4_0 KV is already in use; only a quarter of the layers of the hybrids have a KV cache | **skip** (memory, not speed) |
| MoE expert offloading and caching | [Fiddler](https://arxiv.org/pdf/2402.07033.pdf), [MoE-Infinity](https://arxiv.org/html/2401.14361v2), [HOBBIT](https://arxiv.org/html/2411.01433v2) | CPU compute for missing experts, activation-aware caches, mixed-precision experts | relevant only for models above VRAM, e.g. `qwen3.8-flash-next:125b-a6b` (120 GB on 114 GiB VRAM); `--n-cpu-moe` exists | **track** |
| Megakernels / whole-model kernels | [Hazy Research](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles), [Mirage MPK](https://arxiv.org/abs/2512.22219), [FlashFormer](https://arxiv.org/html/2505.22758v1) | one persistent kernel per forward pass | launch overhead is about 5 % of a Maxwell token (5 to 8 us x 900 kernels at 100 ms), all of it already hidden by CUDA graphs where enabled | **skip** |
| Quantized / overlapped tensor-parallel communication | [Echo](https://arxiv.org/pdf/2610.14277), [Flash Communication](https://arxiv.org/pdf/2412.04964), [PipeMax](https://arxiv.org/pdf/2605.02189) | cut all-reduce cost on PCIe | `-sm tensor` already changes tokens and aborts on Bonsai; the papers favour pipeline parallelism on PCIe boxes, which is our setup | **skip** |

## 3. Experiments run for this review

### 3.1 Maxwell decode: generic against planar (Bonsai 27B, q4_0 KV, `llama-bench`)

| Device | Type | Planar (pp64 / tg32) | Generic (pp64 / tg32) |
|---|---|---|---|
| 1x M60 | PTQ1_0 | 31.1 / 5.68 | 22.2 / 8.17 |
| 2x M60 | PTQ1_0 | 30.6 / 5.67 | 22.0 / 8.28 |
| 2x M60 | PQ2_0 | 34.7 / 10.48 | 25.1 / 10.87 |
| 1x M10 | PTQ1_0 | 0.72 / 0.22 (pp32 / tg16) | 2.61 / 2.39 (pp32 / tg16) |

PQ2_0 does not fit one M10 chip, so no single-chip row. After layer 015 the default for PTQ1_0 is the generic column.
A run on three M10 chips that showed 0.27 tok/s did not reproduce when repeated in isolation (2.46 tok/s) and ran at the same time as a model load on the same host; it is not used.

### 3.2 Speculative decoding on Bonsai PTQ1_0, RTX 2060, `llama-server`

| Mode | code / json / prose tok/s | Draft tokens accepted |
|---|---|---|
| none | 11.1 / 11.8 / 21.2 | n/a |
| `draft-simple`, qwen3.5:0.8b, n-max 4 | 1.6 / 2.1 / 1.3 | 119/200, 146/172, 102/220 |
| `ngram-mod` | no drafts generated | 0 |

The baseline varies by prompt because the first request of each server start carries warm-up; the order of magnitude of the collapse is not in question.

### 3.3 Why Ollama's runner prefills below `llama-bench` (qwen3.6:35b, two RTX 3060)

See the measurement document: context checkpoints cost about a third (1290 against 855 tok/s without them), the vision projector about 10 %; verbosity and `--cache-ram` do nothing.

### 3.4 Fair stock-against-fork run, three RTX GPUs, identical minimal environment (`bench.py`, `num_ctx` 8192)

| Model | Stock decode / prefill / load | Fork decode / prefill / load |
|---|---|---|
| qwen3.6:35b | 49.1 / 537 tok/s / 309 s | 53.3 / 686 tok/s / 119 s |
| qwen3.8:27b | 16.1 / 394 tok/s / 100 s | 17.0 / 344 tok/s / 227 s (single `bench.py` run each, disk-cache noise in the load times) |

Repeat for qwen3.8:27b, two rounds, page cache warmed, prefill of three further 2232-token prompts per container (identical in both rounds): stock 331.6 tok/s, fork 379.6 tok/s (+14 %). The single-run gap in the table above (344 against 394) was noise. Both used `-b 1024 -ub 1024` and a context of 8192; stock spread the model over three GPUs (5.1/4.7/5.3 GiB), the fork log lists buffers of 8.7 and 7.1 GiB on two GPUs and none on the third.

### 3.5 Greedy fill is the latency-optimal split for one stream

In a layer pipeline one token visits every GPU in turn, so its time is the sum over GPUs of (bytes on that GPU) / (bandwidth of that GPU). Moving bytes from a slower to a faster GPU
always lowers the sum, so the minimum fills the fastest GPUs first and spills only the remainder, which is the greedy fill of the fork. A balanced split only helps when several
independent requests keep all stages busy.

## 4. Roadmap by expected value

| # | Item | Expected gain | Effort | Risk to other models |
|---|---|---|---|---|
| 1 | Layer 015 rollout (generic PTQ1_0 decode on Maxwell) | M60 +44 %, M10 11x for PTQ1_0 | done, in build 46520594930 | none (Bonsai type, cc < 6.1) |
| 2 | Layer 014 rollout (PT layout, Turing/Ampere) | RTX 2060 +13 %, 3060 +29 % for PTQ1_0 | done, in the same build | none (Bonsai type, cc 7.5 to < 8.9) |
| 3 | GEMM that reads the original block layout, so prefill keeps its +38 % without the planar layout | PTQ1_0/PQ2_0 prefill on Maxwell without losing generic decode | medium | none (Bonsai types) |
| 4 | Activation-side LUT kernel (T-MAC style) for M10 decode, microbenchmark first | 1.3 to 1.6x on M10 if LDS conflicts allow, unproven | high | none (Bonsai types) |
| 5 | Rollback-free speculative verification for GDN hybrids | potentially 1.5 to 2x decode on all Qwen3.5/3.6/3.8 models | very high | touches every hybrid model, needs golden tests |
| 6 | Per-instance `LLAMA_ARG_CTX_CHECKPOINTS=0` for single-shot workloads | +51 % prefill on hybrids, loses prompt reuse | none (env var) | none when set per instance |
| 7 | Balanced split for multi-stream pools | throughput under concurrency, not latency | medium | none |
| 8 | Activation sparsity (TEAL) | up to 1.5x, lossy | very high | quality gate required |

## 5. Addendum 2026-12-01: PCIe links on N04-RTX, speculation cost breakdown

* `nvidia-smi` on N04-RTX: every RTX card (indices 0, 1, 2, 3, 6) and the GTX 1060 train at **PCIe Gen1 x1** (`pcie.link.gen.max` 1, width 1 of 16); the Tesla M60 sit on Gen3 x16 and the M10 on Gen3 x8.
  Measured `cudaMemcpy` rate on the RTX 2060: 0.21 GB/s device to host, 0.19 GB/s host to device (150 MiB in 0.75 s). Consequences measured or derived this session:
  model loads of 20 to 30 GB take minutes (qwen3.6:35b 119 to 309 s), a 150 MiB recurrent-state checkpoint costs about 0.75 s, and a speculative round of a hybrid model costs about one second even at 100 % acceptance.
  The prefill loss from context checkpoints (section 3.3) is the same effect. These are slot or riser properties of the host, not of the software; a Gen3 x8/x16 slot would remove them.
* Speculation on hybrids, details and the rejected patch: `docs/SPEC-DECODING-GDN-2026-12-01.md`. Root cause: `need_n_rs_seq()` enables the in-VRAM rollback only for MTP, EAGLE3 and DFlash types, so `draft-simple` and n-gram fall back to host checkpoints.
  `draft-mtp` runs without a crash on Bonsai but is not faster than the quiet baseline on the RTX 2060 (22 to 28.7 against 28.6 tok/s); `OLLAMA_DRAFT_NUM_PREDICT=0` stays.

* Speculation on a Gen3 x16 Tesla M60 (2026-12-01, same server, Bonsai PTQ1_0 target, qwen3.5:0.8b draft): no speculation 8.1 tok/s; `draft-simple` 1.3 to 2.0 tok/s with 60 to 90 % acceptance.
  The collapse therefore does not come from the x1 link alone. Verifying several tokens does not amortise the weight decode on Maxwell: PQ2_0 on 2x M60 takes about 0.31 s for a four-token batch
  (12.95 tok/s) against 0.092 s for one decode step (10.87 tok/s), i.e. about 3.4 decode steps, measured while other jobs shared the hosts (the numbers scatter, pp6 came out below pp4).
  A bandwidth-bound decode only profits from speculation when k columns cost about as much as one; here they cost about k times as much. Roadmap item 5 (rollback-free verification for GDN hybrids) is
  therefore **downgraded**: it needs a decode-once multi-column kernel for PTQ1_0 and PQ2_0 first, and even then the best case on an M60 is a modest gain. It stays worthwhile on Ampere/Turing, where the one-column kernel is already bandwidth-bound.

## Addendum 2026-12-01: decode-once multi-column MMVQ (rejected)

Integer decode-once multi-column kernels for PQ2_0/PTQ1_0 on cc<6.1 were built and measured on a Tesla M60.
They were 0-20 % slower than the baseline: the cost is the emulated dp4a (VMAD) per column, not the weight decode
(1 column already ALU-bound: 315 us vs ~154 us read time; 4 columns cost 3.5-5.2x). No layer 017 from this strand.
Open idea (not built): FP32-FMA kernel on F32 activations, column tile 8; it changes the summation order and would need the perplexity gate.
Evidence: docs/evidence/rejected-mc-decode-once-RESULT.md, docs/evidence/rejected-017-integer-mc.diff.

## Addendum 2026-12-01: backend sampling matrix (opt-in decision)

`LLAMA_ARG_BACKEND_SAMPLING=1` (logits stay on the GPU; avoids ~1 MB/token readback over the 2.5 GT/s x1 ports of N04):
- 1x RTX 2060 qwen3.5:9b: 39.3 -> 48.3 tok/s (+23 %), identical md5.
- 2x M60 gpt-oss:20b 24.0 -> 26.9 (+12 %), qwen3.5:9b 15.4 -> 17.2 (+12 %); greedy hash identical, JSON format and stop sequences correct.
- 3x RTX qwen3.8:27b 17.4 -> 18.1 (+4 %), greedy identical. The qwen3.6:35b cluster rows are invalid (runner failed to create_context while the VRAM was shared with other loads; both on and off failed).
Decision: stays opt-in per instance. Seeded temperature>0 sampling uses a different RNG stream than stock, which would violate the "identical to stock" priority if it were the default.

## Addendum 2026-12-01: FP32-FMA multi-column kernel (rejected) and clock check

FP32-FMA decode-once kernel (ne11 2..8, cc<610, `GGML_CUDA_MWP_MC`): perplexity unchanged (4.1335), k=1 path untouched, but the k<=1.6x gate is missed
(PTQ1_0 k=4 2.03x vs 2.9x before; PQ2_0 slower than generic). For PTQ1_0 k=3..6 it is 12-29 % faster than generic, not enough for speculation.
Evidence: docs/evidence/rejected-mc2-fp32-fma-RESULT.md and rejected-017-fp32-mc.diff.
The agent measured at application clock 557 MHz (N02 GPUs 4-11 are not pinned, only GPUs 0-3 are by nvidia-pool-app-clocks.service).
Check: under sustained load the SM clock auto-boosts to ~1075 MHz; pinning GPU 4 to 1177 MHz gave no decode change (qwen3.5:4b 25.5 -> 25.7 tok/s, prefill 135.3 -> 135.2).
Short micro-benchmarks therefore under-state M60 throughput; real workloads are not clock-limited. Pinning reverted.

## Addendum 2026-12-01: backend sampling enabled by default on the pools (user decision)

The user asked for performance for agentic coding harnesses (opencode etc.) and approved enabling `LLAMA_ARG_BACKEND_SAMPLING=1` by default.
Rolled out (compose `environment:` or `.env.*` file, backups `*.bak-pre-backendsampling`): N11 `ollama`; N02 `ollama-m60-pool` and `ollama-m60-gpu4..11`;
N04 `ollama-m60-guard`, `ollama-m10`, `ollama`, `ollama-2060a`, `ollama-2060b`. All healthy, no CUDA errors.
Measured after rollout: M60 single chip qwen3.5:4b 25.7 -> 30.05 tok/s (+17 %); RTX 2060 qwen3.5:9b 36.1 -> 48.9 tok/s (+36 %, with the --no-op-offload wrapper).
Verified before: greedy output identical, JSON format, stop sequences, tool calls (qwen3.6:35b, off/on both return the same read_file call).
Known difference: temperature>0 with a fixed seed draws from another RNG stream than stock. Kill switch: remove the variable and recreate the container.
Test-harness pitfalls found while measuring (not product bugs): containers started without `OLLAMA_AUTO_OPTIMIZE=0` let the proxy reload the model on follow-up requests,
`OLLAMA_GPU_AUTODETECT=0` requires CUDA_VISIBLE_DEVICES, and client timeouts shorter than the ~120 s model load cancel the load.

## Addendum 2026-12-01: cuda13-rtx A/B on RTX 2060

Same wrapper (--no-op-offload), env file and backend sampling; qwen3.5:9b, 2232-token prompt, two runs each.
cuda12-maxwell (ARCHS 500..900): decode 48.77 / 48.97 tok/s, prefill 1013.3 / 1013.2.
cuda13-rtx (ARCHS 750,800,860,890,900,1000,1200): decode 49.08 / 49.00, prefill 1005.7 / 1008.1.
Decode +0.3 %, prefill -0.6 %: no measurable benefit, RTX pools stay on cuda12-maxwell. cuda13-rtx is the image for Blackwell (sm_120 compiled, verified in the runtime ARCHS line).
Also measured: qwen3.6:35b on 4x M10 (N04 `ollama-m10`, backend sampling on): decode 14.24 tok/s, prefill 27.2 tok/s (2231 tokens), load 119 s.

## Addendum 2026-12-01: backend sampling on the production RTX cluster (qwen3.6:35b, 3 GPUs behind the x1 Gen1 ports)

Same instance (`ollama`, wrapper `--no-op-offload`, ctx 262144), before/after the rollout, greedy, 150 tokens:
- before (backend sampling off): decode 54.1 tok/s (measured after the v0.40.18 rollout)
- after (on): decode 89.6 / 91.6 tok/s, prefill 1243 tok/s (2232 tokens; fork test without wrapper 937, stock 605)
Per token 18.5 ms -> 11.0 ms: the ~7 ms saved is the logit read-back (~1 MB for vocab 248320) over the 0.2 GB/s PCIe port plus the host sync, as predicted by the topology analysis.
This is the largest single gain on N04 and is a workaround for the ASM2824 downstream ports training at 2.5 GT/s x1.

## Addendum 2026-12-01: qwen3.6:35b on 4x Tesla M10, stock Ollama 0.24.0 vs fork

Stock `ollama/ollama:0.24.0` on N11 (4x M10, CC 5.0): GPU discovery finds no device (`initial_count=0`, `inference compute id=cpu`), so the model runs on the CPU
(the user's reference measurement was 3.5 tok/s, consistent with CPU inference); with the shared store it also failed with HTTP 500 in our container run.
The fork supplies the Maxwell CUDA build, so the entire GPU path (not a tuning step) is what turns ~3.5 tok/s into ~10 tok/s.
Clean A/B on the same four M10 chips (N04, qwen3.6:35b, ctx 8192, greedy, 150 tokens, prompt 2232):
old fork image 4b3e08b8 7.78 tok/s / 26.5 prefill; new image (backend sampling off) 9.53 / 27.3; new image + backend sampling 10.15 / 27.3; + batch 512: 10.25 / 50.6 (prefill +85 %).
Production `ollama-m10` (extra settings, batch 64) measured 14.2 tok/s decode and 27.2 prefill; not reproducible with the plain test container, so 10.2 is the comparable number.
N02 pool (4x M60) qwen3.6:35b: decode 29.6 tok/s, prefill 148 (load 120 s), backend sampling on.
Test-harness pitfall: containers with OLLAMA_AUTO_OPTIMIZE=0 listen on 11435 unless OLLAMA_INTERNAL_PORT=11434 and OLLAMA_HOST are set (connection reset otherwise).

## Addendum 2026-12-01 (later): correction on N11 and the stock 0.24.0 comparison

The previous addendum claimed stock 0.24.0 cannot see Maxwell. That was wrong: stock 0.24.0 detects M10 (CC 5.0, N04 and N11 after reboot) and M60 (CC 5.2, N02) via its cuda_v12 library.
Root cause on N11: the four M10 had fallen off the bus on 2026-11-29 15:54 (Xid 79, "GPU Reset Required") and were never reset; `ollama` ran CPU-only (`inference compute id=cpu`)
while Docker reported it healthy. The user's 3.5 tok/s reference is therefore most likely CPU inference caused by the dead GPUs, not stock-on-M10 performance.
N11 was rebooted (authorised); GPUs are back. Fork production instance on N11 after the reboot, qwen3.6:35b, batch 64: decode 13.52 tok/s, prefill 21.3 (load 63 s).
Stock 0.24.0 cannot load the current qwen3.6:35b blob at all (`unable to load model`, the model carries nextn/MTP tensors and newer metadata), so no stock number exists for this model.
Process fix: post-rollout verification must check the `inference compute` lines (GPU count), not only the container health status; Xid 79 on any Tesla host needs a reboot.

## Addendum 2026-12-01: LUT / prmt decode experiment on M60 (rejected)

Microbenchmark (median of 3 runs, one M60 chip, shapes of Bonsai 27B): PQ2_0 prmt with masked selector 0.87-1.0x; shared-memory table (T-MAC style) 1.00-1.13x, gain from geometry/relayout not from the table;
prmt register table 0.3-0.4x (reads 4x the weight bytes). Even a zero-ALU kernel would reach only 1.41/1.25/1.19/1.18x over the current kernel, so the 1.3x gate is impossible on three of four shapes.
The claim "prmt tables give 2x ALU" is refuted: a VMAD costs 2 issue slots, not 4. PTQ1_0 re-encoding to 2 bit would reach 1.11-1.45x but costs 21 % more weight memory, breaks the layer-016 prefill GEMM and makes split-K non-deterministic: not implemented.
Side finding: the current PQ2_0 decode on cc<6.1 (R=2 rows, 4 warps) is 1.01-1.18x slower than R=4 rows, 1 warp in the microbenchmark (K=5120: 40 blocks over 4 warps unevenly); to be verified in llama-bench.
Evidence: docs/evidence/rejected-lut-decode-RESULT.md.

## Addendum 2026-12-01: stratallm.org / Strata (assessment)

Secondary community site about the Niko1221/Strata engine (MIT; own C++/CUDA engine with vendored ggml). Techniques: frequency-based hot-expert cache in VRAM, router-predicted prefetch into the page cache (Linux file path), MTP draft + prompt lookup,
own MMQ kernels. Minimum GPU unclear (CMake comment sm_80, benchmarks down to sm_60/61); Maxwell not supported. Expert streaming needs fast PCIe, useless on the 0.2 GB/s x1 ports of N04.
Not adopted. Candidate experiment: expert tensors to CPU (-ot exps=CPU) for qwen3.8-flash-next:125b (120 GB) on N02/N04 against the layer split.

## Addendum 2026-12-01: split mode tensor on 4x M60 (rejected)

`LLAMA_ARG_SPLIT_MODE=tensor` against the default layer split on 4 M60 chips (decode / prefill, tok/s): qwen3.5:9b 19.5/104 -> 20.0/69; gpt-oss:20b 27.2/88 -> 29.4/50 (output diverges: number list); qwen3.6:35b 28.7/76.5 -> 19.5/26 (output diverges later in the text).
Decode gains at most +8 %, prefill drops 35-65 %, outputs are not identical. Layer split stays. Bug found (only reached with the tensor split): the tensor branch of `llama_prepare_model_devices` does not drop the devices
enumerated twice through the second load of libggml-cuda.so (8 devices on 4 chips, NCCL fails, 2.5 tok/s); the layer branch filters by device_id. A dedupe in the tensor branch would fix it; not built because the mode brings no gain.
Evidence: docs/evidence/rejected-split-mode-tensor-RESULT.md.

## Addendum 2026-12-01: MTP retest on a single M60 (Xid 31 not reproduced, no gain)

Image 42e4e0af, one M60 chip, 0 Xid and 0 CUDA errors with `OLLAMA_DRAFT_NUM_PREDICT` 0/2/3, default batch and production batch 64, and an ~11k-token prompt.
qwen3.5:4b: MTP off 25.3 tok/s, draft 2 19.0, draft 3 15.3 (acceptance 23-30 %): slower. Bonsai PTQ1_0-mtp: off 5.8, draft 2 7.5 (+30 %, acceptance 60-67 %, noisy), draft 3 5.9.
Outputs are not always identical to the non-MTP run (verification uses other kernels than the one-column decode), texts stay coherent.
The earlier crash was seen with qwen3.6:35b on the 4-GPU pool; that case was not retested. `OLLAMA_DRAFT_NUM_PREDICT=0` stays the default (stock-identical output); `draft_num_predict 2` is an opt-in per request for Bonsai only.
Evidence: docs/evidence/mtp-retest-m60-RESULT.md.

## Addendum 2026-12-01: layer 017, PQ2_0 decode with R=4 rows and one warp on cc<610

llama-bench on one M60 (Bonsai 2.5 27B PQ2_0, 3 runs, medians): tg64 10.42 -> 12.41 tok/s (1.19x), tg128 10.39 -> 12.38, pp64 35.05 -> 35.12 (unchanged).
Perplexity via the decode path (-b 1 -ub 1): 4.1363 (R=2) vs 4.1353 (R=4), reference 4.1335, both within 0.5 %. Kill switch `GGML_CUDA_MWP_PQ2_R4=0`. Only PQ2_0, cc<610, one column; the small_k path (K<4096) keeps priority.
M10 not measured yet (chips busy at the time); to be verified end to end with the built image on N06.
Evidence: docs/evidence/layer-017-pq2-r4-RESULT.md. Note: the RPC patch on `test/bonsai-rpc` is also numbered 017 and must be renumbered to 018 when the branches are merged.

## Addendum 2026-12-01: 4x Tesla M10 (N11), fork image 42e4e0af, exclusive GPUs, batch 512, FA + Q4 KV, SCHED_SPREAD

Decode / prefill tok/s, backend sampling off -> on:
Bonsai 2.5 27B PQ2_0 2.92/10.5 -> 2.85/10.5; PTQ1_0 2.36/9.0 -> 2.25/9.0; qwen3.8:27b Q4_K_M 1.61/3.2 -> 1.53/3.2; qwen3.6:35b 8.79/45.4 -> 8.97/45.8.
Earlier (before the Maxwell kernels): Bonsai PQ2_0 1.9/12.8, PTQ1_0 0.34/11.8, qwen3.8:27b 1.25/2.0 on 4x M10 (N04).
Backend sampling on M10: dense models -3..-12 %, only the MoE model gains (+2 %), gpt-oss:20b -12 % (reproducible): it is not enabled on M10 pools (decision pending the analysis of strand D).
(A first run of this matrix was invalid: the production instance had loaded qwen3.6:35b on the same GPUs and the test hit CUDA out of memory. The production container is stopped during exclusive tests.)

## Addendum 2026-12-01: layers 018/019, backend sampling on small GPUs

Root cause of the sampler slowdown on 4x Tesla M10 for chains without top-k (top_k=0, top_p=0.9): the backend top-p sampler gathers the 201k sorted logits with `ggml_get_rows` on a (1 x n_vocab) matrix;
`k_get_rows_float` launches 201,088 blocks of 256 threads with one working thread each; on a 5-SM chip this takes 9423 ms instead of 54 ms per 300 tokens (~31 ms per token).
Effect with top_k=0/top_p=0.9: gpt-oss:20b 10.0 -> 7.6 tok/s (-24 %), qwen3.5:9b -27 %, qwen3.6:35b -34 %. With the Ollama default top_k=40 backend sampling is equal or faster (+0..+9 %).
Layer 018: one-thread-per-row kernel for rows of at most 8 elements and at least 1024 rows (pure copy, bit-identical on every GPU). The kernel falls to 57 ms; top_k=0/top_p=0.9 reaches 9.5-9.8 tok/s instead of 7.6.
Layer 019: chains without top-k stay on the host (as with backend sampling off; `LLAMA_BACKEND_SAMPLING_WIDE=1` re-enables them on the device). Gate: no model slower than with backend sampling off.
Greedy output and fixed-seed sampling md5 identical (off / on / fix). Open: top_k=40/top_p=1.0/temperature=1.0/seed=1 through Ollama returns varying md5 with backend sampling on, i.e. seeded sampling is not reproducible on pools that run backend sampling.
The agent could not reproduce the -12 % of gpt-oss:20b seen in my N11 runs (it measured +5 %); the difference is unexplained (hosts, batch defaults). Evidence: docs/evidence/layer-018-019-backend-sampling-m10-RESULT.md.

## Addendum 2026-12-02: model load speed is hardware-limited on N04 and N02 (and why a tmpfs cache would not help)

N04 and N02 both have 125 GB RAM; 101-106 GB of it is already page cache and the qwen3.6:35b blob (20.2 GiB) is fully cached on both (fincore); `dd` from it reads at 6.1-6.4 GB/s, the SATA SSDs (no NVMe) are not involved (atop on N02: ~2 MB/s disk read in the load interval).
During a model load the PCIe RX of one M60 chip is a constant ~220 MB/s (nvidia-smi dmon), CPU 65-70 % idle. `lspci -vv` shows that the downstream ports of the ASM2824 switch on N02 (05:02.0, 05:03.0, 05:07.0) are, like on N04, 2.5 GT/s x1 (LnkCap and LnkSta),
while the GPUs themselves report Gen3 x16 on the board side of the PLX bridge; an earlier note that N02 is "PCIe 3.0 x16" was wrong. The 2 chips of an M60 board share one such port.
Consequences: a RAM disk (tmpfs) would only copy what the page cache already holds; loading a 28 GB model takes ~2 minutes whatever the storage; expert streaming over these links (Strata, llama.cpp-v100 style) cannot work on N02/N04.
Measure/avoid reloads instead (keep_alive, constant context, one model per pool). N04 atop was failing (missing /var/log/atop); fixed.

## Addendum 2026-12-02: expert routing skew and tiering feasibility (qwen3.6:35b)

Routing trace (4 prompt classes, 4x M10): the top 10 % of the experts take 60-76 % of the decode accesses, the top 25 % take 84-93 %; 44-52 % of a token's experts were already active for the previous token.
A static profile is class dependent (50 % cache: 94-96 % hits with its own profile, 65-90 % with a pooled profile of the other classes). SLRU with one global pool: 91.5 % at 30 % cache size, 97.5 % at 50 %. A 512-token prefill batch touches 77-80 % of all experts per layer.
Host-to-GPU is 0.194 GB/s on both N02 (M60) and N04 (M10), pinned or not (x1 Gen1 uplink); one expert costs 9.8 ms (35B, 1.9 MB) / 16.9 ms (125B, 3.28 MB) to copy.
Conclusion: expert tiering by copying over these links is not worthwhile (at most 1-2.5 tok/s extrapolated for the 125B). Cold experts computed on the CPU would give ~3.6-4 tok/s for qwen3.8-flash-next:125b on N04 only (85 % of the experts in VRAM; N02 63 %; N11 impossible). Extrapolated from the 35B curves, not measured; trace the 125B and measure the CPU matvec rate on the EPYC 3151 before building anything.
Evidence: docs/evidence/expert-trace/.

## Addendum 2026-12-02: rollout of layers 017-019 (image 6705ffee, GH run 46736226120, commit 058f91f)

Checks before the rollout (N11, 4x M10, image 6705ffee against 42e4e0af): greedy md5 over three prompts identical for Bonsai PQ2_0, Bonsai PTQ1_0 and qwen3.6:35b. Layer 017 gives no gain on M10 (2.92 -> 2.93 tok/s; sm_50 keeps the planar PQ2_0 kernel, the R=4 path serves cc 5.2),
+19 % on M60. Backend sampling on the M10 pools: Bonsai -2 %, qwen3.6:35b equal, default sampling -6 % (single run) -> switched off there; the top_k=0/top_p=0.9 case no longer regresses (8.38 vs 8.36 tok/s).
Rolled out (digest-pinned, GPU-count check added to the rollout script: the `inference compute` lines must show at least one non-CPU device): N11 `ollama` (backend sampling off, batch 512); N04 `ollama`, `ollama-2060a/b`, `ollama-m60-guard`, `ollama-m10` (backend sampling off, batch 512);
N02 `ollama-m60-pool` and `ollama-m60-gpu4..11`. All healthy, GPUs detected. N06 still runs the local image copy of 42e4e0af and is updated after the open tests. Backups: `*.bak-pre-017`, `*.bak-pre-bonsai014`, `*.bak-pre-backendsampling`.

## Addendum 2026-12-02: R=4 rows for standard quantisations and cuBLAS algorithm choice on Maxwell (not adopted)

F1: R=4 rows with 4 warps in the MAXWELL MMVQ table is bit-identical (greedy md5, perplexity -b 1 -ub 1; R=4 with 1 warp is not: the reduction order changes). Speed against layer 013: M60 qwen3.5:9b 1.047x, gpt-oss:20b 1.015x; M10 qwen3.5:9b 1.14x but qwen3.5:4b 0.88x.
The gate (>= 1.05x on M60 and M10) is missed and the M10 result is inconsistent; the patch stays an opt-in (`GGML_CUDA_MWP_STD_R4=1`, default off) in docs/evidence, not part of the series. N02 measurements were noisy (shared 4 cores with production load).
F2: no cuBLAS GEMM algorithm (DEFAULT, 0..23) beats the default cublasSgemm for the dequantised prefill on M60/M10 (best 1.07x, within noise; ALGO6 slower at pp2048; 0 and 14-23 are rejected on cc 5.2). No patch.
Evidence: docs/evidence/rejected-std-mmvq-r4-cublas-algo-RESULT.md, docs/evidence/std-mmvq-r4-optin.patch.

## Addendum 2026-12-02: single-GPU matrix (model + KV cache fully in one GPU)

Decode does not depend on the KV type or the configured context (ctx 2048-16384, f16/q8_0/q4_0: differences under 5 %, filled context 150-2000 tokens; deep-context decode not measured). The KV type decides the maximum context.
KV per 1000 tokens for Bonsai: f16 ~65 MiB, q8_0 ~35 MiB, q4_0 ~19 MiB. Maximum context on an 8 GiB chip (checked with a real prefill): Bonsai PTQ1_0 q4_0 65-78k / q8_0 41-45k / f16 25k; PQ2_0 q4_0 20-22k / q8_0 12-13k / f16 7k; qwen3.5:9b q4_0 ~82k / q8_0 49-51k / f16 33-35k.
Loading alone overestimates the usable context by 5-25 % (PQ2_0 f16 at 8192 and q8_0 at 16384 load but hit CUDA OOM in the first prefill).
Single chip decode (tok/s): M10 PTQ1_0 2.7 / PQ2_0 3.8; M60 8.0 / 10.3; RTX 2060 34 / 23.7 (solo); RTX 3060 39-42 / 31-33. One M60 chip (10.3) is as fast as the 4xM60 pool (11.1) and the 2xM60 pair (10.9); one M10 chip (PQ2_0 3.8) is faster than the 4xM10 pool (2.9).
Several single instances scale linearly: 4 M10 chips with PTQ1_0 10.9 tok/s in total (3.98x), qwen3.5:9b 25.5; 2 M60 chips 16.9 (2.0x). Simultaneous loading is slower (4 M10: 125 s instead of 35 s; 2 M60: 70 s instead of 34 s: shared x1 port).
gpt-oss:20b fits on neither RTX 2060 nor 3060 (13.8 GB buffer, CUDA OOM). Caveat: the 4-core hosts are a risk with many instances (CPU). Evidence: docs/evidence/single-gpu/RESULT.md.

## Addendum 2026-12-02: layer 020, quantised MMQ for MoE prefill on Maxwell (opt-in)

Upstream `ggml_cuda_should_use_mmq` returns false for every card below Pascal. Layer 020 allows MMQ for MoE (`n_experts > 0`) on cc >= 5.0 only with `GGML_CUDA_MMQ_MOE_MAXWELL=1` (default off) and only for prefill batches (`ne11 >= 8`, override `GGML_CUDA_MMQ_MOE_MAXWELL_MIN_NE11`); decode is bit-identical to the switch off (md5 on M10 and M60).
qwen3.6:35b Q4_K_M, 4 chips, production batch (-b 512 -ub 512): 4x M10 pp512 85 -> 103 (1.22x), pp2048 83 -> 212 (2.57x); 4x M60 pp512 181 -> 273, pp2048 176 -> 545 (3.1x). tg unchanged within +-4 %.
The gain grows with the number of 512-token ubatches per prompt (1 ubatch 1.22x, 2 1.90x, 4 2.57x on M10); likely cause (from the code, not profiled): the cuBLAS path of `ggml_cuda_mul_mat_id` copies `ids` to the host and synchronises the stream twice per MoE matmul, which prevents consecutive batches from overlapping across the chips. A follow-up could remove that synchronisation for all models.
Quality: perplexity +0.14 % (M10), +0.09 % (M60); greedy text diverges after ~20-30 tokens on long prompts (Q8_1 instead of F32 activations), hence default off. MMQ for dense types (Q4_K..Q8_0) on Maxwell is slower (0.62x M10, 0.72x M60): not adopted.
Evidence: docs/evidence/layer-020-moe-mmq-RESULT.md.

## Addendum 2026-12-02: page-cache warm-up after a reboot

`scripts/model-cache-warm.sh <models-dir> <model:tag>...` reads the blobs of the listed models (manifest lookup for registry and hf.co names) into the page cache at boot (systemd oneshot, nice 19, idle IO class), installed on N02, N04 and N11 as `model-cache-warm.service` (enabled).
Reason: the hosts' RAM is the only cache (SATA SSDs, no NVMe); after a reboot (N11 on 2026-12-01) the first load otherwise reads cold from disk. N04: qwen3.6:35b, qwen3.5:9b, qwen3.8:27b-q4_K_M, gpt-oss:20b; N02: qwen3.6:35b, qwen3.5:9b, qwen3.8:27b, gpt-oss:20b; N11: qwen3.6:35b, qwen3.5:9b.

## Addendum 2026-12-02: broad regression matrix, old (42e4e0af) against new image (6705ffee, layers 001-019)

Greedy md5 (seed 1, temperature 0, 100 tokens, 3 prompts): M60 chip, 23 models: 69 of 69 identical (also with `LLAMA_ARG_BACKEND_SAMPLING=1`); RTX 2060, 24 models incl. deepseek-r1:14b: 72 of 72 identical. gpt-oss:20b does not fit a 12 GiB chip (same CUDA OOM before and after); Kolibri (44 GiB) and models beyond 12 GiB not covered.
Against stock Ollama 0.35.0 (not the same engine version as the fork base 0.40.18): only 15 of 66 prompts match on M60; prompt token counts are equal, texts diverge mid-sentence (numerics, not template). A stock reference of the same version (0.40.18) is needed to separate engine-version from fork-kernel differences.
Side note: Apertus-8B repeats itself on both chips in old and new image (not a regression). Evidence: docs/evidence/regression/RESULT.md.

## Addendum 2026-12-02: removing the host synchronisation in mul_mat_id (rejected)

The cuBLAS path of `ggml_cuda_mul_mat_id` needs `tokens_per_expert` on the host to launch one GEMM per expert, so the host thread waits for the GPU and the layer split works GPU after GPU. A GPU-side count/sort kernel (one synchronisation instead of two, bit-identical: greedy md5 and perplexity -b 512 equal) gives 1.02x on M10 (pp512/pp2048), 0.99x for gpt-oss:20b, 1.08-1.57x (best against best 1.13x) on M60 with noisy neighbours.
Concurrency (nvidia-smi sampling, sum of active GPUs on 4x M10): 0.96 switch off, 0.98 with the fix, 1.69 with the MMQ path of layer 020: the host loop costs only 3.6 % of the function time on M10; the real difference is that the MMQ path submits work asynchronously.
Not adopted (gate 1.15x missed). Structural alternative not attempted: one worker thread per device in the CUDA backend. Evidence: docs/evidence/sync/.

## Addendum 2026-12-02: fork against stock Ollama of the same version (0.40.18)

Greedy md5 over 10 models x 3 prompts, new fork image against `ollama/ollama:0.40.18` (stock detects M60 as compute 5.2 and RTX 2060 as 7.5): M60 29/30 for KV f16 and q4_0; RTX 2060 28/30 (f16) and 24/30 (q4_0). The earlier 15/66 against stock 0.35.0 was the engine version (stock 0.35.0 against stock 0.40.18 on the same M60: 7/9 for f16, 2/9 for q4_0).
Differences: qwen3.5:9b on the M60 (the fork keeps 1 of 34 layers on the CPU where stock offloads all 34; with `num_gpu=99` identical: a speed question for single 8 GiB chips, see below); gemma3:4b / gemma-4-E4B on the RTX (near ties of single tokens, top-2 logprobs 0.05-0.4 nat apart, probably another flash-attention path on Turing, not isolated).
Kill switches `OLLAMA_MAXWELL_OPT=0`, `GGML_CUDA_MWP_PQ2_R4=0`, `LLAMA_ARG_BACKEND_SAMPLING=0` do not change the outputs. Speed on M60: fork decode 5-25 % faster than stock when the model is fully in VRAM; RTX prefill 2-18 % faster (gemma-4 +55 %).
Finding: the per-load pool logic of `patch-ollama-dynamic-pool.py` (active with GPU auto-detection when a fast pool exists) overwrote an explicit `OLLAMA_KV_CACHE_TYPE` (q4_0 / f16 per model size) and `OLLAMA_FLASH_ATTENTION` on every load: with `f16` set the first model loaded f16 and all following ones q4_0. Fixed: the entrypoint remembers the operator's values (`*_EXPLICIT`), the pool logic only fills defaults. Evidence: docs/evidence/stock/RESULT.md. Next build.

## Addendum 2026-12-02: the duplicate CUDA backend library and the embedding/"index layer" on the CPU

Root cause of the layer that stays on the CPU on 8 GiB chips (qwen3.5:9b 33/34, stock 34/34): the fork image contains `libggml-cuda.so` twice (`/usr/lib/ollama/` and `cuda_v12/`). The GPU registers twice and the multimodal projector worst case is added to the fit target with 1261 instead of 24 MiB (target 3156 instead of 1919 MiB; stock 1919).
Hiding the base copy gives 34/34 without `num_gpu`, greedy md5 15/15 identical to stock (f16 and q4_0), no OOM. Overhead scale, `OLLAMA_GPU_OVERHEAD` and the tier/pool patches were not the cause. The same duplication made the tensor split count 8 devices on 4 chips.
Gain with every layer on the GPU (qwen3.5:9b, M60): decode 15.4 -> 17.3 tok/s at ctx 4096, 12.9 -> 17.3 at ctx 16384; prefill +28 % to +105 %; M10 decode 5.3 -> 5.4, prefill +9 % to +33 %. Fix: `rm -f /runtime/libggml-cuda.so` in both Dockerfiles (cuda12-maxwell, cuda13-rtx); to be verified on RTX and the multi-GPU pools with the next image.
"Index layer" on the CPU (the user's Blackwell laptop with `num_gpu = n-1` and `LLAMA_ARG_FIT=off`): it moves the token embedding and layer 0 (PTQ1_0: 347 MiB = 265 embedding + 82 layer 0), not `output.weight`. Better: `LLAMA_INPUT_LAYER_GPU=0` (only the embedding on the host, all layers on the GPU): saves 265-546 MiB, decode/prefill -1..-2 %, md5 identical; maximum context (q4_0, 4272-token prefill) PTQ1_0 75,776 -> 88,064, PQ2_0 22,528 -> 36,864 on an 8 GiB M60 chip.
`num_gpu = n-1`: PTQ1_0 90,112 / PQ2_0 40,960, but decode -20..-29 % and different md5. `output.weight` on the CPU: decode -42..-52 %, not recommended. `OLLAMA_NUM_GPU` as an environment variable has no effect in 0.40.18 (only `options.num_gpu`). Evidence: docs/evidence/layers-RESULT.md. M10 matrix for the embedding part still running.

Final data of the layer study (agent U): on the M10 `num_gpu = n-1` costs 0..-6 % decode and gives +14k (PTQ1_0) / +18k (PQ2_0) context (acceptable when context is short); the Tesla cards have no host spill of the compute buffer, the limit is a hard OOM at load, not the prefill collapse seen on the Blackwell laptop.
Gain of all layers on the GPU (qwen3.5:9b, M60): decode +24..+55 % (f16) / +19..+34 % (q4_0), prefill +27..+110 %; stock Ollama is slower than the fork on both chips (M60 f16: 7.7 against 17.3 tok/s). `num_gpu = n-1` changes the md5 for 4 of 5 models, `LLAMA_INPUT_LAYER_GPU=0` does not.
Not tested: Modelfile `PARAMETER num_gpu`, `num_gpu = n-1` with the fit active, `Dockerfile.cuda13-rtx` (the next image is tested on RTX and the multi-GPU pools before the rollout).

## Addendum 2026-12-02: rollout of image 19dd8590 (GH run 46945961593, commit 76bf302, git tag 0.40.18-bonsai-dev.3)

The image drops the duplicate `libggml-cuda.so`. Rolled out on N02 (pool and 8 single endpoints), N04 (`ollama`, `ollama-2060a/b`, `ollama-m10`, `ollama-m60-guard`), N11 and N06; all healthy, GPUs detected.
Measured after the rollout on a single M60 chip: qwen3.5:9b 34/34 layers on the GPU, decode 19.3 tok/s (before 33/34 and 15-17), prefill 74.8; qwen3.5:4b unchanged (29.8 tok/s, it fitted already). Single RTX 2060: greedy md5 identical, decode 49.7 against 49.3 tok/s.
3 RTX (qwen3.6:35b, 2 runs per image, deterministic): the md5 differs from the previous image (`76161ee9d6d1` against `32090d3f3b90`) because the layer split changed: weights per GPU 3341/8567/8268 MiB before, 4311/7596/8268 MiB now (smaller fit reserve like stock, ~1 GB of layers moved to CUDA0, another GPU generation), decode 93.9 against 91.8 tok/s (-2 %, noise). The output on the same hardware is deterministic per image; stock-like placement is the intended behaviour.
Test pitfall: a test container on GPUs that a production instance reloads at the same moment gives HTTP 500; stop the production container for the duration of the test.

## Addendum 2026-12-02: port of the series to Ollama v0.40.19 (llama.cpp b12734)

Ollama v0.40.19 pins llama.cpp b12734 (v0.40.18: b12651). The first build failed fail-closed at `001-types.patch` (`src/llama-quant.cpp` was refactored: the fallback table moved into `fallback_type_for()` and the default-type switch into `llama_ftype_get_default_type()`).
Ported: 001 (the three Bonsai fallback cases and the three ftype cases now live in the new functions) and 004 (the AMD CDNA config hunk dropped: upstream rewrote that file and the images are NVIDIA only). Patches 002, 003 and 005-020 apply unchanged to b12734; a fresh worktree of b12734 takes the whole series (42 files).
The b12651 versions of 001 and 004 are kept in docs/evidence/b12651-series/ (for a build of Ollama v0.40.18 or older).

## Addendum: Ollama v0.40.19 build and rollout (2026-12-03)

- GitHub run 46986130020 (commit 6edd3b3, Bonsai ON, llama.cpp b12734): both jobs succeeded.
  - `cuda12-maxwell`: `ghcr.io/h3rb3rn/ollama-legacy@sha256:33dabdd483eeb2c22da744002c35b9a146681fb7c32d58ecae38bdc379d65b2b` (tag `candidate-46986130020-1-cuda12-maxwell-native`)
  - `cuda13-rtx`: `ghcr.io/h3rb3rn/ollama-legacy@sha256:0cdc7f9a9bf2d69fadb57d8b469223abcbea8a935236493d5b449130c24290f1` (tag `candidate-46986130020-1-cuda13-rtx-native`)
- Rolled out (cuda12-maxwell digest everywhere) to N11 (4x M10), N04 (RTX pool, 2060a/b, M10 pool, M60 guard), N02 (M60 pool + 8 single endpoints) and N06 (M10). All containers healthy, version 0.40.19, all GPUs detected.
- Smoke tests (think off, temp 0): qwen3.5:9b on N11 M10 7.7 tok/s, N02 M60 16.9 tok/s, qwen3.5:4b on N06 13.2 tok/s, qwen3.6:35b on N04 RTX pool 88 tok/s. No errors in the logs.
- Not done: full golden/md5 matrix against 0.40.18 for v0.40.19.

### v0.40.19 golden comparison on N11 (4x M10, temp 0, seed 1, FA on, KV q4_0, 150 tokens)

| Model | fork 0.40.18 (19dd8590) | fork 0.40.19 (33dabdd4) | stock ollama/ollama:0.40.19 | decode tok/s fork / stock |
|---|---|---|---|---|
| qwen3.5:4b | b8a8653b | b8a8653b | b8a8653b | 12.1 / 4.6 |
| qwen3.5:9b | 2782c056 | 4e91a03e | 4e91a03e | 7.7 / 4.0 |
| gemma3:270m | cd9996ed | a24c96a3 | a24c96a3 | 79.7 / 58.4 |
| gemma4:12b | 6e3ed889 | 5094e422 | CUDA OOM (stock fails) | 5.3 / - |
| phi4:14b | abort | abort | abort | identical failure on all three (llama-server abort on sm_50) |

The fork 0.40.19 output is identical to stock 0.40.19 on every model stock can run; the differences to 0.40.18 come from the llama.cpp bump (b12651 -> b12734). phi4:14b aborts on stock as well (pre-existing, not caused by the patches).

### v0.40.19 golden comparison on M60 (N02, one chip) and RTX 2060 (N04) against stock 0.40.19

Same prompt, temp 0, seed 1, `num_ctx 4096` for both sides, same GPU and model blobs.

- RTX 2060: qwen3.5:9b identical to stock (48.6 vs 14.7 tok/s). Only this model was present there.
- M60 (16 models): identical to stock for qwen3.5:4b/9b, llama3.2:3b, gemma3:4b, mistral:7b, granite4.2:3b, nemotron-3-nano:4b, lfm2.5, gemma-4-E4B, qwen2.5:0.5b, phi4-mini-reasoning, mistral-nemo, Llama-3.1-8B (fork 1.2-1.9x faster). olmo-3:7b returns an empty answer on both. gpt-oss-20b fails on the fork endpoint only because the production config forces all layers on GPU (`OLLAMA_FORCE_GPU_LAYERS=1`, model > 8 GiB); not retested with a smaller config.
- The first fork run failed with cudaMalloc on five models because the production endpoints use `OLLAMA_CONTEXT_LENGTH=172032`; this is a configuration effect, not a regression (all but gpt-oss pass with 4096).
- SmolLM3-3B differs from stock only with `OLLAMA_KV_CACHE_TYPE=q4_0` + flash attention. With KV f16 (FA on or off) fork and stock are identical (md5 fbdf37c3). The difference is independent of batch size, backend sampling and fork build (0.40.18 and 0.40.19 give the same fork output). Cause: the fork enables flash attention (TILE kernel) with a q4_0 KV cache on Maxwell; this is the intentional fork feature, so quantised KV is really applied there. It is numerically different from stock by design and only affects configurations that request q4_0 KV.
- phi4:14b aborts on M10 on stock as well (pre-existing).

### v0.40.19 golden comparison on 2x RTX 2060 (N04) against stock 0.40.19

Two RTX 2060 together, SCHED_SPREAD, `num_ctx 4096`, temp 0, seed 1; fork digest 33dabdd4 vs `ollama/ollama:0.40.19`.

| Model | KV | fork md5 | stock md5 | tok/s fork / stock |
|---|---|---|---|---|
| gpt-oss:20b | q4_0 | ccb46536 | ccb46536 | 59.3 / 12.9 |
| qwen3.5:9b | q4_0 | 2c07c67f | 2c07c67f | 48.9 / 48.4 |
| qwen3.8:27b-q4_K_M | q4_0 | ea17c7cb | ea17c7cb | 16.4 / 16.4 |
| gpt-oss:20b | f16 | 24556e44 | 24556e44 | 58.6 / 5.3 |
| qwen3.5:9b | f16 | 263e5ac8 | 263e5ac8 | 49.2 / 48.6 |
| qwen3.8:27b-q4_K_M | f16 | 7b49797b | 7b49797b | 16.5 / 16.5 |

All six outputs are identical to stock. The gpt-oss gain comes from the fork's GPU layer placement (stock leaves layers on the CPU with the same settings).

### phi4:14b abort (M10, all builds)

`phi4:14b` aborts during model load with `GGML_ABORT("fatal error")` at `ggml/src/ggml-impl.h:337` (graph hash set insert finds the table full) right after `common_params_fit_impl: getting device memory data`. It happens on stock ollama/ollama:0.40.19, the fork 0.40.18 and the fork 0.40.19, so it is an upstream llama.cpp (b12651/b12734) problem and not caused by the patches. `LLAMA_ARG_FIT=off` does not avoid it (still aborts). Not fixed; needs an upstream fix or a graph-size patch for this architecture.

Follow-up: `phi4:14b` loads and answers correctly on stock ollama/ollama:0.24.0 (same 4x M10, same blobs), so the abort is a regression introduced between 0.24.0 and 0.40.x. Backtrace: `common_fit_params -> llama_init_from_model -> llama_context::sched_reserve -> resolve_fused_ops -> graph_reserve -> ggml_backend_sched_split_graph -> ggml_abort` (hash set full). Stock 0.40.19 fails identically. Next step would be to bisect llama.cpp between the 0.24.0 pin and b12734 or to raise the scheduler hash-set size for this graph.

### Layer 021: scheduler hash set size*2 (fixes phi4:14b)

`patches/bonsai/llama/021-sched-hash-set-2x.patch` creates the backend scheduler hash set with `graph_size*2` (the upstream code carries the FIXME "needs to be size*2 to account for leafs"). With a table of exactly `graph_size` entries `ggml_backend_sched_split_graph` aborted for phi4:14b. Only the table size changes, no numerics.

- Build: GitHub run 47023499425; cuda12-maxwell `ghcr.io/h3rb3rn/ollama-legacy@sha256:119f5433e2121b3477833de054eeee5a63cb6b73034fcad93c281c166f485317` (tag `candidate-47023499425-1-cuda12-maxwell-native`).
- N11 golden (temp 0, seed 1) 33dabdd4 vs 119f5433: qwen3.5:4b, qwen3.5:9b, gemma3:270m, gemma4:12b byte-identical; phi4:14b now runs (4.99 tok/s) where it aborted on every earlier build and on stock 0.40.19.
- Rolled out to N11, N04, N02, N06 (all healthy, all GPUs seen). Smoke: qwen3.5:4b 12.8, qwen3.5:9b 17.7, phi4:14b 5.0, qwen3.6:35b (RTX pool) 89.8 tok/s.

cuda13-rtx image of run 47023499425 (`sha256:d969e239...`) on 2x RTX 2060: all six outputs (gpt-oss:20b, qwen3.5:9b, qwen3.8:27b-q4_K_M, each with q4_0 and f16 KV) are byte-identical to stock 0.40.19 (same md5 values as the table above), 59.0/49.1/16.4 tok/s. Not rolled out (production keeps the cuda12-maxwell image on all hosts).

### MoE MMQ on the N02-M60 pool (2026-12-03)

`qwen3.6:35b` on 4x M60, `num_ctx 196608`, 3795-token prompt, temp 0, seed 1, image 119f5433: `GGML_CUDA_MMQ_MOE_MAXWELL` off 159.3 pp / 22.4 tg tok/s, on 281.9 pp / 22.3 tg tok/s (prefill 1.77x, decode equal). First prompt: identical output (md5 `bd99581c95`). Second prompt (same prefix, other last token): outputs differ between off (`bbac81b4fe`) and on (`bd99581c95`); the numerical difference of the Q8_1 MMQ path, as documented for layer 020. At `num_ctx 262144` the pool runs out of memory with the switch off as well (also on 0.40.18), so the OOM is independent of the switch.

Follow-up (N02 pool, `num_ctx 262144`, 3794-token prompt, MMQ on): `LLAMA_ARG_FIT_TARGET=768` still OOM, `1280` works (244.2 pp / 20.1 tg tok/s), `LLAMA_ARG_MMPROJ_OFFLOAD=false` works (281.5 pp / 22.3 tg tok/s). The second setting is now in `.env.m60-pool`; the pool runs 262144 context with 100 % of `qwen3.6:35b` in VRAM (24.4 tok/s on a short prompt).

### Extended golden sweep on one Tesla M60 (N02, 2026-12-03)

25 further models (all remaining models up to 6.6 GiB of the N02 store, temp 0, seed 1, `num_ctx 4096`, FA on + q4_0 KV as deployed) against `ollama/ollama:0.40.19` on the same chip and blobs. Together with the first sweep this is 40 models on M60.

- Byte-identical to stock (20 of 25): Qwen3-8B (and its GPT-5.2 distill), granite-4.1-8b/3b, Nemotron-3-Nano-4B, Nanbeige4.2-3B, Qwen3.5-4B, moe-sovereign-planner-9b, Llama-3.2-3B, arcee AFM-4.5B, Phi-4-mini, gemma-3-4b, K2-Horizon-7B/3.7B, basal-1.0-4.5B, TwIL-LM3-Pro, Qwen3.8-4B-Distill, Spark-X2.5-4B, qwen3.5:latest, and the moe-sovereign-planner-olmo3-7b (empty answer on both). `Olmo-3-7B-Instruct` loads only in the fork (stock: llama-server exit status 1).
- Different from stock (4): `Apertus-8B`, `LFM2.5-8B-A1B`, `Ministral-3-3B`, `ornith:9b`. Isolation with the same prompt:
  - `LFM2.5-8B-A1B`: only the q4_0 KV cache (identical to stock with f16 KV, with FA on or off).
  - `Apertus-8B`: identical to stock with FA off and f16 KV (`01aac15f`); differs with FA on.
  - `Ministral-3-3B` and `ornith:9b`: still different with FA off and f16 KV (fork `76c11cae` / `64725988`, stock `50794fd8` / `9b8bcd36`); both sides are deterministic across repeated runs, and the fork result does not change with `OLLAMA_MAXWELL_OPT=0`, `GGML_CUDA_MWP_GEMM=0` or `GGML_CUDA_MMQ_MOE_MAXWELL=0`, so neither the Maxwell kernels nor the opt-in switches cause it. Remaining candidates are the always-on changes (VMAD dp4a emulation, row-slab cuBLAS, get_rows layer) and build differences (toolchain, CUDA version); not yet isolated. Both answers are plausible text.

### Remaining deviations (Ministral-3-3B, ornith:9b): causes excluded, source not yet isolated

`Ministral-3-3B-Instruct-2512` and `ornith:9b` differ from stock 0.40.19 on a Tesla M60 even with f16 KV, flash attention off and one chip (fork `76c11cae` / `64725988`, stock `50794fd8` / `9b8bcd36`); both sides are deterministic. Excluded by test:

- engine: both run through `llama-server`; the command lines are identical (`-c 4096 -np 1 --cache-type-k/v f16 --flash-attn off -b 512 -ub 512 --mmproj ...`, the fork only adds the default `--cont-batching`), 27/27 layers on the GPU, same sm_52 architecture list;
- CUDA toolkit: an image built with CUDA 12.8.1 (run 47127145946, `sha256:753f4aa4...`, candidate tag only) gives byte-identical output to the CUDA 12.0.1 image (`76c11cae`, `64725988`, and the same for Apertus, LFM2.5, SmolLM3, qwen3.5:9b), so the runtime/compiler version (stock ships 12.8) is not the cause;
- switches: `OLLAMA_MAXWELL_OPT=0`, `GGML_CUDA_MWP_GEMM=0`, `GGML_CUDA_MMQ_MOE_MAXWELL=0`, `LLAMA_ARG_BACKEND_SAMPLING=0` and batch 64 vs 512 do not change the fork output.

What is left is code that is always on in the fork and not behind a switch (Maxwell VMAD dp4a emulation `007`, the cuBLAS row slabs `006`, the narrow-row get_rows `018`, the Python patch scripts of the Dockerfile) or the Bonsai type changes in shared files. 43 of 45 tested models on this chip are byte-identical to stock (with FA on + q4_0 KV the known KV difference applies). The next step is a bisection by build (one layer or script less per candidate image, about 1.5 h each); not done.

### Bisection of the Ministral-3-3B / ornith:9b deviation by build (2026-12-03)

New build knob: `bonsai_max_layer` (dispatch input of `build.yml`, Dockerfile arg `BONSAI_MAX_LAYER`, `patch-llama-bonsai.py --max-layer N`; `0` applies no Bonsai layer). Candidate images of v0.40.19 (candidate tags only, nowhere deployed), tested on one Tesla M60 with f16 KV and flash attention off, same prompt and settings as the stock reference (`50794fd8` / `9b8bcd36`):

| Image | Run | Ministral-3-3B | ornith:9b | Apertus | LFM2.5-8B | SmolLM3 |
|---|---|---|---|---|---|---|
| all layers 001-021 | 47023499425 | `76c11cae` | `64725988` | `01aac15f` | `ebaf69bc` | `fbdf37c3` |
| layers 001-006 | 47152871527 | `76c11cae` | `64725988` | `01aac15f` | `ebaf69bc` | `fbdf37c3` |
| no Bonsai layer (0) | 47182293809 | `76c11cae` | `64725988` | `01aac15f` | `ebaf69bc` | `fbdf37c3` |
| stock 0.40.19 | - | `50794fd8` | `9b8bcd36` | `01aac15f` | `ebaf69bc` | `fbdf37c3` |

Result: the output for these models is the same with every Bonsai layer set, including none; **the deviation does not come from the Bonsai layers**. It comes from the part of the fork build that is always applied: the Python patch scripts for llama.cpp / Ollama (`patch-llama-tier-fitting`, `fit-nextn`, `pipeline-parallel`, `vmm-peer-access`, `nccl-config`, `kolibri1`, `jev-decision`, `input-gpu`, `jinja-tojson`, `cuda-graphs-legacy`, `patch-ollama-*`) or the build flags of `Dockerfile.cuda12-maxwell` (`GGML_CUDA_PEER_MAX_BATCH_SIZE=512`, `GGML_CPU_ALL_VARIANTS`, the architecture list). Not yet isolated; the next step would be to switch these scripts off one by one (one build of about 1.5-2.5 h each).

Side finding: with the deployed settings (FA on, q4_0 KV, `GGML_CUDA_MMQ_MOE_MAXWELL=1` in the environment) `LFM2.5-8B-A1B` equals stock (`172dcd7a`) on the images without layer 020 and differs (`1ac3c982`) on the full image; consistent with the opt-in MoE MMQ path of layer 020 (LFM2.5-8B-A1B is a MoE model), the switch the user enabled.

### Root cause of the Ministral-3-3B / ornith:9b deviation: the deployed batch size 64 (2026-12-03)

The fork image started with a plain environment (flash attention off, f16 KV, nothing else) gives, on a Tesla M60, **exactly the stock output** for both models (150 tokens: `50794fd8` / `9b8bcd36`; also the same prompt token arrays, the same first 40 tokens, and the same output with `raw: true`). The production environment of the N02 endpoints was then added group by group to that clean container:

| Added to the clean fork container | Ministral-3-3B | ornith:9b |
|---|---|---|
| nothing (plain) | `50794fd8` = stock | `9b8bcd36` = stock |
| `LLAMA_INPUT_LAYER_GPU=0` | = stock | = stock |
| `LLAMA_ARG_BATCH=64`, `LLAMA_ARG_UBATCH=64`, `OLLAMA_NUM_BATCH=64`, `OLLAMA_MAX_BATCH_SIZE=64` | `76c11cae` (differs) | `64725988` (differs) |
| `LLAMA_ARG_MMPROJ_OFFLOAD=false` | = stock | = stock |
| `GGML_CUDA_MMQ_MOE_MAXWELL=1` | = stock | = stock |
| `LLAMA_ARG_BACKEND_SAMPLING=1` | = stock | = stock |
| `LLAMA_PIPELINE_PARALLEL=0`, `LLAMA_ARG_FIT_TARGET=256`, `OLLAMA_FORCE_GPU_LAYERS=1`, `OLLAMA_GPU_OVERHEAD` | = stock | = stock |

The deviation is caused by the deployed physical batch size of 64 (the fork's batch patch lets the endpoints use `-b 64 -ub 64`, stock keeps 512): the prompt is processed in chunks of 64 instead of 512, which changes the float summation order of the prefill and with it the greedy continuation after a few dozen tokens. It is a configuration choice (small compute buffers on 8 GiB chips, and the village agents send `num_batch 64`), not a code difference of the build. The earlier suspicions (Python patch scripts, build flags, CUDA toolkit, Bonsai layers) are all excluded by the builds above; they were unnecessary. The same mechanism (batch 64 against 512) very probably explains other small differences seen with the deployed configuration; the model-specific exceptions that remain are the quantized KV cache (q4_0, applied for real on Maxwell by the fork) and the opt-in MoE MMQ path.
