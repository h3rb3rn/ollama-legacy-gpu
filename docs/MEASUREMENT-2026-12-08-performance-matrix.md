# Performance matrix 2026-12-07/08: what each switch buys on which GPU class

Question: which fork switches are worth turning on for which GPU architecture, what do they cost in numerical fidelity, and where is the stock-vs-fork deviation of the MoE models coming from?
All numbers are decode tok/s unless stated. One run per cell unless stated; greedy (`temperature 0`, `seed 1`); Flash Attention on; Ollama 0.40.21 / llama.cpp b12973.
Companion document with the full stock-vs-fork M10 matrix: [MEASUREMENT-2026-12-07-stock-vs-fork-m10.md](MEASUREMENT-2026-12-07-stock-vs-fork-m10.md).

## 1. Result in one table

| GPU class | What the fork switches buy (vs. stock Ollama 0.40.21 unless noted) | Switches |
|---|---|---|
| **Maxwell, Tesla M10 (sm_50)** | decode **+65 % to +160 %** without opt-ins, **+110 % to +230 %** with the wide kernel (qwen3.5:9b 4.5 -> 10.5, qwen3.6:35b 9.2 -> 19.4, qwen4 4.6 -> 15.1, gpt-oss:20b 5.9 -> 10.6) | graphs-legacy on (bit-identical), `GGML_CUDA_MMVQ_WIDE=1`, MoE-MMQ off |
| **Maxwell, Tesla M60 (sm_52)** | gpt-oss:20b **+47 % decode, +19 % prefill**; Bonsai PTQ1_0 +44 %, backend sampling +17 %; MoE prefill 1.8x with MoE-MMQ | graphs-legacy on, `GGML_CUDA_MMQ_MOE_MAXWELL=1`, wide kernel **off** (-6 % here) |
| **Turing (RTX 2060)** | backend sampling **+36 %**, Bonsai PTQ1_0 +13 % (layer 014) | `LLAMA_ARG_BACKEND_SAMPLING=1` |
| **Ampere (RTX 3060)** | Bonsai PTQ1_0 **+29 %** (layer 014); qwen4 agent workload (OpenCode, 4 parallel prompts) 20.2 -> **25.3** (`NUM_PARALLEL=1`) -> **28.5** (`NUM_PARALLEL=4`) -> **31.7** (two instances on 6 RTX) | `NUM_PARALLEL` = GPU count (default), backend sampling |
| Kepler, Pascal, Blackwell | not measured (no hardware test of this release) | |

`OLLAMA_PERF_PROFILE=max` applies the right row automatically (see section 8).

## 2. Cumulative effect on Tesla M10 (4 chips, N04 chips 7-10, qwen3.6:35b MoE, f16 KV, 8192 context)

| Step | Decode tok/s | Numerics vs. stock |
|---|---|---|
| Stock Ollama 0.40.21 | 9.2 | reference |
| Fork, CUDA graphs on CC < 7.0 **off**, patch 013 on | 9.2 | identical to the fork row below |
| Fork without patch 013 (stock rows per block), graphs on | 12.6 | identical to the fork row below |
| **Fork, no opt-ins** (graphs-legacy + patch 013) | **15.2** | 4 of 5 texts identical, max |dlogprob| 0.28 |
| + wide-load K-quant kernel (`GGML_CUDA_MMVQ_WIDE=1`) | **19.4** | 2 of 5 texts identical, mean KL 0.0020 |

* `GGML_CUDA_GRAPHS_LEGACY=1` is worth **+65 %** on MoE decode (9.2 -> 15.2) and changes no number (F0 and F0G have identical logprobs).
* Patch 013 (two rows per MMVQ block for one column on CC < 6.1) is worth **+20 %** (12.6 -> 15.2; qwen4 10.1 -> 11.9) and changes no number (the build without 013 gives identical logprobs).
* qwen4 (MoE): 4.6 -> 11.9 (no opt-ins) -> 15.1 (wide).

## 3. Where does the MoE deviation from stock come from?

qwen3.6:35b and qwen4:35b-a3b are not bit-identical to stock even without opt-ins (dense models are: 0 of 832 logprobs differ for qwen3.5:9b and qwen3.8:27b).
Facts measured:

* The prefill and the **first 2-5 generated tokens are bit-identical**; the deviation starts in the **decode** of the MoE layers (`MUL_MAT_ID`, one column).
* Max |dlogprob| over the shared token prefix: qwen3.6 0.28 (258 of 328 positions differ in the last digits), qwen4 0.42 (282 of 326). 4 of 5 greedy texts are identical in both models; the differing text diverges at a near-tie token.
* **Excluded as cause:** the Maxwell kill switch `OLLAMA_MAXWELL_OPT=0` (identical logprobs to the fork default), patch 013 (identical logprobs without it), `GGML_CUDA_GRAPHS_LEGACY` (identical logprobs with it off), MoE-MMQ and the wide kernel (both off in F0).
* **Not yet tested:** `LLAMA_ARG_BACKEND_SAMPLING`, `LLAMA_INPUT_LAYER_GPU`, the layer distribution of the fork's fitting, and the build itself (CUDA toolchain / compile flags of the stock image).
  The harness passes the same environment to stock and fork; stock ignores the fork-only variables.

## 4. Opt-in assignment per GPU type (deployed 2026-12-08)

| Instance (host) | GPUs | `MMVQ_WIDE` | `MMQ_MOE_MAXWELL` | Why |
|---|---|---|---|---|
| `ollama` (N11), `ollama` (N06), `ollama-m10` (N04) | Tesla M10 | **1** | **0** | wide +27 % decode; MoE-MMQ cuts prefill (qwen3.6 -57 %, gpt-oss -60 %, qwen4 +12 %) and adds no decode |
| `ollama-m60-pool` and 8 singles (N02), `ollama-m60-guard` (N04) | Tesla M60 | 0 | 1 | MoE-MMQ prefill 1.8x; wide **-6 %** decode on M60 (below) |
| `ollama`, `ollama-rgtx` (N04) | RTX 2060/3060, GTX 1060 | - | - | the switches are gated to CC < 6.1 |

**Wide kernel on M60 (A/B on the N02 pool, 4x Tesla M60, qwen3.6:35b, 262144 context, production configuration):** decode 16.6 (off) -> 15.6 tok/s (on) (-6 %), repeated: 15.7 / 15.6.
The prefill of that A/B is not comparable (the repeated identical prompt was served from the prompt cache: 1087 tok/s on the second run); see section 7.
After the rollout N11 (4x M10, qwen3.6:35b): **16.3 decode, 40.9 prefill** (with MoE-MMQ on M10 the prefill was 14.8 in the bench configuration).

## 5. Wide kernel across prompt lengths (residue sweep)

Idea from HyperQwen (a kernel bug broke exactly one of 128 prompt lengths there): the same greedy request at 51 prompt lengths (1-1025 tokens, including the multi-column boundaries 8, 64, 128, 256 and 512), wide kernel off vs. on, one Tesla M10 chip each.

| Host | Model | Lengths | max |dlogprob| (first 6 tokens) | flagged > 0.05 | token flips |
|---|---|---|---|---|---|
| N11 | qwen3.5:9b | 51 | 0.11 | 14 | 2 (near-tie tokens) |
| N06 | qwen3.5:4b | 51 | 0.13 | 18 | 4 (near-tie tokens) |

No length shows a pattern of a large deviation; the scattered 0.05-0.13 differences are the same order as the measured KL (0.0004-0.002). This does not exclude a defect at a length outside the 51 samples.

## 6. Lookup speculation (ngram-mod / ngram-simple / ngram-map-k): negative result

HyperQwen reports 3x for text that reproduces its prompt. The llama-server of this fork can do prompt-lookup speculation (`--spec-type ngram-*`), switched on through `OLLAMA_LLAMA_SERVER_ARGS`; the output stays exact.
Measured with a copy prompt (reproduce 12 functions, replace one word) and a chat prompt, 256 tokens, median of 3 runs, prompts varied per run, `--cpus 1.5`, production containers stopped for the test and restarted afterwards.

Round 1 (`mod8` = ngram-mod n-match 8, n 2-8; `simple`/`mapk` = n 6, m 8; `mod` = defaults, n-max 64):

| Host / GPU / model | Base copy / chat | mod8 | simple | mapk | mod |
|---|---|---|---|---|---|
| N11, 4x M10, qwen3.6:35b | 18.1 / 18.5 | 4.0 / 12.5 | 4.0 / 16.1 | 5.2 / 16.1 | 8.3 / 13.1 |
| N02, 4x M60, qwen3.6:35b | 30.3 / 30.2 | 5.1 / 10.7 | 4.5 / 21.6 | 5.7 / 20.6 | 11.1 / 18.8 |
| N06, 1x M10, qwen3.5:4b | 16.1 / 16.1 | 5.9 / 9.6 | 6.1 / 15.3 | 7.8 / 15.3 | 17.3 / 36.3 (artifact) |
| N04, 1x M10, qwen3.5:9b | 10.5 / 10.5 | 2.6 / 6.4 | 2.7 / 9.8 | 3.5 / 9.9 | 6.0 / 9.8 |
| N04, RTX 2060, qwen3.5:9b | 50.5 / 50.8 | 13.2 / 28.9 | 13.5 / 36.3 | 14.2 / 36.4 | 37.1 / 40.9 |

Round 2 (block of at most 7 tokens, so that the verify batch stays within 8 columns; `mod7`, `mod4`, `simple7`, `mapk7`):

| Host / model | Base copy / chat | mod7 | mod4 | simple7 | mapk7 |
|---|---|---|---|---|---|
| N11, qwen3.6:35b | 17.9 / 18.7 | 6.1 / 16.2 | 6.5 / 15.9 | 5.7 / 16.4 | 7.0 / 16.3 |
| N02, qwen3.6:35b | 29.4 / 27.9 | 5.8 / 21.6 | 5.5 / 18.8 | 5.3 / 20.1 | 6.1 / 22.7 |
| N06, qwen3.5:4b | 16.1 / 16.1 | 9.7 / 15.3 | 13.6 / 15.3 | 9.7 / 15.3 | 12.4 / 15.4 |

* The acceptance is high (mean accepted length 7.2-7.7 per step at 8-token blocks, 4.2 at 4-token blocks, 80-91 % per position), and the decode is still **slower** on every GPU class tested.
* Cause (N06 probe, qwen3.5:4b, `mod4`): 200 tokens in 13.3 s = 15.0 tok/s at 80 % acceptance and 4.2 tokens per step, i.e. one verify step of ~5 tokens costs ~280 ms, about 4.5x a single-token step. On Maxwell the decode is ALU-limited (emulated dp4a), so a multi-token verify does not amortize; for hybrid models the speculation also needs context checkpoints (50 MiB per checkpoint for the 4B model).
* Artifact trap: repeating one identical prompt lets ngram-mod find its own earlier output (N06 chat 36.3 tok/s in round 1). Vary the prompt per run.
* Outputs: `simple`/`mapk` reproduce the base text; `mod` differs at the end for chat (batch-shape numerics).
* Decision: not enabled anywhere. Raw data: `/tmp/claude-1000/bench/lk*/` (not committed).
* Note: the N02 base is 30 tok/s here and 16.6 tok/s in the A/B of section 4 because this bench uses 8192 context and f16 KV, the production pool 262144 context and q4_0 KV.

## 7. Benchmark hygiene

* A repeated identical prompt is answered from the prompt cache: the N02 A/B showed 187.8 tok/s prefill on the first request and 1087 tok/s on the identical second one. `bench/quick2.py` (outside the repo) uses a unique prompt per call; use that for prefill numbers. Earlier prefill comparisons in the M10 matrix came from fresh containers (the first request after a start), so they are not affected.
* One run per cell; the 5-prompt x 120-token quality sample is small and the KL over the top-20 lists has heavy tails.

## 8. `OLLAMA_PERF_PROFILE=max`

New in this release: the entrypoint sets the switches of the table in section 1 for the GPUs it sees (`nvidia-smi --query-gpu=compute_cap`), never overriding a variable the operator set.
It is opt-in; unset, the container behaves as before.

| GPUs of the instance | Variables set (if unset) |
|---|---|
| any | `LLAMA_ARG_BACKEND_SAMPLING=1` |
| any CC < 7.0 | `GGML_CUDA_GRAPHS_LEGACY=1` |
| only CC 5.0 (Tesla M10) | `GGML_CUDA_MMVQ_WIDE=1`, `GGML_CUDA_MMQ_MOE_MAXWELL=0` |
| only CC 5.2 (Tesla M60) | `GGML_CUDA_MMQ_MOE_MAXWELL=1`, `GGML_CUDA_MMVQ_WIDE=0` |
| mixed CC 5.0 and 5.2 | no Maxwell-specific switch |

Tests: `tests/test_entrypoint_perf_profile.py`.

## 9. Not done / open

* fp16 recurrent state (HyperQwen): the GDN kernel and the memory module keep the state as `float` (`recurrent_type_r/s = GGML_TYPE_F32`); estimated at a few percent of the single-stream decode traffic for qwen3.6, relevant only with many slots. Not implemented.
* Perplexity per domain (text, code, German) for every opt-in, the stall watchdog, a reduced draft vocabulary for MTP: see [EXTERNAL-CONCEPTS-2026-12-08.md](EXTERNAL-CONCEPTS-2026-12-08.md).
* MoE deviation from stock: cause not isolated (section 3).
* Kepler, Pascal, Blackwell: not measured.
