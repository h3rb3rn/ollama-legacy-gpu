# inkling-2-mini and flint-1.1 on the N04 RTX GPUs (Ampere/Turing), 2026-12-04

Question: why is `inkling-2-mini` (advertised as fast) so slow on our Ampere GPUs, and how does `flint-1.1:40b-a2b-q4_K_M` behave on the same cards?
Branch: `investigate/inkling-2-mini`. All measurements on N04-RTX, Ollama v0.40.19, one request at a time (`OLLAMA_NUM_PARALLEL=1`).

## Setup

| Item | Value |
|---|---|
| Hardware | 2x RTX 3060 12 GiB (Ampere, sm_86), 3x RTX 2060 12 GiB (Turing, sm_75), PCIe **Gen1 x1** per card (`nvidia-smi`), 4 CPU threads for the runner |
| Fork images | `cuda13-rtx-0.40.19` = `sha256:d969e2394ae5a634372fc6d53b2ca32a4c7249d68be7f605a73539ea6ae78acd`, `cuda12-maxwell-0.40.19` = `sha256:119f5433e2121b3477833de054eeee5a63cb6b73034fcad93c281c166f485317` |
| Stock | `ollama/ollama:0.40.19` |
| Fork container env | `OLLAMA_AUTO_OPTIMIZE=0`, `OLLAMA_INTERNAL_PORT=11434`, `OLLAMA_GPU_AUTODETECT=0`, `CUDA_VISIBLE_DEVICES=<n GPUs>`, `OLLAMA_SCHED_SPREAD=true`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_KEEP_ALIVE=10m`, `OLLAMA_LOAD_TIMEOUT=20-25m`, `OLLAMA_FLASH_ATTENTION` as listed (default KV f16) |
| Stock container env | `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_KEEP_ALIVE=10m`, `OLLAMA_LOAD_TIMEOUT=20m`, `OLLAMA_FLASH_ATTENTION` as listed |
| Request | `/api/generate`, `think:false`, `temperature 0`, `seed 1`, `num_ctx` 8192 (32768 where listed), prefill = ~1760 (inkling) / ~1970 (flint) token German text, `num_predict 1`; decode = "Erkläre in einem Absatz, was ein Ansible-Playbook ist.", `num_predict 200` (flint stops earlier on its own: 94-147 tokens) |
| Models | `inkling-2-mini:latest` (arch `inkling2_loop`, 26.1B, IQ4_NL, 19 GB, needs Ollama >= 0.40.18); `flint-1.1:40b-a2b-q4_K_M` (arch `flint`, 39.8B total / ~2.5B active, Q4_K_M, 24 GB, needs >= 0.40.9) |
| Production | the N04 pool (`ollama`, `ollama-2060a/b`) was stopped during the runs and restarted by the scripts afterwards |

What the model page says about inkling-2-mini: 26B parameters, 5.4B active, **12 of 24 layers run three times per token**, trained and shipped in NVFP4, "runs on a Mac with 32 GB+ or a DGX Spark" (unified memory, no PCIe link in the way).

## Results inkling-2-mini

| Run | GPUs | Prefill tok/s | Decode tok/s | Remarks |
|---|---|---|---|---|
| stock, FA on | 2x 3060 | 14.9 | 5.0 | load 174 s |
| fork cuda13, FA off | 2x 3060 | 10.0 | 4.3 | |
| fork cuda13, FA on | 2x 3060 | 20.6 | 6.5 | |
| fork cuda12-maxwell, FA on | 2x 3060 | 20.6 | 6.3 | same as cuda13 |
| fork cuda13, FA on, `LLAMA_ARG_NO_OP_OFFLOAD=1` | 2x 3060 | 20.6 | 6.7 | no effect |
| fork cuda13, FA on, KV q8_0 / q4_0 | 2x 3060 / 3 cards | - | - | HTTP 500 (first run) / empty answer (repeat on 3 cards, fork **and stock** `ollama/ollama:0.40.19`): upstream behaviour, not caused by the fork; log shows `dflash requires ctx_other to be set` while fitting the draft model |
| fork cuda13, FA on | 1x 3060 (CPU overflow) | - | - | HTTP 500 |
| fork cuda13, FA on | 3060, 3060, 2060 | 12.8 | 2.0 | |
| fork cuda13, FA on | 3060, 3060, 2060, 2060 | 12.8 | 2.0 | fourth card stays empty |
| fork cuda13, FA on | 2060 x3 | 12.7 | 2.0 | |
| stock, FA on | 3060, 3060, 2060 | 8.7 | 1.9 | stock is just as slow |
| fork, `LLAMA_ARG_FIT=off`, layer split, pipeline parallel 0/1, batch 128-1024 | 2 or 3 cards | - | - | HTTP 500: `cudaMalloc` out of memory (first card gets 10.3 GiB, `LLAMA_ARG_TENSOR_SPLIT` has no effect behind Ollama's wrapper; with pipeline parallelism the compute buffer alone is 13.4 GiB) |

Reference on the same two 3060 (`qwen3.6:35b`, 21 GB, 3B active): stock 35.9 prefill / 3.3 decode, fork 50.3 / 32.6.

### Speculative drafting (found later, 2026-12-04)

Ollama starts inkling-2-mini with `--spec-draft-n-max 4 --spec-draft-model <blob>` (the model ships a DFlash draft model; its own 4-layer graph is loaded on the same cards). The fork switch `OLLAMA_DRAFT_NUM_PREDICT=0` removes it (`llama-server` is then started without `--spec-draft-*`). Same request, fork cuda13, FA on, ctx 8192:

| Run | GPUs | Prefill tok/s | Decode tok/s | Graph splits |
|---|---|---|---|---|
| draft on (default) | 3060, 3060, 2060 | 12.8 | 2.0 | 447 |
| `OLLAMA_DRAFT_NUM_PREDICT=0` | 3060, 3060 | 20.9 | **16.5** | 48 |
| `OLLAMA_DRAFT_NUM_PREDICT=0` | 3060, 3060, 2060 | 13.0 | 2.4 | 447 |

On two cards, switching the draft model off raises decode from 6.5 to 16.5 tok/s (2.5x) with the same output quality (answer text checked, temperature 0); on three cards the 447 splits of the main graph remain the limit. The stock equivalent of the switch was not tested.

### What the logs show

- With three cards the worst-case graph has **447 splits** (`sched_reserve: graph (pp bs=1024, tg bs=1): nodes = 11643, splits = 447`), with two cards 48. Every split is a device switch with synchronisation; on a Gen1 x1 link this adds up to roughly 0.45 s per token, which matches the measured 2.0 tok/s.
- The fit of llama.cpp (b12734) places the dense parts first (`filling dense-only layers back-to-front`: all 49 layers' dense tensors on one card) and fills the expert tensors afterwards on the remaining cards, so attention and expert FFN of a layer sit on different devices. Because 12 layers are evaluated three times, the hops repeat. With two cards the fit additionally leaves 32-34 layers' experts in system memory (`tensor overrides to CPU`, `overflowing`), computed by the 4-thread CPU: 6.5 tok/s.
- More VRAM does not help (3 or 4 cards are slower than 2) because the number of splits grows; stock Ollama 0.40.19 shows the same behaviour, so it is a property of the model graph plus the fit strategy plus the slow links, not of the fork or of Ampere compute.
- The fork is faster than stock for the same two cards only through its prefill/placement handling (inkling 20.6 vs 14.9 prefill; qwen3.6:35b decode 32.6 vs 3.3).

Not measured: the time of a single device switch (the 0.45 s/token is derived from the split count and the observed decode time), and the effect of a contiguous layer placement (every attempt to force it with `LLAMA_ARG_FIT=off` failed with out-of-memory, see table).

## Results flint-1.1:40b-a2b-q4_K_M (ctx 8192, FA on, KV f16 unless listed)

| Run | GPUs | Prefill tok/s | Decode tok/s | Load |
|---|---|---|---|---|
| stock | 2x 3060 | 22.0 | 49.3 | 190 s |
| fork cuda13 | 2x 3060 | 63.9 | 52.7 | 124 s |
| fork cuda13, `LLAMA_ARG_NO_OP_OFFLOAD=1` | 2x 3060 | 63.9 | 51.4 | 122 s |
| fork cuda13 | 3060, 3060, 2060 | **1116.9** | **77.8** | 131 s |
| stock | 3060, 3060, 2060 | 17.6 | 75.4 | 279 s |
| fork cuda13 | 3060, 3060, 2060, 2060 | 990.6 | 74.7 | 131 s |
| fork cuda13, ctx 32768, KV q4_0 | 3060, 3060, 2060, 2060 | 1136.7 | 72.9 | 132 s |

flint fits in two cards only with a few layers' experts in system memory (`24 layers (1 overflowing)`, `26 layers (6 overflowing)`), and in three cards almost completely; with all experts on GPU the fork reaches ~1100 tok/s prefill and ~78 tok/s decode. The fork is up to 63x faster than stock for prefill with three cards (1117 vs 17.6 tok/s) and equal for decode.

## Conclusion

1. inkling-2-mini is slow on our RTX cards because of its looped graph on multiple cards behind Gen1 x1 links (hundreds of device switches per token) and, on two cards, because part of the experts runs on the CPU. It is not an Ampere compute problem: the same cards run flint-1.1 (similar size, MoE) at ~75 tok/s.
2. The advertised speed refers to Apple unified memory / DGX Spark; it cannot be reproduced on this hardware without a contiguous layer placement.
3. Next step (not done; with the draft model off, two cards already give 16.5 tok/s): make the fit place layers contiguously on multi-GPU for looped architectures (fork patch of the fit, since `LLAMA_ARG_FIT=off` plus manual split fails behind Ollama's launcher), then re-measure the split count and decode speed; alternatively keep inkling on two cards (6.5 tok/s) which is not usable for agents.
4. KV q8_0 / q4_0 with inkling-2-mini returns HTTP 500 / an empty answer on stock Ollama 0.40.19 as well (upstream bug, not caused by the fork); keep f16 KV for this model.
5. Practical setting for inkling-2-mini on two RTX 3060: `OLLAMA_DRAFT_NUM_PREDICT=0`, FA on, f16 KV: 20.9 tok/s prefill, 16.5 tok/s decode (instead of 6.5).

## Dedicated inkling container (measured 2026-12-04)

`llm-studio/worker-rtx/docker-compose.inkling.yml` on N04 (2x RTX 3060, `cuda13-rtx-0.40.19`, FA on, f16 KV, `OLLAMA_DRAFT_NUM_PREDICT=0`, ctx 8192, port 11440): prefill 20.9 tok/s, decode **16.3 tok/s** (200 tokens, answer correct), 48 graph splits, load 114 s. The container runs on demand (it shares the two 3060 with the pool instance `ollama`).

Operations note: on 2026-12-04 the NVIDIA userland libraries on N04 and roland-ki-buechse were upgraded to 580.196.07 while the loaded kernel module is still 580.178.04. Running containers keep working, but the nvidia container runtime can no longer start new GPU containers (`Driver/library version mismatch`, missing persistenced socket). Workaround used until the next reboot: the old 580.178.04 libraries are copied from a running container, mounted read-only, and the device nodes are passed through with `runtime: runc` (override files `docker-compose.nvlibs-*.yml`).
