# Ollama legacy GPU fork

Ollama runtime and Docker builds for NVIDIA legacy and current GPUs (Maxwell to Blackwell),
with optional native integration of the [Prism Bonsai demo](https://github.com/PrismML-Eng/Bonsai-demo)
and [Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf).

[Adaptive GPU experiments for Kepler, Maxwell and Ampere](docs/ADAPTIVE-GPU.md) are opt-in builds for Ollama 0.40.22. See the [N04 rollout plan](docs/UMBAUPLAN-N04.md) and [three-worker baseline](docs/evidence/n04-2026-12-19/README.md). Hardware validation of the experimental build is pending.

## Performance at a glance

Measured against **stock Ollama 0.40.21** on the same hardware, same models, same llama.cpp (b12973). Full tables and method:
[docs/MEASUREMENT-2026-12-08-performance-matrix.md](docs/MEASUREMENT-2026-12-08-performance-matrix.md).

### Maxwell: Tesla M10 / M60 (image class `cuda12-maxwell`)

| Model (GPUs) | Stock | **Fork** | **Fork + opt-in wide kernel** | Gain |
|---|---:|---:|---:|---:|
| qwen3.5:9b (1x M10) | 4.5 tok/s | **8.3** | **10.5** | **+133 %** |
| qwen3.6:35b MoE (4x M10) | 9.2 | **15.2** | **19.4** | **+111 %** |
| qwen4:35b-a3b MoE (4x M10) | 4.6 | **11.9** | **15.1** | **+228 %** |
| gpt-oss:20b (2x M10) ¹ | 5.9 | **10.6** | 10.5 | **+80 %** |
| qwen3.8:27b dense (4x M10) | 1.3 | **2.8** | 2.9 | **+123 %** |
| gpt-oss:20b (Tesla M60) | | | | **+47 % decode, +19 % prefill** |

Decode tok/s, greedy, one run per cell. "Fork" needs no opt-in (dense models are byte-identical to stock; the MoE models match stock in 4 of 5 greedy texts); the wide kernel is `GGML_CUDA_MMVQ_WIDE=1` (Tesla M10 only, small numeric deviation). ¹ measured with MoE-MMQ on, which costs prefill on M10 and is off in the profile. The Tesla M60 row is the new release against stock.

### Ampere / Turing: RTX (image class `cuda13-ampere`)

| Workload | Previous fork image / without the switch | **Now** |
|---|---:|---:|
| qwen4 agent workload (OpenCode, 4 parallel prompts, 6 RTX 2060/3060) | 20.2 tok/s | **25.3** (1 instance) / **28.5** (`NUM_PARALLEL=4`) / **31.7** (2 instances) |
| Decode with GPU-side sampling (`LLAMA_ARG_BACKEND_SAMPLING=1`) | | **+36 %** (RTX 2060) |
| Bonsai PTQ1_0 27B ternary model | | **+29 %** (RTX 3060), **+13 %** (RTX 2060) |

### One switch for all of it: `OLLAMA_PERF_PROFILE=max`

Set this one variable and the entrypoint picks the measured best settings for the GPUs it sees (never overriding what you set):

| GPUs | Switches |
|---|---|
| Tesla M10 (CC 5.0) | CUDA graphs on (+65 % MoE decode, bit-identical), wide K-quant kernel (+27 %), GPU-side sampling |
| Tesla M60 (CC 5.2) | CUDA graphs on, MoE-MMQ (prefill 1.8x), GPU-side sampling |
| RTX (CC 7.5+) | GPU-side sampling |

## What this fork changes in Ollama

All changes are applied as patch scripts at build time and fail closed (a moved anchor stops the build). Numerically deviating changes are **opt-in**; everything else is bit-identical to stock.

| Area | Modification | Where |
|---|---|---|
| **Maxwell kernels** | no-`dp4a` matrix-vector paths: two rows per block (+20 % MoE decode, bit-identical), wide-load K-quant kernels (opt-in), multi-column kernels, MoE-MMQ (opt-in), CUDA graphs on CC < 7.0 (+65 % MoE decode, bit-identical), cuBLAS row slabs for huge output layers | layers 007, 013, 020, 022, `patch-llama-cuda-graphs-legacy.py` |
| **Bonsai ternary/2-bit models** | `PQ2_0` / `PTQ1_0` tensor types on CPU, Maxwell, Pascal and RTX, with fused prefill GEMMs and decode kernels | layers 001-019 ([BONSAI.md](BONSAI.md)) |
| **Multi-GPU placement** | greedy layer fill by bandwidth, dynamic GPU pool per model load, tier fitting, up to 12 GPUs per instance, layout cache | `patch-ollama-dynamic-pool.py`, `patch-llama-tier-fitting.py` |
| **Environment passthrough** | `OLLAMA_NUM_GPU`, `OLLAMA_LOAD_MODE`, `OLLAMA_USE_MLOCK`, `OLLAMA_LLAMA_SERVER_ARGS` reach llama-server (stock drops them) | `patch-ollama-env-passthrough.py` |
| **KV cache on disk** (default on) | prompt KV state is written to disk and reused after a model unload or restart (llama-server `--cache-disk`) | `patch-ollama-kv-cache-disk.py` |
| **Parallel slots** | `OLLAMA_NUM_PARALLEL` defaults to the number of GPUs of the instance | entrypoint |
| **Sampling and batching** | GPU-side backend sampling, batch size 512 honoured, 2x scheduler hash set | layers 019, 021, `patch-ollama-batch.py` |
| **Models stock cannot run** | `phi4:14b`, Kolibri-1 on 12 GPUs, qwen4 QSA attention, RPC pooling of GPUs across hosts | layers 021, 023, `patch-ollama-rpc.py` |
| **Release engineering** | image classes by architecture (Kepler / Maxwell / Ampere), version tags, SASS-level checks, SHA-pinned rollouts | workflow, [docs/VERSIONING.md](docs/VERSIONING.md) |

## Status (2026-12-08)

The fork is built on top of an official Ollama release (the patch scripts are applied at build time). The current release is
**Ollama v0.40.21** (llama.cpp b12973, revision `809421e`, git tag `v0.40.21-r2`, GitHub run 48051158362, retag run 48074888639) with `BONSAI=ON` (patch layers 001-023, see [BONSAI.md](BONSAI.md)).
Images (`ghcr.io/h3rb3rn/ollama-legacy`, digest-pinned on the hosts):

| Class | Version tags | Digest |
|---|---|---|
| **Maxwell** `cuda12-maxwell` (Tesla M10/M60 and every other GPU from CC 5.0) | `cuda12-maxwell-0.40.21`, `bonsai-cuda12-maxwell-v0.40.21` | `sha256:28a9def6db1bc9540d0fcec0ba4cce16ceaf528db4ef60cd8c7afb49c9fa5a8b` |
| **Ampere** `cuda13-ampere` (Turing to Blackwell; formerly `cuda13-rtx`, old tags are aliases) | `cuda13-ampere-0.40.21`, `bonsai-cuda13-ampere-v0.40.21`, `cuda13-rtx-0.40.21` | `sha256:7a75344728e77342f01ee9a42f08721ac446f84178b5af17a573fa92ade261bb` |

Pull by tag on any host: `docker pull ghcr.io/h3rb3rn/ollama-legacy:cuda12-maxwell-latest` (or `...:cuda12-maxwell-0.40.21`; RTX-only hosts may use `cuda13-ampere-latest`). Fork environment variables and tested settings: see the tables below and [docs/TUNING.md](docs/TUNING.md).

For every model that stock Ollama 0.40.19 can run, the output at temperature 0 is byte-identical on Tesla M10, Tesla M60 and RTX 2060
(exception: a quantized q4_0 KV cache on Maxwell is really applied by the fork, so such runs differ numerically from stock; with f16 KV they are identical). The fork is 1.2-2x faster on the Tesla cards
and up to 4.6x on `gpt-oss:20b` with two RTX 2060. `phi4:14b`, which does not load on stock 0.40.x, works through layer 021.
Tables: [docs/AUDIT-AND-RESEARCH-2026-11-30.md](docs/AUDIT-AND-RESEARCH-2026-11-30.md); hosts and instances: [docs/FLEET-STATE.md](docs/FLEET-STATE.md); tags: [docs/VERSIONING.md](docs/VERSIONING.md).

Earlier state (2026-10-08): Ollama v0.40.0 / v0.40.1 with `BONSAI=OFF`, `cuda12-maxwell-0.40.1`, run 37744806101.

### Image classes by GPU architecture

| Class | CUDA | GPUs | Image tags (`ghcr.io/h3rb3rn/ollama-legacy`) |
|---|---|---|---|
| **Kepler** `cuda11-kepler` | 11.8 | Tesla K80 (CC 3.7), GT 710 GK208 (CC 3.5), Maxwell, Pascal GP10x on driver R470; Flash Attention built in | `cuda11-kepler-<ollama version>` |
| **Maxwell** `cuda12-maxwell` | 12.x | Tesla M10/M60, Pascal, Volta, Turing and newer (mixed hosts, CC 5.0-9.0) | `cuda12-maxwell-<ollama version>`, `bonsai-cuda12-maxwell-v<ollama version>` |
| **Ampere** `cuda13-ampere` | 13 | Turing GTX 16/RTX 20 through Blackwell (CC 7.5-12.0) | `cuda13-ampere-<ollama version>`, `bonsai-cuda13-ampere-v<ollama version>` |

Until 0.40.19 the Ampere class was called `cuda13-rtx` and the Kepler class `cuda11-legacy`. The old `cuda13-rtx-*` tags stay as aliases of the same digests
(set by the promote and retag jobs); the Dockerfiles are `dockerfiles/Dockerfile.cuda11-kepler`, `Dockerfile.cuda12-maxwell`, `Dockerfile.cuda13-ampere`.
Version tags: [docs/VERSIONING.md](docs/VERSIONING.md).

### Fork-specific environment variables

| Variable | Effect |
| --- | --- |
| `OLLAMA_MAX_BATCH_SIZE` | batch size (stock computes its own and ignores it; measured `-b 2048`) |
| `OLLAMA_DRAFT_NUM_PREDICT` | server-wide default **and upper bound** for `draft_num_predict`, also for the model manifest (the registry's `draft_num_predict 2`); a request value wins; `0` disables MTP (default 0 via gpu-detect; avoids the Maxwell cuBLAS race) |
| `OLLAMA_UNSUPPORTED_GPU` | `mask` (default), `fail`, `ignore` for GPUs not in the image's `CUDA_ARCHS` |
| `OLLAMA_ALLOW_UNKNOWN_CC` | explicitly allow unknown compute capabilities |
| `GGML_CUDA_GRAPHS_LEGACY` | opt-in CUDA graphs on CC < 7.0; bit-identical, +65 % MoE decode on 4x Tesla M10 (qwen3.6:35b 9.2 -> 15.2 tok/s) |
| `OLLAMA_PERF_PROFILE` | `max` sets the measured best switches for the GPUs of the instance (graphs, wide kernel on M10, MoE-MMQ on M60, backend sampling); never overrides a variable you set; unset = unchanged |
| `LLAMA_PIPELINE_PARALLEL` | `0` disables llama.cpp pipeline parallelism (multi-GPU layer split): saves pinned host RAM (4× input buffers) and ~100 MiB VRAM per GPU; no gain on Maxwell, +7 % decode / ~+20 % prefill on the RTX pool |
| `LLAMA_INPUT_LAYER_GPU` | `0` restores upstream CPU placement of the embedding |
| `OLLAMA_FORCE_GPU_LAYERS` | `1` replaces the fit by a greedy fill (highest CUDA index first, as few GPUs as needed); Kolibri-1 Q4_K_M uses 8 of 12 Tesla M60 |
| `OLLAMA_LAYER_OVERHEAD_SCALE` | factor on the per-layer weights in the greedy fill (reserve for compute buffers and KV); `1.10` works on 8 GiB M60, `1.03` runs out of memory |
| `LLAMA_ARG_FIT_TARGET` | fit reserve per GPU in MiB (upstream variable; `256` keeps expert tensors such as `ffn_down_exps`, ~211 MiB, out of host memory) |
| `OLLAMA_NUM_PARALLEL` | request slots of the instance; **default = number of GPUs of the instance** (entrypoint, only when unset). Each slot has its own KV cache (`n_ctx = num_ctx x parallel`): instances that need the VRAM for one long context set `1` or lower `OLLAMA_CONTEXT_LENGTH`. Measured: 1 Tesla M10, `qwen3.5:9b`, 4 requests: 7.4 -> 11.5 tok/s (`1` -> `4`) |
| `OLLAMA_NUM_PARALLEL_CAP` | upper limit of the automatic `OLLAMA_NUM_PARALLEL` (unset: no limit) |
| `OLLAMA_KV_CACHE_DISK` | disk prompt cache, **on by default**; `0` disables it. The files contain the prompts of all users of the instance. A state is written when it drops out of the RAM prompt cache or when the runner stops cleanly (not on a crash); set `stop_grace_period: 2m` in Compose so that `docker stop` does not cut off large states |
| `OLLAMA_KV_CACHE_DIR` | directory of the disk prompt cache (default: `kv-cache` next to the model directory, `/root/.ollama/kv-cache` in the images) |
| `OLLAMA_KV_CACHE_DISK_MAX_SIZE` | size limit in MiB, oldest files are removed first (default `51200`, `-1` = no limit) |
| `OLLAMA_LOAD_MODE` | `auto`, `mmap`, `mlock`, `mmap+mlock`, `dio`, `none`: replaces the `--load-mode` that Ollama passes to llama-server |
| `OLLAMA_USE_MLOCK` | `1` = `OLLAMA_LOAD_MODE=mmap+mlock` (unless the model must not use mmap) |
| `OLLAMA_NUM_GPU` | layers on the GPU when the request does not set `num_gpu` (`0` = CPU only) |
| `OLLAMA_LLAMA_SERVER_ARGS` | extra llama-server command line arguments, split on whitespace and appended last (e.g. `--no-op-offload`) |
| `GGML_CUDA_MMVQ_WIDE` | opt-in wide-load K-quant matrix-vector kernels (layer 022): `qwen4` on 4x Tesla M10 11.9 -> 15.1 tok/s, qwen3.6:35b 15.2 -> 19.4; **Tesla M10 only**, on Tesla M60 it costs 6 % decode |
| `GGML_CUDA_MMQ_MOE_MAXWELL` | opt-in MoE integer matmul for CC < 6.1 (layer 020): prefill 1.8x on Tesla M60, **off on Tesla M10** (prefill -57 % qwen3.6, -60 % gpt-oss) |
| `LLAMA_QSA_GATHER` | opt-in gather branch of the QSA sparse attention (layer 023); neutral on RTX, 5 % slower than the wide kernel alone on M10 with f16 KV, off by default |
| `OLLAMA_RPC_SERVERS` | comma-separated `host:port` of llama.cpp `rpc-server` instances on other hosts; their GPUs join the pool of this instance, so a model larger than one host's VRAM can load (`cuda12-maxwell` only, PoC, see [docs/RPC-POOL.md](docs/RPC-POOL.md)); unset = unchanged |
| `OLLAMA_BACKEND_URLS` | comma-separated Ollama URLs; the proxy then sends a request to the backend holding the longest shared prompt prefix (first URL = primary). Needs the proxy (`OLLAMA_AUTO_OPTIMIZE=1`); unset = unchanged |

### Tuning summary

`OLLAMA_MAX_BATCH_SIZE` / `LLAMA_ARG_BATCH` / `LLAMA_ARG_UBATCH` only take effect in this fork. The effective value is the one in the
runner log (`llama_context: n_batch`), not the env file; `scripts/bench-throughput.sh` prints it next to every measurement.

- **Batch size** speeds up the prompt phase only (×1.7–2.1 for 512 over 64); decode is unaffected. On the 8 GiB hosts 512 is the
  ceiling (higher values are capped to `-b 512`) and leaves a 260 MiB pinned host buffer, so they run with 64; on N04-RTX 512 is the optimum.
- **Quality:** on N04-RTX, 6/6 greedy answers (including an 18k-token needle test) are identical at batch 64 and 512 (not verified on Maxwell).
- **Host buffer** ≈ `n_ctx × n_ubatch × 2 B`, ×4 with pipeline parallelism.
- **Prompt lengths** seen in N04-RTX logs: median 210 tokens, 21 % ≥ 4096, 7 % ≥ 32768; batch 512 matters for the long ones.
- **MTP** is off (`OLLAMA_DRAFT_NUM_PREDICT=0`): it is slower on the RTX pool and crashes on Maxwell.

Details, tables and limits: [docs/TUNING.md](docs/TUNING.md).

### More than nine GPUs and Kolibri-1

- **Kolibri 1.1** (renamed by Aleph Alpha to Bienenelfe 1.1; GGUF architecture still `kolibri1`): all images carry the runtime part of
  [llama.cpp PR 32891](https://github.com/ggml-org/llama.cpp/pull/32891) (`patch-llama-kolibri11.py`: sparse attention, K/V sharing, dense FFN
  prefix, NVFP4 rounding). Build-tested only so far, not yet run with the model. With more than one parallel slot the sparse attention needs a
  unified KV cache (`--kv-unified`).

- **Twelve GPUs in one instance:** NCCL builds forced peer access on every VMM pool allocation; CUDA allows one device plus 8 peers per mapping,
  so 12 visible GPUs aborted with `peer mapping resources exhausted` (8 and 9 GPUs run without the patch). `patch-llama-vmm-peer-access.py`
  limits the forcing to eight devices; 12× Tesla M60 now load `qwen3.6:35b` in one instance (10.4 tok/s, slower than the 4-GPU pool).
- **Kolibri-1** (`kolibri1`, 78.1B MoE, native context 262144): `patch-llama-kolibri1.py` adds the architecture. `Kolibri-1-Q4_K_M` runs with
  `-c 262144`, all 51 layers in VRAM on 8 to 12 GPUs (10.4–11.1 tok/s decode, 65–69 tok/s prefill); with `OLLAMA_FORCE_GPU_LAYERS=1` and scale
  `1.10` it uses 8 of 12 GPUs (7 run out of memory). Needle tests pass up to 250k prompt tokens (decode falls to 2.7 tok/s there); a 60-minute
  soak (220 requests) ran without errors.

Kolibri-1 on N02-M60 (12-GPU single instance, `docker-compose.single12.yml` in the deployment repository, not the current deployment; greedy fill, 8 of 12 GPUs, `-c 262144`, q4_0, batch 64):

| GPUs (spread fit) | Decode (tok/s) | Prefill (tok/s) | | Prompt tokens (needles at 25 % / 80 %) | Prefill (tok/s) | Decode (tok/s) | Needles found |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 11.1 / 10.9 | 68.9 | | 36 554 | 50.6 | 6.4 | 2/2 |
| 9 | 10.8 / 10.7 | 67.5 | | 73 159 | 42.3 | 4.6 | 2/2 |
| 10 | 10.7 / 10.5 | 66.6 | | 147 213 | 31.7 | 3.7 | 2/2 |
| 11 | 10.4 / 10.4 | 65.0 | | 221 383 | 25.2 | 3.0 | 2/2 |
| 12 | 10.5 / 10.4 | 65.0 | | 250 112 | 23.3 | 2.7 | 2/2 |
| 12 visible, greedy 1.10 (uses 8) | 11.1 / 10.9 | 67.4 | | | | | |

Soak, 60 min, 220 mixed requests: 0 errors, decode 10.7 / 12.1 / 17.3 tok/s (min / median / max), VRAM constant at 7 314 MiB per GPU, ≤ 55 °C.
A first 245k run was invalid (the prompt exceeded the context and was truncated); the repeat with 250 112 tokens passes (180 min). Raw data and driver script: `docs/evidence/kolibri-n02-2026-10-07/`.
Driver Xid messages could not be checked (`dmesg` is not readable for the test user).

Tables, context ladder and limits: [docs/TUNING.md](docs/TUNING.md).

### Dense 27B model on legacy Tesla GPUs (N04-RTX, 2026-11-13/14)

`qwen3.8:27b-q4_K_M` (dense, 64 layers, 18 GiB) against `qwen3.6:35b` (MoE) on the two Tesla instances of N04-RTX, Q4_K_M weights, `q4_0` KV cache,
all layers in VRAM, greedy sampling, `/api/chat` without thinking. Prefill prompts of about 135 and 960 tokens, decode over 32 tokens. Two runs shared the
host (4 CPU cores) at the same time, so single values scatter; read them as orders of magnitude.

| Instance (GPUs) | Model | Context | Load (s) | VRAM (GiB) | Prefill ~135 / ~960 tok (tok/s) | Decode (tok/s) |
| --- | --- | --- | --- | --- | --- | --- |
| `ollama-m10`, 4× Tesla M10 (32 GiB) | qwen3.8:27b | 131072 | 506 / 518 | 19.9 / 20.1 | 0.2 / 0.5 | 1.69, 0.04 and 0.38, 0.71 (two series) |
| `ollama-m10`, 4× Tesla M10 | qwen3.6:35b (MoE) | 131072 | 187 | 21.8 | 1.8–16.5 / 2.1–4.8 | 8.4, 5.2 |
| `ollama-m60-guard`, 2× Tesla M60 + GTX 1060 (21 GiB) | qwen3.8:27b | 65536 | 104 | 17.9 | 21.1 / 43.0 | 2.95, 2.97 |

- **Dense on M10:** prefill stays below 1 tok/s, so long prompts are not usable (a 512-token prompt ran into a 900 s timeout in one series). Decode is below
  2 tok/s. Maxwell has almost no FP16 throughput and every token passes all 27 B weights; the MoE reads only a fraction of them. The cause was not isolated
  by a separate test.
- **256k does not fit:** `qwen3.8:27b` at 262144 runs out of memory on 4× 8 GiB; 131072 is the largest context that loads there.
- **M60 + GTX 1060:** 21 GiB in total. 131072 left 0.4 GiB per card and a context of 98304 aborted with `CUDA error: out of memory` during the first
  request (compute buffer); 65536 runs stable. The M60 numbers use half the context of the M10 numbers and a different GPU count, so the two rows are not
  a like-for-like comparison.
- **Single runs:** one load per model, prefill with one prompt per size (two for `qwen3.6:35b`), two decode runs. The scatter (decode 0.04 to 1.69 tok/s on
  the same model and instance) points at CPU contention on the 4-core host; this was not measured.

## GPU placement: as few GPUs as needed

Upstream Ollama knows two placements: one GPU if the model fits there, otherwise every GPU. The fork adds the step in
between and uses it by default: a model goes to the smallest number of GPUs that holds weights, KV cache and vision
projector (per GPU, 2 GiB set aside and 80 % of the rest, 60 % without flash attention). Among sets of that size the newer compute
capability wins. A larger context needs a larger KV cache and therefore more GPUs.

| Setting | Placement |
|---|---|
| default | fewest GPUs that fit |
| `OLLAMA_SCHED_SPREAD=true` | every GPU |
| `OLLAMA_SCHED_MINIMAL=0` | upstream (one or all) |

GPU discovery may take up to 120 s (upstream: 30 s, which hosts with many old GPUs miss and then run on the CPU);
`OLLAMA_GPU_DISCOVERY_TIMEOUT` changes the limit.

## Old GPUs and old CPUs (cuda11-kepler)

- **Kepler (CC 3.x):** cuBLAS 11 has no Kepler kernels behind its `*Ex` API, so llama.cpp aborted with
  `CUBLAS_STATUS_ARCH_MISMATCH` on the first forward pass. The image uses the legacy `cublasSgemm` path below CC 5.0
  ([issue #3](https://github.com/h3rb3rn/ollama-legacy-gpu/issues/3)).
- **CPUs without AVX:** the image ships ggml's CPU backend in several variants (down to SSE4.2 and plain x64) and
  loads the matching one. Not yet tested on a CPU without AVX.
- **Driver:** K80 needs the R470 branch.

### K80 test status

Tested on 2026-12-14 with the published image `cuda11-kepler-0.40.22` (also tagged `cuda11-kepler-latest`) on 4× K80 GPU dies,
`OLLAMA_FLASH_ATTENTION=true`, 16k context unless noted, short prompts (about 1200 tokens):

| Model | GPUs used | Decode tok/s, f16 KV | Decode tok/s, q4_0 KV |
| --- | ---: | ---: | ---: |
| granite-4.1-3b Q4_K_M | 1 | 15.2 | 15.0 |
| qwen3.6:35b | 3 | 15.3 | 14.4 |
| qwen3.6:35b, 262k context | 4 | 14.6 | 14.9 |
| qwen4:35b-a3b | 4 | 7.0 | 7.0 |

Speed deep into a long context was not measured, and no sustained load test is included.

### Measured: fewest GPUs vs. all GPUs (2026-12-13)

One host, two instances: 8× P106-100 (6 GB, `cuda11` local build, 60 W limit) and 4× K80 GPU dies (12 GB, `cuda11-kepler` local build,
137 W limit). Ollama 0.40.21, f16 KV, Flash Attention, one slot, `think: false`, mean of 3 requests (about 1200 prompt tokens, 200 generated).
"fewest" is the fork default, "all" is `OLLAMA_SCHED_SPREAD=true`. Power is the sum over all GPUs of the instance with the model loaded.

| Instance | Model | Context | Placement (GPUs) | Decode tok/s | Prompt tok/s | Idle W | Load W |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| P106 | granite-4.1-3b | 16k | fewest (1) | 30.8 | 541 | 83 | 89 |
| P106 | granite-4.1-3b | 16k | all (8) | 30.7 | 692 | 210 | 251 |
| P106 | granite-4.1-3b | 262k | fewest (3) | 31.3 | 677 | 127 | 140 |
| P106 | granite-4.1-3b | 262k | all (8) | 30.8 | 406 | 209 | 252 |
| P106 | qwen3.6:35b | 16k | fewest (6) | **20.6** | **159** | 174 | 192 |
| P106 | qwen3.6:35b | 16k | all (8) | 26.8 | 309 | 222 | 239 |
| P106 | qwen3.6:35b | 262k | fewest (8) | 19.0 | 57 | | |
| P106 | qwen3.6:35b | 262k | all (8) | 19.2 | 58 | | |
| P106 | qwen4:35b-a3b | 16k | fewest = all (8) | 12.4 | 159 | 204 | 238 |
| P106 | qwen4:35b-a3b | 262k | fewest = all (8) | 8.2 | 45 | 215 | 233 |
| K80 | granite-4.1-3b | 16k | fewest (1) | 14.6 | 145 | 145 | 215 |
| K80 | granite-4.1-3b | 16k | all (4) | 13.1 | 176 | 271 | 320 |
| K80 | granite-4.1-3b | 262k | fewest (2) | 13.7 | 106 | 237 | 233 |
| K80 | granite-4.1-3b | 262k | all (4) | 14.0 | 100 | 259 | 320 |
| K80 | qwen3.6:35b | 16k | fewest (3) | 14.3 | 64 | 215 | 281 |
| K80 | qwen3.6:35b | 16k | all (4) | 15.1 | 72 | 249 | 332 |
| K80 | qwen3.6:35b | 262k | fewest = all (4) | 14.5 | 74 | 258 | 331 |
| K80 | qwen4:35b-a3b | 16k | fewest = all (4) | 6.2 | 60 | 251 | 317 |
| K80 | qwen4:35b-a3b | 262k | fewest = all (4) | 6.2 | 60 | 257 | 320 |

- **Small models gain:** same decode speed, up to 127 W less while loaded (granite, one GPU instead of all).
- **Drawback seen in this series (`qwen3.6:35b` on 6 of 8 P106, 16k):** the chosen set held the weights but not llama.cpp's per-GPU fit reserve.
  llama.cpp then placed layers one by one with tensor overrides, which turns pipeline parallelism off: decode −23 %, prompt processing −49 %.
  Since this series the fork sets 2 GiB aside per GPU before counting; the table shows the placement without that reserve.
- **Variance:** an earlier series measured the all-GPU 262k runs faster (qwen3.6 21.8 tok/s, prompt 165). A repeat after a fresh container
  start did not reproduce this, so the table shows the repeated values (without power readings).

## Tip: run GPUs at their minimum power limit

Older multi-GPU boards burn a lot of power for little extra speed at the top of their range.
Measured on 2026-12-14 with a synthetic compute load (not LLM inference), idle draw unchanged:

| Host | GPU power under load | Server / wall under load | Compute |
|---|---|---|---|
| 12 × Tesla M10, 53 → 26.5 W | 450 → 315 W | 527 → 387 W (BMC) | −20 % |
| 12 mixed (RTX 2060/3060, 1060, M60, M10) | 1035 → 921 W | 1169 → 1057 W (BMC) | −5 % |
| 4 × Tesla M10, 27–38 → 26.5 W | 122 → 105 W | 160 → 140 W (wall) | −10 % |
| 2 × Tesla K80 GPU, 137 → 100 W, fixed 562 MHz | 265 → 181 W | not measured | −34 % |

```bash
sudo install -m 755 scripts/host/gpu-min-power.sh /usr/local/sbin/
sudo install -m 644 scripts/host/gpu-min-power.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now gpu-min-power.service
```

**Do not use the minimum on a K80:** at 100 W its memory clock drops to 324 MHz under LLM load.
110 W was the lowest measured limit without that (same mean draw, prompts about a third faster).
The script above sets the minimum, so raise the K80 limit afterwards.

Per-GPU limits, method and min/mean/max values: [docs/POWER-LIMITS-2026-12-14.md](docs/POWER-LIMITS-2026-12-14.md).

## GPU compatibility

This table describes **this repository's compiled targets**, not every GPU
supported by a CUDA Toolkit. A matching compute capability is build coverage;
only the listed hardware tests establish runtime validation.
The authoritative matrix is [presets/gpu-targets.json](presets/gpu-targets.json).

| Variant | Compiled CC | Tesla / data-center examples | GeForce / gamer examples | Runtime status |
| --- | --- | --- | --- | --- |
| CUDA11.8 `cuda11-kepler` | 3.5,3.7 | Tesla K80 | GT 710 (GK208, CC 3.5) | **K80 tested** (published image `cuda11-kepler-0.40.22`, 2026-12-14, 4 dies: `granite-4.1-3b`, `qwen3.6:35b` up to 262144, `qwen4:35b-a3b`; F16 and Q4_0 KV with Flash Attention; Q8_0 KV on a local 0.40.21 build) |
| CUDA11.8 `cuda11-kepler` | 5.0,5.2 | Tesla M10, M60, M40 | GTX750/750Ti; GTX950/960/970/980/980Ti; Maxwell TITAN X | **Untested with CUDA11**; compiled targets only |
| CUDA11.8 `cuda11-kepler` | 6.1 | P106-100 | GTX 10 series | **Tested on P106-100** (local build, 2026-12-13): F16/Q4_0 KV with Flash Attention |
| CUDA12.0 `cuda12-maxwell` | 5.0 | Tesla M10 | GTX750/750Ti | **M10 tested** (four GPUs: `qwen3.6:35b` at 262144 on v0.40.0, 8.8–8.9 tok/s; Bonsai at 190k on the 0.34.1 build); gamer cards untested |
| CUDA12.0 `cuda12-maxwell` | 5.2 | Tesla M60, M40 | GTX950/960/970/980/980Ti; Maxwell TITAN X | **M60 tested** (four GPUs: `qwen3.6:35b` at 262144 on v0.40.0; twelve GPUs in one instance; single GPUs with 3–4B models at 131072/262144; two GPUs: `llama-guard3:8b`); gamer cards/M40 untested |
| CUDA12.0 `cuda12-maxwell` | 6.0,6.1 | Tesla P100, P4, P40 | GTX1050/1050Ti/1060/1070/1070Ti/1080/1080Ti; Pascal TITAN X/Xp | **GTX 1060 (6 GiB) tested** (v0.40.0, together with an RTX 2060: `moe-sovereign-planner-9b`, 33/33 layers, 24.3 tok/s); other Pascal cards untested |
| CUDA12.0 `cuda12-maxwell` | 7.0 | Tesla V100 | TITAN V | Compiled target, **untested** |
| CUDA12.0 `cuda12-maxwell` | 7.5,8.0,8.6,8.9,9.0 | T4, A100, A10, L4/L40, H100 | RTX20/30/40 series | **RTX2060/RTX3060 tested** (`qwen3.6:35b` at 262144 on v0.40.0, 37.8–42.8 tok/s); other cards untested |
| CUDA13 `cuda13-ampere` | 7.5 | T4 | GTX16 series; RTX20 series; TITAN RTX | **RTX2060 tested** with Bonsai Q4 at256k; other cards untested |
| CUDA13 `cuda13-ampere` | 8.0,8.6 | A100, A10 | RTX30 series | **RTX3060 tested** with Bonsai Q4 at256k; other cards untested |
| CUDA13 `cuda13-ampere` | 8.9,9.0,10.0,12.0 | L4/L40, H100, B200 | RTX40/RTX50 series | Build targets; **untested** |

CUDA13 cannot compile Maxwell, Pascal or Volta. The `cuda12-maxwell` image therefore also contains the Turing to Hopper targets,
so hosts that mix Tesla and RTX cards run one image; GTX16 and newer cards can alternatively use CUDA13. CUDA11's current
preset does **not** contain KeplerCC3.0/3.5: GTX650/660/670/680/760/770/780/780Ti and
Kepler TITAN are not covered. Jetson/mobile variants and other unlisted compute
capabilities are not automatically supported. Driver compatibility and sufficient
VRAM are required independently of the target architecture. A GPU that none of the image's `CUDA_ARCHS` covers is masked at
start (`OLLAMA_UNSUPPORTED_GPU`).

Sources: [NVIDIA legacy compute capabilities](https://developer.nvidia.com/cuda/gpus/legacy),
[current compute capabilities](https://developer.nvidia.com/cuda/gpus),
[CUDA13 architecture removals](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html).

## Bonsai demo integration and the Q2 model

The demo's NVIDIA path uses Prism llama.cpp; its separate MLX path targets
Apple Silicon. This fork integrates the NVIDIA backend into ordinary Ollama
APIs, without launching the demo's standalone server. `BONSAI=ON` builds it; the default is `BONSAI=OFF`. The pinned Prism tree
does not accept the compat patch `002-clef.patch` of Ollama 0.35.1 (not re-tested on 0.40.0, which changed that patch), so `BONSAI=ON` currently applies to the pinned release only. The v0.40.0 images do not serve Bonsai models (`bonsai2:27b-pq2_0` returns HTTP 500).

- `BONSAI=ON` replaces the complete native backend with checksum-verified Prism
  commit `adfffbe41b2cabcd51fff326ab045662265062bb` from
  [source.json](patches/bonsai/source.json). Native libraries and private GGML
  enums stay together; they must not be mixed with upstream libraries.
- [prepare-bonsai.py](scripts/prepare-bonsai.py) applies the Ollama GGUF parser
  extensions and native compatibility hooks, including Prism rotation metadata.
- [import-bonsai.py](scripts/import-bonsai.py) imports the original published
  GGUF unchanged, retaining its embedded template and model parameters.
- Published two-bit **PQ2_0** weights are tested. **PTQ1_0** parser/import support
  is present but not hardware-qualified. PQ2_0 is not ordinary `Q2_K` or the
  different `Q2_0` development format.
- **Weight quantization and KV quantization are independent:** Q8_0/Q4_0 describes the attention cache.
- CUDA12/13 release builds enable Flash Attention. Quantized KV requires both
  compiled kernels and runtime FA; setting an environment variable cannot add
  kernels omitted from an image. The CUDA11 image is built with FA too; F16 stays the default KV type.
- Initial integration covers text inference. It does not import a separate
  vision projector automatically.

See [BONSAI.md](BONSAI.md) for build/import instructions and the
[demo runtime/code audit](BONSAI-DEMO-RUNTIME-AUDIT-2026-09-29.md) for the verified
MLX/Prism paths and Flash Attention differences. Measurement reports:

- [M10 Q8 production rollout](BONSAI-M10-PRODUCTION-Q8-2026-10-01.md).
- [M10 Q8/Q4 candidate validation](BONSAI-M10-190K-2026-09-30.md).
- [M60 Q4 production test](BONSAI-M60-PRODUCTION-Q4-2026-10-01.md).
- [RTX Flash Attention validation](BONSAI-RTX-FA-VALIDATION-2026-09-30.md).
- [PQ2 performance analysis](BONSAI-PQ2-PERFORMANCE-2026-09-30.md).
- [Machine-readable test evidence](tests/evidence/README.md).
- [Isolated Spark2.5 compatibility backend](compat/README.md).

## KV cache configuration

Configuration is the same as Stock Ollama and independent of model weight
quantization. The server-wide default is F16; installing the fork does not
automatically enable quantization. The deployed instances use Q4; set the container environment:

```yaml
environment:
  OLLAMA_FLASH_ATTENTION: "1"
  OLLAMA_KV_CACHE_TYPE: q4_0
```

Use `q8_0` for Q8 or `f16` for the upstream default. Recreate the container after
changing its Compose environment. The setting applies to all models served by
that instance, not a per-model Modelfile parameter. Context size remains a
separate setting (`OLLAMA_CONTEXT_LENGTH` / request `num_ctx`). The flash-attention kernels
compiled into the images support the pairs `q4_0-q4_0`, `q8_0-q8_0`, `f16-f16` and `bf16-bf16`; K-quants
such as Q4_K_M are weight formats and not available for the KV cache.
See [Ollama's FAQ](https://github.com/ollama/ollama/blob/main/docs/faq.mdx).

## Build and import

Build the image for mixed Maxwell and RTX hosts (as deployed):

```bash
docker build -f dockerfiles/Dockerfile.cuda12-maxwell \
  --build-arg OLLAMA_VERSION=v0.40.0 --build-arg BONSAI=OFF \
  --build-arg 'CUDA_ARCHITECTURES=50-real;52-real;61-real;75-real;86-real' \
  --build-arg GGML_CUDA_FA=ON --build-arg JOBS=5 \
  -t ollama-gaps:local .
```

Bonsai variant (pinned release only):

```bash
docker build -f dockerfiles/Dockerfile.cuda12-maxwell \
  --build-arg OLLAMA_VERSION=v0.35.0 --build-arg BONSAI=ON \
  --build-arg 'CUDA_ARCHITECTURES=50-real;52-real' \
  --build-arg GGML_CUDA_FA=ON --build-arg JOBS=4 \
  -t ollama-bonsai:local-maxwell .
```

For a tested N04 Bonsai runtime configuration see
[the M10 Compose manifest](compose/docker-compose.n04-bonsai-m10.yml).
Its pinned local image ID exists on N04; build/import a verified image first
before using that manifest elsewhere. It does not pull a published registry tag.

Import the GGUF already downloaded by Bonsai-demo:

```bash
export OLLAMA_HOST=http://127.0.0.1:11436
python3 scripts/import-bonsai.py \
  /path/to/Bonsai-demo/models/bonsai2-gguf/27B/Ternary-Bonsai-2-27B-PQ2_0.gguf \
  --context 190000 --batch 64
ollama run bonsai2:27b-pq2_0
```

Keep the existing shared pool when updating an image; never download another
copy merely to rebuild or deploy the runtime.

## GitHub Actions

The upstream check detects published Ollama releases; the build workflow applies
the patches and compiles CUDA11/12/13 candidates. `BONSAI` defaults to `OFF`; the repository variable
`OLLAMA_BONSAI` or the dispatch input `bonsai` switches it on. This is a versioned source
build, not a merge of Ollama's entire repository into this packaging repository.
Patch-anchor failures, parser checks and regression failures stop the build.

Without `OLLAMA_GPU_TEST_TARGETS`, Actions builds **candidate images only**.
It does not promote `latest`, deploy production or record the version as fully
validated. With a provisioned inventory, immutable candidates must pass real
K80/M10/M60/RTX hardware tests before configured rollout, promotion and version
recording. CUDA11 was tested by hand on a K80 and on P106-100 cards; no automated gate runs it yet.
See [GPU-RELEASE-AUTOMATION.md](GPU-RELEASE-AUTOMATION.md) for runner/config setup.

Already validated digests get their official version tags without a rebuild through the retag-only dispatch (`retag_version`,
`retag_cuda12_maxwell_digest`, `retag_cuda13_ampere_digest`); the `*-latest` tags stay with the promotion job.

## Local checks

```bash
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s compat -p 'test_*.py' -v
bash -n compose/update.sh
git diff --check
```

The build additionally runs the Go GGUF parser and legacy batch-cap tests against the selected Ollama release when `BONSAI=ON`.
The Go patches are compile- and test-checked against the Ollama release tree (`go build ./discover ./server`,
`go test ./discover ./server`). The CUDA12 Actions job adds the isolated Maxwell Spark compatibility overlay
only for Bonsai builds. GPU evidence is image-specific; it does not qualify every future
release or every gamer card in the compatibility table.

## Related projects and license

[Ollama](https://github.com/ollama/ollama),
[Prism llama.cpp](https://github.com/PrismML-Eng/llama.cpp),
[legacy llama.cpp fork](https://github.com/h3rb3rn/llama.cpp-legacy-gpu).
MIT license; see [LICENSE](LICENSE). Model weights retain their own license and
are not distributed in this repository.
