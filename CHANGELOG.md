# Changelog

All notable changes to this fork are documented here.

---

## [Unreleased] - 2026-12-08

- **`OLLAMA_PERF_PROFILE=max` (entrypoint, opt-in):** sets the measured best switches for the GPUs of the instance: GPU-side sampling everywhere, CUDA graphs on CC < 7.0, wide K-quant kernel on Tesla M10 only, MoE-MMQ on Tesla M60 only; never overrides a variable the operator set (`tests/test_entrypoint_perf_profile.py`).
- **Measured, documented:** [docs/MEASUREMENT-2026-12-08-performance-matrix.md](docs/MEASUREMENT-2026-12-08-performance-matrix.md): graphs-legacy +65 % MoE decode (bit-identical), patch 013 +20 % (bit-identical), wide kernel +27 % on M10 but -6 % on M60, MoE-MMQ prefill -57 % on M10 / 1.8x on M60, wide-kernel length sweep, lookup speculation (negative on every GPU class), MoE-vs-stock bisection (not isolated yet).
- **External concepts assessed:** [docs/EXTERNAL-CONCEPTS-2026-12-08.md](docs/EXTERNAL-CONCEPTS-2026-12-08.md) (Gufo, HyperQwen).
- **Fleet configuration:** Tesla M10 instances run wide on / MoE-MMQ off, Tesla M60 instances MoE-MMQ on / wide off (compose files on N04, N06, N11, N02).
- **README:** performance at a glance for Maxwell and Ampere, list of the modifications to Ollama.

## [0.40.21] - 2026-12-07

- **Based on Ollama v0.40.21 (llama.cpp b12973):** the Bonsai/Maxwell series 001-021 is ported (b12734 series archived in `docs/evidence/b12734-series/`).
- **Layer 022 `maxwell-wide-kq-mmvq` (opt-in `GGML_CUDA_MMVQ_WIDE`):** wide-load K-quant matrix-vector kernels for sm_50/52 including multi-column variants; `qwen4` on 4x Tesla M10: decode 11.8 -> 15.2 tok/s (+29 %), prefill unchanged. Evidence: `docs/evidence/maxwell-wide-kq-mmvq-RESULT.md`.
- **Layer 023 `qwen4exp-qsa-gather` (opt-in `LLAMA_QSA_GATHER`):** gather attention for the QSA selection. Neutral on RTX (the f16-KV sparse MMA kernel already skips masked blocks), 5 % slower than the wide kernel alone on M10: off by default. A fused FP32 K*Q GEMM did not beat MMQ/cuBLAS (`docs/evidence/maxwell-kq-gemm-023-negative/`).
- **Env passthrough (`patch-ollama-env-passthrough.py`):** `OLLAMA_LOAD_MODE`, `OLLAMA_USE_MLOCK`, `OLLAMA_NUM_GPU`, `OLLAMA_LLAMA_SERVER_ARGS` reach the llama-server runner; no wrapper script around the binary is needed any more.
- **`OLLAMA_NUM_PARALLEL` defaults to the number of GPUs of the instance** (entrypoint; an explicit value wins, `OLLAMA_NUM_PARALLEL_CAP` limits it). Measured on one Tesla M10 (`qwen3.5:9b`, 4 requests): 7.4 -> 11.5 tok/s; four single-GPU instances: 27.0 tok/s (3.7x). Every slot has its own KV cache, so instances with one very long context (e.g. `qwen4` at 262144) set `OLLAMA_NUM_PARALLEL=1`.
- **Renamed image classes:** `cuda13-rtx` -> `cuda13-ampere`, `cuda11-legacy` -> `cuda11-kepler` (`cuda12-maxwell` unchanged). The old `cuda13-rtx-*` tags remain as aliases.
- **Build pitfall:** a ccache hit from a `GGML_CUDA_FA=OFF` build produced `libggml-cuda.so` whose Flash Attention kernels (head size 128/256) were trap stubs: `flash_attn_ext_f16 has no device code compatible with CUDA arch ...` at the first request. Check a new image with `cuobjdump -sass -arch sm_75 libggml-cuda.so` (the `flash_attn_ext_f16` kernels must contain `HMMA`).
- **Benchmarks (N04, `qwen4:35b-a3b`, OpenCode, 4 parallel prompts, 3 RTX):** old image 20.2 tok/s, new image 25.3 (`NUM_PARALLEL=1`), 28.5 (`NUM_PARALLEL=4`), two instances on 6 RTX 31.7; GPU utilisation stays at about 30 % because the layer split runs one GPU at a time.

## [Unreleased] - 2026-12-03

- **Investigation (branch `investigate/inkling-2-mini`, 2026-12-04):** `inkling-2-mini` reaches only 2-6.5 tok/s on the N04 RTX cards (stock 1.9-5.0) because the looped graph has 447 device splits with three cards (48 with two) behind Gen1 x1 links and, with two cards, experts run on the CPU; `flint-1.1:40b-a2b-q4_K_M` runs at ~75 tok/s decode and ~1100 tok/s prefill on three cards (fork up to 63x faster prefill than stock). With the draft model of inkling-2-mini switched off (`OLLAMA_DRAFT_NUM_PREDICT=0`) the two-card decode rises from 6.5 to 16.5 tok/s; the q8_0/q4_0 KV failure is upstream (stock identical). Full tables with settings: [docs/INKLING-FLINT-AMPERE-2026-12-04.md](docs/INKLING-FLINT-AMPERE-2026-12-04.md).
- **Final image, pullable by tag on every system:** `ghcr.io/h3rb3rn/ollama-legacy:cuda12-maxwell-latest` (Tesla M10/M60 and every other GPU from CC 5.0, also Pascal/Turing/Ampere) -> `sha256:119f5433e2121b3477833de054eeee5a63cb6b73034fcad93c281c166f485317`; `ghcr.io/h3rb3rn/ollama-legacy:cuda13-rtx-latest` (Turing to Blackwell) -> `sha256:d969e2394ae5a634372fc6d53b2ca32a4c7249d68be7f605a73539ea6ae78acd`. The same digests carry `cuda12-maxwell-0.40.19` / `cuda13-rtx-0.40.19` and `bonsai-<variant>-v0.40.19` / `bonsai-<variant>-latest`. Moved by retag run 47219347665 (`retag_latest=true`). Before, `cuda12-maxwell-latest` pointed to `sha256:cca2aa3233416842ffd04073c413a2d1596ad05d9adb4910a98c0b2e598d8b` (rollback: retag that digest); `cuda13-rtx-latest` and `bonsai-*-latest` did not exist.
- **Rollout by tag:** N11, N02, N06 and N04 reference `cuda12-maxwell-0.40.19` (M10/M60 instances) and `cuda13-rtx-0.40.19` (RTX instances on N04) in their Compose files; all containers healthy with all GPUs.
- **M10 sweep (clean environment):** the 3 small models of N11 (qwen3.5:4b/9b, gemma3:270m) on one Tesla M10 chip (batch 512, FA off, f16 KV) are byte-identical to stock 0.40.19.
- **Based on Ollama v0.40.19 (llama.cpp b12734):** GitHub run 47023499425 (revision `b465da5`, git tag `v0.40.19`, `BONSAI=ON`). Official version tags set by the retag run 47114537633: `cuda12-maxwell-0.40.19` / `bonsai-cuda12-maxwell-v0.40.19` -> `sha256:119f5433e2121b3477833de054eeee5a63cb6b73034fcad93c281c166f485317`, `cuda13-rtx-0.40.19` / `bonsai-cuda13-rtx-v0.40.19` -> `sha256:d969e2394ae5a634372fc6d53b2ca32a4c7249d68be7f605a73539ea6ae78acd`. The `*-latest` tags were not moved. The tags previously pointed to the older builds `sha256:52652ef9f6a6...` (cuda12-maxwell) and `sha256:a6b955beb734...` (cuda13-rtx) of revision `cc10b07` (kept for rollback).
- **Patch series ported to b12734:** `001-types.patch` and `004-mmq-ptq-lanes.patch` rebased onto the `llama-quant.cpp` refactor (the AMD `mmq-config-cdna.cuh` hunk is dropped); `002`, `003`, `005`-`020` apply unchanged. New layers since v0.40.18: `017` PQ2_0 four rows per pass (M60 +19 %), `018` narrow-row get_rows, `019` wide sampler chains on the host, `020` opt-in MoE MMQ prefill on Maxwell (`GGML_CUDA_MMQ_MOE_MAXWELL=1`, default off).
- **Layer 021, fixes `phi4:14b`:** the backend scheduler hash set is created with `graph_size*2` (upstream FIXME). Before, `phi4:14b` aborted while loading (`ggml-impl.h:337` in `ggml_backend_sched_split_graph`) on stock Ollama 0.40.19 and on every fork build; it works on Ollama 0.24.0. Now it loads and answers (4x M10: 5.0 tok/s). The other outputs are unchanged (byte-identical against the previous image).
- **Fixes:** duplicate `libggml-cuda.so` removed from the images (fit-target error, one CPU layer); the dynamic-pool patch no longer overrides an explicit `OLLAMA_FLASH_ATTENTION` / `OLLAMA_KV_CACHE_TYPE` (`*_EXPLICIT` variables from the entrypoint); backend sampling stays off on the M10 pools.
- **Stock equivalence (temp 0, seed 1, same GPU, same blobs, against `ollama/ollama:0.40.19`):** byte-identical for every model stock can run: 4x M10 (qwen3.5:4b/9b, gemma3:270m), 1x M60 (12 models), 2x RTX 2060 (gpt-oss:20b, qwen3.5:9b, qwen3.8:27b with q4_0 and f16 KV, also with the cuda13-rtx image). Exception: with `OLLAMA_KV_CACHE_TYPE=q4_0` plus flash attention on Maxwell the fork really applies the quantized KV cache (SmolLM3-3B differs; with f16 KV it is identical). Speed against stock: M10 1.3-2x, M60 1.2-1.9x, gpt-oss:20b on 2x RTX 2060 4.6x. Tables in [docs/AUDIT-AND-RESEARCH-2026-11-30.md](docs/AUDIT-AND-RESEARCH-2026-11-30.md).
- **Rollout:** N11-M10, N04-RTX (cuda13-rtx on the RTX instances, cuda12-maxwell on the M10/M60 instances), N02-M60 and N06-M10. Enabled by decision: `GGML_CUDA_MMQ_MOE_MAXWELL=1` on the Maxwell instances and `LLAMA_INPUT_LAYER_GPU=0` on the single-GPU endpoints of N02-M60. See [docs/FLEET-STATE.md](docs/FLEET-STATE.md).
- **Extended sweep (25 more models on one M60):** 20 byte-identical to stock; `Olmo-3-7B-Instruct` loads only in the fork; `LFM2.5-8B-A1B` and `Apertus-8B` differ only through q4_0 KV / flash attention / the opt-in MoE MMQ path; `Ministral-3-3B` and `ornith:9b` differ only because the deployed endpoints run batch 64 (`LLAMA_ARG_BATCH/UBATCH`, `OLLAMA_NUM_BATCH`): on a clean environment (batch 512) the fork output is byte-identical to stock for both, and `LLAMA_INPUT_LAYER_GPU=0`, `GGML_CUDA_MMQ_MOE_MAXWELL=1`, backend sampling, `MMPROJ_OFFLOAD=false` and the pipeline/fit settings change nothing. Details in `docs/AUDIT-AND-RESEARCH-2026-11-30.md`.
- **MoE MMQ measured on the N02-M60 pool** (`qwen3.6:35b`, 4x M60, `num_ctx 196608`, 3795-token prompt): prefill 159 -> 282 tok/s (1.8x), decode unchanged (22.4 vs 22.3 tok/s). The first greedy output is identical with the switch on and off; a second prompt diverged after a few tokens (the MMQ path uses Q8_1 activations, so it is numerically different from the default path; this is why the switch is opt-in).
- **N02-M60 pool, 262144 context fixed:** `qwen3.6:35b` on the 4x M60 pool ran out of memory at `num_ctx 262144` (`ggml_cuda_pool_vmm::alloc` on GPU0 during the first decode; 196608 worked; same with 0.40.18, with and without the MMQ switch). Cause: the vision projector (`LLAMA_ARG_MMPROJ_OFFLOAD=true`, 248 MiB compute buffer plus weights on GPU0) left no headroom. `LLAMA_ARG_MMPROJ_OFFLOAD=false` in `.env.m60-pool` (as already used by the single-GPU endpoints) keeps the full 262144 context, 100 % in VRAM, 24.4 tok/s decode, 281 tok/s prefill (3794-token prompt, MMQ on); `LLAMA_ARG_FIT_TARGET=1280` also works (244 / 20.1 tok/s), 768 does not. Images are then encoded on the CPU.
- **CI:** `build.yml` has an optional `bonsai_max_layer` dispatch input (bisection: layers 001..N, 0 = none) and an optional `cuda12_version` dispatch input (default 12.0.1; a CUDA 12.8.1 test build was byte-identical on all tested models) and a retag-only dispatch (`retag_version`, `retag_cuda12_maxwell_digest`, `retag_cuda13_rtx_digest`) that gives validated digests the official version tags without a build and without moving `*-latest`. Compose example for 4x 8 GiB Ampere: `compose/docker-compose.ampere-4x8gb.yml`.

## [Unreleased] - 2026-11-29

- **Bonsai 2.5 27B as a patch series on Ollama v0.40.18:** the Prism delta is applied to the llama.cpp that Ollama fetches (`patches/bonsai/llama/001..008`), instead of swapping the whole tree. Standard images (`BONSAI=OFF`) are unchanged; `BONSAI=ON` is supported for `cuda12-maxwell` and `cuda13-rtx` only. See [docs/MEASUREMENT-2026-11-29-bonsai25-maxwell.md](docs/MEASUREMENT-2026-11-29-bonsai25-maxwell.md).
- **Tesla M10/M60 (cc < 6.1):** PQ2_0 / PTQ1_0 weights are repacked once into a row-planar layout and decoded with FP32 kernels (2x M60 decode 7.6 -> 9.6 tok/s for PQ2_0, 1.3 -> 5.6 for PTQ1_0; 4x M10 1.87 -> 2.84); `OLLAMA_MAXWELL_OPT=0` turns it off.
- **Maxwell prefill (layer 009):** fused decode-on-load GEMM for planar PQ2_0/PTQ1_0 at 2..128 columns (2x M60 prefill at ub 64: PQ2_0 26.4 -> 34.5, PTQ1_0 24.9 -> 30.4 tok/s; perplexity identical); `GGML_CUDA_MWP_GEMM=0` disables it. MTP no longer faults on Maxwell; only draft 1 pays off (+6 %), so it stays off by default. Single- and multi-GPU matrix and compatibility evidence in `docs/MEASUREMENT-2026-11-29-bonsai25-maxwell.md`.
- **All quantized models on cc < 7.0:** the dp4a emulation uses the native `VMAD` instruction (bit-identical; `qwen3.5:9b` on 2x M60 15.5 -> 16.6 tok/s).
- **Out-of-memory on large quantized matrices:** when the F32 dequantization of a quantized weight does not fit in free VRAM, cuBLAS runs in row slabs (previously the run aborted, e.g. perplexity on 8 GiB GPUs).

## [Unreleased] — 2026-10-15

- **Quality gate:** `scripts/quality-gate.py` compares top-20 logprob distributions (KL) between a baseline and a candidate against the baseline's own run-to-run noise. Validated on N04-RTX (2× Tesla M60, `qwen3.5:9b`): batch 64 against the default batch gives mean KL 0.0000 (PASS); see `docs/TUNING.md`.
- **Prefix-affinity routing (opt-in):** `OLLAMA_BACKEND_URLS` makes `ollama-proxy.py` send a request to the backend holding the longest shared prompt prefix (`scripts/prefix_router.py`), with a retry on a backend that does not answer. Unset, the proxy behaves as before. The Dockerfiles copy `prefix_router.py`. Needs the proxy to run (`OLLAMA_AUTO_OPTIMIZE=1`).
- **Benchmarks:** `scripts/bench-agent-turns.py` (prompt re-reading in agent-style conversations) and `scripts/bench-concurrency.py` (one wide instance against several replicas).
- **Not built:** an online draft-length gate. `draft_num_predict` is a runner option, so changing it per request reloads the model; `auto-optimize.py` keeps choosing it offline.

---

## [Unreleased] — 2026-10-09

- **Cleanup of rollback containers:** on N04-RTX, N11-M10 and N02-M60 all stopped Ollama containers except the latest generation (`…-pre-gh0401-…`, the v0.40.0 containers) were removed (18 + 6 + 10): earlier 0.35.1 / stock 0.35.0 / local v0.40.0 builds, the Bonsai production container and its test containers, the 12-GPU Kolibri-1 container. Images and model data were not touched; Bonsai and the Kolibri layout can be recreated from the compose files in the Git history and the images that remain on the hosts.

## [Unreleased] — 2026-10-08

- **N04-RTX rollout:** all four Ollama instances (`:11434`, `:11435`, `:11436`, `:11442`) run the GitHub Actions image of run 37688616665 (Ollama v0.40.0, revision `738c694`, digest-pinned). Validation against the previous state with the same models: `:11435` (stock 0.35.0 → fork) +7 % decode, +19 % prefill; the Tesla instances unchanged; `:11434` prefill equal, decode about 4 % lower on average (single runs). See [docs/TUNING.md](docs/TUNING.md).
- **v0.40.1 on N11-M10 and N02-M60:** `ollama` on N11-M10 (`qwen3.6:35b` 9.3 / 9.4 / 9.2 tok/s decode, 25.0 tok/s prefill, 42/42 layers, no CUDA errors) and the nine AI-Village endpoints of N02-M60 (swapped one at a time, 23:40–23:53, about one minute each) now run the same image; all hosts are on Ollama v0.40.1. On N02-M60 only observation was used (`/api/ps`, logs): every endpoint serves its model fully on the GPU with the agents' `num_batch 64` and the pool loaded once and stayed loaded, so the repeated reloads seen earlier came from the rollout's own test requests. The village session reported that the agents now send `num_batch 64` and use `qwen3.5:4b` on five endpoints.
- **v0.40.1 on N04-RTX:** all four instances (`:11434`, `:11435`, `:11436`, `:11442`) switched to the GitHub Actions image of run 37744806101 (Ollama v0.40.1, revision `b22a75e`, `cuda12-maxwell-0.40.1`). Same models and script as for v0.40.0: decode and prefill equal within the noise (`:11434` 40.0–42.5 tok/s, `:11435` 23.6–24.1, `:11436` 8.8–8.9, `:11442` 30.3–32.8), 100 % on the GPUs, no CUDA errors, no restarts. Git tag `v0.40.1` added. N11-M10 and N02-M60 stay on v0.40.0.
- **N11-M10 rollout:** `ollama` (:11434, 4× Tesla M10) runs the same GitHub Actions image (v0.40.0, digest-pinned) from `docker-compose.m10-pool.yml`; `qwen3.6:35b` 9.3 / 9.3 / 9.2 tok/s decode and 24.8 tok/s prefill (before: 8.7–8.9 and 24.8), 42/42 layers, no CUDA errors. The previous container is kept stopped.
- **N02-M60 rollout:** the nine AI-Village endpoints (pool `:11434`, single GPUs `:11435`–`:11442`) run the same GitHub Actions image, swapped one endpoint at a time while the agents were active (about one minute per endpoint, the model of each agent reloaded with its context). All eight single-GPU endpoints load fully on the GPU (100 %, no CUDA errors, 14.2–23.6 tok/s one at a time); the King's pool generates at the level of the previous container under the same load (8.3 against a median of 7.8 tok/s). The previous containers are kept stopped.
- **Caveat from the N02-M60 rollout:** check requests sent to the King's pool while the agents were active caused repeated model reloads (7 loads in 65 minutes against 2 in 15 hours); the pool was stable once the checks stopped. Live village endpoints should only be observed (`/api/ps`, container log). See [docs/FLEET-STATE.md](docs/FLEET-STATE.md).
- **Versioning:** git tags `vX.Y.Z` mark the last commit based on Ollama `vX.Y.Z` (added for v0.30.10, v0.30.11, v0.32.15, v0.33.2, v0.33.3, v0.34.0, v0.34.1, v0.34.2, v0.34.4, v0.35.1, v0.40.0 and v0.40.1). Every non-Bonsai CI build additionally tags its image `<variant>-<ollama version>`; the first run with this rule (37744806101, revision `b22a75e`) produced `cuda12-maxwell-0.40.1`. See [docs/VERSIONING.md](docs/VERSIONING.md).
- **CI builds the newest Ollama release:** run 37744806101 built Ollama v0.40.1 (nine commits after v0.40.0: cloud usage API proxy, Windows fixes, MLX patch, documentation; no llama.cpp or CUDA change). The v0.40.1 image was later validated on N04-RTX (see above). There is no image tag `cuda12-maxwell-0.40.0` (the v0.40.0 build predates the version tags).
- **Documentation:** README status section and measured values updated to the GitHub-image measurements; runtime status of the GPU table extended (GTX 1060 and the M60 variants tested); the release-automation note about stock Ollama on N04 `:11434`/`:11435` removed.

## [Unreleased] — 2026-10-07

- **Based on:** Ollama v0.40.0 (llama.cpp b11351); `OLLAMA_VERSION` defaults in all three Dockerfiles are `v0.40.0` (was `main`). All patch scripts apply unchanged. A/B on N02-M60 (4× Tesla M60, deployed configuration, `qwen3.6:35b`): decode 13.1–15.8 tok/s on both bases, prefill 84–85 tok/s, load time 141–142 s. Details in [docs/TUNING.md](docs/TUNING.md).
- **Image:** `ollama-gaps:v040-20261007` (`cuda12-maxwell`, CUDA 12.0.1, archs 50;52;61;75;86, FA=ON, `BONSAI=OFF`); the CI builds the same Dockerfile with ten architectures and Ollama `latest`.
- **Deployed on N04-RTX:** `ollama-m10` (:11436, 4× Tesla M10, tuned like N11-M10: `qwen3.6:35b` 8.7–9.0 tok/s decode, 31.6 tok/s prefill, 42/42 layers, context 262144) and `ollama-m60-guard` (:11442, 2× Tesla M60) run on v0.40.0. They replace `ollama-tesla-bonsai` (Bonsai build) and the previous guard; Bonsai models are no longer served there. The shared model store is mounted read-only because v0.40.0 migrates the manifest layout (`manifests-v2`, `metadata`).
- **Upstream changes read for this update:** release notes 0.35.0 / 0.35.1 / 0.40.0, the 26 commits between v0.35.1 and v0.40.0 and the 119 llama.cpp commits b11232…b11351 (summary in docs/TUNING.md).
- **Deployed on N02-M60:** nine endpoints for the AI-Village agents on `ollama-gaps:v040-20261007` (pool on GPU0-3 `:11434` for 01-king, single-GPU instances `:11435`–`:11442` for agents 02-09), context per instance as requested by the agent (131072 or 262144). Every agent's model loads fully on the GPU at its context (batch 64, no CUDA errors; `qwen3.6:35b` 13.5 tok/s, the 4B models 6.5–14.6 tok/s). The 12-GPU Kolibri-1 instance is stopped; its layout stays available as `docker-compose.single12.yml`. Data: `docs/evidence/n02-village-2026-10-07/`.

## 2026-10-06

- **Based on:** Ollama v0.35.1 (llama.cpp b11232)
- **Image:** `ollama-gaps:kolibri-20261006` (`cuda12-maxwell`, CUDA 12.0.1, archs 50;52;61;75;86, FA=ON, `BONSAI=OFF`)

- **VMM peer access:** `patch-llama-vmm-peer-access.py` limits the forced peer access of the CUDA VMM pool in NCCL builds to eight devices. 12 visible GPUs aborted with `peer mapping resources exhausted` (8 and 9 GPUs ran unpatched); 12× Tesla M60 now load `qwen3.6:35b` in one instance (42/42 layers, `-c 262144`, 10.4 tok/s decode).
- **Kolibri-1:** `patch-llama-kolibri1.py` adds the `kolibri1` architecture (runtime part of the patch published with `Hob-forge/Kolibri-1-GGUF`). `Kolibri-1-Q4_K_M` (78.1B MoE, 47.5 GB) loads in one instance over 12× Tesla M60: 51/51 layers, `-c 262144`, batch 64, all in VRAM (53.2 GB).
- **Kolibri-1 measurements:** 8–12 GPUs 10.4–11.1 tok/s decode and 65–69 tok/s prefill; greedy fill (`OLLAMA_FORCE_GPU_LAYERS=1`, scale 1.10) uses 8 of 12 GPUs, 7 fail with CUDA out of memory; needle tests pass up to 250k prompt tokens (250,112 tokens, 180 min, decode 2.7 tok/s); 60-minute soak without errors. Details in [docs/TUNING.md](docs/TUNING.md), raw data in `docs/evidence/kolibri-n02-2026-10-07/`.
- **CI:** `ignore-error=true` on the GitHub Actions cache export, so a lost cache entry does not fail the build.

Details: [docs/FORK-VS-STOCK.md](docs/FORK-VS-STOCK.md), [docs/TUNING.md](docs/TUNING.md), [docs/FLEET-STATE.md](docs/FLEET-STATE.md).

## 2026-10-05

- **Based on:** Ollama v0.35.1 (llama.cpp b11232)
- **Image:** `ollama-gaps:pipefix-20261005` (`cuda12-maxwell`, CUDA 12.0.1, archs 50;52;61;75;86, FA=ON, `BONSAI=OFF`)

### Added

- **GPU coverage:** `cuda12-maxwell` builds 50…90 (Maxwell to Hopper) so that mixed hosts can use one image. The images write their
  targets to `/usr/lib/ollama/CUDA_ARCHS`; `gpu-detect.sh` masks uncovered GPUs (`OLLAMA_UNSUPPORTED_GPU=mask|fail|ignore`),
  and the entrypoint exits with code 3 if no GPU matches. `patch-ollama-discovery.py` determines the compute capability by
  CUDA index and skips devices with an unknown CC (`OLLAMA_ALLOW_UNKNOWN_CC=1` allows them).
- **MTP guard:** `patch-ollama-mtp-default.py` – `OLLAMA_DRAFT_NUM_PREDICT` is the server-wide default and upper bound for
  `draft_num_predict` from the model manifest (0 = MTP off); a request value takes precedence; `gpu-detect.sh` sets 0.
  Go test `TestDraftNumPredictServerDefault`.
- **Embedding in VRAM:** `patch-llama-input-gpu.py` places the input layer (token embedding) on the device of layer 0
  (`LLAMA_INPUT_LAYER_GPU=0` = upstream placement). Recommended with `LLAMA_ARG_FIT_TARGET=256`.
- **Pipeline parallelism:** `patch-llama-pipeline-parallel.py` – `LLAMA_PIPELINE_PARALLEL=0` switches it off (smaller pinned
  host buffers); unchanged without the variable.
- **CUDA graphs on Maxwell:** `patch-llama-cuda-graphs-legacy.py` – opt-in `GGML_CUDA_GRAPHS_LEGACY=1`.
- **Measurement tools:** `scripts/bench-throughput.sh` (effective values from the runner log), `scripts/sweep-batch.sh`,
  `scripts/compare-batch-quality.py`; data in `docs/evidence/batch-quality-2026-10-05/`.
- **CI:** `BONSAI` defaults to `OFF` (repository variable `OLLAMA_BONSAI` or dispatch input `bonsai`); the Spark compat layer
  runs only with `BONSAI=ON`. Bonsai fails on 0.35.1 at the compat patch `002-clef.patch` of the Prism tree.

### Changed

- `gpu-detect.sh` exports `OLLAMA_DRAFT_NUM_PREDICT=0` for all hosts (MTP is slower on the RTX group as well).
- `patch-ollama-dynamic-pool.py` halves `-c` and `-np` when `OLLAMA_MAX_BATCH_SIZE` is set only if Flash Attention
  is explicitly off; the context stays as configured (262144).

### Fixed

- **Fit (nextn slot):** `patch-llama-fit-nextn.py` always counts the nextn slot; with MTP off, layer 0 would otherwise stay on the CPU (`41/42`).
  All instances load `42/42`.

### Hardware state

`qwen3.6:35b` (registry state `a7eb95c53bcf`, 35.5B) runs on N04-RTX (3 GPUs), N02-M60 and N11-M10 with context 262144, q4_0 KV and
42/42 layers; measurements in [docs/TUNING.md](docs/TUNING.md). Open: the cause of the remaining CPU binding of the main thread on Maxwell.

---

## [v0.30.0] — 2026-06-25

**Based on:** Ollama v0.30.10  
**Docker image:** `ghcr.io/h3rb3rn/ollama-legacy:cuda12-maxwell-latest`  
**Hardware:** N04-RTX — 4×Tesla M10 · 2×Tesla M60 · GTX 1060 · 3×RTX 2060 · 2×RTX 3060 (~114 GiB VRAM)

### Added

- **Flash Attention on all GPU architectures** (`scripts/patch-ollama-dynamic-pool.py`)  
  Discovery: `ggml_cuda_get_best_fattn_kernel()` returns `BEST_FATTN_KERNEL_TILE` for CC < 7.0  
  (not `NONE`). The TILE kernel runs on Maxwell/Pascal without tensor cores.  
  Result: FA=ON across all 12 GPUs — compute buffer 22–278 MiB instead of 11.4 GiB.

- **Partial-fill greedy fallback** (`scripts/patch-llama-tier-fitting.py`)  
  When greedy fill cannot place all layers, the previous code discarded all placements  
  and redistributed equally. New behaviour: keep greedy-placed layers, distribute only  
  overflow by remaining bandwidth-weighted budget. RTX 3060 retains its 9 greedy  
  layers; Tesla absorbs the overflow — correct pipeline order without OOM.

- **Dynamic GPU pool selection** (`scripts/patch-ollama-dynamic-pool.py`)  
  `selectGPUPool()` on every model load: small models → RTX fast pool (FA=ON, MMA);  
  large models → all 12 GPUs (FA=ON, TILE for Tesla). Prevents global FA=OFF from  
  a single legacy GPU in `CUDA_VISIBLE_DEVICES`.

- **NVML-based GPU auto-detection** (`scripts/gpu-detect.sh`)  
  Runs at container startup. Outputs `CUDA_VISIBLE_DEVICES` (worst→best bandwidth),  
  `OLLAMA_FAST_GPU_DEVICES`, tier threshold, bandwidth per GPU. No nvidia-smi required.

- **Auto-optimization proxy** (`scripts/ollama-proxy.py`, `scripts/auto-optimize.py`)  
  Transparent HTTP proxy (port 11434 → Ollama 11435). Benchmarks scale values and  
  MTP draft tokens per model; caches optimal config in `/root/.ollama/auto-optimize/`.  
  Result for qwen3.6:35b: scale=1.6, draft=2 → **24.3 tok/s** (vs ~16 default).

- **Layout cache** (`scripts/patch-ollama-dynamic-pool.py`, `scripts/auto-optimize.py`)  
  After a successful model load, measures per-GPU VRAM delta via NVML and writes  
  `--tensor-split` proportions to `/root/.ollama/layout-cache/`. Subsequent loads  
  inject the cached split, bypassing the `common_params_fit_impl` estimation loop.

- **Native CUBIN targets** (`dockerfiles/Dockerfile.cuda12-maxwell`)  
  Compiles with `-real` for CC 5.0–9.0: `50-real;52-real;60-real;61-real;70-real;  
  75-real;80-real;86-real;89-real;90-real`. Eliminates PTX JIT delay on cold start.

### Changed

- **CUDA 12.0.1 base image** — broadest driver compatibility for Maxwell (CC 5.0/5.2).
- **FetchContent fork integration** fixed: `FETCHCONTENT_FULLY_DISCONNECTED=ON` prevents  
  CMake from re-running `git checkout <upstream-sha>` after our `fit.cpp` replacement.  
  (→ now copies only `fit.cpp` from fork, keeping Ollama's bundled llama.cpp API.)
- **Proxy connection timeout** increased from 600s → 1800s: large models (llama4:scout)  
  take ~8 minutes to transfer 62 GiB across 12 GPUs. Short timeouts caused the scheduler  
  to propagate `context canceled`, killing llama-server mid-load.
- **`OLLAMA_NUM_PARALLEL=1`** in `.env`: halves KV-cache per GPU.  
  With partial fill, RTX 3060 at 80%+ model → only 2 GiB free → OOM on 2 GiB KV.  
  `np=1` leaves ~3 GiB headroom per GPU.

### Performance on N04-RTX

| Model | Pool | GPUs | FA | tok/s |
|-------|------|------|----|-------|
| qwen3.6:35b Q4\_K\_M | RTX fast | 3–4 of 12 | MMA (CC 7.5+) | **~24.3** (MTP draft=2) |
| llama4:scout Q4\_K\_M | Full 12-GPU | all 12 | MMA + TILE | **~1.7** |

*llama4:scout is bottlenecked by MoE inter-GPU communication over PCIe (no NVLink).  
Each decode step requires transferring active expert weights across 49 layers.*

### Known limitations

- BW-weighted overflow fix (`944fb9a`) in `patch-llama-tier-fitting.py` is not compiled  
  into the binary due to Docker PATCH_GUARD caching: the Python patch sees "Already patched"  
  on rebuild and skips re-application. A `--no-cache` CI build or PATCH_GUARD redesign  
  is needed to activate the fix. Current runtime uses raw-VRAM overflow distribution.
- `llama4:scout` + `qwen3.6:35b` cannot be loaded simultaneously: combined footprint  
  exceeds 114 GiB when KV-cache is included.

---

## [Unreleased]

- BW-weighted partial fill overflow (properly compiled via `--no-cache` build)
- `OLLAMA_NUM_PARALLEL` dynamic selection per pool (np=2 for fast pool, np=1 for full)
- Layout cache validation and cache-invalidation on model update
