# Adaptive GPU experiments for Ollama 0.40.22

Base revision `d79ea0f`, llama.cpp `b13085`. The experiments use the fork's existing patch workflow. They have no measured GPU speedup yet. Use isolated workers with enough free memory. No production service needs to be stopped by these tools.

## Build and rollback

```bash
ADAPTIVE_IMAGE=ollama-perf-v2 ADAPTIVE_GPU=ON ./scripts/build-local.sh cuda11
ADAPTIVE_IMAGE=ollama-perf-v2 ADAPTIVE_GPU=ON ./scripts/build-local.sh cuda12
ADAPTIVE_IMAGE=ollama-perf-v2 ADAPTIVE_GPU=ON ./scripts/build-local.sh cuda13
```

The v2 commands preserve the original `ollama-perf` tags and build local images named `ollama-perf-v2:cuda11-kepler-0.40.22`, `ollama-perf-v2:cuda12-maxwell-0.40.22` and `ollama-perf-v2:cuda13-ampere-0.40.22`. They enable Flash Attention at build time as in the release matrix. Only CUDA 12 and 13 receive the Bonsai series. Set the runtime switches separately. The Dockerfiles default to `ADAPTIVE_GPU=OFF` and refuse the optional series on a different llama.cpp pin. Leave the existing release image and its digest intact. Recreate only the benchmark container with no experimental settings for a control, or use the original digest for a full rollback.

## What to compare

The original ideas came from PrismML 751851bfd, Strata eb6613fa6 and Basalt 0a44663b1. These patches extend the native operations in the pinned source. They do not require external model packs, libraries or a Blackwell device.

| Switch | Eligible workload and effect |
|---|---|
| `GGML_CUDA_KEPLER_MMVQ=1` | CC 3.7, two rows per block for aligned, unfused single-column Q4_K/Q5_K/Q6_K. The CUDA 11 legacy cuBLAS patch remains in place. |
| `GGML_CUDA_GRAPHS_LEGACY=1` | Enables the fork's pre-Volta graph experiment on CUDA 11 as well as CUDA 12. Test separately from MMVQ. The existing max profile requests graphs below CC 7. |
| `GGML_CUDA_M60_MMVQ=1` | CC 5.2, four rows for the same K-quants. Keep `GGML_CUDA_MMVQ_WIDE=0`. Sweep the existing MoE-MMQ threshold with batches 64, 128, 256 and 512. |
| `GGML_CUDA_PTQ1_MULTI=1` | CC 5.2 or 8.6, Bonsai PTQ1_0, bias-free SwiGLU on 2–4 columns. Uses the generic fused MMVQ kernel. Leave MWP_PTQ1 unset on Maxwell. |
| `GGML_CUDA_AMPERE_INT8_PREFILL=1` | CC 8.6, adjacent same-layout Q8_0, Q4_K or Q6_K dense projections with a shared F32 input and at least 64 columns. Reuse the native MMQ Q8_1 activation for both, preserving the existing weight format. No activation survives the pair. |
| `GGML_CUDA_AMPERE_GDN_MMA=0` | Disable chunked GDN MMA on GA10x for comparison. The four-column and chunked implementations already exist in b13085. The stock graph has no Prism-specific skipped GDN gather to repair. |
| `OLLAMA_GPU_CHECKPOINTS=1` | Single-sequence hybrid models without SWA. Store the live speculative rollback snapshot per context and sequence on the device. Requires speculative decoding that uses checkpoints and sufficient VRAM. Prompt history, disk slots and parallel requests retain the existing serialization. |
| `OLLAMA_EXPERT_CACHE_MB=512` | Example total MiB for native MoE cache when experts are CPU-resident. No forced offload. Explicit llama.cpp settings take precedence. CPU miss share defaults to 0.5 with this alias to allow hot experts to enter a full cache. Size against available VRAM and the largest active expert set. |
| `OLLAMA_EXPERT_HITS_FIRST=1` | Queue cache-resident expert copies first, then host ranges including MMQ padding, during large-batch staging. Ordering does not introduce an additional stream. |

The expert cache in b13085 already tracks recency and frequency per layer and expert. Check `llama_moe_cache` hit, upload and CPU-miss statistics. An undersized cache can abort a run. Keep both cache switches unset for fully resident models. Use `LLAMA_ARG_CTX_CHECKPOINTS`, `LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT` and `LLAMA_ARG_CACHE_RAM` for conversation experiments where supported by the pinned runner. Do not mix the single speculative buffer with persisted or branching histories.

## Placement

Run the probe **inside the isolated GPU environment**, with the same visible cards as the server.

```bash
/usr/lib/ollama/bench-links >links.json 2>links.log
```

It verifies data on each directed path, reports median times for 16 KiB and 8 MiB over seven trials after warm-up, and compares peer DMA with pinned host staging. The table stores the sum in microseconds. The preferred path is a scheduling estimate. GGML retains control over the actual DMA transport. Reject a failed probe, including incomplete output.

Mount the table read-only at `/etc/ollama/perf.json` or set `OLLAMA_PERF_TABLE`. The scheduler reads it when loading a model. Use full GPU UUIDs in `CUDA_VISIBLE_DEVICES` in runner order. The fork's automatic detection normally sets them.

* `OLLAMA_SCHED_TOPOLOGY=1` ranks minimum-size feasible multi-GPU subsets by the sum of directed link costs including the return path. Each candidate preserves parent order. Missing measurements revert to existing placement.
* `OLLAMA_PERF_PROFILE=adaptive` and `OLLAMA_PERF_BUILD=<build-id>` enable measured profiles. Set the actual `OLLAMA_KV_CACHE_TYPE` explicitly. Profiles match the manifest digest from /api/ps, build identifier, configured context, parallel slots, KV type and ordered GPU UUIDs. Use an immutable build ID that also identifies the fixed batch, FA and cache settings. The default cost is median TTFT plus 255 divided by decode tokens/s. This allows a larger measured set to win.
* Both switches can be combined in one file with `Runs` and `Links`. Measurements have precedence. The file is limited to 1 MiB. Missing or invalid data, non-CUDA groups, numeric-only IDs, duplicate IDs, RPC, explicit main GPU or offload counts, spread and disabled minimal placement revert to existing behavior. Profiles only set allowlisted per-runner values and respect inherited overrides.

### Workload-aware placement (prototype v2)

For a worker calibrated with 2048 prompt tokens, set these variables alongside the adaptive profile, build ID, KV type and approved table above.

```bash
export OLLAMA_PERF_PROMPT_TOKENS=2048
export OLLAMA_PERF_REPLY_TOKENS=request
```

* New benchmark rows record the requested `PromptTokens` class (default 2048). Set the same positive value below the context size on the worker. This is a deployment hint, not a tokenizer count. An unset prompt class accepts only legacy rows with missing or zero `PromptTokens`. Keep separate classes for short chat and long document workloads.
* The reply setting accepts a positive integer or `request`. The latter uses the initial request's positive `num_predict` limit as an estimate. Unset settings and unlimited requests use 256. The scheduler caps the estimate at context minus the prompt class and ranks feasible rows by `TTFT + (estimated_tokens - 1) / Decode` in seconds. These estimates do not change generation limits. Subsequent requests reuse the resident runner. Unload between placement trials.
* Invalid settings or missing matches leave topology selection and normal placement available. Use a fresh build identifier for each image and recalibrate profiles. The scheduler never extrapolates TTFT between prompt classes.

For example, synthetic profiles with 0.1 s TTFT at 10 tokens/s and 2 s TTFT at 100 tokens/s predict 1.6 s versus 2.15 s for 16 tokens. For 256 tokens the estimates are 25.6 s versus 4.55 s. The Go test `TestAdaptiveWorkload` checks both choices.

## A/B measurements

Use two isolated local endpoints with independent caches. Keep models resident, avoid contention, and verify identical runtime settings except for the tested variable. Example configuration for `trial.json` with placeholders for actual identifiers follows.

```json
{
  "Model": "qwen3.6:35b", "Digest": "<digest from /api/ps>", "Build": "<build-id>",
  "Context": 16384, "Parallel": 1, "KV": "f16", "PromptTokens": 2048,
  "Baseline": {"Port": 11450, "GPUs": ["GPU-<a>", "GPU-<b>", "GPU-<c>", "GPU-<d>"], "Env": {}},
  "Candidate": {"Port": 11451, "GPUs": ["GPU-<a>", "GPU-<b>", "GPU-<c>", "GPU-<d>"], "Env": {"GGML_CUDA_M60_MMVQ": "1"}}
}
```

```bash
python3 scripts/bench-adaptive.py trial.json result.json --pairs 5
python3 scripts/bench-agent-turns.py run HOST 11450 qwen3.6:35b turns.json --seed 23 --container TEST_CONTAINER
python3 -m pytest -q tests
```

The trial describes already configured endpoints. The script checks the loaded digest and context. Verify the supplied build, settings, slot count, UUIDs, actual layers and kernel dispatch independently using worker logs and a CUDA trace. PromptTokens is an approximation. The report retains actual counts. Ensure the two instances have enough combined VRAM. Where they cannot coexist, use separate sequential worker runs and do not load a second runner on top of the first.

The script alternates A/B and B/A, with an early varying prefix per pair. It records streamed TTFT, wall time, token counts, output hash, prefill/decode rates and memory. It emits candidate rows only with equal greedy text hashes and counts, at least 5% decode or 10% prefill improvement, and at most 2% regression on the other metrics. This check compares text and counts, not token IDs. Never promote a report automatically.

Repeat at 4K, 16K, 64K and 262K contexts where supported, with 512/2048/8192 prompt tokens and F16/Q8_0/Q4_0 KV as supported. Compare warm follow-up TTFT separately (target 20% lower) and run the existing concurrency benchmark for 1, 2 and 4 clients. Use identical seeds on independent servers, a new seed on repeats. Check Xids, wrong answers, unexpected offload, memory growth, exact greedy tokens and the existing quality-gate.py logprob comparison before promotion. Measure domain perplexity separately for numeric changes. Copy only approved rows to the mounted table.

## Verification on the control host

The compatibility and fork patches were applied to the pinned source for all three variants and the experimental series was applied twice to check idempotence. The affected CUDA translation units were compiled for sm_37 with CUDA 11.8, sm_52 with 12.0.1 and sm_86 with 13.0. The probe linked with all three toolchains. C++ syntax checks covered the two checkpoint and expert staging files. The Go scheduler tests in `tests/adaptive_test.go` run after copying the file to the patched Ollama server package and running `go test ./server -run '^TestAdaptive|^TestSelectLlamaServerPlacement'`.

The original candidate and control images were built locally for all three CUDA targets. Runtime CUDA correctness, model quality, power and candidate throughput remain unverified. The [N04 measurements](evidence/n04-2026-12-19/README.md) cover the deployed images only. See the [rollout plan](UMBAUPLAN-N04.md) for controlled comparisons.

### Local v2 verification on 2026-12-20

The local builds used Ollama v0.40.22 (`e6d2dbc2842c67bbb5d5c3fa84139e7c226fe694`), Go 1.26.11 and the Go patch sequence from each target Dockerfile. Only the server executable was replaced on top of each existing native image. The commands at the top reproduce the functionality via full source builds.

| Target | Original image ID | Local v2 image ID |
|---|---|---|
| cuda11-kepler | 497c78b754c9 | 264e1f010223 |
| cuda12-maxwell | 478256a6f926 | 950340018768 |
| cuda13-ampere | 9b764ffbb639 | 2d6423ba32bf |

All three patched packages passed the scheduler tests above. The Python suite passed 117 tests and 16 subtests. Each original and v2 image served a synthetic two-layer Llama GGUF in an isolated CPU-only container. Greedy generation from raw input `abc` with two threads, 2048 context and an eight-token limit returned matching response text, prompt and output counts and stop reason for each pair. The fixture used random weights. This checks model loading and API execution only. The host could not communicate with the NVIDIA driver. GPU placement under real load, output quality and speed still require isolated hardware comparisons.
