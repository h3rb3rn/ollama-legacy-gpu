# N04-RTX: KV cache type and context size for qwen4:35b-a3b (2026-12-09)

Goal: a good compromise between decode speed and a large KV cache, with at least 256k context as a hard requirement. Both instances keep one slot (`OLLAMA_NUM_PARALLEL=1`) and f16 KV, because with a quantized KV cache flash attention takes the vec kernel, which reads the sparse mask of qwen4 densely over the whole context (see the 2026-12-06 finding). The sparse MMA kernel only runs with f16 KV on Turing and Ampere.

## Result

| Instance | GPUs | KV | Context | Decode | Prefill |
|---|---|---|---|---|---|
| `ollama` :11434 | 2x RTX 3060 + 1x RTX 2060 | f16 | 393216 | 42.7 tok/s at 69k | 404 tok/s |
| `ollama-rgtx` :11435 | 2x RTX 2060 + GTX 1060 6 GiB | f16 | 262144 | 29.0 tok/s at 38.7k | 264 tok/s |

Single runs with unique prompts (no prompt-cache hits), `longctx.py`.

## Sweep on :11434 (decode at about 69k tokens)

| KV | Context | Decode |
|---|---|---|
| f16 | 262144 (previous) | 43.8 tok/s |
| f16 | 393216 (chosen) | 42.7 tok/s |
| f16 | 458752 | 36.7 tok/s |
| f16 | 524288 | 32.8 tok/s (short context; weights spill to the CPU) |
| q8_0 | 524288 | 27.5 tok/s (58.5 at short context) |

## Sweep on :11435

| KV | Context | Decode |
|---|---|---|
| f16 | 196608 (previous) | 32.6 tok/s at 38.7k |
| f16 | 262144 (chosen) | 29.0 tok/s at 38.7k |
| f16 | 524288 | 19.4 tok/s (short context) |
| q8_0 | 524288 | 4.4 tok/s (short context) |

## Reading

* Above the chosen sizes the f16 KV cache (about 20 KiB per token over the 10 attention layers, 10 GiB at 512k) pushes weights to the CPU. The cut-off is where VRAM is full, not a software limit.
* q8_0 halves the cache, but the long-context decode drops by about a third on :11434, so it is no substitute for f16 on these cards.
* :11435 has no headroom left: more context needs more VRAM (replace the GTX 1060 6 GiB or add a GPU).
* Config files: `llm-studio/worker-rtx/.env.rtx-pool` and `docker-compose.rgtx.yml` in the deployment repository; backups on the host as `*.bak-pre-512k`.

## Addendum (same day): final setting

The 384k setting was dropped. Under identical load f16 at 262144 was faster than 393216 on :11434 (69k context: prefill 600 vs 383 tok/s, decode 51.8 vs 42 tok/s; the instances share 4 CPU cores, so concurrent runs on the other instance distort the numbers). Further tests on :11434:

| KV | Context | Short decode | Decode at 69k | Weights on CPU |
|---|---|---|---|---|
| f16 | 262144 | 60-64 tok/s | 51.8 tok/s | none |
| q4_0 | 524288 | 62.4 tok/s | 32.2 tok/s (-38 %) | none |
| q4_0 | 1048576 | 1.5 tok/s (:11435: 14.7) | not measured | about 13.6 GiB |

Both instances run f16 with 262144 context. :11435 decode collapses to 2-5 tok/s while another instance prefills, because part of its weights sit on the CPU.
