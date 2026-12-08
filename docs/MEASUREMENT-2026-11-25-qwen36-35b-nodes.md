# qwen3.6:35b across the three nodes, direct vs. MoE gateway (2026-11-25)

> Status: **uncommitted draft** in the fork working tree (branch `feat/rpc-pool`). Not committed or pushed; the fork owner decides.


Measurement taken by the operator's infrastructure session; the raw data are not part of this repository. Treat the numbers as **single-run indications**, not as a benchmark: 2 short runs (mean) and 1 large run per configuration, run sequentially, no repetition.

**Setup:** model `qwen3.6:35b`, all three nodes warm with `context_length` 262144. Each node was queried directly (Ollama `:11434/v1`) and through the MoE gateway (`:8002/v1`, model `qwen3.6:35b@<node>`), streaming. Short prompt ≈ 52 tokens; large prompt ≈ 16,000 tokens with a unique random identifier per run (no KV-cache hit). "Time to first chunk" is the first content chunk, which for a reasoning model is already reasoning text. Prefill = prompt tokens / time to first chunk. Decode is measured in chunks/s and approximates tokens/s.

| | N04-RTX | N02-M60-01 | N11-TM10 |
|---|---|---|---|
| Short: time to first chunk, direct / gateway | 1.28 / 1.71 s | 1.33 / 1.37 s | 2.07 / 1.03 s |
| Short: decode, direct / gateway | 26.7 / 27.0 | 18.6 / 20.1 | 8.8 / 9.4 |
| Large: prompt tokens, direct / gateway | 15,977 / 15,976 | 15,490 / 15,985 | 16,266 / 16,267 |
| Large: time to first chunk, direct / gateway | 10.1 / 10.6 s | 235 / 245 s | 870 / 875 s |
| Large: prefill, direct / gateway | 1,581 / 1,509 tok/s | 66.0 / 65.3 tok/s | 18.7 / 18.6 tok/s |
| Large: decode, direct / gateway | 23.6 / 25.1 | 14.0 / 14.5 | 5.9 / 6.3 |

**Findings**
1. The gateway (a pure Ollama-to-OpenAI conversion) adds no measurable cost. Prompt-token counts match between direct and gateway; deviations up to 5 % are within the noise of a single run.
2. N04-RTX prefills about 24× faster than N02-M60 and about 85× faster than N11-TM10; decode is about 3× and 4× faster.
3. Decode slows down with large context (N11 8.8 → 5.9, N02 18.6 → 14.0).
4. Consequence for agentic clients such as OpenCode: one step with more than 10k prompt tokens needs a little over 9 minutes for prefill alone on N11 (an observed README run took 39 minutes). N04-RTX is the sensible choice for interactive work; N11 only for batch/audit.

**Limitations:** one large run per configuration; the N02 prompt was slightly smaller (15,490 tokens direct), which flatters its prefill figure only marginally.

## N11 hardware note (open point, cause not confirmed)

`ki-m10-node11` (4× Tesla M10, i5-3470T) shows a CPU package temperature of 70–76 °C at idle (limits max 87 / crit 91) at only 2–7 % daily load according to `atop`, while the board sensors read 27–29 °C. Thermal-throttle counters since boot: 630,842 (package) and 183,964 (core). During the large prefill one CPU thread runs permanently at 100 %. A likely cause is the CPU cooling (thermal paste, dust, fan), not load. This is a hypothesis to check on site, not a verified cause.

## Routing note

Through the MoE gateway, `model@node` is only routed if the node name matches `INFERENCE_SERVERS` exactly and the user has a `model_endpoint` permission; otherwise the request silently falls back to the orchestrator (see moe-infra `docs/system/toolstack/ollama_cluster.md`).
