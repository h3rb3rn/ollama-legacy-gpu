# Stock Ollama 0.40.21 vs. fork 0.40.21 on Tesla M10 (N04, 2026-12-07)

Question: how much faster is the fork, what does each opt-in cost in numerical fidelity, and what does that mean?

## Method
* Same llama.cpp (b12973) in both images; N04 chips 7-10 (Tesla M10, sm_50, 8 GiB each, PCIe Gen1 x1 host link), one container per run, `--cpus 1.5`, `OLLAMA_CONTEXT_LENGTH=8192`, `NUM_PARALLEL=1`, f16 KV (F3: q8_0), Flash Attention on.
* Configurations: **S** stock `ollama/ollama:0.40.21`; **F0** fork image `local-022-023-cuda12-fa2` (same source as release v0.40.21) with `GGML_CUDA_MMQ_MOE_MAXWELL=0`, `GGML_CUDA_MMVQ_WIDE=0`; **F1** = F0 + MoE-MMQ; **F2** = F1 + wide-load K-quant kernels (`GGML_CUDA_MMVQ_WIDE=1`); **F3** = F2 + KV q8_0.
* Quality: greedy (`temperature 0`, `seed 1`), 5 prompts x 120 tokens per run with top-20 logprobs (`scripts/quality-gate.py`, KL over the token prefix that both runs share); noise floor = second run in the same container (S/S: always 0, i.e. runs are deterministic). Speed: ~1000-token prompt (250 tokens for the MoE models of the shortened run) and 120 generated tokens.
* Caveats: one run per cell, 5 prompts x 120 tokens is a small sample, the KL over the top-20 lists has heavy tails (a single position with different tails gives a large maximum), `gpt-oss:20b` shared the PCIe link with a concurrent load during its runs, qwen3.6/qwen4 used the shortened prompt.

## Decode (tok/s) and agreement with stock
| Model (chips) | Stock | F0 | F1 | F2 (wide) | F2 vs stock | F2 vs F0 | identical texts F0 / F1 / F2 | mean KL F0 / F1 / F2 |
|---|---|---|---|---|---|---|---|---|
| qwen3.5:9b (1) | 4.5 | 8.3 | 8.3 | 10.5 | +133 % | +27 % | 5/5, 5/5, 3/5 | 0, 0, 0.0007 |
| gpt-oss:20b (2) | 5.9 | - | 10.6 | 10.5 | +78 % | - | -, 4/5, 4/5 (stock vs stock rerun on other hardware: 3/5) | -, 0.0006, 0.0006 |
| qwen3.8:27b (4) | 1.3 | - | 2.8 | 2.9 | +123 % | +4 % vs F1 | -, 5/5, 3/5 | -, 0, 0.0004 |
| qwen3.6:35b (4) | 9.2 | 15.2 | 15.0 | 19.4 | +111 % | +28 % | 4/5, 2/5, 2/5 | 0.0005, 0.0014, 0.0020 |
| qwen4:35b-a3b (4) | 4.6 | 11.9 | 12.0 | 15.1 | +228 % | +27 % | 4/5, 2/5, 1/5 | 0.15, 0.16, 0.15 (max 16.7) |

Prefill (tok/s): dense models equal stock (qwen3.5:9b 64 vs 64). MoE-MMQ changes the MoE prefill, in both directions: qwen3.6:35b 34.7 (F0) -> 14.8 (F1); qwen4 34.5 -> 38.8; `gpt-oss:20b` 50.8 (stock) -> 20.0 (F1; F3 with q8_0 KV 46.0). On the M60 (sm_52) the same switch gave 1.8x prefill (N02 measurement).

## Reading
* The fork **without opt-ins** is already 65-160 % faster in decode on M10; dense models (qwen3.5:9b, qwen3.8:27b) are bit-identical to stock.
* **Accepting deviations** (wide kernel) adds +27 % decode on K-quant models with a dense matrix (qwen3.5:9b, qwen3.6, qwen4), only +4 % on the 4-chip qwen3.8:27b. Price: 2 of 5 greedy texts diverge after some tokens; mean KL 0.0004-0.002 nats.
* The MoE models (qwen3.6, qwen4) are **not** bit-identical to stock even without opt-ins (4/5 identical texts). Cause not isolated; the earlier b12734 sweep found byte equality for stock-runnable models, so the port to b12973 or layers 013/020 are the suspects. qwen4: the mean KL of 0.15 is dominated by outlier positions; both texts are fluent, the first divergence is at a point where several wordings are equally likely.
* GGML_CUDA_MMQ_MOE_MAXWELL=1 is not a win on M10 in general (prefill -57 % on qwen3.6:35b); it stays an opt-in per GPU type.

Raw data: per run `q_a`/`q_b` answers with logprobs in `/tmp/claude-1000/bench/mq/*.json` (not committed, several MB); scripts `mq.py`, `mqa.py`.
