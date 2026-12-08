# Concepts from two external projects (2026-12-08)

Two projects were read for ideas that could carry over to this fork. Neither is a code source: both are written for other stacks (Gufo: AMD Strix Halo; HyperQwen: vLLM on RTX 3090-class cards).

## Gufo (github.com/gufo-org/gufo, MIT)

Inference engine in C++ for AMD Strix Halo (gfx1151), text, speech, image and video models behind OpenAI-compatible APIs. Read: README, `docs/cache.md`, `docs/benchmarks.md`, the file listing.

| Concept | Assessment |
|---|---|
| Checkpoint cache for hybrid (recurrent) models: resume from the longest checkpoint that is an exact prefix, RAM tier with budget and reserve, optional disk tier that survives restarts, concurrent requests with a shared prefix wait for the first one | llama-server already has `--ctx-checkpoints` and `--cache-ram`; worth measuring under agent load, a disk tier would be new |
| Quality gate: greedy speculative decoding must equal the autoregressive output token by token | matches `scripts/quality-gate.py`; add for MTP/draft runs |
| Benchmarks through the HTTP server, depth rows (decode at long context), median of several runs | adopt depth rows |
| One kernel set per model so a change cannot break another model | same as the fork's stock-equivalence rule |

## HyperQwen (github.com/syv-ai/HyperQwen, Apache-2.0)

Patch series against a pinned vLLM plus a model preparation pipeline for Qwen3.8-27B on RTX 3090-class cards. Cloned and read: README, `docs/optimizations.md`, `docs/quality.md`, `docs/turing.md`, `docs/gdn-checkpoints.md`, `PATCHES.md`, `patches/dflash2-lookup-drafting.patch`, `dflash2-ngram-chains.patch`, `engine-stall-sentinel.patch`, `prepare/build_draft_vocab.py`, `bench/verbatim.py`.

| Concept | Assessment for this fork |
|---|---|
| **Lookup drafting**: propose the continuation of the longest, then most recent, earlier occurrence of the generated suffix (matches may overlap the suffix), long verify blocks only while the lookup fires, drafter-free chains until the first rejection | tested through llama-server's `--spec-type ngram-*`: **slower on every GPU class** (section 6 of [MEASUREMENT-2026-12-08-performance-matrix.md](MEASUREMENT-2026-12-08-performance-matrix.md)); a multi-token verify does not amortize on Maxwell and the checkpoints for hybrids cost |
| **16-bit recurrent state** (no measurable perplexity change: 8.045 vs 8.044) | the fork keeps the state in F32 (`recurrent_type_r/s`); the kernel reads `float*`; estimated gain small for single streams; not implemented |
| **Draft vocabulary** counted over the model's own outputs (97.5 % coverage vs 92 % for web text; the difference costs 10 % throughput) | relevant for MTP on RTX only; needs a patch of the MTP graph; not started |
| **Residue sweep** over many prompt lengths and a copy-coverage metric (failure shapes differ, coverage does not) | implemented as a length sweep for the wide kernel, see section 5 of the measurement document |
| **Seeded benchmark prompts** (a repeated seed produced prefix-cache hits that made the prefill numbers 15-20 % too low or 3x too high) | adopted; also confirmed in this fork's N02 A/B |
| **Quality battery**: perplexity per domain (text, German, code), GSM8K, IFBench; code is hit hardest by int8 activations | add perplexity per domain for every numerically deviating opt-in |
| **Stall sentinel**: warn when no step completed for N seconds while requests are live (keyed on completed steps, not on log silence, so long chunked prefills do not trip it) | useful as an entrypoint watchdog; not started |
| Hybrid prefix caching (23 s -> 1 s for a follow-up turn on a 24k document) and GDN checkpoints inside a prefill | llama-server context checkpoints exist; to be measured under OpenCode load |
| Turing FP16 tensor-core unlock (kernel module, TU102 only) | not applicable (the fleet's RTX 2060 is TU106; hardware-damage warning) |
| int8 tensor-core GEMMs (Marlin/Humming), int8-QK prefill attention, split-KV verify attention, KVarN, LSA, CMP 170HX tuning | vLLM- or tensor-core-specific; not applicable to Maxwell and already covered by MMQ on RTX |
