# RPC pool regression on the Bonsai patch series (2026-12-01)

Branch `test/bonsai-rpc` (pushed; `feat/rpc-pool` untouched at 637f882). Head commit 8370647 = `feat/bonsai-patchset` (layers 001-015)
+ merge of `origin/feat/rpc-pool` + layer 016. GitHub run 46539978002 (success, candidate image
`ghcr.io/h3rb3rn/ollama-legacy@sha256:5688906cc69cb7c397b0a9fc41726572a70059149cd18d81f926d992fe04b25d`, tag
`candidate-46539978002-1-cuda12-maxwell-native`; `hardware/deploy/promote` skipped, no runner inventory).

## Merge
Conflicts only in `CHANGELOG.md` (both sections kept) and `tests/test_patch_guards.py` (patch list = both sets plus `patch-ollama-rpc`).
The Dockerfiles merged without conflict (cuda12-maxwell builds the RPC backend and Bonsai; cuda13-rtx has no RPC on `feat/rpc-pool` and
was left so). All Go patches including `patch-ollama-rpc.py` apply to Ollama v0.40.18; `ggml-rpc-server` is the target name in b12651.
Tests: 93 passed (`test_proxy_routing::test_next_turn_of_a_conversation_returns_to_the_same_backend` failed once and passed in 4 reruns: flaky).

## Finding: layer 016 (rpc-server never repacks)
The sm_5x in-place relayout of PQ2_0 weights marks a weight in `tensor->extra`. The RPC server rebuilds tensor objects for every graph,
so the mark is lost and the relayout would run again on already planar weights. `016-rpc-server-no-repack.patch` sets
`OLLAMA_MAXWELL_OPT=0` inside `rpc-server` unless the variable is set. The negative control (worker with the variable set to 1) was not run.

## Test (head: RTX 2060 on N04, workers: four Tesla M60 on N02-M60 over 1 GbE, same image, flash attention, q4_0 KV, greedy, 100 tokens)
| Model | No RPC (decode / prefill tok/s) | RPC (decode / prefill) | Output |
|---|---|---|---|
| qwen3.5:9b | 35.1 / 583 (35.9 / 675 rerun) | 15.5 / 117 (14.6 / 113) | coherent; differs from no-RPC after 85 characters (layers run on other GPU architectures) |
| gpt-oss:20b | HTTP 500 (does not fit one RTX 2060) | 20.9 / 161 | coherent; only RPC runs it |
| Bonsai 2.5 PQ2_0 | 21.5 / 226 | 9.3 / 40.5 | coherent, same opening as no-RPC |
| Bonsai 2.5 PTQ1_0 | 29.0 / 206 | 8.9 / 39.5 | coherent, same opening as no-RPC |

No CUDA error, Xid or abort in any head log. RPC lowers speed when the model fits locally (network hop per token on 1 GbE); it makes
models run that do not fit the head. Outputs across GPU architectures are not bit-identical, as with any mixed-GPU split.

## Cleanup
Worker container, head containers, stores and the pulled image removed on N04 and N02. Scripts: `run-rpc-test.sh`, `head.sh`, `head-bonsai.sh`, `gen.py`.
