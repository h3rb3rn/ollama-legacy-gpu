# Speculative decoding on Gated-DeltaNet hybrids: cost breakdown and result

Task B of the parallel work packages. Target: Bonsai 2.5 27B PTQ1_0 (`qwen35`, 64 layers, recurrent state 149.6 MiB per sequence),
llama.cpp b12651 plus layers 001-015, RTX 2060 on N04-RTX (`GPU-6cf8a010...`), `llama-server`, greedy, q4_0 KV, flash attention,
`--ctx-checkpoints 0`. Draft model `qwen3.5:0.8b` (812 MB, also `qwen35`, recurrent state 19.3 MiB).

## Root cause

1. `common_params_speculative::need_n_rs_seq()` returns a rollback depth only for `draft-mtp`, `draft-eagle3`, `draft-dflash`,
   `draft-dspark`, `draft-dflash2` and `draft-lilicorr`. For `draft-simple` and every n-gram type the target context has
   `n_rs_seq = 0`, so `common_context_can_seq_rm` classifies it `COMMON_CONTEXT_SEQ_RM_TYPE_FULL`
   (`speculative decoding will use checkpoints` in the log). `qwen35` and `qwen35moe` do support rollback
   (`llm_arch_supports_rs_rollback`), the switch is simply not set for these types.
2. In `FULL` mode `server-context.cpp` (pre_decode, around line 3880) does, **every draft round**, whether or not a token is later rejected:
   `update_pos`, `update_dft` (draft state to host), `update_tgt` (target state to host, 149.6 MiB), after drafting `load_dft` (host to
   draft) and a re-evaluation of the drafted tokens; on a rejection `load_tgt` (host to target) and a replay batch.
3. The two RTX 2060 test cards (and, as `nvidia-smi` shows, the RTX 3060 and the other 2060 as well) are on **PCIe Gen1 x1**. Measured with
   `cudaMemcpy` of 150 MiB: **0.21 GB/s device to host, 0.19 GB/s host to device** (750 ms and 809 ms), identical for pinned and pageable
   memory. One checkpoint round trip (169 MiB each way) therefore costs about 1 s.

## Cost breakdown (measured)

| Quantity | Value | How |
|---|---|---|
| Host-device copy rate | 0.21 / 0.19 GB/s (D2H / H2D) | `cudaMemcpy`, `bw.cu`, both test GPUs |
| Target recurrent state | 149.62 MiB | `llama_memory_recurrent` line in the server log |
| Draft recurrent state | 19.27 MiB | same |
| `prompt_save` of a finished request (169.4 MiB) | 904 ms | verbose server log |
| Round time with 100 % acceptance (26 of 26 drafted accepted, 14 rounds) | about 1.0 s per round, 40 tokens in 14.3 s = 2.7 tok/s | trace run, n-max 2 |
| Collapse with rejections, n-max 2 | 1.5 to 2.5 tok/s against 19.3 | A/B run, `b_old_n2` |
| n-max 1 | 1.5 to 1.7 tok/s | earlier run with the image server |

Rejections add the restore and the replay, but they are not what dominates: even with every draft accepted a round costs about a second.
The same cause explains the loss that context checkpoints cause at prefill on this host (62 MiB per checkpoint, about 0.3 s each) and the long model
load times seen on N04 (model files are read through the same link).

## Variants

Baseline varies between runs because the build VM and other forks load the host CPUs while `llama-server` decodes (launch bound);
control runs of the same configuration gave 17.7 and 28.6 tok/s. Comparisons below are therefore only valid inside one block.

| Block | Variant | code / json / prose tok/s | Accepted of drafted | Text equal to baseline |
|---|---|---|---|---|
| A (quiet host) | none | 19.3 / 19.3 / 19.3 | n/a | n/a |
| A | `draft-simple`, 0.8b, n-max 2, checkpoint path | 1.8 / 2.5 / 1.5 | 48/69, 62/64, 37/70 | code, json yes; prose no |
| A | `draft-mtp`, n-max 2 | 25.1 / 28.2 / 23.2 | 59/72, 63/64, 56/77 | code, json yes; prose no |
| B (sweep) | none, run 1 | 28.8 / 17.7 / 17.7 | n/a | n/a |
| B | `draft-mtp` n-max 1 | 25.0 / 26.4 / 24.2 | 59/67, 63/64, 57/69 | code, json yes |
| B | `draft-mtp` n-max 2 | 24.8 / 27.5 / 17.2 | 79/96, 84/86, 74/103 | code, json yes |
| B | `draft-mtp` n-max 3 | 23.0 / 28.7 / 17.6 | 86/122, 94/97, 80/138 | code, json yes |
| B | `draft-mtp` n-max 4 | 22.0 / 24.3 / 13.1 | 91/141, 100/106, 78/193 | code, json yes |
| B | none, run 2 | 28.5 / 28.6 / 28.7 | n/a | n/a |

Reading: against the quiet baseline of block B (28.6 tok/s) `draft-mtp` is not faster for Bonsai PTQ1_0 on this card; it only looks like a gain
against the contended baselines (17.7 in run 1, 19.3 in block A). Acceptance is 60 to 100 %, but a verification batch of 2 to 5 columns costs about as much as
the saved tokens (the one-column kernel of layer 014 is the fast path; two or more columns take the generic kernel). The prose prompt differs from the
baseline text in every speculative variant, including the checkpoint path: different kernels for one and several columns flip near-ties, which is
the same effect as the 0.05 % perplexity difference of layer 014, not a rollback bug.

## Patch attempt (not shipped)

Attempt: make `need_n_rs_seq()` also return `draft.n_max` for `draft-simple` (target rolls back from in-VRAM snapshots, no host copies).
Archived as `rejected-rs-draft-simple.diff`. Results:

* Also giving the draft context `n_rs_seq = n_max`: the server aborts in `pre_decode` (`failed to remove sequence 0`). The draft model's first batch holds the whole pending
  prompt, longer than `n_rs_seq + 1` tokens, so the token the verification batch re-feeds cannot be rolled back.
* Target only (draft context on the checkpoint path): the first request runs (4 of 4 accepted) and the second aborts after prompt processing in `post_decode`
  (`common.cpp:1639 failed to remove sequence 0 with p0=50, p1=-1`, `common_memory::seq_rm` over both contexts). The mixed combination "target RS, draft FULL" is not a
  configuration the b12651 server supports; making it work means changing the server's slot memory handling, not a one-line switch.

Because there is no verified improvement, no `017-*.patch` is delivered.

## Recommendation

1. **Hardware first.** All RTX cards on N04 report PCIe Gen1 x1 (`pcie.link.gen.max` 1, width 1 of 16): check the risers and the BIOS PCIe speed setting. At the measured
   0.2 GB/s every state copy, every context checkpoint, every prompt-cache save and every model load is slow; at Gen3 x16 (about 12 GB/s) the same 169 MiB would take
   roughly 14 ms each way (estimate from the bandwidth ratio, not measured).
2. **Keep speculation with a draft model off for hybrids** in this engine version. On a healthy link the round overhead would shrink from about 1 s to about 30 ms,
   which is still comparable to the 35 ms of a token at 28 tok/s, so the checkpoint path stays a poor fit (estimate).
3. **MTP is functionally fine** (rollback from in-VRAM snapshots, no crash, text identical on two of three prompts), but gives no gain for Bonsai PTQ1_0 on the RTX 2060 at 28.6 tok/s.
   Leave `OLLAMA_DRAFT_NUM_PREDICT=0`; re-measure on a host that is not CPU-loaded and on the Ampere cards before changing it.
4. **Minimal design that would fix the draft-model case** (SpecLA / Weaver / TreeWY style read-only verification, from the literature, not implemented): verify the
   draft tokens through the gated-delta-net kernel without writing the recurrent state, keep the per-token states of the verification batch in VRAM only for the batch
   length (the `n_rs_seq` snapshots already do this for the target), and commit the state of the last accepted token. For `draft-simple` that needs (a) the server's slot memory to
   accept "target RS, draft RS" with a draft context that processes its first batch without a rollback request, and (b) snapshots for the draft context that cover the
   drafted tokens only. Estimated effort: a server change of a few hundred lines plus golden tests on every hybrid; no kernel change.

## Files

* This report, `rejected-rs-draft-simple.diff` (49 lines, `common/common.h` and `common/speculative.cpp`).
* Worktree `~/bonsai-port/wt-spec` (branch `wt/spec`, reverted to the 29985fb82 state), build `~/bonsai-port/devbuild-spec`, test binaries on N04 in
  `/opt/ollama/bonsai-validation/devspec`, scripts in `/opt/ollama/bonsai-validation/cmp` (`spectest.sh`, `spectrace.sh`, `abdrive.sh`, `mtpsweep.sh`, `bw.cu`),
  runtime image `devrun:12.0.1` (CUDA 12.0.1 devel plus python3 and curl) on N04.
