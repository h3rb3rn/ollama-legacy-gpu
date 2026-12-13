# Versioning and tags

The fork is built on top of an official Ollama release (the patch scripts are applied to the Ollama source at build time, see
[FORK-VS-STOCK.md](FORK-VS-STOCK.md)). **The tag is always the Ollama version the build is based on.**

## Git tags

`vX.Y.Z` marks the last commit of this repository that is based on Ollama `vX.Y.Z`. A new Ollama base gets a new tag; commits on the same
base (fixes, documentation) move on after the tag, so the tag stays at the state that was built and deployed.

| Tag | Commit | Base | Note |
| --- | --- | --- | --- |
| `v0.30.0` | `778fe91` | Ollama v0.30.10 | first release; the number is the fork's own release number |
| `v0.30.10` | `778fe91` | Ollama v0.30.10 | same commit as `v0.30.0`, named by the base |
| `v0.30.11` | `5e25fbc` | Ollama v0.30.11 | |
| `v0.32.15` | `aa9cd4a` | Ollama v0.32.15 | commit that records the version in `.last-built-version` |
| `v0.33.2` | `300485d` | Ollama v0.33.2 | same |
| `v0.33.3` | `4fa2d7c` | Ollama v0.33.3 | same |
| `v0.34.0` | `a6ce3cb` | Ollama v0.34.0 | same |
| `v0.34.1` | `672f7d3` | Ollama v0.34.1 | same; the Bonsai-capable build is pinned to this base |
| `v0.34.2` | `6c35cd1` | Ollama v0.34.2 | same |
| `v0.34.4` | `f8eb7f3` | Ollama v0.34.4 | same |
| `v0.35.1` | `26ef996` | Ollama v0.35.1, llama.cpp b11232 | last commit based on 0.35.1 (`BONSAI=OFF`); the images `pipefix-20261005` and `kolibri-20261006` were built from this line |
| `v0.40.0` | `738c694` | Ollama v0.40.0, llama.cpp b11351 | the GitHub Actions candidates of run 37688616665 carry this revision |
| `v0.40.1` | `b22a75e` | Ollama v0.40.1, llama.cpp b11351 | run 37744806101 (`cuda12-maxwell-0.40.1`); validated on the four N04-RTX instances and N11-M10, observed on N02-M60 |
| `v0.40.21` | `3eeb446` | Ollama v0.40.21, llama.cpp b12973 | run 47865655412 (`BONSAI=ON`, layers 001-023); classes renamed to Kepler/Maxwell/Ampere; version tags set by retag run 47901490829 |
| `v0.40.21-r2` | `809421e` (run 48051158362; maxwell `sha256:28a9def6…a5a8b`, ampere `sha256:7a753447…261bb`) | Ollama v0.40.21, llama.cpp b12973 | same Ollama base, adds `OLLAMA_PERF_PROFILE`, documentation and README; rebuild moves the `<variant>-0.40.21` tags |
| `v0.40.19` | `b465da5` | Ollama v0.40.19, llama.cpp b12734 | run 47023499425 (`BONSAI=ON`, layers 001-021); version tags set by retag run 47114537633; validated against stock 0.40.19 on M10, M60 and RTX 2060 and rolled out to N11, N04, N02, N06 |

Not tagged: the bases v0.31.x and v0.32.0–v0.32.14, for which images exist in the registry but the history has no commit that identifies
them. The tags of the older bases point to the state at which the release workflow recorded the version, not to a verified hardware release.

## Image tags (`ghcr.io/h3rb3rn/ollama-legacy`)

| Tag | Meaning |
| --- | --- |
| `<variant>-<ollama version>`, e.g. `cuda12-maxwell-0.40.1` | newest build on that Ollama version (moves when the same base is rebuilt); set by every build from `main`. There is one image per GPU class: `cuda12-maxwell` and `cuda13-ampere` include Bonsai (`BONSAI=ON` by default), `cuda11-kepler` cannot |
| `candidate-<run id>-<attempt>-<variant>-native` | immutable build of one workflow run; the digest is the reference |
| `<variant>-latest` | only set by the promotion job after hardware validation and rollout (disabled without a configured GPU runner inventory) |

`<variant>` is `cuda12-maxwell` (Maxwell), `cuda11-kepler` (Kepler) or `cuda13-ampere` (Ampere). Until 0.40.19 these were `cuda11-legacy` and `cuda13-rtx`; the old `cuda13-rtx-*` tags remain as aliases of the same digests. The workflow resolves the newest published Ollama release, so the version tag follows
that release, not the base that was validated on the hosts: run 37744806101 (revision `b22a75e`) built Ollama v0.40.1 (tag `cuda12-maxwell-0.40.1`), while
the digest deployed on N04-RTX is the v0.40.0 build of run 37688616665, which predates the version tags and is reachable only through its candidate tag
`candidate-37688616665-1-cuda12-maxwell-native`. The v0.40.1 build was validated on the four N04-RTX instances on 2026-10-08, is tagged `v0.40.1` (revision `b22a75e`) and runs on all three hosts. All hosts now run the GitHub-built digest of run 37744806101 (v0.40.1). The local images used earlier
(`ollama-gaps:pipefix-20261005`, `ollama-gaps:kolibri-20261006`, `ollama-gaps:v040-20261007`) were built from the commits named above and remain on the hosts only for rollback.

## Release v0.40.21 (2026-12-07)

Built by run 47865655412 from revision `3eeb446` (tag `v0.40.21`, branch `release/0.40.21`, `BONSAI=ON`, layers 001-023, llama.cpp b12973); version tags set by the retag-only dispatch (run 47901490829) without moving the `*-latest` tags:

| Image tag | Digest |
| --- | --- |
| `cuda12-maxwell-0.40.21`, `bonsai-cuda12-maxwell-v0.40.21`, `candidate-47865655412-1-cuda12-maxwell-native` | `sha256:e921173b14dca3aa8fa1bcd12a80d2ea811b9861bea0919584f0fa7ea30422e4` |
| `cuda13-ampere-0.40.21`, `bonsai-cuda13-ampere-v0.40.21`, `cuda13-rtx-0.40.21` (alias), `bonsai-cuda13-rtx-v0.40.21` (alias), `candidate-47865655412-1-cuda13-ampere-native` | `sha256:0f1bac4a2b52030ac43b4f129c0b3c91ba8f7e10f2b2c4d945f68fcff63af139` |

Smoke test of both digests on N04 (`qwen3.5:9b`, 1008-token prompt): Maxwell image on Tesla M60 169 tok/s prefill / 21.4 decode, on RTX 2060 598 / 37.4; Ampere image on RTX 2060 641 / 37.0. The entrypoint log shows `OLLAMA_NUM_PARALLEL not set: using the GPU count (1)`.

### Rollout of v0.40.21 (2026-12-07)

| Host | Instances | Image | Notes |
| --- | --- | --- | --- |
| N06-M10 | `ollama` | cuda12-maxwell `sha256:e921173b...` | compose pinned by digest, `NUM_PARALLEL=1` kept (262144 context) |
| N11-M10 | `ollama` | cuda12-maxwell `sha256:e921173b...` | same |
| N02-M60 | pool + 8 single-GPU instances | cuda12-maxwell `sha256:e921173b...` | the single-GPU instances were on 0.40.19 before |
| N04-RTX | `ollama` (:11434) | cuda13-ampere `sha256:0f1bac4a...` | llama-server wrapper replaced by `OLLAMA_LLAMA_SERVER_ARGS=--no-op-offload`, `NUM_PARALLEL=1` kept (qwen4 at 262144) |
| N04-RTX | `ollama-rgtx` (:11435), `ollama-m60-guard` (:11442), `ollama-m10` (:11436) | cuda12-maxwell `sha256:e921173b...` | `rgtx`: wrapper replaced as above; `m60-guard`: `NUM_PARALLEL` now defaults to the GPU count (2) |
| N03-M10 | - | - | not reachable by SSH on the day of the rollout |

Rollback: every host keeps the previous image as local tag `ollama-legacy:rollback-*-pre-v0.40.21*`; the compose files have `.bak-pre-v0.40.21-bonsai-<date>` backups. The previous `cuda12-maxwell-0.40.21` build was `sha256:42e4e0af5643c094fc02cdb87d40a2df6802a3bf6fcb3a96bb1171b048cfe2f4`.

## Release v0.40.19 (2026-12-03)

Built by run 47023499425 from revision `b465da5` (tag `v0.40.19`), version tags assigned by the retag-only dispatch of `build.yml` (run 47114537633):

| Image tag | Digest |
| --- | --- |
| `cuda12-maxwell-0.40.19`, `bonsai-cuda12-maxwell-v0.40.19`, `candidate-47023499425-1-cuda12-maxwell-native` | `sha256:119f5433e2121b3477833de054eeee5a63cb6b73034fcad93c281c166f485317` |
| `cuda13-rtx-0.40.19`, `bonsai-cuda13-rtx-v0.40.19`, `candidate-47023499425-1-cuda13-rtx-native` | `sha256:d969e2394ae5a634372fc6d53b2ca32a4c7249d68be7f605a73539ea6ae78acd` |

The `*-latest` tags (`cuda12-maxwell-latest`, `cuda13-rtx-latest`, `bonsai-<variant>-latest`) were moved to the same digests on request (retag run 47219347665, `retag_latest=true`) so that every host can pull by tag; previously `cuda12-maxwell-latest` was `sha256:cca2aa3233416842ffd04073c413a2d1596ad05d9adb4910a98c0b2e598d8b` and the other three did not exist. Before the retag the two `-0.40.19` tags pointed to the earlier Bonsai builds of revision `cc10b07`
(`cuda12-maxwell` `sha256:52652ef9f6a683584f3f9008347b1b090d1dab68eba5db6ae64b777482b5e55c`, `cuda13-rtx` `sha256:a6b955beb7347a96edc3ae12f237890d3f7b74093afd32403d807e7de15a5467`); re-tag those digests with
the retag dispatch to roll back. The development tags `0.40.18-bonsai-dev*` and `0.40.19-bonsai-dev*` mark intermediate states and are not releases.

Retag only (no build): `workflow_dispatch` of `build.yml` with `retag_version`, `retag_cuda12_maxwell_digest`, `retag_cuda13_rtx_digest` (and `retag_latest=true` to move the `-latest` tags too).
