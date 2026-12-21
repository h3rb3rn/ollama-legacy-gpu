#!/usr/bin/env python3
"""
patch-llama-bonsai.py — adds the Prism PQ2_0 / PTQ1_0 weight types (Ternary-Bonsai GGUFs) to
the llama.cpp tree that Ollama fetches, instead of swapping the whole tree for the Prism fork.

Why a patch series: the Prism fork diverges from upstream (hundreds of commits each way), so
Ollama's own compat hooks and Go runner no longer apply to it. Upstream already carries the
Hadamard/FWHT graph integration (GGML_HINT_SRC0_IS_HADAMARD, prism.hadamard.* keys, fwht.cu)
and the official Q2_0 type. What stock llama.cpp lacks are the Prism-private tensor types, so
the series adds exactly those:

  001-types.patch   ggml types 142/143 (+144/145), ftypes, quantize/dequantize reference code,
                    GGUF legacy-layout hint, loader ftype names
  002-cpu.patch     CPU dot products and type dispatch
  003-cuda.patch    CUDA dequantize, get_rows, MMVQ dot products (generic path, no Prism-only
                    kernel layouts), supports_op

Behaviour for every other model is unchanged: the patches only add new enum values, switch
cases and functions; nothing is enabled by default for the existing types.

Usage: patch-llama-bonsai.py <ollama-source-root> [--patches DIR]
Applied in file-name order. Idempotent: a patch that is already applied is skipped; a patch that
neither applies nor is applied aborts with exit status 1 (fail closed).
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

SOURCE_MARKER = Path("ggml") / "src" / "ggml-cuda" / "ggml-cuda.cu"
DEFAULT_PATCHES = Path(__file__).resolve().parent.parent / "patches" / "bonsai" / "llama"


def find_trees(root: Path):
    out = []
    for variant in ("cuda_v12", "cuda_v13", "cuda_v11"):
        base = root / "build" / f"llama-server-{variant}" / "_deps" / "llama_cpp-src"
        if (base / SOURCE_MARKER).is_file():
            out.append(base)
    return out


def git_apply(tree: Path, args, patch: Path) -> int:
    # The tree sits inside /src's own git checkout; without the ceiling git would treat it as a
    # subdirectory of that repository and restrict the patch to it.
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(tree.parent))
    return subprocess.run(
        ["git", "-C", str(tree), "apply", *args, str(patch)],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    ).returncode


# llama.cpp reorganised ggml-cuda between b13085 and b13494 (type traits moved to quantize-types.cuh, new
# MMQ configuration headers, upstream PTQ1_0 in the CPU backend). The series for that layout lives in a sibling
# directory `<patches>-b13494`; trees of the older layout keep using `<patches>`.
NEW_LAYOUT_MARKER = Path("ggml") / "src" / "ggml-cuda" / "quantize-types.cuh"


def series_for(tree: Path, patches_dir: Path, max_layer: int):
    chosen = patches_dir
    if (tree / NEW_LAYOUT_MARKER).is_file():
        sibling = patches_dir.with_name(patches_dir.name + "-b13494")
        if sibling.is_dir():
            chosen = sibling
    return [p for p in sorted(chosen.glob("[0-9][0-9][0-9]-*.patch")) if int(p.name[:3]) <= max_layer]


def apply_series(tree: Path, patches) -> bool:
    applied_any = False
    for patch in patches:
        if git_apply(tree, ["--reverse", "--check"], patch) == 0:
            print(f"  already applied: {patch.name} ({tree})")
            continue
        if git_apply(tree, ["--check"], patch) != 0:
            env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(tree.parent))
            err = subprocess.run(["git", "-C", str(tree), "apply", "--check", str(patch)], env=env,
                                 capture_output=True, text=True).stderr
            print(f"  ERROR: {patch.name} does not apply to {tree}:\n{err}", file=sys.stderr)
            return False
        if git_apply(tree, [], patch) != 0:
            print(f"  ERROR: {patch.name} failed to apply to {tree}", file=sys.stderr)
            return False
        print(f"  applied: {patch.name} ({tree})")
        applied_any = True
    if applied_any:
        # The series adds source files (Maxwell kernels, MMQ instances) that CMake collects with file(GLOB) while
        # configuring. In the Docker build the tree is configured before the patches are applied, so make CMake
        # re-configure on the next `cmake --build` by touching the files the generated build system depends on.
        now = None
        for cml in (tree / "CMakeLists.txt", tree / "ggml" / "CMakeLists.txt", tree / "ggml" / "src" / "ggml-cuda" / "CMakeLists.txt"):
            if cml.is_file():
                os.utime(cml, now)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="Ollama source root (contains build/llama-server-cuda_v*)")
    parser.add_argument("--patches", type=Path, default=DEFAULT_PATCHES)
    parser.add_argument("--max-layer", type=int, default=999,
                        help="Apply only layers 001..N (bisection of output differences; default: all)")
    args = parser.parse_args()

    if args.max_layer == 0:
        print("--max-layer 0: no Bonsai layer applied (bisection baseline)")
        return 0
    trees = find_trees(args.root.resolve())
    if not trees:
        print("ERROR: llama.cpp source not found in any build/llama-server-cuda_v* tree", file=sys.stderr)
        return 1
    for tree in trees:
        if not series_for(tree, args.patches, args.max_layer):
            print(f"ERROR: no patches in {args.patches} for {tree}", file=sys.stderr)
            return 1
    return 0 if all(apply_series(t, series_for(t, args.patches, args.max_layer)) for t in trees) else 1


if __name__ == "__main__":
    sys.exit(main())
