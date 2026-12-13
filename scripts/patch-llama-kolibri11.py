#!/usr/bin/env python3
"""
patch-llama-kolibri11.py — adds Aleph Alpha Kolibri 1.1 (now "Bienenelfe 1.1") to llama.cpp.

The model keeps the architecture name `kolibri1` in its GGUF files but needs sparse attention in the full-attention
layers, K/V sharing, a dense FFN prefix and the NVFP4 rounding op (llama.cpp PR 32891, not merged at b13085).
Runs after patch-llama-kolibri1.py. Fails closed: if the patch does not apply, the build stops.
Sparse attention with several sequences needs a unified KV cache (llama-server --kv-unified).
"""

import os
import subprocess
import sys
from pathlib import Path

PATCH_GUARD = "GGML_OP_ROUND_NVFP4"
GUARD_FILE = Path("ggml") / "include" / "ggml.h"
PATCH_FILE = Path(__file__).resolve().parent.parent / "patches" / "kolibri11" / "kolibri11-llama.cpp.patch"


def find_sources(root: Path):
    out = []
    for variant in ("cuda_v12", "cuda_v13", "cuda_v11"):
        base = root / "build" / f"llama-server-{variant}" / "_deps" / "llama_cpp-src"
        if (base / GUARD_FILE).is_file():
            out.append(base)
    return out


def run_patch(base: Path, patch_file: Path, dry: bool) -> bool:
    cmd = ["patch", "-p1", "--forward", "--batch", "-i", str(patch_file)]
    if dry:
        cmd.append("--dry-run")
    result = subprocess.run(cmd, cwd=base, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout + result.stderr, file=sys.stderr)
    return result.returncode == 0


def patch(base: Path, patch_file: Path = PATCH_FILE) -> bool:
    if PATCH_GUARD in (base / GUARD_FILE).read_text():
        print(f"  Already patched: {base}")
        return True
    if not patch_file.is_file():
        print(f"  ERROR: {patch_file} missing", file=sys.stderr)
        return False
    if not run_patch(base, patch_file, dry=True):
        print(f"  ERROR: kolibri11 patch does not apply to {base}", file=sys.stderr)
        return False
    if not run_patch(base, patch_file, dry=False):
        return False
    # re-run the source GLOBs (round-nvfp4.cu is a new file)
    for cmake_file in (base / "src" / "CMakeLists.txt", base / "ggml" / "src" / "ggml-cuda" / "CMakeLists.txt"):
        if cmake_file.is_file():
            os.utime(cmake_file)
    print(f"  Kolibri 1.1 support applied to {base}")
    return True


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    trees = find_sources(Path(sys.argv[1]))
    if not trees:
        print("ERROR: llama.cpp source not found in any build/llama-server-cuda_v* tree", file=sys.stderr)
        return 1
    return 0 if all([patch(tree) for tree in trees]) else 1


if __name__ == "__main__":
    sys.exit(main())
