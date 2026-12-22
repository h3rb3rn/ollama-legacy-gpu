#!/usr/bin/env python3
"""
patch-llama-kolibri11.py — adds Aleph Alpha Kolibri 1.1 (now "Bienenelfe 1.1") to llama.cpp.

The model keeps the architecture name `kolibri1` in its GGUF files but needs sparse attention in the full-attention
layers, K/V sharing, a dense FFN prefix and the NVFP4 rounding op (llama.cpp PR 32891, not merged at b13085).
Runs after patch-llama-kolibri1.py. Fails closed: if the patch does not apply, the build stops.

llama.cpp >= b13269 renamed the architecture class kolibri1 -> bienenelfe1 (src/models/bienenelfe1.cpp), moved the
KV-cache layer sharing from create_memory() into the per-model get_memory_layers() and split common-context.cuh off
common.cuh. Such trees get patches/kolibri11/kolibri11-llama.cpp.bienenelfe1.patch (generated against b13494), applied
with fuzz 0 so that no hunk can silently land in a different model struct; older trees keep the original patch.
Sparse attention with several sequences needs a unified KV cache (llama-server --kv-unified).
"""

import os
import subprocess
import sys
from pathlib import Path

PATCH_GUARD = "GGML_OP_ROUND_NVFP4"
GUARD_FILE = Path("ggml") / "include" / "ggml.h"
PATCH_DIR = Path(__file__).resolve().parent.parent / "patches" / "kolibri11"
PATCH_FILE = PATCH_DIR / "kolibri11-llama.cpp.patch"
PATCH_FILE_BIENENELFE = PATCH_DIR / "kolibri11-llama.cpp.bienenelfe1.patch"
BIENENELFE_MODEL = Path("src") / "models" / "bienenelfe1.cpp"
KOLIBRI_MODEL = Path("src") / "models" / "kolibri1.cpp"


def select_patch(base: Path, default: Path):
    """The original patch for the kolibri1.cpp layout, the b13494 one for the bienenelfe1.cpp layout; (file, fuzz)."""
    if (base / BIENENELFE_MODEL).is_file() and not (base / KOLIBRI_MODEL).is_file():
        return PATCH_FILE_BIENENELFE, 0
    return default, 2


def find_sources(root: Path):
    out = []
    for variant in ("cuda_v12", "cuda_v13", "cuda_v11"):
        base = root / "build" / f"llama-server-{variant}" / "_deps" / "llama_cpp-src"
        if (base / GUARD_FILE).is_file():
            out.append(base)
    return out


def run_patch(base: Path, patch_file: Path, dry: bool, fuzz: int = 2) -> bool:
    cmd = ["patch", "-p1", f"-F{fuzz}", "--forward", "--batch", "--no-backup-if-mismatch", "-i", str(patch_file)]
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
    patch_file, fuzz = select_patch(base, patch_file)
    if not patch_file.is_file():
        print(f"  ERROR: {patch_file} missing", file=sys.stderr)
        return False
    if not run_patch(base, patch_file, dry=True, fuzz=fuzz):
        print(f"  ERROR: kolibri11 patch does not apply to {base}", file=sys.stderr)
        return False
    if not run_patch(base, patch_file, dry=False, fuzz=fuzz):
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
