#!/usr/bin/env python3
"""Fail-fast check: do this repository's patches still apply to a published Ollama release?

The image builds take hours; a patch anchor that moved upstream only shows up at the end of the llama.cpp
configure step. This script reproduces the patch steps of a Dockerfile against pristine upstream sources in a
few minutes:

  1. shallow-clone the Ollama release and the llama.cpp commit it pins (LLAMA_CPP_VERSION),
  2. apply Ollama's own compat patch (llama/compat, the same one its CMake build applies first),
  3. run every `RUN python3 /tmp/[scripts/]patch-*.py /src ...` line of the Dockerfile in order.

Source-only: nothing is compiled, so this proves that the patches apply, not that the result builds.
Steps that depend on build arguments are evaluated like the Dockerfile does (BONSAI, ADAPTIVE_GPU).

Usage: preflight-patches.py --ollama v0.40.25 --variant cuda12-maxwell [--bonsai ON|OFF] [--adaptive ON|OFF]
       preflight-patches.py --ollama-dir DIR --llama-dir DIR ...   (offline: use existing checkouts)
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VARIANT_DIR = {"cuda11-kepler": "cuda_v11", "cuda12-maxwell": "cuda_v12", "cuda13-ampere": "cuda_v13"}

# RUN python3 /tmp/patch-x.py /src [args]            (unconditional)
# RUN if [ "${BONSAI}" = ON ]; then python3 ... fi   (conditional on a build argument)
STEP = re.compile(r"python3 /tmp/(?:scripts/)?(patch-[\w-]+\.py)\s+(/src)\b([^;&\n]*)")
CONDITION = re.compile(r'if \[ "?\$\{?(\w+)\}?"? = (\w+) \]')


def run(cmd, cwd=None, check=True):
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=check)


def translate(extra):
    """Map the image's /tmp layout back to the repository and drop build-time-only arguments."""
    out, skip = [], False
    for token in extra:
        token = token.strip('"')
        if skip:
            skip = False
            continue
        if token == "--max-layer":
            skip = True
            continue
        out.append(token.replace("/tmp/bonsai-patches", str(REPO / "patches" / "bonsai"))
                        .replace("/tmp/perf", str(REPO / "patches" / "perf")))
    return out


def dockerfile_steps(dockerfile: Path, args: dict):
    """Yield (script, extra_args, line_no) of the patch steps that run for the given build args."""
    text = dockerfile.read_text().replace("\\\n", " ")
    for number, line in enumerate(text.splitlines(), 1):
        if not line.startswith("RUN "):
            continue
        conditions = CONDITION.findall(line)
        if re.search(r'case "\$\{?ADAPTIVE_GPU\}?" in', line):
            conditions.append(("ADAPTIVE_GPU", "ON"))
        if any(args.get(name, "OFF") != value for name, value in conditions):
            continue
        for match in STEP.finditer(line):
            yield match.group(1), translate(match.group(3).split()), number


def prepare(args, work: Path):
    ollama = work / "ollama"
    if args.ollama_dir:
        shutil.copytree(args.ollama_dir, ollama, symlinks=True)
    else:
        run(["git", "clone", "--quiet", "--depth=1", "--branch", args.ollama,
             "https://github.com/ollama/ollama.git", str(ollama)])
    pin = (ollama / "LLAMA_CPP_VERSION").read_text().strip()
    tree = ollama / "build" / f"llama-server-{VARIANT_DIR[args.variant]}" / "_deps" / "llama_cpp-src"
    tree.parent.mkdir(parents=True)
    if args.llama_dir:
        shutil.copytree(args.llama_dir, tree, symlinks=True)
    else:
        run(["git", "clone", "--quiet", "--depth=1", "--branch", pin,
             "https://github.com/ggml-org/llama.cpp.git", str(tree)])
    # llama.cpp patch scripts accept the Ollama root; the compat patch is part of every Ollama build
    compat = ollama / "llama" / "compat" / "001-llama-cpp-hooks.patch"
    if compat.is_file():
        done = run(["git", "apply", str(compat)], cwd=tree, check=False)
        if done.returncode:
            sys.exit(f"Ollama compat patch does not apply to llama.cpp {pin}:\n{done.stderr}")
    return ollama, pin


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ollama", default="latest", help="Ollama release tag (default: latest published)")
    parser.add_argument("--variant", required=True, choices=sorted(VARIANT_DIR))
    parser.add_argument("--bonsai", default="OFF", choices=["ON", "OFF"])
    parser.add_argument("--adaptive", default="OFF", choices=["ON", "OFF"])
    parser.add_argument("--ollama-dir")
    parser.add_argument("--llama-dir")
    args = parser.parse_args()
    if args.ollama == "latest" and not args.ollama_dir:
        tag = run(["gh", "api", "repos/ollama/ollama/releases/latest", "--jq", ".tag_name"]).stdout.strip()
        args.ollama = tag

    dockerfile = REPO / "dockerfiles" / f"Dockerfile.{args.variant}"
    build_args = {"BONSAI": "OFF" if args.variant == "cuda11-kepler" else args.bonsai, "ADAPTIVE_GPU": args.adaptive}
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        ollama, pin = prepare(args, Path(tmp))
        print(f"{args.variant}: Ollama {args.ollama or ollama} / llama.cpp {pin} (BONSAI={build_args['BONSAI']})")
        for script, extra, number in dockerfile_steps(dockerfile, build_args):
            path = REPO / "scripts" / script
            if not path.is_file():
                failures.append((script, f"{path} missing"))
                print(f"FAIL  {script}")
                continue
            done = run([sys.executable, str(path), str(ollama), *extra], cwd=ollama, check=False)
            if done.returncode:
                failures.append((script, (done.stdout + done.stderr).strip()[-1500:]))
                print(f"FAIL  {script}  (Dockerfile line {number})")
            else:
                print(f"PASS  {script}")
    for script, detail in failures:
        print(f"\n--- {script} ---\n{detail}", file=sys.stderr)
    print("RESULT:", "ALL PATCHES APPLY" if not failures else f"{len(failures)} PATCH STEP(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
