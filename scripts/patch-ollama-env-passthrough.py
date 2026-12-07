#!/usr/bin/env python3
"""
patch-ollama-env-passthrough.py - environment variables that the fork sets for the llama-server runner but that stock Ollama ignores.

Stock Ollama builds a minimal llama-server command line from the API options and drops everything else. The runner inherits the container
environment (cmd.Env = os.Environ()), so only variables that llama-server itself parses as LLAMA_ARG_* get through, and those can silently be
the wrong name for the llama.cpp version in the image (LLAMA_ARG_MLOCK does not exist since --load-mode replaced --mlock). Findings that
motivated this patch (2026-12-06, N04-RTX):

  * OLLAMA_NUM_GPU in the environment has no effect (only the API option num_gpu is read).
  * There is no way to select the llama-server load mode (mmap, mlock, mmap+mlock, dio, none) except through use_mmap=false.
  * Extra llama-server flags (--no-op-offload, --cache-ram, ...) had to be injected with a wrapper script around the llama-server binary.

New environment variables (all optional; unset = stock behaviour):

  OLLAMA_LOAD_MODE=auto|mmap|mlock|mmap+mlock|dio|none   replaces the --load-mode chosen by Ollama
  OLLAMA_USE_MLOCK=1                                      same as OLLAMA_LOAD_MODE=mmap+mlock (unless the model must not use mmap)
  OLLAMA_NUM_GPU=<n>                                      layers on the GPU when the request does not set num_gpu (0 = CPU only)
  OLLAMA_LLAMA_SERVER_ARGS="--flag value ..."             extra command line arguments appended last (shell-style quoting is not
                                                          interpreted: split on whitespace), so they win over earlier flags

Applied before `go build`, fail-closed: if an anchor is missing the build stops.
"""

import sys
from pathlib import Path

PATCH_GUARD = "// [OLLAMA_ENV_PASSTHROUGH patch]"
TARGET = Path("llm") / "llama_server.go"

ANCHOR_LOAD = "\tparams = appendLoadModeArgs(params, launch.opts, launch.gpus)\n"
NEW_LOAD = ANCHOR_LOAD + "\tparams = appendEnvLoadModeArgs(params) " + PATCH_GUARD + "\n"

ANCHOR_NGPU = "\tif launch.opts.NumGPU > 0 {\n"
NEW_NGPU = (
    "\t" + PATCH_GUARD + " OLLAMA_NUM_GPU applies when the request leaves num_gpu at its default (-1)\n"
    "\tif launch.opts.NumGPU < 0 {\n"
    "\t\tif v, err := strconv.Atoi(strings.TrimSpace(os.Getenv(\"OLLAMA_NUM_GPU\"))); err == nil && v >= 0 {\n"
    "\t\t\tlaunch.opts.NumGPU = v\n"
    "\t\t}\n"
    "\t}\n" + ANCHOR_NGPU
)

ANCHOR_EXEC = "\t// Set up library paths for GPU backend discovery\n\tcmd = exec.Command(exe, params...)\n"
NEW_EXEC = (
    "\t" + PATCH_GUARD + " extra llama-server arguments, appended last\n"
    "\tparams = append(params, strings.Fields(os.Getenv(\"OLLAMA_LLAMA_SERVER_ARGS\"))...)\n\n" + ANCHOR_EXEC
)

HELPER = '''
// [OLLAMA_ENV_PASSTHROUGH patch] appendEnvLoadModeArgs lets OLLAMA_LOAD_MODE / OLLAMA_USE_MLOCK replace the load mode chosen by
// appendLoadModeArgs. A model whose request disables mmap (--load-mode none) keeps that choice for OLLAMA_USE_MLOCK.
func appendEnvLoadModeArgs(params []string) []string {
	mode := strings.ToLower(strings.TrimSpace(os.Getenv("OLLAMA_LOAD_MODE")))
	switch mode {
	case "auto", "mmap", "mlock", "mmap+mlock", "dio", "none":
	case "":
		switch strings.ToLower(strings.TrimSpace(os.Getenv("OLLAMA_USE_MLOCK"))) {
		case "1", "true", "yes", "on":
			for i := 0; i+1 < len(params); i++ {
				if params[i] == "--load-mode" && params[i+1] == "none" {
					return params
				}
			}
			mode = "mmap+mlock"
		default:
			return params
		}
	default:
		slog.Warn("ignoring unknown OLLAMA_LOAD_MODE", "value", mode)
		return params
	}

	out := make([]string, 0, len(params)+2)
	for i := 0; i < len(params); i++ {
		if params[i] == "--load-mode" && i+1 < len(params) {
			i++
			continue
		}
		out = append(out, params[i])
	}
	return append(out, "--load-mode", mode)
}
'''

ANCHOR_FUNC = "func appendMainGPUArgs(params []string, opts api.Options) []string {"


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    path = root / TARGET
    src = path.read_text()
    if PATCH_GUARD in src:
        print(f"  Already patched: {path}")
        return 0
    for name, anchor in (("load-mode call", ANCHOR_LOAD), ("num_gpu block", ANCHOR_NGPU), ("exec.Command", ANCHOR_EXEC), ("appendMainGPUArgs", ANCHOR_FUNC)):
        if src.count(anchor) != 1:
            print(f"  ERROR: anchor '{name}' not found exactly once in {path}", file=sys.stderr)
            return 1
    for need in ('"os"', '"strings"', '"strconv"', '"log/slog"'):
        if need not in src:
            print(f"  ERROR: import {need} missing in {path}", file=sys.stderr)
            return 1
    src = src.replace(ANCHOR_LOAD, NEW_LOAD, 1)
    src = src.replace(ANCHOR_NGPU, NEW_NGPU, 1)
    src = src.replace(ANCHOR_EXEC, NEW_EXEC, 1)
    src = src.replace(ANCHOR_FUNC, HELPER.lstrip("\n") + "\n" + ANCHOR_FUNC, 1)
    path.write_text(src)
    print(f"  env passthrough patch applied to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
