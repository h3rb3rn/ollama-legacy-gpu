#!/usr/bin/env python3
"""
patch-ollama-discovery-timeout.py — give GPU discovery more than 30 seconds.

Upstream aborts llama-server's device listing after a fixed 30 s. On hosts with many old GPUs (8x P106-100, two
containers starting at once) the first CUDA initialisation takes longer, and Ollama then runs on the CPU until the
container is restarted. The limit becomes OLLAMA_GPU_DISCOVERY_TIMEOUT (a Go duration or seconds), default 120 s.

Usage: patch-ollama-discovery-timeout.py <ollama source root>
"""
import sys
from pathlib import Path

GUARD = "OLLAMA_GPU_DISCOVERY_TIMEOUT"

FUNC = '''
// gpuDiscoveryTimeout bounds one GPU discovery run (OLLAMA_GPU_DISCOVERY_TIMEOUT, default 120 s).
func gpuDiscoveryTimeout() time.Duration {
	value := envconfig.Var("OLLAMA_GPU_DISCOVERY_TIMEOUT")
	if d, err := time.ParseDuration(value); err == nil && d > 0 {
		return d
	}
	if seconds, err := strconv.Atoi(value); err == nil && seconds > 0 {
		return time.Duration(seconds) * time.Second
	}
	return 120 * time.Second
}
'''

# (upstream text, replacement): both discovery passes use the fixed limit
EDITS = (
    ("bootstrapTimeout := 30 * time.Second\n", "bootstrapTimeout := gpuDiscoveryTimeout()\n"),
    ("bootstrapTimeout = 90 * time.Second\n", "bootstrapTimeout = max(bootstrapTimeout, 90*time.Second)\n"),
    ("ctx2ndPass, cancel := context.WithTimeout(ctx, 30*time.Second)\n",
     "ctx2ndPass, cancel := context.WithTimeout(ctx, gpuDiscoveryTimeout())\n"),
    ("bootstrapDevicesWithMetalRetry(ctx2ndPass, ctx, 30*time.Second, ",
     "bootstrapDevicesWithMetalRetry(ctx2ndPass, ctx, gpuDiscoveryTimeout(), "),
)


def patch(root: Path) -> None:
    path = root / "discover/runner.go"
    if not path.is_file():
        raise SystemExit(f"  discovery-timeout: missing {path}")
    code = path.read_text()
    if GUARD in code:
        print("  Already patched: GPU discovery timeout")
        return
    for old, new in EDITS:
        if code.count(old) != 1:
            raise SystemExit(f"  discovery-timeout: expected exactly one {old.strip()!r}, found {code.count(old)}")
        code = code.replace(old, new, 1)
    path.write_text(code + FUNC)
    print("  GPU discovery timeout patched (OLLAMA_GPU_DISCOVERY_TIMEOUT, default 120s)")


if __name__ == "__main__":
    patch(Path(sys.argv[1] if len(sys.argv) > 1 else "/src"))
