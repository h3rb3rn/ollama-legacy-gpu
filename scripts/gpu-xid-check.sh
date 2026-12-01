#!/bin/sh
# Logs to the journal (tag gpu-xid-check) when a GPU has fallen off the bus (Xid 79) or nvidia-smi cannot open every device.
# A Docker health check only tests the API, so an Ollama instance can run CPU-only for days without any alarm (N11-M10, 2026-11-29).
# Exit code 1 = problem, 0 = healthy. Install: see docs/AUDIT-AND-RESEARCH-2026-11-30.md (2026-12-01 addendum).
fail=0
out=$(nvidia-smi -L 2>&1)
if echo "$out" | grep -qiE "unable to determine|error|failed"; then
  logger -t gpu-xid-check -p user.err "nvidia-smi cannot open every GPU: $(echo "$out" | head -2 | tr '\n' ' ')"; fail=1
fi
if dmesg 2>/dev/null | grep -qE "Xid \(PCI:[0-9a-f:]+\): (79|154)"; then
  logger -t gpu-xid-check -p user.err "Xid 79/154 in the kernel log: GPU fell off the bus, a reboot is required"; fail=1
fi
[ $fail = 0 ] && logger -t gpu-xid-check -p user.info "ok: $(echo "$out" | wc -l) GPUs"
exit $fail
