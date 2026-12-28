#!/usr/bin/env bash
# ollama-entrypoint.sh — Container entrypoint with auto GPU detection and optimization.
#
# Flow:
#   1. gpu-detect.sh       → detects GPU capabilities, writes /tmp/ollama-gpu-config.env
#   2. Source config       → applies CUDA_VISIBLE_DEVICES, FAST_POOL settings
#   3. Start Ollama        → runs in background (so we can run optimizer after)
#   4. Wait for API ready  → polls /api/tags until Ollama is up
#   5. Auto-Optimizer      → if OLLAMA_PRIMARY_MODEL is set AND cache is stale:
#                             runs auto-optimize.py in background
#                             finds optimal OVERHEAD_SCALE + spec decoding settings
#                             caches result in /root/.ollama/auto-optimize/<sha>.json
#   6. Wait               → keeps container alive (wait $ollama_pid)
#
# Environment variables:
#   OLLAMA_GPU_AUTODETECT    1 = enable auto-detection (default), 0 = disable
#   OLLAMA_PRIMARY_MODEL     model name to pre-optimize at startup (e.g. "qwen3.6:35b")
#                            if not set, optimization runs on first model request trigger
#   OLLAMA_AUTO_OPTIMIZE     1 = enable auto-optimizer (default if PRIMARY_MODEL set)

set -euo pipefail

AUTODETECT="${OLLAMA_GPU_AUTODETECT:-1}"
AUTO_OPTIMIZE="${OLLAMA_AUTO_OPTIMIZE:-1}"
PRIMARY_MODEL="${OLLAMA_PRIMARY_MODEL:-}"
DETECT_SCRIPT="/usr/local/bin/gpu-detect.sh"
OPTIMIZE_SCRIPT="/usr/local/bin/auto-optimize.py"
PROXY_SCRIPT="/usr/local/bin/ollama-proxy.py"
CONFIG_FILE="/tmp/ollama-gpu-config.env"
SCALE_OVERRIDE="/tmp/ollama-scale-override"
LAYOUT_CACHE_DIR="/root/.ollama/layout-cache"
mkdir -p "$LAYOUT_CACHE_DIR"
# llama.cpp fork: legacy-gpu-support branch merged to master (partial fill fallback in fit.cpp)
# Ollama serves internally on 11435; proxy on 11434 intercepts all requests
OLLAMA_INTERNAL_PORT="${OLLAMA_INTERNAL_PORT:-11435}"
OLLAMA_PROXY_PORT="${OLLAMA_PROXY_PORT:-11434}"
OLLAMA_API="http://localhost:${OLLAMA_INTERNAL_PORT}"
OLLAMA_BACKEND_URL="http://localhost:${OLLAMA_INTERNAL_PORT}"

# ── Step 1: GPU auto-detection ────────────────────────────────────────────────
if [[ "$AUTODETECT" == "1" ]] && [[ -x "$DETECT_SCRIPT" ]]; then
    echo "[entrypoint] Running GPU auto-detection..."
    DETECT_RC=0
    # remember what the operator set on purpose; gpu-detect and the per-load pool logic only fill defaults and never override these
    [[ -n "${OLLAMA_KV_CACHE_TYPE:-}" ]] && export OLLAMA_KV_CACHE_TYPE_EXPLICIT="$OLLAMA_KV_CACHE_TYPE"
    [[ -n "${OLLAMA_FLASH_ATTENTION:-}" ]] && export OLLAMA_FLASH_ATTENTION_EXPLICIT="$OLLAMA_FLASH_ATTENTION"
    "$DETECT_SCRIPT" "$CONFIG_FILE" 2>&1 || DETECT_RC=$?
    if [[ "$DETECT_RC" == "3" ]]; then
        echo "[entrypoint] FATAL: no visible GPU is supported by this image (see gpu-detect output)." >&2
        echo "[entrypoint] Use the matching build (cuda12-maxwell: CC 5.0-9.0, cuda13-ampere: CC 7.5+) or set OLLAMA_UNSUPPORTED_GPU=ignore." >&2
        exit 3
    elif [[ "$DETECT_RC" == "0" ]]; then
        echo "[entrypoint] GPU config written to $CONFIG_FILE"
        # Apply GPU structural settings (always applied)
        while IFS='=' read -r key value; do
            [[ -z "$key" || "$key" =~ ^# ]] && continue
            case "$key" in
                CUDA_VISIBLE_DEVICES|OLLAMA_GPU_TIER_THRESHOLD|OLLAMA_GPU_OVERHEAD|\
                OLLAMA_FAST_GPU_DEVICES|OLLAMA_FAST_POOL_VRAM_GB|OLLAMA_CUDA_REVERSED|\
                OLLAMA_GPU_BANDWIDTHS|OLLAMA_GPU_MAX_BANDWIDTH|\
                OLLAMA_NONLEGACY_REVERSED|OLLAMA_NONLEGACY_VRAM_GB)
                    export "$key"="$value"
                    ;;
                OLLAMA_FLASH_ATTENTION|OLLAMA_KV_CACHE_TYPE|OLLAMA_DRAFT_NUM_PREDICT)
                    # Apply only if not manually set
                    if [[ -z "${!key:-}" ]]; then
                        export "$key"="$value"
                    fi
                    ;;
            esac
        done < "$CONFIG_FILE"
    else
        echo "[entrypoint] GPU detection failed, using environment defaults"
    fi
else
    echo "[entrypoint] Auto-detection disabled"
fi

# Apply cached optimizer scale override if present
if [[ -f "$SCALE_OVERRIDE" ]]; then
    CACHED_SCALE=$(cat "$SCALE_OVERRIDE")
    echo "[entrypoint] Applying cached scale override: OLLAMA_LAYER_OVERHEAD_SCALE=$CACHED_SCALE"
    export OLLAMA_LAYER_OVERHEAD_SCALE="$CACHED_SCALE"
fi

# ── Default parallel slots = number of GPUs of this instance ──────────────────
# An instance that spans N GPUs serves N requests at once unless the operator set OLLAMA_NUM_PARALLEL.
# Measured on Tesla M10 (qwen3.5:9b, 4 requests): NUM_PARALLEL=4 on one chip gives +57 % aggregate decode over NUM_PARALLEL=1.
# Each slot has its own KV cache (n_ctx = num_ctx x parallel): a model that needs most of the VRAM for a long context must set
# OLLAMA_NUM_PARALLEL=1 (or lower OLLAMA_CONTEXT_LENGTH); OLLAMA_NUM_PARALLEL_CAP=<n> limits the automatic value.
if [[ -z "${OLLAMA_NUM_PARALLEL:-}" ]]; then
    _ngpu=0
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "-1" && "${CUDA_VISIBLE_DEVICES}" != "all" ]]; then
        _ngpu=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
    elif command -v nvidia-smi >/dev/null 2>&1; then
        _ngpu=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)
    fi
    if [[ "${_ngpu:-0}" -ge 1 ]]; then
        [[ -n "${OLLAMA_NUM_PARALLEL_CAP:-}" && "$_ngpu" -gt "${OLLAMA_NUM_PARALLEL_CAP}" ]] && _ngpu="${OLLAMA_NUM_PARALLEL_CAP}"
        export OLLAMA_NUM_PARALLEL="$_ngpu"
        echo "[entrypoint] OLLAMA_NUM_PARALLEL not set: using the GPU count (${_ngpu})"
    fi
fi

# Map the optional Ollama budget to b13085's native expert cache.
# Do not choose --cpu-moe implicitly. Respect direct CLI and llama.cpp settings.
if [[ -n "${OLLAMA_EXPERT_CACHE_MB:-}" && ! -v LLAMA_ARG_MOE_CACHE_MIB &&
      "${OLLAMA_LLAMA_SERVER_ARGS:-}" != *--moe-cache-mib* ]]; then
    if [[ ! "$OLLAMA_EXPERT_CACHE_MB" =~ ^(0|[1-9][0-9]{0,5})$ ]]; then
        echo "OLLAMA_EXPERT_CACHE_MB must be a non-negative integer in MiB (0-999999)" >&2
        exit 2
    fi
    export LLAMA_ARG_MOE_CACHE_MIB="$OLLAMA_EXPERT_CACHE_MB"
    if [[ ! -v LLAMA_ARG_MOE_CACHE_CPU_SHARE && "${OLLAMA_LLAMA_SERVER_ARGS:-}" != *--moe-cache-cpu-share* ]]; then
        export LLAMA_ARG_MOE_CACHE_CPU_SHARE=0.5
    fi
fi

# ── Performance profile (opt-in): OLLAMA_PERF_PROFILE=max ────────────────────
# Sets the measured best fork switches for the GPUs of this instance, but never overrides a variable the operator set.
# Measurements 2026-12-07/08 (docs/MEASUREMENT-2026-12-08-performance-matrix.md):
#   * cc < 7.0:            GGML_CUDA_GRAPHS_LEGACY=1  (bit-identical; qwen3.6:35b MoE decode 9.2 -> 15.2 tok/s on 4x Tesla M10)
#   * all GPUs cc 5.0 (Tesla M10): GGML_CUDA_MMVQ_WIDE=1 (+27 % decode on K-quants, tiny numeric deviation), MoE-MMQ stays off (prefill -57 %)
#   * all GPUs cc 5.2 (Tesla M60): GGML_CUDA_MMQ_MOE_MAXWELL=1 (prefill 1.8x), the wide kernel stays off (decode -6 %)
#   * every GPU:           LLAMA_ARG_BACKEND_SAMPLING=1 (+17 % M60, +36 % RTX 2060 decode; seeded temperature > 0 sampling differs from stock)
# Mixed Maxwell instances (cc 5.0 and 5.2 together) get no Maxwell-specific switch. Unset OLLAMA_PERF_PROFILE = stock-equivalent behaviour.
if [[ "${OLLAMA_PERF_PROFILE:-}" == "max" ]]; then
    _cc_list="${OLLAMA_PERF_PROFILE_CC:-}"
    if [[ -z "$_cc_list" ]] && command -v nvidia-smi >/dev/null 2>&1; then
        _cc_list=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' ' | paste -sd, - || true)
    fi
    if [[ -n "$_cc_list" ]]; then
        _all_cc=$(echo "$_cc_list" | tr ',' '\n' | sort -u | paste -sd, -)
        _min_cc=$(echo "$_cc_list" | tr ',' '\n' | sort -n | head -1)
        _applied=""
        _set_default() { if [[ -z "${!1:-}" ]]; then export "$1=$2"; _applied="$_applied $1=$2"; fi; }
        _set_default LLAMA_ARG_BACKEND_SAMPLING 1
        if awk -v c="$_min_cc" 'BEGIN{exit !(c < 7.0)}'; then _set_default GGML_CUDA_GRAPHS_LEGACY 1; fi
        if [[ "$_all_cc" == "5.0" ]]; then
            _set_default GGML_CUDA_MMVQ_WIDE 1
            _set_default GGML_CUDA_MMQ_MOE_MAXWELL 0
        elif [[ "$_all_cc" == "5.2" ]]; then
            _set_default GGML_CUDA_MMQ_MOE_MAXWELL 1
            _set_default GGML_CUDA_MMVQ_WIDE 0
        fi
        echo "[entrypoint] OLLAMA_PERF_PROFILE=max (compute capability ${_all_cc}):${_applied:- nothing to set}"
    else
        echo "[entrypoint] OLLAMA_PERF_PROFILE=max: GPUs not detected, nothing set"
    fi
fi

echo "[entrypoint] Effective GPU config:"
_cvd="${CUDA_VISIBLE_DEVICES:-<not set: all GPUs>}"
echo "  CUDA_VISIBLE_DEVICES     = ${_cvd:0:60}..."
echo "  OLLAMA_GPU_TIER_THRESHOLD = ${OLLAMA_GPU_TIER_THRESHOLD:-0}"
echo "  OLLAMA_NUM_PARALLEL      = ${OLLAMA_NUM_PARALLEL:-<not set>}"
echo "  OLLAMA_FLASH_ATTENTION   = ${OLLAMA_FLASH_ATTENTION:-<not set>}"
echo "  OLLAMA_FAST_POOL_VRAM_GB = ${OLLAMA_FAST_POOL_VRAM_GB:-<not set>}"
echo "  OLLAMA_LAYER_OVERHEAD_SCALE = ${OLLAMA_LAYER_OVERHEAD_SCALE:-1.4}"

# ── Step 2: Start Ollama on internal port ────────────────────────────────────
echo "[entrypoint] Starting Ollama server on internal port ${OLLAMA_INTERNAL_PORT}..."
export OLLAMA_HOST="0.0.0.0:${OLLAMA_INTERNAL_PORT}"
/usr/bin/ollama "$@" &
OLLAMA_PID=$!

# The shell is PID 1: forward docker stop, so that Ollama can write the KV cache to disk before it exits
stop_ollama() {
    trap '' TERM INT
    kill -TERM "$OLLAMA_PID" 2>/dev/null || true
    local rc=0
    wait "$OLLAMA_PID" || rc=$?
    exit "$rc"
}
trap stop_ollama TERM INT

# ── Step 3: Wait for API ready ────────────────────────────────────────────────
echo "[entrypoint] Waiting for Ollama API..."
WAIT_SECS=0
MAX_WAIT=120
while [[ $WAIT_SECS -lt $MAX_WAIT ]]; do
    if curl -sf "$OLLAMA_API/api/tags" > /dev/null 2>&1; then
        echo "[entrypoint] Ollama API ready after ${WAIT_SECS}s"
        break
    fi
    sleep 2
    WAIT_SECS=$((WAIT_SECS + 2))
done

if [[ $WAIT_SECS -ge $MAX_WAIT ]]; then
    echo "[entrypoint] Ollama API not ready after ${MAX_WAIT}s, continuing anyway"
fi

# ── Step 4: Start Auto-Optimize Proxy ────────────────────────────────────────
if [[ "$AUTO_OPTIMIZE" == "1" ]] && [[ -x "$PROXY_SCRIPT" ]]; then
    echo "[entrypoint] Starting auto-optimize proxy on port ${OLLAMA_PROXY_PORT}..."
    export OLLAMA_BACKEND_URL OLLAMA_PROXY_PORT
    python3 "$PROXY_SCRIPT" \
        --backend "$OLLAMA_BACKEND_URL" \
        --port "$OLLAMA_PROXY_PORT" &
    PROXY_PID=$!
    echo "[entrypoint] Proxy running (PID=$PROXY_PID) on :${OLLAMA_PROXY_PORT} → ${OLLAMA_BACKEND_URL}"

    # Pre-optimize PRIMARY_MODEL if set (speeds up first real request)
    if [[ -n "$PRIMARY_MODEL" ]] && [[ -x "$OPTIMIZE_SCRIPT" ]]; then
        echo "[entrypoint] Pre-optimizing primary model: $PRIMARY_MODEL"
        (
            sleep 10  # let proxy settle
            # Check model exists
            if curl -sf "$OLLAMA_API/api/tags" 2>/dev/null | python3 -c "
import json,sys
t=json.load(sys.stdin); n=[m['name'] for m in t.get('models',[])]
sys.exit(0 if '$PRIMARY_MODEL' in n or '$PRIMARY_MODEL:latest' in n or any(x.startswith('$PRIMARY_MODEL') for x in n) else 1)
" 2>/dev/null; then
                echo "[pre-optimize] Starting: $PRIMARY_MODEL"
                python3 "$OPTIMIZE_SCRIPT" "$PRIMARY_MODEL" "$OLLAMA_API"
                echo "[pre-optimize] Complete"
            fi
        ) &
    fi
else
    echo "[entrypoint] Auto-optimize proxy disabled (OLLAMA_AUTO_OPTIMIZE=0)"
    echo "[entrypoint] WARNING: requests will go to internal port ${OLLAMA_INTERNAL_PORT} directly"
    echo "[entrypoint]          Set a port redirect or use OLLAMA_HOST in clients"
fi

# ── Step 5: Keep container alive ─────────────────────────────────────────────
echo "[entrypoint] Ollama running (PID=$OLLAMA_PID)"
wait $OLLAMA_PID
EXIT_CODE=$?
echo "[entrypoint] Ollama exited with code $EXIT_CODE"
exit $EXIT_CODE
