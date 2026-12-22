#!/data/data/com.termux/files/usr/bin/bash
# Run from the isolated candidate directory on backstein.
set -eu
candidate_dir=$(cd -- "$(dirname -- "$0")" && pwd)
mode=${1:-paged}
case "$mode" in
    control)   export LLAMA_QWEN4_PAGED_EXPERTS=0 GGML_ANDROID_EXPERT_READAHEAD=0 ;;
    paged)     export LLAMA_QWEN4_PAGED_EXPERTS=1 GGML_ANDROID_EXPERT_READAHEAD=0 ;;
    readahead) export LLAMA_QWEN4_PAGED_EXPERTS=1 GGML_ANDROID_EXPERT_READAHEAD=1 ;;
    *) echo 'Usage: serve-qwen4.sh [control|paged|readahead] [port]' >&2; exit 2 ;;
esac
exec "$candidate_dir/incremental/bin/llama-server" \
    -m "$HOME/models/qwen4-35b-a3b-q4_K_M.gguf" --host 127.0.0.1 --port "${2:-18081}" \
    -ngl 0 -np 1 -t 2 -tb 2 -c 512 -b 64 -ub 64 -lm mmap -lzm on --no-repack \
    --no-warmup -fa on -ctk q8_0 -ctv q8_0
