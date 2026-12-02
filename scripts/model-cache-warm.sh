#!/bin/sh
# Reads the blobs of the listed models into the page cache after a reboot (the host RAM is the only cache: the SSDs are SATA, the load of a
# model is limited by the x1 PCIe ports, so a warm cache makes a cold start as fast as a warm one).
# usage: model-cache-warm.sh <models-dir> <model:tag> [<model:tag> ...]    e.g. /opt/ollama/models/models qwen3.6:35b qwen3.5:9b
# Names without a registry prefix are looked up under registry.ollama.ai/library/<name>/<tag>; hf.co/<org>/<repo>:<tag> under hf.co/<org>/<repo>/<tag>.
dir=$1; shift
for m in "$@"; do
  name=${m%%:*}; tag=${m#*:}; [ "$tag" = "$m" ] && tag=latest
  case "$name" in
    hf.co/*|huggingface.co/*) mf="$dir/manifests/$name/$tag" ;;
    */*) mf="$dir/manifests/registry.ollama.ai/$name/$tag" ;;
    *) mf="$dir/manifests/registry.ollama.ai/library/$name/$tag" ;;
  esac
  [ -f "$mf" ] || { logger -t model-cache-warm "no manifest for $m"; continue; }
  for d in $(grep -o '"digest":"sha256:[0-9a-f]*"' "$mf" | cut -d'"' -f4 | tr ':' '-'); do
    f="$dir/blobs/$d"; [ -f "$f" ] && cat "$f" > /dev/null
  done
  logger -t model-cache-warm "warmed $m"
done
