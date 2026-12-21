#!/bin/bash
set -eu
cd "$(dirname "$0")"
port=$1; stage=$2; target=$port
case $target in
n02) port=11434; model=qwen3.5:9b; ctx=16384;;
11434) model=qwen4:35b-a3b; ctx=262144;;
11435|11436|11442) model=qwen3.5:9b; ctx=16384;;
*) exit 2;;
esac
worker=../../../scripts/bench-worker.py
[[ -f "$worker" ]] || worker=./bench-worker.py
seed=211225
if [[ "$stage" == repeat ]]; then seed=211325;fi
python3 "$worker" http://127.0.0.1:$port "$model" "$stage-$target.json" --ctx "$ctx" --seed "$seed" --followup --repeats 5 --tokens 64 --words 384 --short-lease
