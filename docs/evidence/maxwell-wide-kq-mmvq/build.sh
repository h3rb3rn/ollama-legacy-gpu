#!/bin/bash
# usage: build.sh file.cu out   (sm_50+sm_52, CUDA 12.0.1)
set -e
S=$HOME/bonsai-port/base
docker run --rm -v $HOME/bonsai-port/microbench/moe:/w -v $S:/src:ro -w /w nvidia/cuda:12.0.1-devel-ubuntu22.04 bash -c "nvcc -O3 -std=c++17 -gencode arch=compute_52,code=sm_52 -gencode arch=compute_50,code=sm_50 -I/src/ggml/include -I/src/ggml/src -I/src/ggml/src/ggml-cuda -DGGML_USE_CUDA -DGGML_CUDA_MMQ_MOE_MAXWELL=0 -o $2 $1 2>&1 | grep -v 'warning\|^\s*$\|~\|\^' | head -40; chown $(id -u):$(id -g) $2"
