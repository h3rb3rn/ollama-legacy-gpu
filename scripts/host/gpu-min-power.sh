#!/bin/sh
# Every GPU to its minimum power limit (read from the driver, so it survives hardware changes).
set -e
nvidia-smi -pm 1
nvidia-smi --query-gpu=index,power.min_limit --format=csv,noheader,nounits | while IFS=', ' read -r idx min; do
    nvidia-smi -i "$idx" -pl "$min"
done
