#!/bin/bash
# the benchmark table of README.md: 1 card and 2 cards (peer, split), 3 repetitions each
set -e
cd "$(dirname "$0")/../.."
export LD_LIBRARY_PATH=/usr/local/cuda-13.5/lib64
export CUDA_VISIBLE_DEVICES=0,1
MODEL=${MODEL:-/home/admin/models/Qwen4-35B-A3B-NVFP4.basalt}
run() {
    local name=$1
    shift
    echo "=== $name: $*"
    ./bin/basalt-bench --model "$MODEL" -p 128 -t conv -r 3 -- "$@"
    sleep 3
}
run 1card --gpu 0
run 2cards_peer --gpu 0,1 --gpu-mode peer
run 2cards_split --gpu 0,1 --gpu-mode split

