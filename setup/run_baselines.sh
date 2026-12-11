#!/usr/bin/env bash
# Week-0 baselines: evaluates one model tag and logs peak VRAM.  Usage: bash setup/run_baselines.sh MODEL TAG [extra eval args]
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p logs
MODEL="$1"; TAG="$2"; shift 2
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done ) > "logs/vram-$TAG.txt" &
VP=$!
python -m scripts.eval_model --model "$MODEL" --tag "$TAG" "$@" > "logs/eval-$TAG.log" 2>&1
code=$?
kill "$VP"
echo "EXIT=$code"
echo "PEAK_VRAM_MiB=$(sort -n "logs/vram-$TAG.txt" | tail -1)"
tail -30 "logs/eval-$TAG.log" | cut -c1-300
