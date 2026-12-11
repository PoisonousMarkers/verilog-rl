#!/usr/bin/env bash
# Runs scripts/run_training.sh (the same path the login autostart uses) while logging whole-card VRAM every 2 s.
# Usage: bash setup/smoke_watch.sh [label]
cd "$(dirname "$0")/.."
mkdir -p logs
LABEL="${1:-smoke}"
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)"; sleep 2; done ) > "logs/vram-$LABEL.txt" &
VP=$!
bash scripts/run_training.sh
code=$?
kill "$VP"
echo "EXIT=$code"
echo "PEAK_VRAM_MiB=$(awk '{gsub(",","",$2); print $2}' "logs/vram-$LABEL.txt" | sort -n | tail -1)"
