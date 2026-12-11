#!/usr/bin/env bash
# Starts (or resumes) the job in train.env. Safe to call repeatedly: a lock stops double starts.
# Runs at lowest CPU priority so the desktop stays responsive.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source train.env; set +a   # export, so env settings like UNSLOTH_VLLM_STANDBY reach Python
mkdir -p logs runs
exec 9>"runs/.lock"
if ! flock -n 9; then echo "training already running"; exit 0; fi
if [ -f "runs/$RUN/DONE" ]; then echo "run $RUN already finished; edit train.env to start another"; exit 0; fi
source .venv/bin/activate
LOG="logs/$RUN-$(date +%Y%m%d-%H%M%S).log"
echo "starting $RUN, log: $LOG"
set +e
nice -n 19 ionice -c 3 python -m scripts.grpo_train --model "$MODEL" --output-dir "runs/$RUN" \
  --gpu-mem "$GPU_MEM" --reward-workers "$REWARD_WORKERS" $EXTRA_ARGS >"$LOG" 2>&1
code=$?
set -e
if [ -d "runs/$RUN/final_adapter" ]; then touch "runs/$RUN/DONE"; fi
echo "exit code $code" >>"$LOG"
