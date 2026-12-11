#!/usr/bin/env bash
# Runs the training queue in train.env (JOBS="sft grpo ..."), one job file per stage in jobs/<name>.env.
# Called at every Windows login by the scheduled task, and by windows/resume_training.ps1.
# Safe to call repeatedly: a lock stops double starts. Lowest CPU/IO priority so the desktop stays usable.
#
# For each job in order:
#   DONE + post-step done  -> skip to the next job
#   DATA set but missing   -> stop quietly (waiting for the dataset); the next login tries again
#   otherwise              -> start/resume the trainer. If it stopped for a periodic eval (EVAL_DUE), run
#                             EVAL_CMD on that checkpoint and resume; if it was paused (SIGTERM), stop.
#   finished               -> run POST_CMD once (eval, merge, ...), mark POST_DONE, go to the next job.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; source train.env; set +a   # export, so env settings like UNSLOTH_VLLM_STANDBY reach Python
mkdir -p logs runs
exec > >(tee -a logs/queue.log) 2>&1   # keep a record of what the login and poll tasks did
echo "== $(date "+%F %T") run_training.sh ${1:-}"
exec 9>"runs/.lock"
if ! flock -n 9; then echo "training already running"; exit 0; fi
# windows/pause_training.ps1 leaves runs/PAUSED; the login task and resume_training.ps1 pass "resume" to clear it.
if [ "${1:-}" = "resume" ]; then rm -f runs/PAUSED; fi
if [ -f runs/PAUSED ]; then echo "paused (runs/PAUSED); run windows/resume_training.ps1 to continue"; exit 0; fi
bash scripts/prepare_data.sh   # pull new data and gate it (VerilogEval overlap, testbench pass)
source .venv/bin/activate

gpu_ok() {  # gpu_ok <fraction of the card> <extra MiB>: is enough VRAM free right now (e.g. no game running)?
  local free total need try
  # Check for up to 2 minutes: right after a trainer exits, the driver takes a moment to release its memory.
  for try in 1 2 3 4 5 6 7 8; do
    read -r free total < <(nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits | tr -d ',')
    need=$(awk -v f="$1" -v t="$total" -v m="$2" 'BEGIN{printf "%d", f*t+m}')
    [ "$free" -ge "$need" ] && return 0
    sleep 15
  done
  echo "[$RUN] GPU busy: $free MiB free, need $need MiB; trying again at the next poll (30 min)"; return 1
}

run_eval_due() {  # evaluate the checkpoint named in EVAL_DUE (also after an eval that was interrupted)
  local dir="$1" step; step=$(cat "$dir/EVAL_DUE")
  if [ -n "${EVAL_CMD:-}" ]; then
    gpu_ok 0.6 256 || return 30
    echo "[$RUN] periodic eval at step $step"
    if ! STEP="$step" CKPT="$dir/checkpoint-$step" nice -n 19 bash -c "$EVAL_CMD" >>"logs/$RUN-evals.log" 2>&1; then
      [ -f runs/PAUSED ] && return 20
      echo "[$RUN] eval at step $step failed, see logs/$RUN-evals.log"
    fi
  fi
  rm -f "$dir/EVAL_DUE"
}

run_job() {  # runs inside a subshell with the job's variables
  local job="$1"
  set -a; source "jobs/$job.env"; set +a
  local dir="runs/$RUN"
  mkdir -p "$dir"
  if [ -f "$dir/DONE" ] && { [ -z "${POST_CMD:-}" ] || [ -f "$dir/POST_DONE" ]; }; then
    echo "[$job] $RUN already finished"; return 0
  fi
  if [ -n "${DATA:-}" ] && [ ! -f "$DATA" ]; then
    echo "[$job] waiting for $DATA (not there yet); nothing to do"; return 10
  fi
  while [ ! -f "$dir/DONE" ]; do
    if [ -f "$dir/EVAL_DUE" ]; then run_eval_due "$dir" || return 20; fi
    [ -f runs/PAUSED ] && return 20
    gpu_ok "$GPU_MEM" 512 || return 30   # leave the GPU alone while something else (a game) is using it
    local log="logs/$RUN-$(date +%Y%m%d-%H%M%S).log"
    echo "[$job] starting/resuming $RUN ($TRAINER), log: $log"
    set +e
    nice -n 19 ionice -c 3 python -m "scripts.${TRAINER}_train" --model "$MODEL" --output-dir "$dir" \
      ${DATA:+--data "$DATA"} --gpu-mem "$GPU_MEM" --reward-workers "$REWARD_WORKERS" $EXTRA_ARGS >"$log" 2>&1
    local code=$?
    set -e
    echo "exit code $code" >>"$log"
    if [ -d "$dir/final_adapter" ]; then touch "$dir/DONE"; break; fi
    if [ $code -ne 0 ]; then echo "[$job] trainer failed (exit $code), see $log"; return 1; fi
    if [ -f "$dir/EVAL_DUE" ] && [ ! -f runs/PAUSED ]; then continue; fi  # eval runs at the loop top
    echo "[$job] paused (checkpoint saved); resumes at next login or windows/resume_training.ps1"
    return 20
  done
  if [ -n "${POST_CMD:-}" ] && [ ! -f "$dir/POST_DONE" ]; then
    gpu_ok 0.6 256 || return 30
    echo "[$job] post-step: $POST_CMD"
    if nice -n 19 bash -c "$POST_CMD" >>"logs/$RUN-post.log" 2>&1; then touch "$dir/POST_DONE"
    elif [ -f runs/PAUSED ]; then return 20
    else echo "[$job] post-step failed, see logs/$RUN-post.log"; return 1; fi
  fi
  return 0
}

for job in ${JOBS:-}; do
  set +e; ( run_job "$job" ); rc=$?; set -e
  [ $rc -eq 0 ] || exit 0   # waiting for data, paused or failed: stop the queue here
done
echo "queue finished: ${JOBS:-<empty>}"
