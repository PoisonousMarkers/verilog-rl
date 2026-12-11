#!/usr/bin/env bash
# Training queue status (windows/status.ps1 calls this): per-job state, live step stats, last log lines, GPU.
cd "$(dirname "$0")/.."
source train.env
[ -f runs/PAUSED ] && echo "queue: PAUSED (windows/resume_training.ps1 to continue)"
if pgrep -f 'scripts[.](grpo|sft)_train' >/dev/null; then echo "trainer: running"
elif pgrep -f 'scripts[.](eval_model|promote_best)' >/dev/null; then echo "trainer: stopped, evaluation running"
else echo "trainer: stopped"; fi
for job in $JOBS; do
  ( source "jobs/$job.env"; d="runs/$RUN"
    if [ -f "$d/DONE" ]; then s="done$( [ -f "$d/POST_DONE" ] && echo ', evaluated')"
    elif [ -n "${DATA:-}" ] && [ ! -f "$DATA" ]; then s="waiting for $DATA"
    elif [ -f "$d/session_stats.json" ]; then s="in progress, step $(python3 -c "import json;print(json.load(open('$d/session_stats.json'))['global_step'])")"
    else s="not started"; fi
    echo "  $job ($TRAINER -> $d): $s" )
done
latest=$(ls -t runs/*/session_stats.json 2>/dev/null | head -1)
[ -n "$latest" ] && { echo "latest stats ($latest):"; python3 - "$latest" <<'PY'
import json, sys
s = json.load(open(sys.argv[1])); l = s.get("last_log") or {}
print(f"  step {s['global_step']}, {s['steps_per_hour']} steps/h, peak VRAM {s['peak_vram_gb_reserved']} GB, "
      f"reward {l.get('reward', '-')}, loss {l.get('loss', '-')}")
PY
}
log=$(ls -t logs/*.log 2>/dev/null | head -1)
[ -n "$log" ] && { echo "last log lines ($log):"; tail -n 3 "$log" | cut -c1-200; }
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
