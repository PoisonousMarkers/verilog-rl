#!/usr/bin/env bash
# One-line training status: checkpoints, error count, running/stopped, last step seen.
cd ~/verilog-rl
L=$(ls -t logs/${1:-smoke}-*.log 2>/dev/null | head -1)
c=$(ls -d runs/${1:-smoke}/checkpoint-* 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')
e=$(grep -cE "Traceback|CUDA out of memory|Killed" "$L" 2>/dev/null || echo 0)
r=$(pgrep -f scripts.grpo_train >/dev/null && echo run || echo stopped)
st=$(grep -aoE "[0-9]+/[0-9]+ \[" "$L" 2>/dev/null | tail -1)
echo "ckpts=[$c] errs=$e $r step=$st"
