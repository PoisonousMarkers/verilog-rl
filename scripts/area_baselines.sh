#!/usr/bin/env bash
# Size baselines on the held-out size set (data/val_area.jsonl, n=20) for comparing area stage v2:
# the SFT model, the correctness model (GRPO step 500, merged) and area stage v1's final adapter.
# Each eval runs only if its summary is missing, so this is cheap to call again (e.g. from every periodic eval).
set -e
cd "$(dirname "$0")/.."
ev() {  # ev <tag> <eval_model args...>
  local tag="$1"; shift
  [ -f "results/$tag.summary.json" ] || python -m scripts.eval_model --data data/val_area.jsonl --n 20 --tag "$tag" "$@"
}
ev sft-varea-n20 --model runs/sft/merged
ev rl-500-varea-n20 --model runs/grpo/merged-best
if [ -d runs/grpo-area/final_adapter ]; then
  ev area-final-varea-n20 --model runs/grpo/merged-best --lora runs/grpo-area/final_adapter
fi
