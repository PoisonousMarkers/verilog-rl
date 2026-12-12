#!/usr/bin/env bash
# Called by scripts/run_training.sh before the queue: pull new data from GitHub (fast-forward only, best effort),
# then run the data gate on any raw file whose checked copy is missing or older:
#   data/train_sft.jsonl -> data/train_sft.clean.jsonl (sft)
#   data/train_rl.jsonl  -> data/train_rl.clean.jsonl  (rl)
#   data/val_rl.jsonl    -> data/val_rl.clean.jsonl    (rl)
# Reports land in results/data_check_<name>.json.
cd "$(dirname "$0")/.."
# runs/NO_PULL holds the pull (e.g. while a manual run must not see new code on main).
if [ -d .git ] && [ ! -f runs/NO_PULL ]; then
  timeout 60 git pull --ff-only -q 2>&1 | head -3 || true
fi
source .venv/bin/activate
for spec in "train_sft:sft" "train_rl:rl" "val_rl:rl"; do
  name=${spec%%:*}; kind=${spec##*:}
  raw="data/$name.jsonl"; clean="data/$name.clean.jsonl"
  [ -f "$raw" ] || continue
  if [ ! -f "$clean" ] || [ "$raw" -nt "$clean" ]; then
    echo "[data] checking $raw"
    if nice -n 19 python -m scripts.check_data "$raw" --kind "$kind" --clean "$clean.tmp" >"logs/data_check_$name.log" 2>&1; then
      mv "$clean.tmp" "$clean"
      python3 -c "import json;d=json.load(open('results/data_check_$name.json'));print(f\"[data] $name: kept {d['kept']}/{d['rows']}, dropped {d['drop_reasons']}\")"
    else
      rm -f "$clean.tmp"; echo "[data] check of $raw failed, see logs/data_check_$name.log"
    fi
  fi
done
# Keep SFT and RL problems disjoint (see scripts/split_data.py).
if [ -f data/train_rl.clean.jsonl ] && [ -f data/train_sft.clean.jsonl ]; then
  if [ ! -f data/train_rl.split.jsonl ] || [ data/train_rl.clean.jsonl -nt data/train_rl.split.jsonl ] || \
     [ data/train_sft.clean.jsonl -nt data/train_sft.split.jsonl ]; then
    python -m scripts.split_data && echo "[data] split SFT/RL problems"
  fi
fi
# Area stage v2 trains on the RL problems with bigger reference designs (see scripts/make_area_data.py).
if [ -f data/train_rl.split.jsonl ] && { [ ! -f data/train_rl.area.jsonl ] || [ ! -f data/val_area.jsonl ] || \
     [ data/train_rl.split.jsonl -nt data/train_rl.area.jsonl ]; }; then
  python -m scripts.make_area_data
fi
# Area stage v3 (optimizer task) data, built only once area stage v2 has finished without a clear size gain.
if [ -f data/train_rl.area.jsonl ] && [ ! -f data/train_rl.opt.jsonl ]; then
  python -m scripts.make_opt_data --only-if-area2-flat
fi
