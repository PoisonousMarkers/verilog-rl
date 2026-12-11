"""Split the checked data so SFT and RL never see the same problem.

The dataset thread ships the same 8k problems twice (train_sft = spec+code, train_rl = spec+test+ref).
If SFT trains on a problem's reference, RL on that problem is mostly memorised: every sample in a GRPO group
passes, the advantage is zero and the step teaches nothing. So:

  RL  gets every medium and hard problem plus a fixed share of easy ones (where the base model still fails
      often enough for the reward to vary),
  SFT gets the remaining easy problems (it mainly has to teach format and syntax: half the base model's
      samples don't compile).

Assignment is deterministic (hash of the row id), so reruns give the same split.

    python -m scripts.split_data --rl data/train_rl.clean.jsonl --sft data/train_sft.clean.jsonl
"""
import argparse
import hashlib
import json
from collections import Counter


def bucket(key: str) -> float:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def assign(row: dict, easy_rl_share: float) -> str:
    if row.get("difficulty", "medium") != "easy":
        return "rl"
    return "rl" if bucket(str(row.get("id") or row["spec"])) < easy_rl_share else "sft"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rl", default="data/train_rl.clean.jsonl")
    ap.add_argument("--sft", default="data/train_sft.clean.jsonl")
    ap.add_argument("--rl-out", default="data/train_rl.split.jsonl")
    ap.add_argument("--sft-out", default="data/train_sft.split.jsonl")
    ap.add_argument("--easy-rl-share", type=float, default=0.2)
    a = ap.parse_args()

    rl_rows = [json.loads(l) for l in open(a.rl) if l.strip()]
    side = {}
    for r in rl_rows:
        side[r["spec"]] = assign(r, a.easy_rl_share)
    rl_keep = [r for r in rl_rows if side[r["spec"]] == "rl"]
    # SFT rows have no difficulty: use the RL row with the same spec; unknown specs stay in SFT.
    sft_keep = [r for r in (json.loads(l) for l in open(a.sft) if l.strip()) if side.get(r["spec"], "sft") == "sft"]

    rl_specs = {r["spec"] for r in rl_keep}
    assert not rl_specs & {r["spec"] for r in sft_keep}, "SFT and RL overlap"
    for path, rows in ((a.rl_out, rl_keep), (a.sft_out, sft_keep)):
        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(json.dumps({"rl": len(rl_keep), "rl_by_difficulty": Counter(r.get("difficulty") for r in rl_keep),
                      "sft": len(sft_keep)}))


if __name__ == "__main__":
    main()
