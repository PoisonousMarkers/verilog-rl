"""Build the area-stage training set: RL problems whose reference design is big enough to optimize.

Most RL problems are tiny, and GRPO advantages are relative within a group of samples, so the size term only
carries signal when samples of one problem differ in size. Keeping problems with ref_size >= --min-ref
(LUTs + FFs) gives the area reward something to work with.

    python -m scripts.make_area_data            # data/train_rl.split.jsonl -> data/train_rl.area.jsonl
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/train_rl.split.jsonl")
    ap.add_argument("--out", default="data/train_rl.area.jsonl")
    ap.add_argument("--min-ref", type=int, default=16)
    ap.add_argument("--min-rows", type=int, default=600, help="if fewer rows pass, lower the threshold to --fallback")
    ap.add_argument("--fallback", type=int, default=10)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.src) if l.strip()]
    keep = [r for r in rows if (r.get("ref_size") or 0) >= a.min_ref]
    used = a.min_ref
    if len(keep) < a.min_rows:
        used = a.fallback
        keep = [r for r in rows if (r.get("ref_size") or 0) >= used]
    with open(a.out, "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    print(f"[data] area set: {len(keep)}/{len(rows)} problems with ref_size >= {used} -> {a.out}")


if __name__ == "__main__":
    main()
