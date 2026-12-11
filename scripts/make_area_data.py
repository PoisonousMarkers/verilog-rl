"""Build the area-stage data: RL problems whose reference design is big enough to optimize.

Most RL problems are tiny, and GRPO advantages are relative within a group of samples, so the size term only
carries signal when samples of one problem differ in size. Keeping problems with ref_size >= --min-ref
(LUTs + FFs) gives the area reward something to work with.

The validation sets have few such problems (18 of 97 in val_rl, 30 of 152 in VerilogEval), too few to measure
size, so --holdout of them become a held-out size set, data/val_area.jsonl, and are removed from the area
training file. The pick is deterministic (sha1 of the row id) and stratified by ref_size quartile.

Note: these rows come from the RL split, so the correctness stage (grpo) and area stage v1 (grpo-area) trained
on them; only area stage v2 (grpo-area2) and later never see them. Compare area v2 against the correctness
model, which saw them too.

    python -m scripts.make_area_data   # data/train_rl.split.jsonl -> data/train_rl.area.jsonl + data/val_area.jsonl
"""
import argparse
import hashlib
import json
from pathlib import Path


def h(row) -> str:
    return hashlib.sha1(str(row.get("id") or row["spec"]).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/train_rl.split.jsonl")
    ap.add_argument("--out", default="data/train_rl.area.jsonl")
    ap.add_argument("--val-out", default="data/val_area.jsonl")
    ap.add_argument("--min-ref", type=int, default=16)
    ap.add_argument("--min-rows", type=int, default=600, help="if fewer rows pass, lower the threshold to --fallback")
    ap.add_argument("--fallback", type=int, default=10)
    ap.add_argument("--holdout", type=int, default=200)
    ap.add_argument("--strata", type=int, default=4)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.src) if l.strip()]
    keep = [r for r in rows if (r.get("ref_size") or 0) >= a.min_ref]
    used = a.min_ref
    if len(keep) < a.min_rows + a.holdout:
        used = a.fallback
        keep = [r for r in rows if (r.get("ref_size") or 0) >= used]

    # Held-out size set: split the rows into ref_size quantile bins, take the same share of each by id hash.
    by_size = sorted(keep, key=lambda r: (r["ref_size"], h(r)))
    bins = [by_size[i * len(by_size) // a.strata:(i + 1) * len(by_size) // a.strata] for i in range(a.strata)]
    held = []
    for i, b in enumerate(bins):
        quota = a.holdout // a.strata + (1 if i < a.holdout % a.strata else 0)
        held += sorted(b, key=h)[:quota]
    held_ids = {h(r) for r in held}
    train = [r for r in keep if h(r) not in held_ids]

    with open(a.out, "w") as f:
        for r in train:
            f.write(json.dumps(r) + "\n")
    with open(a.val_out, "w") as f:
        for r in sorted(held, key=lambda r: r["ref_size"]):
            f.write(json.dumps({"name": r.get("id"), **r}) + "\n")
    sizes = sorted(r["ref_size"] for r in held)
    report = {"src": a.src, "min_ref": used, "area_rows": len(keep), "train_rows": len(train),
              "val_area_rows": len(held),
              "val_area_ref_size": {"min": sizes[0], "median": sizes[len(sizes) // 2], "max": sizes[-1]},
              "bins_ref_size": [[b[0]["ref_size"], b[-1]["ref_size"]] for b in bins],
              "val_area_ids": sorted(r.get("id") for r in held)}
    Path("results").mkdir(exist_ok=True)
    Path("results/data_area.json").write_text(json.dumps(report, indent=2))
    print(f"[data] area set: {len(keep)}/{len(rows)} problems with ref_size >= {used}; "
          f"{len(held)} held out -> {a.val_out}, {len(train)} -> {a.out}")


if __name__ == "__main__":
    main()
