"""Area stage v4 data, "known-shrinkable" variant.

The bloated-input curriculum (scripts/make_bloat_data.py) found almost no bloated designs: under Yosys + ABC, 84%
of the correctness model's passing designs synthesize to exactly the reference size, ~3% bigger and ~10% smaller.
So the references themselves are the bloated designs, on the problems where some sample is proven smaller.

Training rows (data/train_rl.shrink.jsonl), all in the optimization format with input_code/input_size:
  - "shrinkable": reference-input rows for problems where an rl-500 sample (results/bloatgen-train) is proven
    smaller than the reference (data/smaller_pool.train.jsonl), with target_size = the smallest proven size
  - "bloat": the bloated-input rows from data/train_rl.bloatmix.jsonl
  - "ref": ordinary reference-input rows, ~40% of the mix
Eval rows (data/val_area.shrink.jsonl): val_area.opt problems where an rl-500 or SFT sample (n=20 evals) is proven
smaller than the reference, plus the val_area.bloat rows. Report: results/data_shrink.json.
"""
import json
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vrl.equiv import check_equiv


def as_top(code):
    return re.sub(r"\bmodule\s+RefModule\b", "module TopModule", code).strip()


def ref_row(r, kind, target=None):
    name = r.get("name") or r["id"]
    return {**r, "name": name, "input_kind": kind, "input_code": as_top(r["ref"]), "input_size": r["ref_size"],
            **({"target_size": target} if target else {})}


def proven_smaller(tags, rows, workers=5):
    cands = []
    for t in tags:
        for l in open(f"results/{t}.samples.jsonl"):
            s = json.loads(l)
            r = rows.get(s["name"])
            if r and s["status"] == "pass" and s.get("size") and s["size"] < r["ref_size"]:
                cands.append(s)
    with ThreadPoolExecutor(workers) as ex:
        ok = list(ex.map(lambda s: check_equiv(s["code"], rows[s["name"]]["ref"])["equivalent"], cands))
    best = defaultdict(lambda: 10 ** 9)
    for s, good in zip(cands, ok):
        if good:
            best[s["name"]] = min(best[s["name"]], s["size"])
    return dict(best)


def main():
    rng = random.Random(0)
    report = {}
    # Training
    train = {(r.get("id") or r["name"]): r for r in map(json.loads, open("data/train_rl.opt.jsonl"))}
    best = defaultdict(lambda: 10 ** 9)
    for l in open("data/smaller_pool.train.jsonl"):
        s = json.loads(l)
        best[s["name"]] = min(best[s["name"]], s["size"])
    shrink = [ref_row(train[n], "shrinkable", sz) for n, sz in best.items() if n in train]
    bloat = [r for r in map(json.loads, open("data/train_rl.bloatmix.jsonl")) if r["input_kind"] == "bloat"]
    rest = [ref_row(r, "ref") for n, r in train.items() if n not in best]
    n_ref = round((len(shrink) + len(bloat)) * 0.4 / 0.6)
    out = shrink + bloat + rng.sample(rest, n_ref)
    rng.shuffle(out)
    with open("data/train_rl.shrink.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    report["data/train_rl.shrink.jsonl"] = {"shrinkable": len(shrink), "bloat": len(bloat), "ref": n_ref, "rows": len(out)}
    # Eval
    val = {r["name"]: r for r in map(json.loads, open("data/val_area.opt.jsonl"))}
    vbest = proven_smaller(["rl-500-varea-n20", "sft-varea-n20"], val)
    vshrink = [ref_row(val[n], "shrinkable", sz) for n, sz in vbest.items()]
    vbloat = [json.loads(l) for l in open("data/val_area.bloat.jsonl")]
    with open("data/val_area.shrink.jsonl", "w") as f:
        for r in vshrink + vbloat:
            f.write(json.dumps(r) + "\n")
    report["data/val_area.shrink.jsonl"] = {"shrinkable": len(vshrink), "bloat": len(vbloat), "rows": len(vshrink) + len(vbloat)}
    Path("results/data_shrink.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
