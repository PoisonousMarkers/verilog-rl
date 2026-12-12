"""Best-of-n distillation data for the area track (expert iteration).

For each RL training problem with at least one passing sample from the current model, the target is the
smallest passing sample that is proven equivalent to the reference when it is smaller than the reference
(vrl.equiv), else the smallest passing sample at or above the reference size. The reference text itself is never
a target, so the model learns from its own distribution. val_area and val_rl problems are never used.

    python -m scripts.make_distill_data gen --round 1     -> data/distill_gen_r1.rest.jsonl (spec-to-RTL rows for
                                                            the RL-split problems outside the opt-train set)
    python -m scripts.make_distill_data build --round 1 --samples bloatgen-train,distill-r1-rest
                                                          -> data/distill_smallest.jsonl (spec, code, ...)
Report: results/data_distill_r<round>.json.
"""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vrl.equiv import check_equiv


def held_out() -> set:
    names = set()
    for f in ("data/val_area.jsonl", "data/val_rl.clean.jsonl"):
        for i, l in enumerate(open(f)):
            r = json.loads(l)
            names.update(x for x in (r.get("id"), r.get("name")) if x)
    return names


def train_rows() -> dict:
    skip = held_out()
    return {r["id"]: r for r in map(json.loads, open("data/train_rl.split.jsonl")) if r["id"] not in skip}


def spec_rows(rows) -> list[dict]:
    return [{"name": n, "spec": r["spec"], "test": r["test"], "ref": r["ref"], "ref_size": r.get("ref_size") or 0}
            for n, r in rows.items()]


def gen(a):
    rows = train_rows()
    opt = {json.loads(l)["id"] for l in open("data/train_rl.opt.jsonl")}
    rest = {n: r for n, r in rows.items() if n not in opt} if a.round == 1 else rows
    out = f"data/distill_gen_r{a.round}.{'rest' if a.round == 1 else 'all'}.jsonl"
    with open(out, "w") as f:
        for r in spec_rows(rest):
            f.write(json.dumps(r) + "\n")
    print(f"[distill] {out}: {len(rest)} problems")


def build(a):
    rows = train_rows()
    by = defaultdict(list)
    for tag in a.samples.split(","):
        for l in open(f"results/{tag}.samples.jsonl"):
            s = json.loads(l)
            if s["name"] in rows and s["status"] == "pass" and s.get("size") is not None:
                by[s["name"]].append(s)
    smaller = [(n, s) for n, ss in by.items() for s in ss if rows[n].get("ref_size") and s["size"] < rows[n]["ref_size"]]
    with ThreadPoolExecutor(a.workers) as ex:
        proven = list(ex.map(lambda t: check_equiv(t[1]["code"], rows[t[0]]["ref"])["equivalent"], smaller))
    ok = {(n, id(s)) for (n, s), p in zip(smaller, proven) if p}
    out, beats, at, above = [], 0, 0, 0
    for n, ss in by.items():
        ref = rows[n].get("ref_size") or 0
        good = [s for s in ss if (n, id(s)) in ok]
        if good:
            t = min(good, key=lambda s: (s["size"], len(s["code"])))
            beats += 1
        else:
            pool = [s for s in ss if not ref or s["size"] >= ref]  # smaller-but-unproven samples are never targets
            if not pool:
                continue
            t = min(pool, key=lambda s: (s["size"], len(s["code"])))
            at += t["size"] == ref
            above += t["size"] > ref
        out.append({"id": n, "spec": rows[n]["spec"], "code": t["code"].strip(), "size": t["size"], "ref_size": ref})
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    rep = {"round": a.round, "samples_from": a.samples, "train_problems": len(rows), "problems_with_pass": len(by),
           "rows": len(out), "smaller_candidates": len(smaller), "smaller_proven": sum(proven),
           "target_beats_ref": beats, "target_at_ref": at, "target_above_ref": above,
           "share_beats_ref": round(beats / len(out), 4) if out else None}
    Path(f"results/data_distill_r{a.round}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["gen", "build"])
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--samples", default="bloatgen-train,distill-r1-rest")
    ap.add_argument("--out", default="data/distill_smallest.jsonl")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    gen(a) if a.step == "gen" else build(a)


if __name__ == "__main__":
    main()
