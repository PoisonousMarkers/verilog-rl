"""Find held-out problems that have a functional twin in the training pool.

The dataset build removes exact and near-duplicate reference code (token 6-gram Jaccard >= 0.8), but the sources
ask about the same circuit several times with different wording and slightly different code (for example the same
standard cell with and without supply nets). Such a pair has different text and passes the near-duplicate filter,
yet it is the same problem. A held-out problem with a twin in training is not unseen.

A twin is a training problem with the same port names, directions and widths whose reference passes the
equivalence check against the held-out reference (vrl.equiv; "proven", or "bounded" for designs with registers
where induction does not close). Each twin is tagged with where it was used: "sft" (its solution was SFT training
text) or "rl" (GRPO saw the spec and got rewards, never the solution).

    python -m scripts.val_twins            # CPU only, a few minutes; needs Yosys

Writes results/val_twins.json: per set (val_rl, val_area) the counts, the twins, and `clean_names`, the problems
with no twin, named the way scripts.eval_model names them, for scripts.bootstrap_ci --subset.
"""
import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.check_data import rl_ref_as_top
from scripts.split_data import assign
from vrl.equiv import check_equiv

_PORT = re.compile(r"^\s*-\s*(input|output)\s+(\S+)(?:\s*\((\d+) bits\))?", re.M)


def iface_key(spec: str) -> str:
    """Ports from the interface list every spec starts with (dataset/problem.py writes it from Yosys)."""
    return json.dumps(sorted(_PORT.findall(spec)))


def load(path) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()]


def find_twins(targets: list[dict], pool: list[dict], side: dict, workers: int = 4, timeout: int = 10) -> dict:
    """{target id: [[twin id, side, check result], ...]} for targets with at least one twin in pool."""
    by = defaultdict(list)
    for r in pool:
        by[iface_key(r["spec"])].append(r)
    jobs = [(t, c) for t in targets for c in by.get(iface_key(t["spec"]), []) if c["id"] != t["id"]]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda tc: check_equiv(rl_ref_as_top(tc[1]["ref"]), tc[0]["ref"], timeout=timeout), jobs))
    out = defaultdict(list)
    for (t, c), r in zip(jobs, res):
        if r["equivalent"]:
            out[t["id"]].append([c["id"], side[c["id"]], r["result"]])
    return dict(out)


def report(targets: list[dict], names: list[str], twins: dict) -> dict:
    has = lambda s: sum(any(x[1] == s for x in v) for v in twins.values())  # noqa: E731
    return {"problems": len(targets), "with_twin": len(twins), "twin_in_sft": has("sft"), "twin_in_rl": has("rl"),
            "clean": len(targets) - len(twins),
            "clean_names": [n for n, t in zip(names, targets) if t["id"] not in twins],
            "twins": {n: {"id": t["id"], "twins": twins[t["id"]]} for n, t in zip(names, targets) if t["id"] in twins}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train_rl.jsonl")
    ap.add_argument("--val", default="data/val_rl.jsonl")
    ap.add_argument("--area-report", default="results/data_area.json", help="lists the val_area problem ids")
    ap.add_argument("--easy-rl-share", type=float, default=0.2, help="as scripts/split_data.py")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/val_twins.json")
    a = ap.parse_args()

    train, val = load(a.train), load(a.val)
    area_ids = set(json.loads(Path(a.area_report).read_text())["val_area_ids"]) if Path(a.area_report).exists() else set()
    pool = [r for r in train if r["id"] not in area_ids]
    side = {r["id"]: assign(r, a.easy_rl_share) for r in pool}
    val_area = sorted((r for r in train if r["id"] in area_ids), key=lambda r: r["ref_size"])
    out = {"note": "see scripts/val_twins.py",
           # eval_model names JSONL problems row<i> unless the row has a name; val_area rows are named by id
           "val_rl": report(val, [f"row{i}" for i in range(len(val))], find_twins(val, pool, side, a.workers)),
           "val_area": report(val_area, [r["id"] for r in val_area], find_twins(val_area, pool, side, a.workers))}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for k in ("val_rl", "val_area"):
        print(k, {x: out[k][x] for x in ("problems", "with_twin", "twin_in_sft", "twin_in_rl", "clean")})


if __name__ == "__main__":
    main()
