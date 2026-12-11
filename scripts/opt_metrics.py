"""Optimization-task eval metrics (area stages v3/v4), from an eval's samples and its data file.

    python -m scripts.opt_metrics area4-100-bloat area4-100-opt rl-500-bloat-n20

For each tag, over the passing samples: copy rate (same text as the given design once comments and whitespace
are removed), mean size vs the given design and vs the reference, share smaller than the given design (raw, and
proven equivalent to the reference with vrl.equiv), and share that are proven equivalent, not copies and no
bigger than the reference. The given design is the row's input_code/input_size (val_area.bloat) or, for
reference-input rows (val_area.opt), the reference itself. Writes results/<tag>.opt.json.
"""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vrl.equiv import check_equiv
from vrl.reward import normalize_code


def rows_by_name(data: str) -> dict:
    rows = [json.loads(l) for l in open(data) if l.strip()]
    out = {}
    for i, r in enumerate(rows):
        r.setdefault("input_code", re.sub(r"\bmodule\s+RefModule\b", "module TopModule", r["ref"]))
        r.setdefault("input_size", r["ref_size"])
        out[r.get("name") or f"row{i}"] = r
    return out


def metrics(tag: str, workers: int = 6) -> dict:
    summ = json.loads(Path(f"results/{tag}.summary.json").read_text())
    rows = rows_by_name(summ["data"])
    samples = [json.loads(l) for l in open(f"results/{tag}.samples.jsonl")]
    passing = [s for s in samples if s["status"] == "pass" and s["name"] in rows]
    for s in passing:
        s["copy"] = normalize_code(s["code"]) == normalize_code(rows[s["name"]]["input_code"])
    sized = [s for s in passing if s.get("size") is not None and rows[s["name"]]["input_size"]]
    smaller = [s for s in sized if not s["copy"] and s["size"] < rows[s["name"]]["input_size"]]
    with ThreadPoolExecutor(workers) as ex:
        proven = list(ex.map(lambda s: check_equiv(s["code"], rows[s["name"]]["ref"])["equivalent"], smaller))
    verified = [s for s, ok in zip(smaller, proven) if ok]
    at_ref = [s for s in verified if s["size"] <= rows[s["name"]]["ref_size"]]
    n = len(passing)
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    out = {"tag": tag, "data": summ["data"], "samples": len(samples), "pass@1": summ["pass@1"], "passing": n,
           "copy_rate": round(sum(s["copy"] for s in passing) / n, 4) if n else None,
           "size_vs_input_mean": mean([s["size"] / rows[s["name"]]["input_size"] for s in sized]),
           "size_vs_ref_mean": mean([s["size"] / rows[s["name"]]["ref_size"] for s in sized if rows[s["name"]]["ref_size"]]),
           "smaller_than_input_raw": round(len(smaller) / n, 4) if n else None,
           "smaller_than_input_verified": round(len(verified) / n, 4) if n else None,
           "reached_ref_size_verified": round(len(at_ref) / n, 4) if n else None,
           "smaller_unproven": len(smaller) - len(verified)}
    Path(f"results/{tag}.opt.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    for t in a.tags:
        print(json.dumps(metrics(t, a.workers)))


if __name__ == "__main__":
    main()
