"""Equivalence-checked "% smaller" for an eval: of the passing samples that synthesize smaller than the reference,
how many pass the equivalence check against it (vrl.equiv)? A testbench may not exercise everything, so raw
"% smaller" can count designs that dropped untested logic. "verified" counts full proofs plus, for designs with
registers, bounded checks (20 cycles) that induction could not close; the two are reported separately.

    python -m scripts.verify_smaller area3-100-opt rl-500-opt-n20

Writes results/<tag>.equiv.json: passing samples, raw smaller, verified smaller, and the check results.
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vrl.equiv import check_equiv


def refs_for(data: str) -> dict:
    rows = [json.loads(l) for l in open(data) if l.strip()]
    return {(r.get("name") or f"row{i}"): r for i, r in enumerate(rows)}


def verify(tag: str, workers: int = 6) -> dict:
    summ = json.loads(Path(f"results/{tag}.summary.json").read_text())
    refs = refs_for(summ["data"])
    samples = [json.loads(l) for l in open(f"results/{tag}.samples.jsonl")]
    passing = [s for s in samples if s["status"] == "pass" and s.get("size") is not None and s["name"] in refs]
    smaller = [s for s in passing if s["size"] < int(refs[s["name"]].get("ref_size") or 0)]
    with ThreadPoolExecutor(workers) as ex:
        checks = list(ex.map(lambda s: check_equiv(s["code"], refs[s["name"]]["ref"]), smaller))
    verified = sum(c["equivalent"] for c in checks)
    # "proven" is a formal proof; "bounded" (designs with registers) only says no difference in the first 20 cycles.
    full = sum(c["result"] == "proven" for c in checks)
    out = {"tag": tag, "passing": len(passing), "smaller_raw": len(smaller), "smaller_verified": verified,
           "smaller_full_proof": full, "smaller_bounded_only": verified - full,
           "frac_smaller_raw": round(len(smaller) / len(passing), 4) if passing else None,
           "frac_smaller_verified": round(verified / len(passing), 4) if passing else None,
           "checks": dict(Counter(c["result"] for c in checks))}
    Path(f"results/{tag}.equiv.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    for t in a.tags:
        print(json.dumps(verify(t, a.workers)))


if __name__ == "__main__":
    main()
