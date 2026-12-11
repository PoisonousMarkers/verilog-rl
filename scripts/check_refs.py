"""Sanity check: run every reference solution through the harness as if a model had written it.
Expect ~100% pass. Also records the reference design size (LUTs+FFs) used by the area reward.

    python -m scripts.check_refs --verilog-eval ~/verilog-eval --out data/ref_stats.jsonl
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from vrl.dataset import load_verilogeval, ref_as_top
from vrl.sim import simulate
from vrl.synth import synthesize


def run(p):
    code = ref_as_top(p)
    sim = simulate(code, p.test, p.ref)
    syn = synthesize(code)
    return {"name": p.name, "status": sim.status, "log": "" if sim.passed else sim.log[-500:],
            "synth": syn.to_dict() if syn else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verilog-eval", required=True)
    ap.add_argument("--out", default="data/ref_stats.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    probs = load_verilogeval(a.verilog_eval)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run, probs))
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    passed = sum(r["status"] == "pass" for r in rows)
    synthed = sum(r["synth"] is not None for r in rows)
    print(f"reference pass: {passed}/{len(rows)}   synthesized: {synthed}/{len(rows)}")
    for r in rows:
        if r["status"] != "pass":
            print(f"  {r['name']}: {r['status']}  {r['log'][-200:]!r}")


if __name__ == "__main__":
    main()
