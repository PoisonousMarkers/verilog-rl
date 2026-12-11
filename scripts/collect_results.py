"""Collect every results/*.summary.json into one table for the README and the pass-vs-area chart.

    python -m scripts.collect_results

Writes results/all_results.csv (one row per eval) and results/pass_vs_luts.csv (VerilogEval and validation runs:
tag, pass@1, pass@k, size vs reference on all problems, and on problems whose reference has >= 16 LUTs+FFs:
median and mean ratio and the fraction of passing designs smaller than the reference; see scripts/size_stats.py).
"""
import csv
import json
import re
from pathlib import Path

from scripts.size_stats import MIN_REF, size_stats


def step_of(tag: str) -> int:
    m = re.search(r"-(\d+)(?:-val|-varea|-opt|-bloat)?(?:-n\d+)?$", tag)
    return int(m.group(1)) if m else -1


def main():
    rows = []
    for f in sorted(Path("results").glob("*.summary.json")):
        s = json.loads(f.read_text())
        pk = next((k for k in s if k.startswith("pass@") and k != "pass@1"), None)
        big = size_stats(s["tag"]) or {}
        ef = Path("results") / f"{s['tag']}.equiv.json"
        eq = json.loads(ef.read_text()) if ef.exists() else {}
        rows.append({
            "tag": s["tag"], "data": s.get("data", "VerilogEval-v2 spec-to-rtl"), "model": s["model"],
            "lora": s.get("lora"), "step": step_of(s["tag"]), "problems": s["problems"], "n": s["n"],
            "pass@1": s["pass@1"], "pass@k": s.get(pk), "k": pk,
            "compile_error_frac": round(s["status_counts"].get("compile_error", 0) / max(1, s["problems"] * s["n"]), 4),
            "size_ratio_median": s.get("size_ratio_median"), "size_ratio_mean": s.get("size_ratio_mean"),
            "big_problems": big.get(f"big_problems(ref>={MIN_REF})"), "big_pass_samples": big.get("big_pass_samples"),
            "big_size_ratio_median": big.get("big_size_ratio_median"),
            "big_size_ratio_mean": big.get("big_size_ratio_mean"), "big_frac_smaller": big.get("big_frac_smaller"),
            # Optimizer evals: share of passing designs smaller than the reference, raw and proven equivalent
            # (scripts/verify_smaller.py).
            "frac_smaller_raw": eq.get("frac_smaller_raw"), "frac_smaller_verified": eq.get("frac_smaller_verified"),
        })
    if not rows:
        print("no results yet"); return
    with open("results/all_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    cols = ["tag", "set", "step", "n", "pass@1", "pass@k", "size_ratio_median", "size_ratio_mean",
            "big_pass_samples", "big_size_ratio_median", "big_size_ratio_mean", "big_frac_smaller",
            "frac_smaller_raw", "frac_smaller_verified"]
    keep = [r for r in rows if r["data"].startswith("VerilogEval") or "val" in r["data"]]
    with open("results/pass_vs_luts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in sorted(keep, key=lambda r: (not r["data"].startswith("VerilogEval"), r["tag"].split("-")[0], r["step"], r["n"])):
            r = dict(r, set="VerilogEval" if r["data"].startswith("VerilogEval") else Path(r["data"]).name.split(".")[0])
            w.writerow([r[c] for c in cols])
    print(f"{len(rows)} evals -> results/all_results.csv, {len(keep)} rows -> results/pass_vs_luts.csv "
          f"(big = reference >= {MIN_REF} LUTs+FFs)")


if __name__ == "__main__":
    main()
