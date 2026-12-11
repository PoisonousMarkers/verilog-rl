"""Collect every results/*.summary.json into one table for the README and the pass-vs-area chart.

    python -m scripts.collect_results

Writes results/all_results.csv (one row per eval) and results/pass_vs_luts.csv (VerilogEval runs only:
tag, pass@1, pass@5, median and mean size vs reference) for plotting.
"""
import csv
import json
import re
from pathlib import Path


def step_of(tag: str) -> int:
    m = re.search(r"-(\d+)(?:-val)?$", tag)
    return int(m.group(1)) if m else -1


def main():
    rows = []
    for f in sorted(Path("results").glob("*.summary.json")):
        s = json.loads(f.read_text())
        pk = next((k for k in s if k.startswith("pass@") and k != "pass@1"), None)
        rows.append({
            "tag": s["tag"], "data": s.get("data", "VerilogEval-v2 spec-to-rtl"), "model": s["model"],
            "lora": s.get("lora"), "step": step_of(s["tag"]), "problems": s["problems"], "n": s["n"],
            "pass@1": s["pass@1"], "pass@k": s.get(pk), "k": pk,
            "compile_error_frac": round(s["status_counts"].get("compile_error", 0) / max(1, s["problems"] * s["n"]), 4),
            "size_ratio_median": s.get("size_ratio_median"), "size_ratio_mean": s.get("size_ratio_mean"),
        })
    if not rows:
        print("no results yet"); return
    with open("results/all_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    ve = [r for r in rows if r["data"].startswith("VerilogEval")]
    with open("results/pass_vs_luts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "step", "pass@1", "pass@5", "size_ratio_median", "size_ratio_mean"])
        for r in sorted(ve, key=lambda r: (r["tag"].split("-")[0], r["step"])):
            w.writerow([r["tag"], r["step"], r["pass@1"], r["pass@k"], r["size_ratio_median"], r["size_ratio_mean"]])
    print(f"{len(rows)} evals -> results/all_results.csv, {len(ve)} VerilogEval rows -> results/pass_vs_luts.csv")


if __name__ == "__main__":
    main()
