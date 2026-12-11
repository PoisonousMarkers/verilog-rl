"""Design size vs reference on bigger problems, from an eval's results/<tag>.samples.jsonl.

Most problems are tiny (VerilogEval and validation medians are a handful of LUTs), where a ratio of e.g. 3/2 is
noise and there is little to optimize. This restricts the comparison to problems whose reference has at least
--min-ref LUTs+FFs and reports, over passing samples: the median and mean size ratio (lower is smaller) and the
fraction of passing designs strictly smaller than the reference.

    python -m scripts.size_stats rl-500-val area-final-val
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path
from statistics import mean, median

MIN_REF = 16


@lru_cache(maxsize=None)
def ref_sizes(data: str | None) -> dict:
    """Problem name -> reference size, named the way scripts.eval_model names problems."""
    if data and not data.startswith("VerilogEval"):
        rows = [json.loads(l) for l in open(data) if l.strip()]
        return {(r.get("name") or f"row{i}"): int(r.get("ref_size") or 0) for i, r in enumerate(rows)}
    sizes = {}
    for r in map(json.loads, open("data/ref_stats.jsonl")):
        s = r.get("synth") or {}
        if r.get("status") == "pass" and s:
            sizes[r["name"]] = int(s.get("luts") or 0) + int(s.get("ffs") or 0)
    return sizes


def size_stats(tag: str, min_ref: int = MIN_REF) -> dict | None:
    summ = Path("results") / f"{tag}.summary.json"
    samples = Path("results") / f"{tag}.samples.jsonl"
    if not (summ.exists() and samples.exists()):
        return None
    refs = ref_sizes(json.loads(summ.read_text()).get("data"))
    big = {n for n, s in refs.items() if s >= min_ref}
    ratios = []
    for r in map(json.loads, open(samples)):
        if r["name"] in big and r["status"] == "pass" and r.get("size") is not None:
            ratios.append(r["size"] / refs[r["name"]])
    return {
        f"big_problems(ref>={min_ref})": len(big),
        "big_pass_samples": len(ratios),
        "big_size_ratio_median": round(median(ratios), 3) if ratios else None,
        "big_size_ratio_mean": round(mean(ratios), 3) if ratios else None,
        "big_frac_smaller": round(sum(x < 1 for x in ratios) / len(ratios), 3) if ratios else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--min-ref", type=int, default=MIN_REF)
    a = ap.parse_args()
    for t in a.tags:
        print(t, size_stats(t, a.min_ref))


if __name__ == "__main__":
    main()
