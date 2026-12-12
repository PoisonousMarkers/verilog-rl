"""Inference-time search + formal check: best-of-n by size with the equivalence verifier, from existing samples.

    python -m scripts.best_of_n rl-500-varea-n20 --ns 1,5,20

For each problem, take its first n samples (in generation order) and pick the smallest passing sample, where a
sample smaller than the reference counts only if it is proven equivalent to it (vrl.equiv); otherwise the
smallest passing sample at or above the reference size. Reports, per n: share of problems with a pick (pass),
mean and median pick size / reference, share of problems whose pick beats the reference, and the same over the
problems solved at every n. Writes results/<tag>.best_of_n.json.

Two things to keep in mind when quoting these numbers:
  * This is an oracle search. Choosing the pick uses the problem's testbench and its reference design (for the
    equivalence check), so it measures what the samples contain, not something a user without a reference can run.
  * "beats_ref" counts full proofs and bounded checks (vrl.equiv: designs with registers that agree for 20 cycles
    but where induction did not close). "beats_ref_full_proof" counts only the formally proven ones.
"""
import argparse
import json
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vrl.equiv import check_equiv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--ns", default="1,5,20")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    summ = json.loads(Path(f"results/{a.tag}.summary.json").read_text())
    rows = {}
    for i, l in enumerate(open(summ["data"])):
        r = json.loads(l)
        rows[r.get("name") or f"row{i}"] = r
    by = defaultdict(list)
    for l in open(f"results/{a.tag}.samples.jsonl"):
        s = json.loads(l)
        if s["name"] in rows:
            by[s["name"]].append(s)
    smaller = [s for ss in by.values() for s in ss
               if s["status"] == "pass" and s.get("size") is not None and s["size"] < rows[s["name"]]["ref_size"]]
    with ThreadPoolExecutor(a.workers) as ex:
        checks = list(ex.map(lambda s: check_equiv(s["code"], rows[s["name"]]["ref"]), smaller))
    proven = [c["equivalent"] for c in checks]
    bad = {id(s) for s, p in zip(smaller, proven) if not p}
    full = {id(s) for s, c in zip(smaller, checks) if c["result"] == "proven"}

    def pick(ss):
        ok = [s for s in ss if s["status"] == "pass" and s.get("size") is not None and id(s) not in bad]
        return min(ok, key=lambda s: s["size"]) if ok else None

    ns = [int(x) for x in a.ns.split(",")]
    picks = {n: {p: pick(ss[:n]) for p, ss in by.items()} for n in ns}
    common = [p for p in by if all(picks[n][p] for n in ns)]
    out = {"tag": a.tag, "problems": len(by), "smaller_samples": len(smaller), "smaller_proven": sum(proven),
           "smaller_full_proof": len(full), "solved_at_every_n": len(common)}
    for n in ns:
        got = {p: s for p, s in picks[n].items() if s}
        r = [s["size"] / rows[p]["ref_size"] for p, s in got.items()]
        rc = [picks[n][p]["size"] / rows[p]["ref_size"] for p in common]
        out[f"n={n}"] = {"pass": round(len(got) / len(by), 4), "size_ratio_mean": round(statistics.mean(r), 4),
                         "size_ratio_median": round(statistics.median(r), 4),
                         "beats_ref": round(sum(x < 1 for x in r) / len(by), 4),
                         "beats_ref_full_proof": round(sum(id(s) in full for s in got.values()) / len(by), 4),
                         "common_size_ratio_mean": round(statistics.mean(rc), 4),
                         "common_beats_ref": round(sum(x < 1 for x in rc) / len(common), 4)}
    Path(f"results/{a.tag}.best_of_n.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
