"""Error bars for pass@1: bootstrap over problems, from per-problem pass counts.

Samples of one problem are correlated, so the unit that is resampled is the problem, not the sample. For a
comparison the two models are resampled on the same problems (paired), which is what makes a small gain on a
shared problem set detectable or not.

    python -m scripts.bootstrap_ci counts rl-500 sft-1.5b        # results/<tag>.samples.jsonl -> <tag>.counts.json
    python -m scripts.bootstrap_ci ci rl-500-val-n20             # pass@1 with a 95% interval
    python -m scripts.bootstrap_ci diff sft-1.5b rl-500          # paired difference B - A with a 95% interval
    python -m scripts.bootstrap_ci diff sft-val-n20 rl-500-val-n20 --subset val_rl   # twin-free problems only

results/<tag>.counts.json is {"problem": [passes, samples]}; it is small and committed, unlike the raw samples, so
these intervals can be recomputed from the repository. scripts.eval_model writes it for every new eval.
--subset val_rl | val_area keeps the problems scripts.val_twins lists as having no twin in the training pool.
"""
import argparse
import json
import random
from pathlib import Path

RESULTS = Path("results")


def counts_from_samples(path) -> dict:
    by = {}
    for l in open(path):
        s = json.loads(l)
        c = by.setdefault(s["name"], [0, 0])
        c[0] += s["status"] == "pass"
        c[1] += 1
    return by


def load_counts(tag: str) -> dict:
    f = RESULTS / f"{tag}.counts.json"
    if f.exists():
        return json.loads(f.read_text())
    s = RESULTS / f"{tag}.samples.jsonl"
    if not s.exists():
        raise SystemExit(f"neither {f} nor {s} exists: run `python -m scripts.bootstrap_ci counts {tag}` where the samples are")
    return counts_from_samples(s)


def subset_names(which: str | None, twins_file="results/val_twins.json"):
    if not which:
        return None
    return set(json.loads(Path(twins_file).read_text())[which]["clean_names"])


def _interval(xs: list[float], level: float) -> tuple[float, float]:
    xs = sorted(xs)
    lo = (1 - level) / 2
    return xs[int(lo * (len(xs) - 1))], xs[int((1 - lo) * (len(xs) - 1) + 0.5)]


def pass1_ci(counts: dict, names=None, reps: int = 10000, level: float = 0.95, seed: int = 0) -> dict:
    """pass@1 (mean over problems of the per-problem pass rate) with a bootstrap interval over problems."""
    rates = [c / n for k, (c, n) in sorted(counts.items()) if n and (names is None or k in names)]
    rng = random.Random(seed)
    m = len(rates)
    boots = [sum(rng.choices(rates, k=m)) / m for _ in range(reps)]
    lo, hi = _interval(boots, level)
    return {"problems": m, "pass@1": round(sum(rates) / m, 4), "lo": round(lo, 4), "hi": round(hi, 4)}


def paired_diff(a: dict, b: dict, names=None, reps: int = 10000, level: float = 0.95, seed: int = 0) -> dict:
    """pass@1 of b minus pass@1 of a on the problems both have, resampling problems; p is two-sided."""
    keys = [k for k in sorted(a) if k in b and a[k][1] and b[k][1] and (names is None or k in names)]
    d = [b[k][0] / b[k][1] - a[k][0] / a[k][1] for k in keys]
    rng = random.Random(seed)
    m = len(d)
    boots = [sum(rng.choices(d, k=m)) / m for _ in range(reps)]
    lo, hi = _interval(boots, level)
    mean = sum(d) / m
    p = 2 * min(sum(x <= 0 for x in boots), sum(x >= 0 for x in boots)) / reps
    return {"problems": m, "a": round(sum(a[k][0] / a[k][1] for k in keys) / m, 4),
            "b": round(sum(b[k][0] / b[k][1] for k in keys) / m, 4), "diff": round(mean, 4),
            "lo": round(lo, 4), "hi": round(hi, 4), "p": round(min(1.0, p), 4),
            "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d), "same": sum(x == 0 for x in d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["counts", "ci", "diff"])
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--subset", choices=["val_rl", "val_area"], default=None)
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    if a.cmd == "counts":
        for t in a.tags:
            c = counts_from_samples(RESULTS / f"{t}.samples.jsonl")
            (RESULTS / f"{t}.counts.json").write_text(json.dumps(c, sort_keys=True))
            print(t, len(c), "problems")
        return
    names = subset_names(a.subset)
    if a.cmd == "ci":
        for t in a.tags:
            print(t, a.subset or "all", json.dumps(pass1_ci(load_counts(t), names, a.reps)))
    else:
        if len(a.tags) != 2:
            ap.error("diff takes two tags: baseline, then the model compared against it")
        print(f"{a.tags[1]} - {a.tags[0]}", a.subset or "all",
              json.dumps(paired_diff(load_counts(a.tags[0]), load_counts(a.tags[1]), names, a.reps)))


if __name__ == "__main__":
    main()
