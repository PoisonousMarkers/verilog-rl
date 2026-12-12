"""Tables for results/fsm_round.md and results/seeds.md from the per-problem counts. CPU only.

    python -m scripts.fsm_seeds_report fsm      # results/fsm_round.json
    python -m scripts.fsm_seeds_report seeds    # results/seeds.json

Intervals are 95% bootstrap over problems, differences are paired on the same problems (scripts/bootstrap_ci.py).
Evals that do not exist yet are skipped.
"""
import json
import sys
from pathlib import Path

from scripts.bootstrap_ci import load_counts, paired_diff, pass1_ci, subset_names
from scripts.failure_analysis import problems

R = Path("results")


def have(tag):
    return (R / f"{tag}.counts.json").exists() or (R / f"{tag}.samples.jsonl").exists()


def score(tag, names=None):
    return pass1_ci(load_counts(tag), names) if have(tag) else None


def diff(a, b, names=None):
    return paired_diff(load_counts(a), load_counts(b), names) if have(a) and have(b) else None


def pass_any(tag):
    """Share of problems solved by at least one sample."""
    c = load_counts(tag)
    return round(sum(p > 0 for p, _ in c.values()) / len(c), 4)


def fsm():
    fam = {}
    for l in open("data/val_fsm.jsonl"):
        r = json.loads(l)
        fam.setdefault(r["fsm"]["family"], set()).add(r["name"])
    clean = subset_names("val_rl")
    out = {"val": {}, "verilogeval": {}}
    stages = {"rl-500": ("rl-500-vfsm-n20", "rl-500-val-n20"), "fsm-sft": ("fsm-sft-vfsm-n20", "fsm-sft-val-n20"),
              **{f"fsm-grpo {s}": (f"fsm-{s}-vfsm-n20", f"fsm-{s}-val-n20") for s in ("100", "200", "300", "final")}}
    for name, (vf, vr) in stages.items():
        if have(vf) and have(vr):
            out["val"][name] = {"val_fsm": score(vf), "val_rl": score(vr), "val_rl_twin_free": score(vr, clean),
                                "val_fsm_by_family": {k: score(vf, v)["pass@1"] for k, v in sorted(fam.items())},
                                "val_fsm_vs_rl500": diff("rl-500-vfsm-n20", vf), "val_rl_vs_rl500": diff("rl-500-val-n20", vr)}
    cats = {}
    for n, p in problems()["VerilogEval"].items():
        cats.setdefault(p["cat"], set()).add(n)
    for n, (a, b) in {"n=5": ("rl-500", "fsm-best"), "n=20": ("rl-500-n20", "fsm-best-n20")}.items():
        if have(a) and have(b):
            out["verilogeval"][n] = {"all": {"rl-500": score(a), "fsm-best": score(b), "diff": diff(a, b),
                                             "solved_by_any_sample": {"rl-500": pass_any(a), "fsm-best": pass_any(b)}},
                                     **{c: diff(a, b, s) for c, s in sorted(cats.items())},
                                     "not FSM": diff(a, b, set().union(*(s for c, s in cats.items() if c != "FSM")))}
            ca, cb = load_counts(a), load_counts(b)
            out["verilogeval"][n]["fsm_problems"] = {k: [ca[k][0], cb[k][0], cb[k][1]] for k in sorted(cats["FSM"])
                                                     if k in ca and k in cb and (ca[k][0] or cb[k][0])}
    return out


SEEDS = {"3407": {"sft": ("sft-1.5b", "sft-1.5b-n20", "sft-val-n20"), "rl": ("rl-500", "rl-500-n20", "rl-500-val-n20")},
         **{str(s): {"sft": (f"sft-s{s}", f"sft-s{s}-n20", f"sft-s{s}-val-n20"), "rl": None} for s in (1, 2)}}


def seeds():
    clean = subset_names("val_rl")
    out = {"base": {"verilogeval n=5": score("base-1.5b"), "val_rl n=20": score("base-val-n20"),
                    "val_rl twin-free n=20": score("base-val-n20", clean)}, "seeds": {}}
    metrics = [("verilogeval n=5", 0, None), ("verilogeval n=20", 1, None), ("val_rl n=20", 2, None),
               ("val_rl twin-free n=20", 2, clean)]
    for s, t in SEEDS.items():
        rl = t["rl"]
        if rl is None:
            f = R / f"grpo-s{s}_best.json"
            if not f.exists():
                continue
            step = json.loads(f.read_text())["step"]
            rl = (f"rl-s{s}-best", f"rl-s{s}-best-n20", f"rl-s{s}-{step}-val-n20")
        else:
            step = "500"
        out["seeds"][s] = {"selected_step": step, **{
            m: {"sft": score(t["sft"][i], names), "rl": score(rl[i], names), "rl-sft": diff(t["sft"][i], rl[i], names)}
            for m, i, names in metrics}}
    out["summary"] = {}
    for m, _, _ in metrics:
        out["summary"][m] = {}
        for k in ("sft", "rl"):
            xs = [v[m][k]["pass@1"] for v in out["seeds"].values() if v[m][k]]
            if xs:
                out["summary"][m][k] = {"mean": round(sum(xs) / len(xs), 4), "min": min(xs), "max": max(xs), "seeds": len(xs)}
        ds = [v[m]["rl-sft"]["diff"] for v in out["seeds"].values() if v[m]["rl-sft"]]
        if ds:
            out["summary"][m]["rl-sft"] = {"mean": round(sum(ds) / len(ds), 4), "min": min(ds), "max": max(ds),
                                           "rl_better_in": f"{sum(d > 0 for d in ds)} of {len(ds)}"}
    return out


if __name__ == "__main__":
    which = sys.argv[1]
    res = {"fsm": fsm, "seeds": seeds}[which]()
    (R / {"fsm": "fsm_round.json", "seeds": "seeds.json"}[which]).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
