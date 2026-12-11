"""Pick the best GRPO checkpoint and merge it into a standalone 16-bit model for the next stage.

Selection uses only the held-out validation set, never VerilogEval, so the benchmark stays a clean test set.

1. Candidates: every periodic eval results/<prefix>-<step>-val.summary.json (n=5), plus the final adapter
   (results/<prefix>-final-val.summary.json) if it was evaluated.
2. At n=5 on ~100 problems, pass@1 differences of about a point are noise. So every candidate within
   --margin points of the best n=5 score is re-scored on the validation set with --rescore-n samples
   (same temperature), logged as results/<prefix>-<step>-val-n<N>.summary.json.
3. The winner has the highest re-scored pass@1; remaining ties go to fewer compile errors, then the earlier step.

The base model is scored on the same validation set too (n=5 and n=<N>, tags <base-tag>-val and
<base-tag>-val-n<N>), so the RL gain on validation has a baseline.

    python -m scripts.promote_best --run grpo --prefix rl --base runs/sft/merged

With --select area (area stages): checkpoints are re-scored on validation at n=<N>; among those whose pass@1 stays
within --margin points of the correctness model's (--ref-pass, default from results/grpo_best.json), the one with
the smallest designs on the held-out size set (--size-data, data/val_area.jsonl, n=<N>) wins.

Writes runs/<run>/merged-best and results/<run>_best.json.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from scripts.size_stats import size_stats

RESULTS = Path("results")


def summary(tag):
    f = RESULTS / f"{tag}.summary.json"
    return json.loads(f.read_text()) if f.exists() else None


def evaluate(model, lora, data, n, tag):
    """Run scripts.eval_model unless its summary already exists (so a resumed post-step skips finished work)."""
    if summary(tag) is None:
        cmd = [sys.executable, "-m", "scripts.eval_model", "--model", model, "--data", data, "--n", str(n), "--tag", tag]
        if lora:
            cmd += ["--lora", lora]
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    return summary(tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--prefix", required=True, help="eval tag prefix, e.g. rl -> results/rl-<step>-val.summary.json")
    ap.add_argument("--base", required=True, help="model the run's adapters were trained on")
    ap.add_argument("--base-tag", default=None, help="tag for the base model's validation scores "
                    "(default: the base model's run name, e.g. runs/sft/merged -> sft)")
    ap.add_argument("--val-data", default="data/val_rl.clean.jsonl")
    ap.add_argument("--metric", default="pass@1")
    ap.add_argument("--margin", type=float, default=1.5, help="re-score candidates within this many points of the best")
    ap.add_argument("--rescore-n", type=int, default=20)
    ap.add_argument("--select", choices=["pass", "area"], default="pass",
                    help="pass: highest re-scored pass@1. area: among checkpoints whose re-scored pass@1 is within "
                         "--margin of --ref-pass, the smallest designs (mean size ratio on problems with reference "
                         ">= 16 LUTs+FFs, from the re-score)")
    ap.add_argument("--ref-pass", type=float, default=None,
                    help="area mode: correctness model's n=<N> validation pass@1 (default: from results/grpo_best.json)")
    ap.add_argument("--size-data", default="data/val_area.jsonl",
                    help="area mode: held-out size set (built by scripts/make_area_data.py)")
    a = ap.parse_args()

    run = Path("runs") / a.run
    N = a.rescore_n

    # Base model on validation: the baseline the RL gain is measured against.
    base_tag = a.base_tag or Path(a.base).parent.name
    baseline = {f"n={n}": evaluate(a.base, None, a.val_data, n, tag)[a.metric]
                for n, tag in ((5, f"{base_tag}-val"), (N, f"{base_tag}-val-n{N}"))}
    if a.select == "area":  # and on the size set
        s = evaluate(a.base, None, a.size_data, N, f"{base_tag}-varea-n{N}")
        baseline.update({"val_area_pass@1": s[a.metric], "val_area_size_ratio_mean": s.get("size_ratio_mean"),
                         "val_area_size_ratio_median": s.get("size_ratio_median"),
                         "val_area_frac_smaller": (size_stats(f"{base_tag}-varea-n{N}") or {}).get("big_frac_smaller")})
    print("baseline", base_tag, baseline, flush=True)

    cands = {}  # step -> (n=5 score, adapter dir)
    for f in RESULTS.glob(f"{a.prefix}-*-val.summary.json"):
        m = re.fullmatch(rf"{re.escape(a.prefix)}-(\d+|final)-val\.summary\.json", f.name)
        if not m:
            continue
        step = m.group(1)
        # The job's EVAL_CMD copies each evaluated adapter to evaluated/step-N, since save_total_limit prunes checkpoints.
        adapter = run / "final_adapter" if step == "final" else run / "evaluated" / f"step-{step}"
        if not adapter.exists():
            raise SystemExit(f"{adapter} missing: EVAL_CMD should copy evaluated adapters there")
        cands[step] = (json.loads(f.read_text())[a.metric], adapter)

    if cands:
        top = max(s for s, _ in cands.values())
        if a.select == "area":
            ref = a.ref_pass if a.ref_pass is not None else \
                json.loads((RESULTS / "grpo_best.json").read_text())[f"{a.metric} n={N}"]
            # Screen loosely at n=5 (its noise is about a point), then apply the margin to the n=<N> re-score.
            floor5 = ref - 2 * a.margin / 100
            close = {st: c for st, c in cands.items() if c[0] >= floor5}
            print(f"area selection: correctness model {a.metric} n={N} {ref:.4f}; re-scoring {sorted(close)} "
                  f"(n=5 >= {floor5:.4f}) at n={N}", flush=True)
        else:
            close = {st: c for st, c in cands.items() if c[0] >= top - a.margin / 100}
            print(f"best n=5 {a.metric} {top:.4f}; re-scoring {sorted(close)} at n={N}", flush=True)
        rescored = []
        for st, (s5, adapter) in close.items():
            tag = f"{a.prefix}-{st}-val-n{N}"
            r = evaluate(a.base, str(adapter), a.val_data, N, tag)
            big = size_stats(tag) or {}
            order = 10**9 if st == "final" else int(st)
            rescored.append({"step": st, f"{a.metric} n=5": s5, f"{a.metric} n={N}": r[a.metric],
                             "compile_errors": r["status_counts"].get("compile_error", 0),
                             "size_ratio_mean": r.get("size_ratio_mean"),
                             "big_size_ratio_mean": big.get("big_size_ratio_mean"),
                             "big_frac_smaller": big.get("big_frac_smaller"),
                             "adapter": str(adapter), "_order": order})
        key = f"{a.metric} n={N}"
        if a.select == "area":
            ok = [c for c in rescored if c[key] >= ref - a.margin / 100]
            # Size on the held-out size set (every problem there has a big reference), at n=<N>.
            for c in ok:
                stag = f"{a.prefix}-{c['step']}-varea-n{N}"
                s = evaluate(a.base, c["adapter"], a.size_data, N, stag)
                st = size_stats(stag) or {}
                c.update({"val_area_pass@1": s[a.metric], "val_area_size_ratio_mean": s.get("size_ratio_mean"),
                          "val_area_size_ratio_median": s.get("size_ratio_median"),
                          "val_area_frac_smaller": st.get("big_frac_smaller")})
            ok = [c for c in ok if c["val_area_size_ratio_mean"] is not None]
            if ok:
                ok.sort(key=lambda c: (c["val_area_size_ratio_mean"], -c[key], c["_order"]))
                rest = [c for c in rescored if c not in ok]
                rescored = ok + sorted(rest, key=lambda c: (-c[key], c["_order"]))
            else:  # nothing kept correctness: fall back to the most correct checkpoint, and say so
                print(f"area selection: no checkpoint within {a.margin} points of {ref:.4f}; "
                      "falling back to the highest pass@1", flush=True)
                rescored.sort(key=lambda c: (-c[key], c["compile_errors"], c["_order"]))
        else:
            rescored.sort(key=lambda c: (-c[key], c["compile_errors"], c["_order"]))
        for c in rescored:
            c.pop("_order")
        chosen = dict(rescored[0])
        chosen["rescored"] = rescored
        if a.select == "area":
            chosen["ref_pass"] = ref
        adapter = Path(chosen["adapter"])
    else:  # no periodic evals: use the final adapter
        adapter = run / "final_adapter"
        chosen = {"step": "final", a.metric: None, "adapter": str(adapter)}
    chosen["baseline"] = {"tag": base_tag, **baseline}
    chosen["selection"] = (
        f"validation only; candidates within {a.margin} points of the best n=5 {a.metric} re-scored at n={N}; "
        "ties -> fewer compile errors, then earlier step" if a.select == "pass" else
        f"validation only; checkpoints re-scored on {a.val_data} at n={N}; among those within {a.margin} points "
        f"of the correctness model's {a.metric}, the lowest mean size ratio on {a.size_data} at n={N}")
    print("promoting", json.dumps(chosen, indent=2), flush=True)

    from unsloth import FastLanguageModel
    from peft import PeftModel

    model, tok = FastLanguageModel.from_pretrained(model_name=a.base, max_seq_length=2048, load_in_4bit=False)
    model = PeftModel.from_pretrained(model, str(adapter))
    model = model.merge_and_unload()
    out = run / "merged-best"
    model.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    chosen["merged"] = str(out)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{a.run}_best.json").write_text(json.dumps(chosen, indent=2))
    print("merged into", out)


if __name__ == "__main__":
    main()
