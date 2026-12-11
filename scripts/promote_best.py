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

Writes runs/<run>/merged-best and results/<run>_best.json.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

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
    a = ap.parse_args()

    run = Path("runs") / a.run
    N = a.rescore_n

    # Base model on validation: the baseline the RL gain is measured against.
    base_tag = a.base_tag or Path(a.base).parent.name
    baseline = {f"n={n}": evaluate(a.base, None, a.val_data, n, tag)[a.metric]
                for n, tag in ((5, f"{base_tag}-val"), (N, f"{base_tag}-val-n{N}"))}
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
        close = {st: c for st, c in cands.items() if c[0] >= top - a.margin / 100}
        print(f"best n=5 {a.metric} {top:.4f}; re-scoring {sorted(close)} at n={N}", flush=True)
        rescored = []
        for st, (s5, adapter) in close.items():
            r = evaluate(a.base, str(adapter), a.val_data, N, f"{a.prefix}-{st}-val-n{N}")
            order = 10**9 if st == "final" else int(st)
            rescored.append({"step": st, f"{a.metric} n=5": s5, f"{a.metric} n={N}": r[a.metric],
                             "compile_errors": r["status_counts"].get("compile_error", 0),
                             "adapter": str(adapter), "_order": order})
        rescored.sort(key=lambda c: (-c[f"{a.metric} n={N}"], c["compile_errors"], c["_order"]))
        for c in rescored:
            c.pop("_order")
        chosen = dict(rescored[0])
        chosen["rescored"] = rescored
        adapter = Path(chosen["adapter"])
    else:  # no periodic evals: use the final adapter
        adapter = run / "final_adapter"
        chosen = {"step": "final", a.metric: None, "adapter": str(adapter)}
    chosen["baseline"] = {"tag": base_tag, **baseline}
    chosen["selection"] = (f"validation only; candidates within {a.margin} points of the best n=5 {a.metric} "
                           f"re-scored at n={N}; ties -> fewer compile errors, then earlier step")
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
