"""Pick the best GRPO checkpoint and merge it into a standalone 16-bit model for the next stage.

Selection uses the held-out validation set (results/<prefix>-<step>-val.summary.json), never VerilogEval,
so the benchmark stays a clean test set. Ties go to the earlier step.

    python -m scripts.promote_best --run grpo --prefix rl --base runs/sft/merged

Writes runs/<run>/merged-best and results/<run>_best.json.
"""
import argparse
import json
import re
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--prefix", required=True, help="eval tag prefix, e.g. rl -> results/rl-<step>-val.summary.json")
    ap.add_argument("--base", required=True, help="model the run's adapters were trained on")
    ap.add_argument("--metric", default="pass@1")
    a = ap.parse_args()

    run = Path("runs") / a.run
    cands = []
    for f in Path("results").glob(f"{a.prefix}-*-val.summary.json"):
        m = re.fullmatch(rf"{re.escape(a.prefix)}-(\d+)-val\.summary\.json", f.name)
        if m:
            cands.append((json.loads(f.read_text())[a.metric], -int(m.group(1)), int(m.group(1))))
    if cands:
        best = max(cands)
        step = best[2]
        # The job's EVAL_CMD copies each evaluated adapter here, since save_total_limit prunes checkpoints.
        adapter = run / "evaluated" / f"step-{step}"
        if not adapter.exists():
            raise SystemExit(f"{adapter} missing: EVAL_CMD should copy evaluated adapters there")
        chosen = {"step": step, a.metric: best[0], "adapter": str(adapter)}
    else:  # no periodic evals: use the final adapter
        adapter = run / "final_adapter"
        chosen = {"step": "final", a.metric: None, "adapter": str(adapter)}
    print("promoting", chosen, flush=True)

    from unsloth import FastLanguageModel
    from peft import PeftModel

    model, tok = FastLanguageModel.from_pretrained(model_name=a.base, max_seq_length=2048, load_in_4bit=False)
    model = PeftModel.from_pretrained(model, str(adapter))
    model = model.merge_and_unload()
    out = run / "merged-best"
    model.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    chosen["merged"] = str(out)
    Path("results").mkdir(exist_ok=True)
    (Path("results") / f"{a.run}_best.json").write_text(json.dumps(chosen, indent=2))
    print("merged into", out)


if __name__ == "__main__":
    main()
