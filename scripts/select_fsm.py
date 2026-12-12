"""Pick the FSM-round checkpoint and merge it.

    python -m scripts.select_fsm            # after the fsm-grpo job; GPU for the n=20 evals that are missing

Rule, fixed before training: every evaluated fsm-grpo checkpoint (100, 200, 300, final) is scored at n=20 on val_fsm
and val_rl. Among those whose val_rl pass@1 is within --margin points of rl-500's, the highest val_fsm pass@1 wins
(ties: higher val_rl, then the earlier step). If none qualifies, the fsm-sft model (step 0) is used if it qualifies,
else the checkpoint with the highest val_rl, and the report says so. VerilogEval is not looked at.

Writes runs/fsm-grpo/merged-best and results/fsm_best.json.
"""
import argparse
import json
from pathlib import Path

from scripts.promote_best import evaluate

STEPS = ["100", "200", "300", "final"]


def choose(cands: list[dict], floor: float) -> tuple[dict, str]:
    """cands: {"step", "val_rl", "val_fsm"}; step "0" is the fsm-sft model."""
    order = {s: i for i, s in enumerate(["0"] + STEPS)}
    key = lambda c: (-c["val_fsm"], -c["val_rl"], order[c["step"]])  # noqa: E731
    ok = [c for c in cands if c["val_rl"] >= floor - 1e-9]
    rl = [c for c in ok if c["step"] != "0"]
    if rl:
        return min(rl, key=key), "best val_fsm among GRPO checkpoints that kept val_rl"
    if ok:
        return ok[0], "no GRPO checkpoint kept val_rl; the fsm-sft model did"
    return min(cands, key=lambda c: (-c["val_rl"], order[c["step"]])), "nothing kept val_rl within the margin; highest val_rl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/fsm-sft/merged")
    ap.add_argument("--margin", type=float, default=1.5)
    a = ap.parse_args()
    run = Path("runs/fsm-grpo")
    ref = json.loads(Path("results/rl-500-val-n20.summary.json").read_text())["pass@1"]
    cands = []
    for st in ["0"] + STEPS:
        lora = None if st == "0" else str(run / "final_adapter" if st == "final" else run / "evaluated" / f"step-{st}")
        tag = "fsm-sft" if st == "0" else f"fsm-{st}"
        cands.append({"step": st, "adapter": lora,
                      "val_fsm": evaluate(a.base, lora, "data/val_fsm.jsonl", 20, f"{tag}-vfsm-n20")["pass@1"],
                      "val_rl": evaluate(a.base, lora, "data/val_rl.clean.jsonl", 20, f"{tag}-val-n20")["pass@1"]})
    best, why = choose(cands, ref - a.margin / 100)
    print(why, json.dumps(best), flush=True)

    from unsloth import FastLanguageModel
    from peft import PeftModel
    model, tok = FastLanguageModel.from_pretrained(model_name=a.base, max_seq_length=2048, load_in_4bit=False)
    if best["adapter"]:
        model = PeftModel.from_pretrained(model, best["adapter"]).merge_and_unload()
    out = run / "merged-best"
    model.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    Path("results/fsm_best.json").write_text(json.dumps(
        {"chosen": best, "reason": why, "rl-500 val_rl pass@1 n=20": ref, "margin": a.margin, "candidates": cands,
         "merged": str(out)}, indent=2))


if __name__ == "__main__":
    main()
