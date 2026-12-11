"""Build the optimization-task data for area stage v3: rewrite a known-correct design to be smaller.

Each row's "spec" becomes the original spec, then the reference implementation (renamed TopModule), then the
instruction to rewrite it with fewer LUTs and flip-flops; test, ref and ref_size are unchanged, so the reward
and scripts.eval_model work as for the spec-to-RTL task.

    data/train_rl.area.jsonl -> data/train_rl.opt.jsonl   (training, 1,812 big problems)
    data/val_area.jsonl      -> data/val_area.opt.jsonl   (held-out size set, 200 problems)

Rows whose prompt or reference would not fit the trainer's limits are dropped (--max-prompt-tokens,
--max-ref-tokens), and the counts are written to results/data_opt.json.

With --only-if-area2-flat, nothing is built unless area stage v2 finished without a clear size gain on val_area
(results/grpo-area2_best.json: mean size ratio > 0.98 or fewer than 10% of passing designs smaller). The queue's
data step calls it that way, so stage v3 starts only when v2 did not already solve the problem.
"""
import argparse
import json
import re
import sys
from pathlib import Path

from vrl.prompting import chat_messages

INSTRUCTION = ("Rewrite this module to use fewer LUTs and flip-flops on a Xilinx 7-series FPGA while keeping "
               "exactly the same behaviour.")


def opt_spec(row) -> str:
    ref = re.sub(r"\bmodule\s+RefModule\b", "module TopModule", row["ref"])
    return (f"{row['spec'].strip()}\n\nHere is a correct implementation:\n\n```verilog\n{ref.strip()}\n```\n\n"
            f"{INSTRUCTION}")


def area2_flat(path="results/grpo-area2_best.json", max_mean=0.98, min_smaller=0.10):
    p = Path(path)
    if not p.exists():
        return None  # stage v2 not finished
    best = json.loads(p.read_text())
    mean, smaller = best.get("val_area_size_ratio_mean"), best.get("val_area_frac_smaller")
    clear = mean is not None and smaller is not None and mean <= max_mean and smaller >= min_smaller
    print(f"[data] area v2 on val_area: mean size ratio {mean}, smaller {smaller} -> "
          f"{'clear size gain, area v3 not needed' if clear else 'no clear size gain, building area v3 data'}")
    return not clear


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-if-area2-flat", action="store_true")
    ap.add_argument("--max-prompt-tokens", type=int, default=1536)
    ap.add_argument("--max-ref-tokens", type=int, default=1024)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    a = ap.parse_args()

    if a.only_if_area2_flat and not area2_flat():
        sys.exit(0)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)

    report = {"instruction": INSTRUCTION, "max_prompt_tokens": a.max_prompt_tokens, "max_ref_tokens": a.max_ref_tokens}
    for src, dst in (("data/train_rl.area.jsonl", "data/train_rl.opt.jsonl"),
                     ("data/val_area.jsonl", "data/val_area.opt.jsonl")):
        rows = [json.loads(l) for l in open(src) if l.strip()]
        kept, too_long = [], 0
        for r in rows:
            spec = opt_spec(r)
            prompt = tok.apply_chat_template(chat_messages(spec), add_generation_prompt=True, tokenize=False)
            if len(tok(prompt)["input_ids"]) > a.max_prompt_tokens or len(tok(r["ref"])["input_ids"]) > a.max_ref_tokens:
                too_long += 1
                continue
            kept.append({**r, "spec": spec, "orig_spec": r["spec"]})
        tmp = Path(dst + ".tmp")
        with open(tmp, "w") as f:
            for r in kept:
                f.write(json.dumps(r) + "\n")
        tmp.rename(dst)
        report[dst] = {"from": src, "rows": len(rows), "kept": len(kept), "too_long": too_long}
        print(f"[data] {dst}: {len(kept)}/{len(rows)} rows ({too_long} too long)")
    Path("results/data_opt.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
