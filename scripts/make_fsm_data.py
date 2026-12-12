"""Training mixes for the FSM round (run dataset.gen_fsm first).

    python -m scripts.make_fsm_data

  data/train_fsm_sft.jsonl   all synthetic FSM SFT rows + 600 rows of the original SFT split (against forgetting)
  data/train_fsm_rl.jsonl    all synthetic FSM RL rows + original RL-split rows at 70 : 30

RL rows whose prompt is longer than the trainer's 768-token limit are dropped, since they would be cut off.
Original rows are picked by hash of the row id. val_area and val_rl problems are never used.
"""
import argparse
import hashlib
import json
from pathlib import Path

from scripts.make_distill_data import held_out
from vrl.prompting import chat_messages


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def pick(rows, n, salt):
    return sorted(rows, key=lambda r: hashlib.sha256(f"{salt}:{r['id']}".encode()).hexdigest())[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-extra", type=int, default=600)
    ap.add_argument("--tokenizer", default="runs/grpo/merged-best")
    ap.add_argument("--max-prompt", type=int, default=768)
    ap.add_argument("--rl-fsm-share", type=float, default=0.7)
    a = ap.parse_args()
    out = held_out()
    val = {r["sig"] for r in load("data/val_fsm.jsonl")}
    fsm_sft, fsm_rl = load("data/fsm_sft.jsonl"), load("data/fsm_rl.jsonl")
    assert not val & {r["sig"] for r in fsm_sft + fsm_rl}, "a val_fsm machine is in training"
    sft = [r for r in load("data/train_sft.split.jsonl") if r["id"] not in out]
    rl = [r for r in load("data/train_rl.split.jsonl") if r["id"] not in out]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)

    def fits(r):
        ids = tok.apply_chat_template(chat_messages(r["spec"]), tokenize=True, return_dict=False, add_generation_prompt=True)
        return len(ids) <= a.max_prompt
    fsm_rl, rl = [r for r in fsm_rl if fits(r)], [r for r in rl if fits(r)]
    n_rl = round(len(fsm_rl) * (1 - a.rl_fsm_share) / a.rl_fsm_share)
    mixes = {"train_fsm_sft": [{k: r[k] for k in ("id", "source", "spec", "code")} for r in fsm_sft + pick(sft, a.sft_extra, "sft")],
             "train_fsm_rl": [{k: r[k] for k in ("id", "source", "spec", "test", "ref", "ref_size")}
                              for r in fsm_rl + pick(rl, n_rl, "rl")]}
    rep = {"fsm_sft": len(fsm_sft), "original_sft": a.sft_extra, "fsm_rl": len(fsm_rl), "original_rl": n_rl}
    for name, rows in mixes.items():
        assert len({r["id"] for r in rows}) == len(rows)
        tmp = Path(f"data/{name}.jsonl.tmp")
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        tmp.rename(f"data/{name}.jsonl")
        rep[name] = len(rows)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
