"""Week 2 SFT warm-up: Unsloth 4-bit QLoRA on spec -> Verilog pairs, before GRPO.

Same pause/resume design as scripts/grpo_train.py:
  * checkpoints every --save-steps steps, keeps the last 3
  * SIGTERM / Ctrl-C saves at the end of the current step and exits (windows/pause_training.ps1)
  * rerunning the same command resumes from the newest complete checkpoint in --output-dir

    python -m scripts.sft_train --data data/train_sft.jsonl --output-dir runs/sft

Input JSONL rows: {"spec": "...", "code": "module TopModule ..."}.
Run scripts/check_data.py on the file first (VerilogEval overlap, simulation where tests exist).

At the end it saves the LoRA adapter to <output-dir>/final_adapter and, with --merge (default), a merged
16-bit model to <output-dir>/merged, which scripts/grpo_train.py takes as --model for the GRPO stage.
"""
import os

import argparse
import json
import signal
from pathlib import Path

from unsloth import FastLanguageModel  # noqa: E402  (import before trl so Unsloth can patch it)
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

from scripts.grpo_train import PauseAndStats, latest_checkpoint, parse_deadline  # noqa: E402
import scripts.grpo_train as _gt  # noqa: E402
from vrl.prompting import chat_messages  # noqa: E402


def _request_stop(signum, frame):
    _gt._STOP_REQUESTED = True  # PauseAndStats reads the flag in scripts.grpo_train
    print(f"\n[signal {signum}] will save a checkpoint and stop after this step", flush=True)


def to_messages(row: dict) -> dict:
    code = row["code"].strip()
    return {"messages": chat_messages(row["spec"]) + [
        {"role": "assistant", "content": f"```verilog\n{code}\n```"}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--data", required=True, help="JSONL with spec, code")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0")
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--stop-at", help="local time HH:MM to save and exit")
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=3407, help="LoRA init, data order, validation split")
    ap.add_argument("--no-merge", action="store_true")
    # Accepted so run_training.sh can pass the same flags to every trainer; SFT does not use them.
    ap.add_argument("--gpu-mem", type=float, default=None)
    ap.add_argument("--reward-workers", type=int, default=None)
    a = ap.parse_args()

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)

    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))

    model, tok = FastLanguageModel.from_pretrained(model_name=a.model, max_seq_length=a.max_seq, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=a.lora_rank, lora_alpha=2 * a.lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=a.seed,
    )

    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    ds = Dataset.from_list([to_messages(r) for r in rows]).shuffle(seed=a.seed)
    n_val = max(1, int(len(ds) * a.val_frac)) if len(ds) > 50 else 0
    split = ds.train_test_split(test_size=n_val, seed=a.seed) if n_val else {"train": ds, "test": None}
    print(f"{len(split['train'])} train rows, {n_val} validation rows", flush=True)

    cfg = SFTConfig(
        output_dir=str(out), learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        optim="adamw_8bit", weight_decay=0.0, max_grad_norm=1.0,
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        num_train_epochs=a.epochs, max_steps=a.max_steps, max_length=a.max_seq,
        eval_strategy="steps" if n_val else "no", eval_steps=a.save_steps * 4, per_device_eval_batch_size=a.batch,
        save_steps=a.save_steps, save_total_limit=3, logging_steps=5, report_to="none", seed=a.seed,
        bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
    )
    trainer = SFTTrainer(
        model=model, processing_class=tok, args=cfg, train_dataset=split["train"], eval_dataset=split["test"],
        callbacks=[PauseAndStats(parse_deadline(a.stop_at), out / "session_stats.json")],
    )
    ck = latest_checkpoint(out)
    print(f"resuming from {ck}" if ck else "starting fresh", flush=True)
    trainer.train(resume_from_checkpoint=ck)

    if trainer.state.global_step >= trainer.state.max_steps:
        model.save_pretrained(str(out / "final_adapter")); tok.save_pretrained(str(out / "final_adapter"))
        print("finished; adapter in", out / "final_adapter", flush=True)
        if not a.no_merge:
            model.save_pretrained_merged(str(out / "merged"), tok, save_method="merged_16bit")
            print("merged 16-bit model in", out / "merged", "(use as --model for scripts.grpo_train)", flush=True)
    print((out / "session_stats.json").read_text())


if __name__ == "__main__":
    main()
