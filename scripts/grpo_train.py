"""GRPO training with Unsloth (4-bit QLoRA + vLLM generation), sized for an 8 GB RTX 4060 that is
also the desktop's display GPU. Built to be paused and resumed:

  * checkpoints every --save-steps steps (LoRA weights + optimizer + RNG), keeps the last 3
  * --stop-at HH:MM  optionally saves and exits cleanly at that local time
  * SIGTERM / Ctrl-C saves at the end of the current step and exits (windows/pause_training.ps1)
  * rerunning the same command resumes from the newest complete checkpoint in --output-dir, so an
    unplanned shutdown loses at most --save-steps steps (scripts/run_training.sh does this at login)

Week 0 smoke test (throwaway adapter, trains on VerilogEval problems purely to measure memory/speed):
    python -m scripts.grpo_train --smoke --output-dir runs/smoke --max-steps 30

Real runs (week 3+) use --data with a JSONL of {"spec","test","ref","ref_size"} built from public
training sets, never VerilogEval.
"""
import os

os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")  # must be set before importing unsloth

import argparse
import datetime as dt
import json
import signal
import time
from pathlib import Path

from unsloth import FastLanguageModel  # noqa: E402  (import before trl so Unsloth can patch it)
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from transformers import TrainerCallback  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from vrl.dataset import load_verilogeval  # noqa: E402
from vrl.prompting import chat_messages  # noqa: E402
from vrl.reward import make_dense_reward_fn, make_opt_reward_fn, make_reward_fn  # noqa: E402

_STOP_REQUESTED = False


def _request_stop(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[signal {signum}] will save a checkpoint and stop after this step", flush=True)


class PauseAndStats(TrainerCallback):
    """Stops at a wall-clock deadline or on SIGTERM (saving first) and records VRAM / speed."""

    def __init__(self, deadline: dt.datetime | None, stats_path: Path, stop_every: int | None = None):
        self.deadline, self.stats_path, self.stop_every = deadline, stats_path, stop_every
        self.t0, self.steps0 = None, None

    def on_train_begin(self, args, state, control, **kw):
        self.t0, self.steps0 = time.time(), state.global_step

    def on_step_end(self, args, state, control, **kw):
        if _STOP_REQUESTED or (self.deadline and dt.datetime.now() >= self.deadline):
            control.should_save = True
            control.should_training_stop = True
        elif (self.stop_every and state.global_step % self.stop_every == 0
              and state.global_step != self.steps0 and state.global_step < state.max_steps):
            # Periodic eval stop: save, exit, and leave a marker so scripts/run_training.sh evaluates
            # checkpoint-<step> on the GPU before resuming.
            control.should_save = True
            control.should_training_stop = True
            (self.stats_path.parent / "EVAL_DUE").write_text(str(state.global_step))
        self._write(state)

    def on_train_end(self, args, state, control, **kw):
        self._write(state)

    def _write(self, state):
        el = time.time() - self.t0
        steps = state.global_step - self.steps0
        self.stats_path.write_text(json.dumps({
            "global_step": state.global_step,
            "steps_this_session": steps,
            "hours_this_session": round(el / 3600, 3),
            "steps_per_hour": round(steps / (el / 3600), 1) if el > 0 and steps else None,
            "peak_vram_gb_torch": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_vram_gb_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "last_log": state.log_history[-1] if state.log_history else None,
        }, indent=2))


def parse_deadline(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    h, m = map(int, s.split(":"))
    now = dt.datetime.now()
    d = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return d if d > now else d + dt.timedelta(days=1)


def load_rows(a) -> list[dict]:
    if a.smoke:
        print("SMOKE TEST: training on VerilogEval problems to measure speed/memory only. "
              "Do not evaluate or publish this adapter.")
        probs = load_verilogeval(a.verilog_eval)[: a.smoke_problems]
        return [{"prompt": chat_messages(p.prompt), "test": p.test, "ref": p.ref, "ref_size": 0} for p in probs]
    rows = [json.loads(l) for l in open(a.data)]
    return [{"prompt": chat_messages(r["spec"]), "test": r["test"], "ref": r["ref"],
             "ref_size": int(r.get("ref_size") or 0), "id": str(r.get("name") or r.get("id") or i),
             # optimization task v2: the design given in the prompt, which the reward measures against
             **({"input_code": r["input_code"], "input_size": int(r["input_size"])} if "input_code" in r else {})}
            for i, r in enumerate(rows)]


def latest_checkpoint(out: Path) -> str | None:
    """Newest *complete* checkpoint. If the PC was switched off mid-save, the newest folder can be
    half-written, so fall back to the previous one."""
    cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    for ck in cks:
        if (ck / "trainer_state.json").exists() and (ck / "optimizer.pt").exists() and \
                any(ck.glob("adapter_model.*")):
            return str(ck)
        print(f"skipping incomplete checkpoint {ck}", flush=True)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--data", help="training JSONL (spec, test, ref, ref_size)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-problems", type=int, default=64)
    ap.add_argument("--verilog-eval", default=str(Path.home() / "verilog-eval"))
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--save-steps", type=int, default=5,
                    help="checkpoint often: the PC may be switched off at any time")
    ap.add_argument("--stop-at", help="local time HH:MM to save and exit, e.g. 07:30")
    ap.add_argument("--stop-every", type=int, default=None,
                    help="save and exit every N steps, writing EVAL_DUE, so the runner can evaluate the checkpoint")
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--max-prompt-length", type=int, default=768)
    ap.add_argument("--max-completion-length", type=int, default=1024)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--gpu-mem", type=float, default=0.55,
                    help="vLLM share of VRAM. Windows keeps ~1 GB of the 4060 for the desktop; raise slowly.")
    ap.add_argument("--area-weight", type=float, default=0.0, help="week 5: LUT/FF reward weight (e.g. 0.3)")
    ap.add_argument("--reward-workers", type=int, default=8)
    ap.add_argument("--reward", choices=["spec", "opt", "opt2", "dense"], default="spec",
                    help="spec: write from a spec (correctness + --area-weight). opt: rewrite a given correct design "
                         "smaller (data from scripts/make_opt_data.py; see vrl.reward.score_opt)")
    ap.add_argument("--seed", type=int, default=3407, help="LoRA init, data order and sampling")
    a = ap.parse_args()
    if not (a.smoke or a.data):
        ap.error("give --data or --smoke")

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)

    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))

    max_seq = a.max_prompt_length + a.max_completion_length
    model, tok = FastLanguageModel.from_pretrained(
        model_name=a.model, max_seq_length=max_seq, load_in_4bit=True,
        fast_inference=True, max_lora_rank=a.lora_rank, gpu_memory_utilization=a.gpu_mem,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=a.lora_rank, lora_alpha=2 * a.lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth", random_state=a.seed,
    )

    ds = Dataset.from_list(load_rows(a)).shuffle(seed=a.seed)
    cfg = GRPOConfig(
        output_dir=str(out), learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.05,
        optim="adamw_8bit", weight_decay=0.0, max_grad_norm=0.5,
        per_device_train_batch_size=a.num_generations, gradient_accumulation_steps=2,
        num_generations=a.num_generations, temperature=1.0,
        max_prompt_length=a.max_prompt_length, max_completion_length=a.max_completion_length,
        max_steps=a.max_steps, save_steps=a.save_steps, save_total_limit=3,
        logging_steps=1, report_to="none", seed=a.seed,
    )
    trainer = GRPOTrainer(
        model=model, processing_class=tok, args=cfg, train_dataset=ds,
        reward_funcs=[make_opt_reward_fn(a.reward_workers, version=2, counts_file="results/opt2_reward_counts.json") if a.reward == "opt2"
                      else make_opt_reward_fn(a.reward_workers) if a.reward == "opt"
                      else make_dense_reward_fn(a.reward_workers, str(out / "reward_log.jsonl")) if a.reward == "dense"
                      else make_reward_fn(a.area_weight, a.reward_workers)],
        callbacks=[PauseAndStats(parse_deadline(a.stop_at), out / "session_stats.json", a.stop_every)],
    )
    ck = latest_checkpoint(out)
    print(f"resuming from {ck}" if ck else "starting fresh", flush=True)
    trainer.train(resume_from_checkpoint=ck)
    if trainer.state.global_step >= a.max_steps:
        model.save_pretrained(str(out / "final_adapter")); tok.save_pretrained(str(out / "final_adapter"))
        print("finished all steps; adapter in", out / "final_adapter")
    print((out / "session_stats.json").read_text())


if __name__ == "__main__":
    main()
