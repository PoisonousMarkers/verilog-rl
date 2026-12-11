# verilog-rl

[![reward-pipeline](https://github.com/PoisonousMarkers/verilog-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/PoisonousMarkers/verilog-rl/actions/workflows/ci.yml)

**Reinforcement learning that teaches a 1.5B-parameter model to write Verilog that is correct *and* small.**
Qwen2.5-Coder-1.5B-Instruct is trained with GRPO, where the reward comes from real EDA tools: Icarus Verilog
simulates each generated design against a testbench, and Yosys synthesizes passing designs for a Xilinx
7-series FPGA to count LUTs and flip-flops. The whole loop runs on a single 8 GB RTX 4060
under WSL2, while the PC stays usable as a desktop.

> **Status:** baselines measured, GRPO training pipeline in its smoke test. RL results are coming; the placeholders
> below (`TBD`) are filled in as runs finish.

## Why this is interesting

- **Verifiable rewards for hardware.** Code-generation RL usually checks unit tests. Here the "unit test" is a
  cycle-accurate simulation, and a second signal (post-synthesis area) rewards designs that use less silicon.
- **Correctness first, then area.** The area bonus is only paid on designs that already pass, so the model
  cannot trade function for size.
- **Small model, small GPU.** 4-bit QLoRA, vLLM generation and checkpoint-every-5-steps training that pauses and
  resumes around normal desktop use. No cloud GPUs.
- **Clean evaluation.** VerilogEval v2 is held out: it is used for evaluation only, never for RL training.

## Method

```
spec ──► policy (Qwen2.5-Coder-1.5B + LoRA) ──► G samples ──► extract `module TopModule`
                                                                  │
                         ┌────────────────────────────────────────┤
                         ▼                                        ▼
         Icarus Verilog (iverilog -g2012, 30 s timeout)    Yosys synth_xilinx -family xc7
           pass / fail / compile error / timeout             LUTs + FFs, carry, DSP, BRAM, depth
                         │                                        │
                         └──────────────► reward ◄────────────────┘
                                            │
                                 GRPO update (group-relative advantages)
```

**Reward** (`vrl/reward.py`)

| Outcome | Reward |
|---|---|
| Passes the testbench (`Mismatches: 0`) | 1.0 |
| Compiles and runs but fails (or times out) | 0.1 |
| Does not compile, or no code found | 0.0 |
| Area bonus, passing designs only | `+ w · clip((ref_size − size) / ref_size, −1, 1)` with size = LUTs + FFs |

The simulation flags and pass rule match the official VerilogEval flow. The harness itself is validated by
running every reference solution through it: **152/156 references pass** on Icarus 12 (the four that fail are
excluded from evaluation) and 148/156 synthesize (`data/ref_stats.jsonl`).

## Results

VerilogEval v2, spec-to-RTL, 152 problems, n = 5 samples per problem, temperature 0.8, top-p 0.95.
pass@k uses the unbiased estimator of Chen et al. (2021).

| Model | Training | pass@1 | pass@5 | Compile errors | Median size vs reference |
|---|---|---:|---:|---:|---:|
| Qwen2.5-Coder-0.5B-Instruct | none (baseline) | 1.6% | 5.3% | 77% | 1.00× |
| Qwen2.5-Coder-1.5B-Instruct | none (baseline) | **10.3%** | **23.0%** | 50% | 1.00× |
| Qwen2.5-Coder-1.5B-Instruct | GRPO, correctness reward | TBD | TBD | TBD | TBD |
| Qwen2.5-Coder-1.5B-Instruct | GRPO, correctness + area reward | TBD | TBD | TBD | TBD |

Size is LUTs + FFs after Yosys `synth_xilinx` for 7-series, on passing designs only; lower is better.
Raw summaries are in [`results/`](results/).

**What the baseline shows.** Half of the 1.5B model's samples do not compile, and another 37% compile but fail
the testbench. That is a lot of easy signal for RL: the 0.1 compile reward pushes toward valid
SystemVerilog first, and the pass reward then pushes toward correct behaviour.

<details>
<summary>Baseline outcome breakdown (760 samples per model)</summary>

| Model | pass | fail | compile error | no code |
|---|---:|---:|---:|---:|
| 0.5B | 12 | 116 | 587 | 45 |
| 1.5B | 78 | 283 | 380 | 19 |

Peak whole-card VRAM during 1.5B evaluation with vLLM: about 6.4 GB (including about 1.4 GB used by the
Windows desktop). Generating all 760 samples took 115 s.
</details>

## Roadmap

- [x] **Week 0:** WSL2 + Unsloth + vLLM setup, simulation and synthesis harness, reference validation, baselines
- [x] GRPO training loop with pause/resume, auto-start at login, checkpoint every 5 steps
- [ ] **Training data:** open Verilog problems with testbenches beyond VerilogEval, decontaminated against it
- [ ] **RL run 1:** correctness-only reward (pass@1 / pass@5 vs baseline: TBD)
- [ ] **RL run 2:** correctness + area reward (area vs reference: TBD)
- [ ] Ablations: group size, compile-reward value, area weight
- [ ] Release LoRA adapters on the Hugging Face Hub
- [ ] Web demo: base vs trained model side by side, with simulation and synthesis results
- [ ] Write-up: what RL changed (error types, design size, failure cases)

## Repository layout

| Path | What it does |
|---|---|
| `vrl/sim.py` | Runs a candidate against a VerilogEval testbench, same flags and pass rule as the official flow |
| `vrl/synth.py` | Yosys `synth_xilinx` for 7-series: LUTs, flip-flops, carry, DSP, BRAM, logic depth |
| `vrl/reward.py` | GRPO reward: 1.0 pass, 0.1 compiles but fails, 0 otherwise, plus an optional size bonus for passing designs |
| `dataset/` | Builds the RL training set (`data/train_rl.jsonl`, `val_rl.jsonl`, `train_sft.jsonl`) from CodeV-R1 and VeriThoughts: generated testbenches, decontaminated against VerilogEval and RTLLM. See `dataset/README.md` |
| `scripts/check_refs.py` | Runs every reference solution through the harness (should be ~100%) and records reference sizes |
| `scripts/eval_model.py` | pass@1 / pass@5 and size-vs-reference for any model or LoRA checkpoint (vLLM) |
| `scripts/sft_train.py` | SFT warm-up (Unsloth 4-bit QLoRA, TRL SFTTrainer), same pause/resume design; merges to 16-bit at the end |
| `scripts/grpo_train.py` | Unsloth GRPO trainer: 4-bit QLoRA, frequent checkpoints, clean pause, auto-resume, `--stop-every` for periodic evals |
| `scripts/check_data.py` | Training-data gate: drops rows that overlap VerilogEval and rows whose code/reference fails its testbench |
| `scripts/run_training.sh` | Runs the job queue in `train.env` (`jobs/*.env`), at lowest CPU priority, never twice |
| `scripts/promote_best.py` | Picks a GRPO checkpoint on *validation* only (near-ties re-scored at n=20; area stages: smallest designs that keep pass@1) and merges it |
| `scripts/collect_results.py` | All eval summaries into `results/all_results.csv` and `results/pass_vs_luts.csv` |
| `scripts/size_stats.py` | Size vs reference on problems whose reference has >= 16 LUTs+FFs (median, mean, % smaller) |
| `scripts/make_area_data.py` | Area-stage data: RL problems with reference >= 16 LUTs+FFs, 200 held out as a size set (`data/val_area.jsonl`) |
| `scripts/area_baselines.sh` | Size baselines on `val_area` (SFT, correctness model, area stage v1) |
| `scripts/make_opt_data.py` | Optimizer-task data (spec + correct reference, "rewrite it smaller"), built only if area v2 shows no clear size gain |
| `jobs/*.env` | One file per training stage: SFT, GRPO (correctness), GRPO (area), GRPO (area v2) |
| `setup/*.sh` | WSL setup, baseline runner with VRAM logging, training smoke-test watcher and status probe |
| `tests/` | CPU tests for the reward pipeline (run in CI on every push) |
| `windows/*.ps1` | Auto-resume at login, pause, resume, status |

## Reproduce

Hardware used: RTX 4060 8 GB, Windows + WSL2 Ubuntu 24.04, Icarus Verilog 12.0, Yosys 0.33.


### 1. Windows side (PowerShell, once)

```powershell
wsl --install -d Ubuntu-24.04   # skip if you already have it; reboot if asked
wsl --update
```

Keep your normal NVIDIA Windows driver up to date. Do not install an NVIDIA driver inside WSL.

### 2. Inside Ubuntu (WSL)

Copy or clone this folder to `~/verilog-rl` (keep it in the Linux filesystem, not under `/mnt/c`, or
simulation and training get much slower), then:

```bash
cd ~/verilog-rl
bash setup/wsl_setup.sh
source .venv/bin/activate
python -m scripts.check_refs --verilog-eval ~/verilog-eval     # expect 152/156 pass (4 references fail on Icarus 12; they are skipped)
```

### 3. Baseline numbers (about 10 to 30 minutes)

```bash
python -m scripts.eval_model --model Qwen/Qwen2.5-Coder-1.5B-Instruct --tag base-1.5b
python -m scripts.eval_model --model Qwen/Qwen2.5-Coder-0.5B-Instruct --tag base-0.5b
```

Results land in `results/<tag>.summary.json`. If vLLM runs out of memory, lower `--gpu-mem` (try 0.5).

### 4. Training smoke test and auto-resume

```powershell
powershell -ExecutionPolicy Bypass -File windows\install_autostart.ps1   # run from a Windows copy of the windows\ folder
powershell -File windows\resume_training.ps1                            # start now
powershell -File windows\status.ps1                                     # steps/hour, peak VRAM, last log lines
```

The smoke test (`jobs/smoke.env`, 30 GRPO steps) measures real VRAM use and steps per hour on the 4060
while you use the PC. **The smoke-test adapter is throwaway: it trains on benchmark problems.**

### 5. Training queue

`train.env` lists the stages to run in order (`JOBS="sft grpo grpo-area grpo-area2 grpo-area3"`); each is a file in `jobs/`.
Check the data first, then let the queue run:

```bash
python -m scripts.check_data data/train_sft.jsonl --kind sft --clean data/train_sft.clean.jsonl
python -m scripts.check_data data/train_rl.jsonl  --kind rl  --clean data/train_rl.clean.jsonl
python -m scripts.check_data data/val_rl.jsonl    --kind rl  --clean data/val_rl.clean.jsonl
```

| Stage | Starts from | Data | After it |
|---|---|---|---|
| `sft` | Qwen2.5-Coder-1.5B-Instruct | `train_sft.split.jsonl` | VerilogEval eval (`sft-1.5b`), merged model in `runs/sft/merged` |
| `grpo` | `runs/sft/merged` | `train_rl.split.jsonl`, area weight 0 | evals every 100 steps (`rl-<step>`, `rl-<step>-val`); best by validation merged to `runs/grpo/merged-best` |
| `grpo-area` | `runs/grpo/merged-best` | `train_rl.split.jsonl`, area weight 0.3 | evals every 100 steps (`area-<step>`), then `results/pass_vs_luts.csv` |
| `grpo-area2` | `runs/grpo/merged-best` | `train_rl.area.jsonl` (reference >= 16 LUTs+FFs, 1,812 problems), area weight 0.5 | evals every 100 steps (`area2-<step>`, plus the held-out size set `val_area.jsonl`, 200 problems); the smallest designs on `val_area` among checkpoints within 1.5 points of the correctness model's validation pass@1 are merged to `runs/grpo-area2/merged-best` |
| `grpo-area3` (only if v2 shows no clear size gain) | `runs/grpo/merged-best` | `train_rl.opt.jsonl`: optimizer task, rewrite a given correct design with fewer LUTs+FFs | evals every 100 steps on `val_area.opt.jsonl` (`area3-<step>-opt`); baseline: correctness model zero-shot (`rl-500-opt-n20`) |

A stage whose data file is missing waits quietly; the next login tries again.

### Living with it

- Training starts by itself 3 minutes after each login and picks up from the last checkpoint
  (or the evaluation that was due).
- Checkpoints every 5 steps, so switching the PC off loses at most a few minutes of training.
- Before gaming or other GPU-heavy work: `windows\pause_training.ps1`. It stops training and any running
  evaluation, and nothing restarts until the next login or `windows\resume_training.ps1`.
- If apps stutter, lower `GPU_MEM` in `train.env` (default 0.5 of 8 GB) and fewer `REWARD_WORKERS`.
- Remove autostart with `windows\uninstall_autostart.ps1`.
- If you edit files with a Windows editor, keep Unix line endings (LF); shell scripts break with CRLF.

## Tests

The reward pipeline (extraction, simulation, synthesis, reward shaping, pass@k) has CPU-only tests that run
on GitHub Actions on every push, with the same Icarus and Yosys versions as the training machine:

```bash
sudo apt-get install -y iverilog yosys
python -m pip install pytest
python -m pytest
```

## Artifacts policy

Checkpoints, LoRA adapters and raw generations are not committed (see `.gitignore`). The training JSONL files in
`data/` are committed so the training machine can pull them; CI rejects weight files, data files over 50 MB and
any other file over 5 MB. Adapters and the dataset will also be published on the Hugging Face Hub and linked here.

## Acknowledgements

- [VerilogEval v2](https://github.com/NVlabs/verilog-eval) (NVIDIA) for the benchmark and evaluation protocol
- [Qwen2.5-Coder](https://github.com/QwenLM/Qwen2.5-Coder), [Unsloth](https://github.com/unslothai/unsloth),
  [TRL](https://github.com/huggingface/trl), [vLLM](https://github.com/vllm-project/vllm)
- [Icarus Verilog](https://github.com/steveicarus/iverilog) and [Yosys](https://github.com/YosysHQ/yosys)

## License

MIT, see [LICENSE](LICENSE).
