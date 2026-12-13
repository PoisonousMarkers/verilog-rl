# verilog-rl

[![reward-pipeline](https://github.com/PoisonousMarkers/verilog-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/PoisonousMarkers/verilog-rl/actions/workflows/ci.yml)

**Reinforcement learning that teaches a 1.5B-parameter model to write correct Verilog, on a single 8 GB GPU.**

**[Demo gallery](https://huggingface.co/spaces/PoisonousMarkers/verilog-rl-demo)** (nothing to install) ·
**[Model weights](https://huggingface.co/PoisonousMarkers/verilog-rl-qwen2.5-coder-1.5b-grpo)** ·
[run the live demo yourself](demo/README.md)

![The demo: a saturating-adder spec is given to the RL-tuned and the base model; the RL-tuned answer passes 999 of 999 simulated cycles, the base answer does not compile](docs/demo.gif)

The demo gives one spec to the RL-tuned model and to the base model, then simulates and synthesizes both answers.
Recorded live on a CPU; about 40 seconds of generation are skipped. One example is an anecdote, the table is the
measurement.

| pass@1 (chance that one sample is correct) | Base | SFT | SFT + GRPO | Gain from GRPO |
|---|---:|---:|---:|---|
| **VerilogEval v2**, 152 held-out problems | 10.3%<br>[7.0, 14.0] | 20.9%<br>[16.0, 26.1]<br>seeds 20.1 to 22.1 | **24.1%**<br>[18.7, 29.7]<br>seeds 23.7 to 24.7 | **+3.2 points**<br>[+0.7, +5.7] |
| **Validation**, 64 twin-free problems | 14.5%<br>[9.5, 20.1] | 47.2%<br>[37.3, 57.2]<br>seeds 46.9 to 47.6 | **52.4%**<br>[41.6, 63.1]<br>seeds 52.0 to 52.7 | **+5.2 points**<br>[+2.3, +7.9] |

Means over three training seeds, with the lowest and highest seed; brackets are 95% bootstrap intervals over problems.
GRPO beats SFT in all three seeds ([`results/seeds.md`](results/seeds.md)).

![pass@1 for the base model, after SFT and after SFT + GRPO, on VerilogEval and on validation](results/figures/headline.png)

- **Read with care:** GRPO makes right answers more frequent on problems already within reach; it does not solve new ones.
  Validation problems come from the same source as the training data, so VerilogEval is the harder, fairer test.
- **What did not work:** training for smaller designs ([`area_findings.md`](results/area_findings.md)) and a
  state-machine round on synthetic data ([`fsm_round.md`](results/fsm_round.md)).
- **Full write-up:** [`results/final_results.md`](results/final_results.md).

## Overview

Qwen2.5-Coder-1.5B-Instruct is trained with GRPO, where the reward comes from real EDA tools: Icarus Verilog
simulates each generated design against a testbench, and Yosys synthesizes passing designs for a Xilinx
7-series FPGA to count LUTs and flip-flops. The whole loop runs on a single 8 GB RTX 4060
under WSL2, while the PC stays usable as a desktop.

> **Status:** SFT warm-up and correctness GRPO are done and evaluated, with three training seeds. On size ("area"), four reward designs and two
> rounds of best-of-n distillation gave no gain; only inference-time search with an equivalence check does.
> A round on synthetic state machines did not carry over to VerilogEval.
> Every number below comes from a file in [`results/`](results/); what each one does and does not show is spelled
> out in [What these numbers do and do not show](#what-these-numbers-do-and-do-not-show).

## Why this is interesting

- **Verifiable rewards for hardware.** Code-generation RL usually checks unit tests. Here the "unit test" is a
  cycle-accurate simulation, and a second signal (post-synthesis area) rewards designs that use less silicon.
- **Correctness first, then area.** The area bonus is only paid on designs that already pass, so the model
  cannot trade function for size.
- **Small model, small GPU.** 4-bit QLoRA, vLLM generation and checkpoint-every-5-steps training that pauses and
  resumes around normal desktop use. No cloud GPUs.
- **Clean evaluation.** VerilogEval v2 is held out: it is used for evaluation only, never for training, and the
  training data is decontaminated against it. Checkpoints are picked on a separate validation set.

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

The full tables, figures and failure analysis are in [`results/final_results.md`](results/final_results.md).

### Correctness

VerilogEval v2, spec-to-RTL, 152 of the 156 problems (the four whose own reference fails on Icarus 12 are left
out, so these are not directly comparable to numbers published on all 156), n = 5 samples per problem,
temperature 0.8, top-p 0.95. This table is the original training run (seed 3407), the model used in all later
experiments; the means over three seeds are at the top of this page and in [`results/seeds.md`](results/seeds.md). pass@k uses the unbiased estimator of Chen et al. (2021).

| Model | Training | pass@1 (95% interval) | pass@5 | Compile errors |
|---|---|---:|---:|---:|
| Qwen2.5-Coder-0.5B-Instruct | none | 1.6% | 5.3% | 77% |
| Qwen2.5-Coder-1.5B-Instruct | none | 10.3% (7.0 to 14.0) | 23.0% | 50% |
| Qwen2.5-Coder-1.5B-Instruct | SFT warm-up (3,985 easy problems, 2 epochs) | 20.1% (15.1 to 25.4) | 37.5% | 19% |
| Qwen2.5-Coder-1.5B-Instruct | SFT, then GRPO correctness reward (step 500 of 600) | **24.7%** (19.0 to 30.7) | 37.5% | 15% |

Intervals are bootstrap intervals over problems (`scripts/bootstrap_ci.py`, 10,000 resamples). The gain from
GRPO over SFT, paired on the same problems, is **+4.6 points (95% interval +1.5 to +7.6, p = 0.008)**: 33 problems
improved, 11 got worse, 108 did not change. This was the largest gain of the three seeds; the mean is +3.2 (+0.7 to +5.7).

The GRPO checkpoint was chosen on the validation set, not on VerilogEval. On VerilogEval the six evaluated
checkpoints (steps 100, 200, 300, 400, 500, final) scored 21.5%, 23.6%, 22.9%, 24.1%, 24.7% and 24.5% pass@1, so
the chosen one also happens to be the best of them. The two later seeds scored 23.9% and 23.7%, so "about 24%" is the
fair reading.

Validation (`data/val_rl.jsonl`, 97 problems from the same pool as the training data, n = 20):

| Model | pass@1, all 97 | pass@1, 64 twin-free problems | pass@20, all 97 |
|---|---:|---:|---:|
| Base | 20.7% (15.9 to 25.8) | 14.5% (9.5 to 20.1) | |
| SFT | 56.2% (48.2 to 64.0) | 46.9% (37.0 to 56.9) | 78.4% |
| SFT + GRPO (step 500) | 62.1% (53.5 to 70.4) | 52.3% (41.5 to 63.1) | 77.3% |
| Paired gain | +5.8 (+3.3 to +8.5) | +5.5 (+2.2 to +8.8, p = 0.002) | |

A third of the validation problems have a functional twin in the training data (see below), so the twin-free
column is the honest absolute number. The gain from GRPO is the same size with or without them.

**What RL changed.** GRPO raised pass@1 (the chance that one sample is right) and cut compile errors, but pass@5
on VerilogEval did not move and pass@20 on validation did not either. The model did not learn to solve problems
it could not solve before; it became more reliable on the ones it could. The GRPO run was small: 500 steps of
2 prompts x 4 samples at learning rate 5e-6, about 1,000 of the 4,172 RL problems, each seen once.

### State machines (a round that did not work)

State machines are the clearest weak spot (34 VerilogEval problems, under 1% solved per sample), and the training data
held almost none. A further SFT + GRPO round on 2,400 generated state machines raised pass@1 on held-out synthetic ones
from 0.6% to 11.7%, but on the VerilogEval ones only from 0.6% to 2.5% (n = 20, p = 0.15, not significant), while
VerilogEval overall fell from 24.4% to 22.0% (p = 0.03). The earlier model was kept. Details:
[`results/fsm_round.md`](results/fsm_round.md).

### Size (LUTs + flip-flops)

Size is LUTs + FFs after Yosys `synth_xilinx` for 7-series, on passing designs only; lower is better. Measured on
`val_area`: 200 problems with a reference of at least 16 LUTs+FFs. Full write-up:
[`results/area_findings.md`](results/area_findings.md).

- **Training for size did not work (four attempts).** Adding an area term to the reward (two variants), an
  "optimize this design" task, and a bloated-input variant left size unchanged: the median size ratio to the
  reference is 1.00 for every model. The reason is measurable: 84% of passing samples synthesize to exactly the
  reference size, because Yosys/ABC maps different but equivalent RTL to the same netlist.
- **Searching at inference time does.** Sampling n designs and keeping the smallest one that passes the testbench
  and the equivalence check beats the reference on 1.5% of `val_area` problems at n = 1, 4.0% at n = 5 and 8.5%
  (17 of 200) at n = 20. Counting only formally proven designs: 1.5%, 3.0% and 6.5% (13 of 200); the rest are
  sequential designs that agree with the reference for 20 cycles. This is an oracle search: the pick uses the
  testbench and the reference design.
- **Distilling that search back into the model did not** (two rounds of training on the model's own smallest
  verified samples, [`results/distill_round2.md`](results/distill_round2.md)). Correctness held (validation
  pass@1 62.1% -> 63.0% -> 62.2%, paired change after round 2 +0.1 points, interval -2.1 to +2.3), the share of
  passing designs smaller than the reference stayed at 6 to 6.5%, and best-of-20 stayed at 8.0%.

### What these numbers do and do not show

- **Three seeds for SFT and correctness GRPO, one for everything else.** The area, distillation and state-machine
  experiments were each run once. Three seeds show that the main result repeats, not how wide the spread really is. The
  intervals cover which problems and samples were drawn, not the choice of seed. They come from the per-problem counts in `results/<tag>.counts.json`
  (`python -m scripts.bootstrap_ci diff sft-1.5b rl-500`), so they can be recomputed from this repository.
- **The validation set overlaps the training pool in function.** The build removes exact and near-duplicate code,
  but 33 of the 97 validation problems still have a functional twin in training (same ports, equivalent
  reference, different wording), 28 of them with the twin's solution in the SFT data
  (`scripts/val_twins.py`, [`results/val_twins.json`](results/val_twins.json)). The absolute validation numbers
  are therefore optimistic (62.1% on all 97, 52.3% on the 64 twin-free problems); the SFT-to-GRPO gain is the same
  on both.
- **`val_area` was not held out from the correctness model.** Its 200 problems were taken from the RL training
  split after the correctness stage, so that GRPO run could sample them (rewards only, never the reference
  solution). Only the area stages from v2 on and distillation never trained on them. 13 of them also have a twin
  in the RL training problems.
- **"Equivalent" is a proof only for combinational designs** and for sequential designs where induction closes.
  Otherwise the check is bounded: no difference in the first 20 clock cycles from the all-zero register state.
  `vrl/equiv.py` reports the two separately. Of the 79 smaller-than-reference samples from the correctness model
  that pass the check on `val_area`, 68 are full proofs and 11 are bounded only.
- **VerilogEval decontamination** is by text, code, interface and behaviour (a candidate with a VerilogEval
  problem's ports that passes its testbench is dropped; see [`dataset/README.md`](dataset/README.md)). A reworded
  benchmark problem with renamed ports would get through the behaviour check. A later check with the equivalence
  checker (`scripts/verilogeval_twins.py`, `results/verilogeval_twins.json`) found one VerilogEval problem,
  `Prob022_mux2to1`, with a functional twin in the SFT data, and none for the validation sets.
- **Where it still fails.** State machines are essentially unsolved (34 VerilogEval problems, under 1% after RL),
  and a training round aimed at them did not fix it; see [`results/failure_analysis.md`](results/failure_analysis.md) and
  [`results/fsm_round.md`](results/fsm_round.md).
- The SFT row on VerilogEval was measured with the adapter on the base model; the GRPO rows with the adapter on
  the merged SFT model. On validation both use the merged model.

<details>
<summary>Outcome breakdown on VerilogEval (760 samples per model)</summary>

| Model | pass | fail | compile error | no code | timeout |
|---|---:|---:|---:|---:|---:|
| 0.5B base | 12 | 116 | 587 | 45 | 0 |
| 1.5B base | 78 | 283 | 380 | 19 | 0 |
| 1.5B SFT | 153 | 445 | 146 | 15 | 1 |
| 1.5B SFT + GRPO (step 500) | 188 | 442 | 112 | 18 | 0 |

Peak whole-card VRAM during 1.5B evaluation with vLLM: about 6.4 GB (including about 1.4 GB used by the
Windows desktop). Generating all 760 samples took 115 s.
</details>

## Roadmap

- [x] **Week 0:** WSL2 + Unsloth + vLLM setup, simulation and synthesis harness, reference validation, baselines
- [x] GRPO training loop with pause/resume, auto-start at login, checkpoint every 5 steps
- [x] **Training data:** 8,157 open Verilog problems with generated testbenches, decontaminated against VerilogEval and RTLLM
- [x] **SFT warm-up and RL run 1:** correctness-only reward (VerilogEval pass@1 10.3% -> 20.1% -> 24.7%)
- [x] **RL run 2:** correctness + area reward (no size gain; see `results/area_findings.md`)
- [x] Best-of-n distillation for size (two rounds, no gain; see `results/distill_round2.md`)
- [x] Error bars for the headline numbers; validation numbers on the twin-free subset
- [x] More than one training seed (three; GRPO beats SFT in each, see `results/seeds.md`)
- [x] State-machine round on synthetic data (no significant gain on VerilogEval; see `results/fsm_round.md`)
- [ ] Deduplicate the validation set by function in the dataset build
- [ ] Ablations: group size, compile-reward value, area weight
- [x] Release the GRPO model (merged weights) on the Hugging Face Hub, with a demo gallery
- [ ] Release the LoRA adapters and the dataset on the Hugging Face Hub
- [ ] Web demo: base vs trained model side by side, with simulation and synthesis results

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
| `scripts/bootstrap_ci.py` | Error bars: pass@1 intervals and paired differences, resampling problems (`results/<tag>.counts.json`) |
| `scripts/headline.py`, `scripts/fsm_seeds_report.py` | Table and chart at the top of this page (all seeds); numbers behind `results/seeds.md` and `results/fsm_round.md` |
| `dataset/gen_fsm.py`, `scripts/make_fsm_data.py` | Synthetic state machines with references and testbenches, and the data mixes for that round |
| `scripts/val_twins.py` | Finds held-out problems with a functional twin in the training pool (`results/val_twins.json`) |
| `vrl/equiv.py` | Equivalence check against the reference with Yosys: full proof, or bounded (20 cycles) for sequential designs where induction does not close |
| `scripts/best_of_n.py`, `scripts/verify_smaller.py` | Smallest verified sample out of n; share of "smaller" designs that pass the equivalence check |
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

`train.env` lists the stages to run in order (`JOBS="sft grpo grpo-area grpo-area2 ..."`); each is a file in `jobs/`.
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

The reward pipeline (extraction, simulation, synthesis, equivalence check, reward shaping, pass@k, error bars) has CPU-only tests that run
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
