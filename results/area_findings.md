# Area track: findings

Goal: after correctness RL (GRPO, step 500 = "rl-500", val_rl pass@1 62.1% at n=20), make the designs smaller
in LUTs + flip-flops (Yosys 0.33 `synth_xilinx`, 7-series) without losing correctness. Size sets: val_area
(200 problems with reference >= 16 LUTs+FFs) and its optimization-format twin val_area.opt (196). Numbers below
are n=20 unless marked.

Two caveats on the terms used below (added after review, 2026-12-12):

* **"Held out".** val_area was carved out of the RL training split after the correctness stage, so rl-500 (and
  area v1) could sample these problems during GRPO: rewards only, never the reference solution, and that run
  touched about 1,000 of the 4,172 RL problems once each. Area v2 and later, and distillation, never trained on
  them. 13 of the 200 also have a functional twin among the RL training problems (results/val_twins.json).
* **"Verified" / "proven".** Checked against the reference with Yosys (miter + SAT; vrl/equiv.py). For
  combinational designs that is a proof. For designs with registers (96 of the 200 val_area problems) it was a
  bounded check: no difference in the first 20 cycles from the all-zero register state. Every count below was
  produced when both were called "proven". vrl/equiv.py now tries temporal induction and reports `proven` and
  `bounded` separately; rerunning scripts/verify_smaller.py and scripts/best_of_n.py on the saved samples gives
  the split (`smaller_full_proof`, `beats_ref_full_proof`).

## The pipeline leaves little room: Yosys/ABC normalizes designs

Of 4,296 passing rl-500 samples on the 1,781 opt-train problems (n=8), **84% synthesize to exactly the
reference size**, 2.8% are >= 15% bigger and 9.6% are smaller (341 of those 412 proven equivalent, over 115
problems; median reduction 33%). rl-500 and SFT samples on val_area look the same. Different but equivalent
RTL mostly maps to the same netlist, so for most problems size is fixed by function, and a size reward has
nothing to differentiate. Where a smaller design exists, it is usually a different architecture, found rarely.

## v1, v2: spec-to-RTL with an area term (negative)

| Model | val_rl pass@1 | val_area pass@1 | val_area size/ref (mean) | val_area % smaller raw / verified |
|---|---:|---:|---:|---:|
| SFT | 56.2% | 29.1% | 1.070 | 6.6% / 6.4% |
| rl-500 (correctness GRPO) | 62.1% | 32.4% | 1.009 | 6.3% / 6.1% |
| v1 final (area weight on all RL problems) | — | 32.7% | 1.026 | 6.4% / 6.0% |
| v2 step 100, selected (ref >= 16, weight 0.5, 4 gens) | 62.0% | 32.6% | 1.024 | 6.5% / 6.2% |
| v2 final | 62.3% | 32.8% | 1.045 | 6.3% / 6.0% |

Correctness held, size did not move (medians 1.0 throughout). 94-97% of "smaller" designs proved equivalent,
so this was no reward hacking, just no signal.

## v3: optimizer task, "rewrite this correct design smaller" (negative: copy collapse)

The prompt gives the reference; reward 1.0 for a pass, + up to 0.5 for a proven-smaller design, +/-0.2 rank.

| val_area.opt | pass@1 | copy rate (of passing) | size/ref | % smaller raw / verified |
|---|---:|---:|---:|---:|
| rl-500 zero-shot | 53.7% | 47.9% | 1.048 | 3.05% / 2.86% |
| v3 step 100 (n=5) | 90.9% | — | 1.054 | 0% / 0% |

The policy learned that returning the given design is a safe 1.0; when every sample in a group copies, GRPO's
group-relative advantage is zero and the size terms never act. Stopped at step 104. Training saw 14 smaller
samples in 1,600 (13 bonuses paid, 1 denied as a counterexample).

## v4 attempt: bloated inputs (not run: no data)

Plan: give the model its own correct-but-bloated designs (>= 15% bigger, proven equivalent). Yield: 66 rows at
>= 15%, 78 rows over 52 problems at >= 5%; 6 rows on val_area. Same cause as above: almost nothing is bigger.

## Inference-time search + formal check (positive, no training)

Best-of-n on val_area with rl-500 samples: pick the smallest passing sample, where smaller-than-reference
counts only if proven equivalent (scripts/best_of_n.py, results/rl-500-varea-n20.best_of_n.json).

| n | problems solved | pick size / ref (mean) | problems where the pick beats the reference |
|---:|---:|---:|---:|
| 1 | 33.0% | 0.998 | 1.5% |
| 5 | 44.5% | 0.998 | 4.0% |
| 20 | 54.0% | 0.980 | 8.5% |

On the 66 problems solved at every n, the share beating the reference goes 4.5% -> 7.6% -> 13.6% and the mean
size ratio 0.998 -> 0.990 -> 0.977. Sampling more and keeping the smallest verified design gives real
savings; the verifier is what makes "smaller" trustworthy (79 of 82 smaller samples passed the check; the other
3 would have been wrong answers). Read with care: this is an oracle search (the pick uses the testbench and the
reference design, so it shows what the samples contain, not a tool usable without a reference), 8.5% is 17
problems, and the share rises with n by construction.

## Next: best-of-n distillation (expert iteration)

Round 1: rl-500 samples (n=8) on all 3,972 RL-split train problems; target = smallest proven-equivalent passing
sample (else smallest passing at or above reference size; never the reference text); short LoRA SFT from rl-500.

Round 1 result (results/distill1*.json): correctness held, size did not improve yet.

| Model | val_rl pass@1 | VerilogEval pass@1 (n=5) | val_area pass@1 | val_area size/ref (mean) | val_area % smaller raw / verified |
|---|---:|---:|---:|---:|---:|
| rl-500 | 62.1% | 24.7% | 32.4% | 1.009 | 6.3% / 6.1% |
| distill round 1 | 63.0% | 23.6% | 33.2% | 1.089 | 6.9% / 6.4% |

All of these differences are within what resampling would give (no error bars yet; scripts/bootstrap_ci.py).
The mean size ratio went up, the median stayed 1.0. Round 2 and the error bars are in results/distill_round2.md:
two rounds did not make single samples smaller.
