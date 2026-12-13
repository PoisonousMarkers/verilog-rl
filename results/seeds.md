# Training seeds: does the result repeat?

**Yes.** SFT and correctness GRPO were rerun from scratch with two more seeds. GRPO has the
higher pass@1 in all three, on every set below. On VerilogEval the three GRPO models score 23.7% to 24.7% (mean 24.1%); on
the 97 validation problems they are within 0.2 points of each other.

Same data, settings, 600 GRPO steps and selection rule (validation only) each time; only `--seed` changes, in both stages,
and each GRPO run starts from its own seed's SFT model. 3407 is the original run. Numbers: results/seeds.json
(scripts/fsm_seeds_report.py). Intervals are 95% bootstrap over problems; gains are paired on the same problems.

## pass@1 per seed

**VerilogEval v2, 152 problems, n=5** (the headline setting)

| seed | SFT | SFT + GRPO | gain | p |
|---|---:|---:|---|---:|
| 3407 (step 500) | 20.1% | 24.7% | +4.6 [+1.5, +7.6] | 0.008 |
| 1 (step 600) | 20.4% | 23.9% | +3.6 [+0.7, +6.6] | 0.021 |
| 2 (step 600) | 22.1% | 23.7% | +1.6 [-1.2, +4.3] | 0.27 |
| **mean (range)** | **20.9%** (20.1 to 22.1) | **24.1%** (23.7 to 24.7) | **+3.2 [+0.7, +5.7]** | 0.014 |

**VerilogEval v2, n=20** (same models, four times the samples, so less sampling noise)

| seed | SFT | SFT + GRPO | gain | p |
|---|---:|---:|---|---:|
| 3407 | 20.7% | 24.4% | +3.7 [+1.9, +5.7] | <0.001 |
| 1 | 21.2% | 24.1% | +2.9 [+0.9, +5.0] | 0.006 |
| 2 | 21.7% | 24.2% | +2.5 [+0.4, +4.5] | 0.018 |
| **mean (range)** | **21.2%** (20.7 to 21.7) | **24.2%** (24.1 to 24.4) | **+3.0 [+1.3, +4.8]** | <0.001 |

**val_rl, n=20**

| seed | SFT, all 97 | GRPO, all 97 | gain | SFT, twin-free 64 | GRPO, twin-free 64 | gain |
|---|---:|---:|---|---:|---:|---|
| 3407 | 56.2% | 62.1% | +5.8 [+3.3, +8.5] | 46.9% | 52.3% | +5.5 [+2.2, +8.8] |
| 1 | 56.0% | 61.9% | +5.9 [+3.6, +8.4] | 47.6% | 52.0% | +4.5 [+1.9, +7.0] |
| 2 | 56.0% | 61.9% | +5.9 [+3.4, +8.4] | 47.2% | 52.7% | +5.6 [+2.1, +9.1] |
| **mean** | **56.1%** | **61.9%** | **+5.9 [+3.7, +8.1]** | **47.2%** | **52.4%** | **+5.2 [+2.3, +7.9]** |

Base model, for reference: VerilogEval 10.3% (n=5) and 9.8% (n=20); val_rl 20.7%, twin-free 14.5%.

## What this changes

* **Quote 24%, not 24.7%.** The original run was the luckiest of the three at n=5, and its gain (+4.6) was the largest. The
  mean gain on VerilogEval is about 3 points, not 4.6.
* **Seed 2's gain at n=5 is not significant by itself** (p = 0.27); its SFT model scored higher there. At n=20 all three are.
* **GRPO still does not solve new problems.** The share of VerilogEval problems solved at least once in 20 samples went
  48.0% -> 48.0%, 51.3% -> 47.4% and 47.4% -> 47.4%. It makes right answers more frequent on problems already within reach.

## Caveats

* Three seeds show that the result repeats; they are too few for a precise estimate of seed-to-seed spread, so a range is
  given and not an interval over seeds.
* In the mean rows the interval is a bootstrap over problems of the seed-averaged pass rate. It covers which problems are
  in the set, not the choice of seeds.
* The val_rl GRPO scores are of checkpoints selected on val_rl, so they are slightly optimistic. VerilogEval was not used
  for selection.
* The area, distillation and state-machine rounds were run with one seed each.
