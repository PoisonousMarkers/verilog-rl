# Best-of-n distillation (expert iteration), rounds 1 and 2

Round 1: rl-500 samples (n=8, temperature 0.8) on the 3,972 RL-split train problems (val_area and val_rl
excluded); per problem, the target is the smallest passing sample that is proven equivalent to the reference
when smaller than it, else the smallest passing sample at or above reference size (never the reference text);
LoRA SFT from rl-500, lr 2e-5, 1 epoch. Round 2: the same with the round-1 model's samples (n=8, all 3,972
problems), targets taken over the samples of both rounds, LoRA SFT from the round-1 merged model.
Pipeline: scripts/make_distill_data.py, scripts/distill_round2.sh.

## Targets

| | problems with a pass | target rows | target beats the reference | at reference | above |
|---|---:|---:|---:|---:|---:|
| Round 1 | 2,299 | 2,280 | 198 (8.7%) | 2,019 | 63 |
| Round 2 | 2,448 | 2,423 | 254 (10.5%) | 2,100 | 69 |

Round 2 checked 1,679 smaller candidates, 1,449 proven (counted as equivalent: proven, or for sequential designs
passing the 20-cycle bounded check).

## Results (n=20 unless marked)

| | rl-500 | distill r1 | distill r2 |
|---|---:|---:|---:|
| val_rl pass@1 | 62.1% | 63.0% | 62.2% |
| val_rl pass@20 | 77.3% | 79.4% | 79.4% |
| val_area pass@1 | 32.4% | 33.2% | 34.0% |
| val_area % smaller, raw / equivalence-checked | 6.3% / 6.1% | 6.9% / 6.35% | 6.95% / 6.5% |
| val_area size/ref, mean over designs <= 3x ref | 0.995 | 0.997 | 1.008 |
| val_area share of passing designs above ref | 6.1% | 5.4% | 5.8% |
| VerilogEval pass@1 (n=5, report only) | 24.7% | 23.6% | 23.4% |

Plain means of size/ref are dominated by one problem whose samples are 23-25x the reference (1.009 / 1.089 /
1.098), so the table trims at 3x. Correctness held in both rounds; the share of smaller designs moved by about
half a point, which is inside the run-to-run noise at this sample size. **Conclusion: two rounds of best-of-n
distillation did not make single samples smaller.** The model learns its own smallest designs only about as
often as it already produced them; the 8.7-10.5% of targets that beat the reference are too few to shift the
policy in one epoch at lr 2e-5.

## Best-of-n with the equivalence check, val_area

Smallest passing sample among the first n, smaller-than-reference counted only if equivalence-checked
(scripts/best_of_n.py). Share of the 200 problems where the pick beats the reference:

| n | rl-500 | distill r1 | distill r2 |
|---:|---:|---:|---:|
| 1 | 1.5% | 2.5% | 3.0% |
| 5 | 4.0% | 4.5% | 5.5% |
| 20 | 8.5% | 8.0% | 8.0% |

Problems solved: n=20 54.0% / 53.5% / 53.0%.

## Caveats (from the review, PR 1)

- Best-of-n is an oracle search: it uses the reference testbench to filter and the reference design for the
  equivalence check, so it measures what search plus a verifier can reach, not what the model does alone.
- "Equivalent" for sequential designs means bounded to 20 cycles unless induction succeeds.
- val_area problems were sampled during the correctness GRPO stage (they come from the RL split), so it is not
  fully held out from RL training; it is held out from the distillation targets.
- 33 of 97 val_rl problems have a functional twin in training; twin-free val_rl scores are to be added with
  scripts/val_twins.py and bootstrap intervals with scripts/bootstrap_ci.py once PR 1 is merged.
