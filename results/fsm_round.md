# FSM round: synthetic state machines, SFT then GRPO with a dense reward

**Result: it did not work as hoped.** The model learned the synthetic state machines partly (0.6% -> 11.7% pass@1 on
held-out ones), but on the real test, the 34 VerilogEval FSM problems, the change is 0.6% -> 2.5%, which is not
statistically significant (p = 0.15), and VerilogEval overall dropped by 2.4 points (p = 0.03). No checkpoint met the
rule of keeping val_rl within 1.5 points of rl-500. **rl-500 stays the project's best model.**

Numbers: results/fsm_round.json (scripts/fsm_seeds_report.py), selection: results/fsm_best.json, data:
results/data_fsm.json, diagnosis that motivated the round: results/fsm_diagnosis.md. Intervals are 95% bootstrap over
problems; differences are paired.

## Setup

* **Data** (dataset/gen_fsm.py): 2,400 random machines with spec, reference and testbench, split 1,200 SFT / 1,000 RL /
  200 held out (val_fsm). Families: transition table, arrows, prose, bit-pattern detector, other behaviour-only specs,
  next-state logic only, timers. The split groups by canonical machine, so no held-out machine is in training under other
  names or wording. Dropped for VerilogEval overlap: 34 that were the same machine up to port names, 80 that shared a run
  of text or code.
* **fsm-sft**: from rl-500, 1,200 FSM rows + 600 original SFT rows, lr 5e-5, 2 epochs.
* **fsm-grpo**: from fsm-sft, 400 steps, 8 samples per prompt, 997 FSM + 427 original RL rows. Reward: pass 1.0; compiles
  but fails 0.1 + 0.5 x (match fraction above the best constant-output design, rescaled); otherwise 0.

## Validation (pass@1, n=20)

| model | val_fsm (200) | val_rl (97) | val_rl twin-free (64) |
|---|---|---|---:|
| rl-500 (start) | 0.6% [0.3, 1.0] | 62.1% [53.5, 70.4] | 52.3% |
| fsm-sft | 7.5% [5.2, 10.0] | 55.9% [48.1, 63.4] | 46.1% |
| fsm-grpo 100 | 9.2% [6.5, 12.1] | 56.3% [48.4, 63.8] | 46.8% |
| fsm-grpo 200 | 12.1% [8.7, 15.7] | 56.7% [48.7, 64.4] | 47.2% |
| **fsm-grpo 300 (selected)** | 11.7% [8.4, 15.2] | 57.4% [49.3, 65.1] | 47.7% |
| fsm-grpo 400 | 11.9% [8.6, 15.4] | 57.4% [49.3, 65.2] | 47.8% |

* The damage to ordinary problems came from the SFT stage (-6.2 points, p < 0.001), which put val_rl back at the level of
  the original SFT model (56.2%). GRPO won back 1.5 points in 300 steps.
* FSM gains from GRPO levelled off after step 200.
* **Selection:** the floor was 60.6% on val_rl and nothing reached it. The fallback written before training (highest val_rl,
  ties to the earlier step) picked step 300, which is 4.7 points below rl-500 on val_rl (p = 0.007).

val_fsm by family, rl-500 -> fsm-sft -> selected:

| family | problems | rl-500 | fsm-sft | selected |
|---|---:|---:|---:|---:|
| arrows | 35 | 0.3% | 19.0% | 27.3% |
| prose | 33 | 1.2% | 15.8% | 24.1% |
| table | 43 | 0.0% | 3.8% | 6.9% |
| timer | 13 | 0.0% | 3.9% | 5.4% |
| next-state logic only | 29 | 1.0% | 1.4% | 3.8% |
| pattern detector | 31 | 0.5% | 1.9% | 2.9% |
| other behaviour-only | 16 | 1.6% | 0.3% | 1.3% |

The model learned to copy explicitly listed transitions into a case statement. It did not learn to read them out of a
table reliably, or to work out the states from a description of behaviour.

## VerilogEval (test, run once on the selected model)

| category | problems | rl-500 n=20 | selected n=20 | difference (95%) | p |
|---|---:|---:|---:|---|---:|
| **FSM** | 34 | 0.6% | 2.5% | +1.9 [-0.4, +4.9] | 0.15 |
| combinational logic | 60 | 44.8% | 39.8% | **-5.1 [-8.3, -1.9]** | 0.001 |
| arithmetic | 6 | 37.5% | 26.7% | -10.8 [-17.5, -5.0] | (6 problems) |
| k-map / truth table | 8 | 9.4% | 2.5% | -6.9 [-16.9, -0.6] | (8 problems) |
| counter / shift register | 19 | 13.2% | 14.7% | +1.6 [-2.6, +5.8] | 0.43 |
| memory / other sequential | 25 | 17.8% | 16.4% | -1.4 [-8.0, +6.0] | 0.69 |
| all but FSM | 118 | 31.2% | 27.6% | **-3.6 [-6.1, -1.1]** | 0.005 |
| **all** | 152 | 24.4% | 22.0% | **-2.4 [-4.5, -0.3]** | 0.026 |

At n=5, as in the headline table: all 24.7% -> 22.2% (p = 0.12), FSM 0.6% -> 2.4% (p = 0.32).

* FSM samples at n=20: 17 of 680 pass, up from 4. Eight of those 17 are one problem (Prob110_fsm2). Seven problems have at
  least one pass after the round and one before; the one solved before (Prob121) no longer is.
* FSM compile errors fell from 196 to 134 of 680, but wrong-behaviour failures rose from 445 to 508: more of the FSM
  code compiles, and nearly all of it is still wrong.

## Caveats

* val_fsm measures the synthetic distribution, written by the same templates as the training data. VerilogEval FSM is the
  real test, and it did not move significantly.
* The selected checkpoint failed the val_rl rule. It is the fallback, not a model that won.
* One seed, one data mix, one learning rate. This does not show that synthetic FSM data cannot work, only that this recipe
  did not.
* Several categories are small (6 and 8 problems), and the categories are assigned by keywords. No correction was made for
  testing several categories.
* The synthetic templates were written without consulting VerilogEval prompts. The choice to work on FSMs, and the
  diagnosis, did come from VerilogEval results.

## If this is tried again

Untested ideas, in the order I would try them: more original rows and a lower learning rate in the SFT stage (the loss on
ordinary problems started there); skipping SFT and letting GRPO alone see FSM prompts; more weight on tables and
behaviour-only specs, where the model is still near zero.
