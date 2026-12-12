# RL training data

Verilog problems for GRPO, in the same format as the VerilogEval v2 harness in `vrl/`:
a spec that asks for `module TopModule`, a reference solution `module RefModule`, and a testbench
whose top module `tb` instantiates both and prints `Mismatches: N in M samples`.
Problems overlapping VerilogEval or RTLLM were removed (see Decontamination).

## Files (in `data/`)

| File | Rows | Use |
|---|---|---|
| `train_rl.jsonl` | 8,157 | `scripts/grpo_train.py --data data/train_rl.jsonl` |
| `val_rl.jsonl` | 97 | held-out problems from the same pool (100 drawn, 3 removed by the training gate), for checkpoint selection. 33 of them have a functional twin in the training files: see Known limits |
| `train_sft.jsonl` | 8,157 | optional SFT warm-up: `{"spec", "code"}`, code is the verified reference as `TopModule` |
| `dataset_stats.json` | | counts by source, difficulty and every drop reason |

RL rows: `spec`, `test`, `ref`, `ref_size` (Yosys `synth_xilinx` 7-series LUTs + FFs of the reference, as
`vrl/synth.py` measures it; 0 if Yosys could not map it), plus `id`, `source`, `difficulty`
(`easy`/`medium`/`hard`), `kind` (`comb`/`seq`), `ref_synth` (full Yosys counts) and `samples`.
`grpo_train.py` reads only the first four.

## Contents

8,254 problems in all (8,157 training + 97 validation): 6,504 from VeriThoughts and 1,750 from CodeV-R1;
5,268 combinational and 2,986 sequential; heuristic difficulty
5,080 easy / 2,431 medium / 743 hard.
Median reference is 5 LUT+FF and ~360 characters; 179 references have `ref_size` 0
(no LUTs or flops after mapping, e.g. pure wiring). 13,202 candidates went in; the biggest drop reasons were
exact duplicates, over-long specs, HDLBits-style `top_module` designs and constant-output references.
Decontamination removed 373 candidates, including 55 whose reference passes a VerilogEval v2 testbench
(the same circuit under a reworded description). A further 273 rows that `scripts/check_data.py` flags
for a 20-token code overlap with a VerilogEval reference were removed too, so the training gate drops
nothing: it passes all 8,157 training rows, simulation included.

## Sources and licenses

| Source | License | What we take |
|---|---|---|
| [CodeV-R1 dataset](https://huggingface.co/datasets/zhuyaoyu/CodeV-R1-dataset), RL split (3.1K) | CC-BY-SA-4.0 | spec + the original GitHub reference code. CodeV-R1 kept only problems where DeepSeek-R1 wrote code equivalent to that reference, so spec and reference agree. |
| [VeriThoughts](https://huggingface.co/datasets/wilyub/VeriThoughtsTrainSet) train set (20K rows, 10K verified) | MIT | question + ground-truth module, only rows marked `verified` (a generated answer was formally proven equivalent to the ground truth). |

Rows derived from CodeV-R1 are CC-BY-SA-4.0 (share-alike): if this data is republished, publish it under the
same license with attribution. The CodeV-R1 SFT split (87K) was not used: its code is DeepSeek-R1 output that
was never checked against the original, so a wrong reference would teach wrong behaviour.

## Pipeline (`dataset/build.py`)

1. **Load** both sources; strip answer-format boilerplate from the questions and comments from the code.
2. **Cheap filters**: reference 60 to 2,400 characters (~800 tokens), spec at most 2,200 characters
   including the interface list (~600 tokens, under the 768-token prompt budget), exact duplicates
   (normalised code or question) removed, top module must be unambiguous.
3. **Decontamination** (`dataset/decontam.py`) against VerilogEval v2 (spec-to-rtl and completion),
   VerilogEval v1 (human and machine descriptions) and RTLLM v1.1 / v2.0:
   * text: shares >= 3 rare word 8-grams with a benchmark description (or >= 25% of them),
   * code: code-token 6-gram Jaccard >= 0.5 with a benchmark reference,
   * name: top module named like an RTLLM task with >= 50% of its port names, HDLBits' `top_module`,
     or any mention of HDLBits / VerilogEval / RTLLM,
   * behaviour: same interface as a VerilogEval problem *and* passes that problem's official testbench,
   * interface: identical port list to an RTLLM design.
4. **Build and verify each problem** (`dataset/problem.py`, `dataset/tbgen.py`):
   * top renamed to `RefModule`, other modules suffixed `_ref` so a candidate can reuse their names;
   * Yosys (`proc; flatten`) reads the interface; the clock comes from the flip-flops' clock pins and
     asynchronous resets from `$adff` cells; synchronous resets are guessed from port names;
     multi-clock, derived-clock, latch, inout and set/reset-flop designs are dropped;
   * a testbench is generated: combinational designs get every input combination up to 12 input bits,
     otherwise 1,500 random vectors; sequential designs get 3 reset cycles then 1,000 random cycles with
     occasional reset pulses, compared after each input change and each rising edge; outputs where the
     reference is X are don't-care, as in VerilogEval;
   * the reference must pass its own testbench through `vrl/sim.py` (same iverilog flags and pass rule as
     training), and constant-0 and constant-1 stubs must fail (drops designs whose outputs never move);
   * Yosys `synth_xilinx` gives `ref_size`; references above 3,000 LUT+FF are dropped.
5. **Near-duplicates** (code 6-gram Jaccard >= 0.8) removed, then a fixed shuffle (seed 3407) and the
   first 100 rows become `val_rl.jsonl` (97 after step 6).
6. **Training gate**: rows that `scripts/check_data.py` would drop are removed (done by hand for this
   release; rerun it on a rebuild).

Difficulty is a heuristic from reference size, lines of code and sequential vs combinational; it has not
been calibrated against the model. Before a long run it is worth sampling the base 1.5B model 4 times per
problem and dropping problems it never solves *and* problems it always solves: GRPO gets no signal from either.

## Known limits

* **Functional twins across the split.** Deduplication is on code text (exact after normalisation, then token
  6-gram Jaccard >= 0.8). The sources contain the same circuit several times with different wording and slightly
  different code, for example a standard cell with and without supply nets. `scripts/val_twins.py` finds these
  with the equivalence checker: 33 of the 97 validation problems have a training problem with the same ports and
  an equivalent reference (`results/val_twins.json`). Validation scores are therefore optimistic in absolute
  terms. Use `python -m scripts.bootstrap_ci ... --subset val_rl` for the 64 twin-free problems; a rebuild should
  deduplicate by function before drawing the validation rows.
* **Behavioural decontamination needs matching ports.** A candidate is run against a VerilogEval testbench only
  when its port names, directions and widths equal that problem's. The same circuit with renamed ports is caught
  only by the text and code checks.
* **Generated testbenches are random, not exhaustive, for sequential designs** (1,000 cycles). Across the size
  evals, 1 to 4 of every ~85 passing samples that were smaller than the reference failed the equivalence check.

## Rebuilding

Raw files are not in git (the SFT file alone is 2 GB). Download into a folder such as `data/raw/`:
`codev_r1_rl_train.parquet` and `codev_r1_rl_val.parquet` from CodeV-R1, and VeriThoughts'
`hf_complete_trainset.jsonl` compacted to `verithoughts_compact.jsonl.gz` (keys `question`,
`ground_truth`, `verified`). Then, with VerilogEval and CodeV-R1's repo (for the RTLLM / VerilogEval v1
copies under `test/testbench`) cloned:

```bash
python -I dataset/build.py --raw data/raw --verilog-eval ~/verilog-eval \
    --codev-tb ~/CodeV-R1/test/testbench --out data --work data/cache/build --workers 4
```

It takes about an hour on 4 cores. Tests: `pytest tests/test_tbgen.py`.
