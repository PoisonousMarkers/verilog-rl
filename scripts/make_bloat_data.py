"""Bloated-input optimization data for area stage v4.

Area stage v3 (rewrite the given reference smaller) collapsed to copying: the references are usually already
minimal, so a smaller design is rarely reachable and every sample in a group copies. Here the given design is
instead a correct but bloated one, written by the RL model itself, so a smaller design is known to exist (the
reference) and samples can differ.

    1. gen:   python -m scripts.make_bloat_data gen     -> data/bloat_gen.{train,val}.jsonl (spec-to-RTL rows),
              then scripts.eval_model on each (n=8, temperature 0.8) -> results/bloatgen-{train,val}.samples.jsonl
    2. build: python -m scripts.make_bloat_data build   -> data/train_rl.bloatmix.jsonl, data/val_area.bloat.jsonl

A sample becomes a bloated input if it passed, synthesized at least --min-bloat (15%) bigger than the reference
and is proven equivalent to the reference (vrl.equiv); at most 2 per problem, biggest first. If that gives fewer
than --min-rows training rows, the bar drops to --fallback-bloat (5%). Training mixes about 60% bloated-input
rows with 40% reference-input rows (the v3 task); val_area.bloat is for evaluation only.

Every row carries input_code / input_size (the design given in the prompt) and input_kind ("bloat" or "ref"), which
the v2 optimization reward (vrl.reward.score_opt2) measures against. Report: results/data_bloat.json.
"""
import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vrl.equiv import check_equiv
from vrl.prompting import chat_messages

INSTRUCTION = ("Rewrite this module to use fewer LUTs and flip-flops on a Xilinx 7-series FPGA while keeping "
               "exactly the same behaviour.")
SETS = {"train": ("data/train_rl.opt.jsonl", "data/train_rl.bloatmix.jsonl"),
        "val": ("data/val_area.opt.jsonl", "data/val_area.bloat.jsonl")}


def as_top(code: str) -> str:
    return re.sub(r"\bmodule\s+RefModule\b", "module TopModule", code).strip()


def opt_prompt(orig_spec: str, given: str) -> str:
    return (f"{orig_spec.strip()}\n\nHere is a correct implementation:\n\n```verilog\n{given.strip()}\n```\n\n"
            f"{INSTRUCTION}")


def gen(a):
    for s, (src, _) in SETS.items():
        rows = [json.loads(l) for l in open(src) if l.strip()]
        with open(f"data/bloat_gen.{s}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({"name": r["id"] if "id" in r else r["name"], "spec": r["orig_spec"],
                                    "test": r["test"], "ref": r["ref"], "ref_size": r["ref_size"]}) + "\n")
        print(f"[bloat] data/bloat_gen.{s}.jsonl: {len(rows)} spec-to-RTL rows")


def pick(samples, refs, min_bloat, per_problem, workers):
    """Passing samples >= (1+min_bloat) x reference size, biggest first, proven equivalent; <= per_problem each."""
    cands = defaultdict(list)
    for s in samples:
        r = refs.get(s["name"])
        if r and s["status"] == "pass" and s.get("size") and s["size"] >= (1 + min_bloat) * r["ref_size"]:
            cands[s["name"]].append(s)
    todo = []
    for name, ss in cands.items():
        seen, uniq = set(), []
        for s in sorted(ss, key=lambda s: -s["size"]):
            h = hashlib.sha1(s["code"].encode()).hexdigest()
            if h not in seen:
                seen.add(h); uniq.append(s)
        todo += [(name, s) for s in uniq[:per_problem * 2]]  # a few spares in case some are not proven
    with ThreadPoolExecutor(workers) as ex:
        eq = list(ex.map(lambda t: check_equiv(t[1]["code"], refs[t[0]]["ref"])["equivalent"], todo))
    out = defaultdict(list)
    for (name, s), ok in zip(todo, eq):
        if ok and len(out[name]) < per_problem:
            out[name].append(s)
    return out, sum(1 for ok in eq if not ok)


def build(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ntok = lambda t: len(tok(t)["input_ids"])
    report = {"min_bloat": a.min_bloat, "per_problem": a.per_problem, "bloat_share": a.bloat_share}
    rng = random.Random(0)
    for s, (src, dst) in SETS.items():
        rows = [json.loads(l) for l in open(src) if l.strip()]
        refs = {(r.get("id") or r["name"]): r for r in rows}
        samples = [json.loads(l) for l in open(f"results/bloatgen-{s}.samples.jsonl")]
        bar = a.min_bloat
        picked, not_eq = pick(samples, refs, bar, a.per_problem, a.workers)
        n = sum(map(len, picked.values()))
        if s == "train" and n < a.min_rows:
            print(f"[bloat] only {n} rows at >= {bar:.0%} bigger; using >= {a.fallback_bloat:.0%}")
            bar = a.fallback_bloat
            picked, not_eq = pick(samples, refs, bar, a.per_problem, a.workers)
        bloat, too_long = [], 0
        for name, ss in picked.items():
            r = refs[name]
            for i, smp in enumerate(ss):
                spec = opt_prompt(r["orig_spec"], smp["code"])
                prompt = tok.apply_chat_template(chat_messages(spec), add_generation_prompt=True, tokenize=False)
                if ntok(prompt) > a.max_prompt_tokens or ntok(smp["code"]) > a.max_input_tokens:
                    too_long += 1
                    continue
                bloat.append({**r, "name": f"{name}#b{i}", "spec": spec, "input_kind": "bloat",
                              "input_code": smp["code"].strip(), "input_size": smp["size"]})
        refrows = [{**r, "name": r.get("id") or r["name"], "input_kind": "ref", "input_code": as_top(r["ref"]),
                    "input_size": r["ref_size"]} for r in rows]
        if s == "train":
            # ~bloat_share of the mix is bloated-input rows; the rest are reference-input rows.
            n_ref = min(len(refrows), round(len(bloat) * (1 - a.bloat_share) / a.bloat_share))
            out = bloat + rng.sample(refrows, n_ref)
            rng.shuffle(out)
        else:
            out = bloat  # eval only: val_area.opt is the reference-input set
        with open(dst + ".tmp", "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        Path(dst + ".tmp").rename(dst)
        ratios = sorted(r["input_size"] / r["ref_size"] for r in bloat)
        report[dst] = {"problems": len(rows), "samples": len(samples), "bloat_bar": bar,
                       "problems_with_bloat": len(picked), "bloat_rows": len(bloat), "not_equivalent_skipped": not_eq,
                       "too_long": too_long, "ref_rows": len(out) - len(bloat), "rows": len(out),
                       "input_over_ref_median": ratios[len(ratios) // 2] if ratios else None}
        print(f"[bloat] {dst}: {json.dumps(report[dst])}")
    Path("results/data_bloat.json").write_text(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["gen", "build"])
    ap.add_argument("--min-bloat", type=float, default=0.15)
    ap.add_argument("--fallback-bloat", type=float, default=0.05)
    ap.add_argument("--min-rows", type=int, default=400)
    ap.add_argument("--per-problem", type=int, default=2)
    ap.add_argument("--bloat-share", type=float, default=0.6)
    ap.add_argument("--max-prompt-tokens", type=int, default=1536)
    ap.add_argument("--max-input-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    a = ap.parse_args()
    gen(a) if a.step == "gen" else build(a)


if __name__ == "__main__":
    main()
