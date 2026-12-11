"""Check a training JSONL before it is used: no VerilogEval leakage, and every row with a testbench passes it.

    python -m scripts.check_data data/train_sft.jsonl --kind sft --clean data/train_sft.clean.jsonl
    python -m scripts.check_data data/train_rl.jsonl  --kind rl  --clean data/train_rl.clean.jsonl

Leakage: a row is dropped if its spec (or code) matches a VerilogEval prompt (or reference) after
normalization, or shares a long word n-gram with one (default 12 words for specs, 20 tokens for code).
Simulation:
  sft rows with `test` and `ref`: the row's `code` must pass the testbench.
  rl rows (`spec`, `test`, `ref`): the reference, renamed to TopModule, must pass its own testbench;
    `ref_size` (LUTs + FFs) is filled in from Yosys when missing.
Writes a report to results/data_check_<name>.json and, with --clean, the rows that survive.
"""
import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from vrl.dataset import load_verilogeval
from vrl.sim import simulate
from vrl.synth import synthesize


# VerilogEval's fixed opening sentence and its interface lines ("- input  clk") appear in every spec written
# in its style, so they are removed before comparing specs; only the task description is compared.
_VE_BOILER = re.compile(r"I would like you to implement a module named TopModule with the following\s+interface\.\s+"
                        r"All input and output ports are one bit unless otherwise\s+specified\.|^\s*-\s*(input|output)\b.*$",
                        re.M)


def norm_text(s: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", _VE_BOILER.sub(" ", s).lower())


def norm_code(s: str) -> list[str]:
    s = re.sub(r"//.*?$|/\*.*?\*/", " ", s, flags=re.S | re.M)
    return re.findall(r"[A-Za-z_][A-Za-z0-9_$]*|\d+'[sS]?[bBoOdDhH][0-9a-fA-FxXzZ_?]+|\d+|[^\s\w]", s)


def ngrams(toks: list[str], n: int) -> set[tuple]:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def rl_ref_as_top(ref: str) -> str:
    """RefModule renamed to TopModule. dataset/build.py suffixes a reference's submodules with `_ref` so a
    candidate can define its own; strip that suffix here too, or the copy clashes with the reference."""
    top = re.sub(r"\bmodule\s+RefModule\b", "module TopModule", ref, count=1)
    for name in set(re.findall(r"\bmodule\s+([A-Za-z_][A-Za-z0-9_$]*)_ref\b", ref)):
        top = re.sub(rf"(?<![A-Za-z0-9_$]){re.escape(name)}_ref(?![A-Za-z0-9_$])", name, top)
    return top


def sim_job(job):
    i, kind, row = job
    out = {"i": i}
    try:
        if kind == "rl":
            res = simulate(rl_ref_as_top(row["ref"]), row["test"], row["ref"])
            out["status"] = res.status
            if res.passed and not row.get("ref_size"):
                syn = synthesize(rl_ref_as_top(row["ref"]))
                out["ref_size"] = (syn.luts + syn.ffs) if syn else 0
        else:
            res = simulate(row["code"], row["test"], row["ref"])
            out["status"] = res.status
    except Exception as e:  # malformed row
        out["status"] = f"error: {type(e).__name__}: {e}"[:200]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--kind", choices=["sft", "rl"], required=True)
    ap.add_argument("--verilog-eval", default=str(Path.home() / "verilog-eval"))
    ap.add_argument("--spec-ngram", type=int, default=12)
    ap.add_argument("--code-ngram", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--clean", help="write surviving rows here")
    ap.add_argument("--no-sim", action="store_true")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    probs = load_verilogeval(a.verilog_eval)
    ve_spec_exact = {" ".join(norm_text(p.prompt)) for p in probs}
    ve_spec_ng = set().union(*(ngrams(norm_text(p.prompt), a.spec_ngram) for p in probs))
    ve_code_exact = {" ".join(norm_code(p.ref)) for p in probs}
    ve_code_ng = set().union(*(ngrams(norm_code(p.ref), a.code_ngram) for p in probs))

    drop, reasons = set(), {}
    need = ("spec", "code") if a.kind == "sft" else ("spec", "test", "ref")
    for i, r in enumerate(rows):
        missing = [k for k in need if not r.get(k)]
        if missing:
            drop.add(i); reasons[i] = f"missing {missing}"; continue
        st = norm_text(r["spec"])
        if " ".join(st) in ve_spec_exact or ngrams(st, a.spec_ngram) & ve_spec_ng:
            drop.add(i); reasons[i] = "spec overlaps VerilogEval"; continue
        code = r.get("code") or r.get("ref") or ""
        ct = norm_code(code)
        if " ".join(ct) in ve_code_exact or ngrams(ct, a.code_ngram) & ve_code_ng:
            drop.add(i); reasons[i] = "code overlaps a VerilogEval reference"

    sim_status = {}
    if not a.no_sim:
        jobs = [(i, a.kind, r) for i, r in enumerate(rows) if i not in drop and
                (a.kind == "rl" or (r.get("test") and r.get("ref")))]
        with ProcessPoolExecutor(a.workers) as ex:
            for res in ex.map(sim_job, jobs, chunksize=4):
                sim_status[res["i"]] = res["status"]
                if res["status"] != "pass":
                    drop.add(res["i"]); reasons[res["i"]] = f"sim {res['status']}"
                elif "ref_size" in res:
                    rows[res["i"]]["ref_size"] = res["ref_size"]

    counts: dict[str, int] = {}
    for why in reasons.values():
        key = why.split(":")[0]
        counts[key] = counts.get(key, 0) + 1
    report = {"file": a.data, "kind": a.kind, "rows": len(rows), "kept": len(rows) - len(drop),
              "dropped": len(drop), "drop_reasons": counts,
              "simulated": len(sim_status), "sim_pass": sum(s == "pass" for s in sim_status.values()),
              "examples": [{"row": i, "why": reasons[i]} for i in sorted(reasons)[:20]]}
    Path("results").mkdir(exist_ok=True)
    (Path("results") / f"data_check_{Path(a.data).stem}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if a.clean:
        with open(a.clean, "w") as f:
            for i, r in enumerate(rows):
                if i not in drop:
                    f.write(json.dumps(r) + "\n")
        print("wrote", a.clean)


if __name__ == "__main__":
    main()
