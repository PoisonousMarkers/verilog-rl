"""Where do base, SFT and RL fail? pass@1 and failure types by problem category, top compile errors, and the
problems RL fixed or broke relative to SFT.

    python -m scripts.failure_analysis      # CPU only (re-runs Icarus on compile errors to get the messages)

Sets and models: VerilogEval v2 spec-to-rtl (n=5; base-1.5b, sft-1.5b, rl-500) and val_rl (n=20; base-val-n20,
sft-val-n20, rl-500-val-n20). Categories: val_rl uses the dataset's kind (comb/seq) and difficulty; VerilogEval
problems are classified by name and prompt (classify_ve). Writes results/failure_analysis.csv (one row per set,
model, category), results/failure_compile_errors.csv and results/failure_fixed_broken.json; the write-up is
results/failure_analysis.md.
"""
import csv
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vrl.sim import simulate

VE = Path.home() / "verilog-eval" / "dataset_spec-to-rtl"
SETS = {"VerilogEval": ["base-1.5b", "sft-1.5b", "rl-500"], "val_rl": ["base-val-n20", "sft-val-n20", "rl-500-val-n20"]}
FAILS = ["no_code", "compile_error", "fail", "timeout"]


def classify_ve(name: str, prompt: str, ref: str) -> str:
    n, p = name.lower(), prompt.lower()
    if re.search(r"kmap|truthtable", n) or "karnaugh" in p or "truth table" in p:
        return "k-map / truth table"
    if re.search(r"fsm|lemmings", n) or re.search(r"state machine|moore|mealy|state transition", p):
        return "FSM"
    if re.search(r"count|shift|rotate|lfsr|timer", n) or re.search(r"\bcounter\b|shift register", p):
        return "counter / shift register"
    if re.search(r"add|popcount|adder", n) or re.search(r"\badder\b|overflow|two's complement|2's complement", p):
        return "arithmetic"
    if not re.search(r"posedge|negedge", ref):
        return "combinational logic"
    return "memory / other sequential"


def problems():
    """{set: {problem name: {"cat": ..., "spec": ..., "test": ..., "ref": ...}}}"""
    ve = {}
    for p in sorted(VE.glob("*_prompt.txt")):
        name = p.name[: -len("_prompt.txt")]
        ref = (VE / f"{name}_ref.sv").read_text()
        ve[name] = {"cat": classify_ve(name, p.read_text(), ref), "spec": p.read_text(), "ref": ref,
                    "test": (VE / f"{name}_test.sv").read_text()}
    val = {}
    for i, l in enumerate(open("data/val_rl.clean.jsonl")):
        r = json.loads(l)
        val[f"row{i}"] = {"cat": f"{r['kind']} / {r['difficulty']}", "kind": r["kind"], "spec": r["spec"],
                          "ref": r["ref"], "test": r["test"], "id": r["id"]}
    return {"VerilogEval": ve, "val_rl": val}


def samples(tag):
    by = defaultdict(list)
    for l in open(f"results/{tag}.samples.jsonl"):
        s = json.loads(l)
        by[s["name"]].append(s)
    return by


def error_message(log: str) -> str:
    """First Icarus error line, with file, line numbers and identifiers normalized so messages group."""
    for line in log.splitlines():
        if "error" in line.lower() or "syntax" in line.lower():
            m = re.sub(r"^.*?:\d+:\s*", "", line.strip())
            m = re.sub(r"'[^']*'|`[^`]*'|\"[^\"]*\"", "<id>", m)
            m = re.sub(r"\b\d+\b", "<n>", m)
            m = re.sub(r"\b(of|in|for|to) [A-Za-z_][\w.\[\]]*", r"\1 <id>", m)
            return m[:120]
    return "(no message)"


def spec_summary(spec: str) -> str:
    body = re.split(r"\n\s*\n", spec.strip())
    text = " ".join(x for x in body if not re.search(r"^\s*-\s*(input|output)", x, re.M) and "TopModule" not in x)
    return re.sub(r"\s+", " ", text)[:180]


def main():
    probs = problems()
    rows, errs, fixed_broken = [], [], {}
    for st, tags in SETS.items():
        P = probs[st]
        cats = sorted({p["cat"] for p in P.values()})
        S = {t: samples(t) for t in tags}
        for t in tags:
            for cat in cats + (["comb", "seq"] if st == "val_rl" else []) + ["all"]:
                names = [n for n, p in P.items() if n in S[t] and
                         (cat == "all" or p["cat"] == cat or p.get("kind") == cat)]
                ss = [s for n in names for s in S[t][n]]
                if not ss:
                    continue
                c = Counter(s["status"] for s in ss)
                rows.append({"set": st, "model": t, "category": cat, "problems": len(names), "samples": len(ss),
                             "pass@1": round(c["pass"] / len(ss), 4),
                             **{f"{f}_frac": round(c[f] / len(ss), 4) for f in FAILS}})
            # Compile errors: re-run Icarus to get the message.
            ce = [(n, s) for n in P for s in S[t].get(n, []) if s["status"] == "compile_error"]
            with ThreadPoolExecutor(6) as ex:
                logs = list(ex.map(lambda ns: simulate(ns[1]["code"], P[ns[0]]["test"], P[ns[0]]["ref"]).log, ce))
            for msg, k in Counter(error_message(lg) for lg in logs).most_common(5):
                errs.append({"set": st, "model": t, "message": msg, "count": k, "of_compile_errors": len(ce)})
        # RL vs SFT per problem: fixed = SFT <= 20% and RL >= 60%; broken = the reverse.
        sft, rl = S[tags[1]], S[tags[2]]
        rate = lambda by, n: sum(s["status"] == "pass" for s in by[n]) / len(by[n])  # noqa: E731
        both = [n for n in P if n in sft and n in rl]

        def describe(n, by):
            c = Counter(s["status"] for s in by[n])
            worst = c.most_common(1)[0][0] if c else "?"
            ex = next((s for s in by[n] if s["status"] == worst), None)
            what = worst
            if worst == "compile_error" and ex:
                what += ": " + error_message(simulate(ex["code"], P[n]["test"], P[n]["ref"]).log)
            return {"problem": n, "category": P[n]["cat"], "spec": spec_summary(P[n]["spec"]),
                    "sft_pass": round(rate(sft, n), 2), "rl_pass": round(rate(rl, n), 2),
                    "failure_statuses": dict(c), "what_went_wrong": what}

        fixed = sorted([n for n in both if rate(sft, n) <= 0.2 and rate(rl, n) >= 0.6], key=lambda n: rate(sft, n) - rate(rl, n))
        broken = sorted([n for n in both if rate(sft, n) >= 0.6 and rate(rl, n) <= 0.2], key=lambda n: rate(rl, n) - rate(sft, n))
        fixed_broken[st] = {"rule": "fixed: SFT pass rate <= 0.2 and RL >= 0.6; broken: the reverse",
                            "fixed": fixed, "broken": broken,
                            "fixed_examples": [describe(n, sft) for n in fixed[:3]],
                            "broken_examples": [describe(n, rl) for n in broken[:3]],
                            "category_of_fixed": dict(Counter(P[n]["cat"] for n in fixed)),
                            "category_of_broken": dict(Counter(P[n]["cat"] for n in broken)),
                            "ve_categories": dict(Counter(p["cat"] for p in P.values())) if st == "VerilogEval" else None}
    with open("results/failure_analysis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open("results/failure_compile_errors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(errs[0])); w.writeheader(); w.writerows(errs)
    Path("results/failure_fixed_broken.json").write_text(json.dumps(fixed_broken, indent=1))
    for r in rows:
        if r["category"] in ("all", "comb", "seq") or r["set"] == "VerilogEval":
            print(r)
    for e in errs:
        print(e)
    print(json.dumps({k: {x: v[x] for x in ("fixed", "broken", "category_of_fixed", "category_of_broken")}
                      for k, v in fixed_broken.items()}))


if __name__ == "__main__":
    main()
