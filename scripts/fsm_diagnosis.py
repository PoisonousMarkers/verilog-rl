"""Why are state machines unsolved? Counts of FSM-like references in the training splits, how often the RL model
passes FSM-like training problems, and how its VerilogEval FSM samples fail.

    python -m scripts.fsm_diagnosis        # CPU only; writes results/fsm_diagnosis.json

"FSM-like" is a heuristic on the reference code (is_fsm): a clocked design in which a register that is assigned
with `<=` (directly, or through a next-state signal) is the subject of a case statement or is compared with named
constants, and is loaded with at least two different constant values. Counters and shift registers do not match.
Pass rates on training problems come from samples already on disk (results/<tag>.samples.jsonl of --train-tags).
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median

from dataset.tbgen import Reject, read_interface, strip_comments, stub_module
from scripts.failure_analysis import problems
from vrl.sim import simulate

_CONST = r"(?:\d+\s*'\s*[sS]?[bBdDhHoO]\s*[0-9a-fA-F_]+|\d+|[A-Za-z_]\w*)"


def is_fsm(code: str) -> bool:
    c = strip_comments(code)
    if not re.search(r"\b(posedge|negedge)\b", c):
        return False
    named = set(re.findall(r"\b(?:parameter|localparam)\b[^;=]*?\b([A-Za-z_]\w*)\s*=", c))
    for blk in re.findall(r"\b(?:parameter|localparam|enum)\b([^;]*)", c):
        named |= set(re.findall(r"\b([A-Za-z_]\w*)\b\s*(?:=|,|\})", blk))
    named |= set(re.findall(r"`define\s+(\w+)", c))
    regs = defaultdict(set)        # register -> right-hand sides
    for x, rhs in re.findall(r"\b([A-Za-z_]\w*)\s*<=\s*([^;]+);", c):
        regs[x].add(rhs.strip())
    for x, rhss in regs.items():
        names = {x} | {r for r in rhss if re.fullmatch(r"[A-Za-z_]\w*", r) and r not in named}
        subject = any(re.search(rf"\bcase[xz]?\s*\(\s*{re.escape(n)}\s*\)", c) for n in names)
        compared = any(re.search(rf"\b{re.escape(n)}\s*==\s*`?(\w+)", c) and
                       set(re.findall(rf"\b{re.escape(n)}\s*==\s*`?(\w+)", c)) & named for n in names)
        if not (subject or compared):
            continue
        vals = set()
        for n in names:
            for rhs in re.findall(rf"\b{re.escape(n)}\s*<?=\s*([^;=][^;]*);", c):
                parts = re.split(r"[?:]", rhs) if "?" in rhs else [rhs]
                vals |= {p.strip(" ()`") for p in parts if re.fullmatch(_CONST, p.strip(" ()`"))
                         and (p.strip(" ()`")[0].isdigit() or p.strip(" ()`") in named)}
        if len(vals) >= 2:
            return True
    return False


def rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def stub_baseline(p) -> float:
    """Best match fraction of the all-zeros and all-ones designs."""
    try:
        itf = read_interface(p["ref"], "RefModule")
    except Reject:
        return 0.0
    best = 0.0
    for v in "01":
        s = simulate(stub_module(itf, v), p["test"], p["ref"])
        if s.samples:
            best = max(best, 1 - s.mismatches / s.samples)
    return best


def hist(xs, edges=(0, .25, .5, .75, .9, .99, 1.0001)):
    return {f"{a:g}-{min(b, 1):g}": sum(a <= x < b for x in xs) for a, b in zip(edges, edges[1:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tags", nargs="*", default=[], help="sample files on train_rl.split problems, named by id")
    a = ap.parse_args()
    out = {}
    sft, rl = rows("data/train_sft.split.jsonl"), rows("data/train_rl.split.jsonl")
    all_rl = {r["id"]: r for r in rows("data/train_rl.clean.jsonl")}
    fs, fr = [r for r in sft if is_fsm(r["code"])], [r for r in rl if is_fsm(r["ref"])]
    seq = lambda rs: sum(all_rl.get(r["id"], r).get("kind") == "seq" for r in rs)  # noqa: E731
    out["counts"] = {"sft_rows": len(sft), "sft_seq": seq(sft), "sft_fsm": len(fs), "rl_rows": len(rl),
                     "rl_seq": seq(rl), "rl_fsm": len(fr),
                     "rl_fsm_by_difficulty": dict(Counter(r["difficulty"] for r in fr)),
                     "rl_fsm_spec_mentions_state_machine":
                         sum(bool(re.search(r"state machine|\bfsm\b", r["spec"], re.I)) for r in fr)}
    ve = problems()["VerilogEval"]
    fsm_ve = {n: p for n, p in ve.items() if p["cat"] == "FSM"}
    out["counts"]["verilogeval_fsm_category"] = len(fsm_ve)
    out["counts"]["verilogeval_fsm_category_ref_is_fsm"] = sum(is_fsm(p["ref"]) for p in fsm_ve.values())

    fids, rids = {r["id"] for r in fr}, {r["id"]: r for r in rl}
    out["train_pass_rate"] = {}
    for tag in a.train_tags:
        by = defaultdict(list)
        for s in rows(f"results/{tag}.samples.jsonl"):
            if s["name"] in rids:
                by[s["name"]].append(s["status"])
        res = {}
        for k, pick in (("fsm", lambda i: i in fids),
                        ("other_seq", lambda i: i not in fids and rids[i]["kind"] == "seq"),
                        ("comb", lambda i: rids[i]["kind"] == "comb")):
            g = {i: v for i, v in by.items() if pick(i)}
            if not g:
                continue
            c = Counter(s for v in g.values() for s in v)
            n = sum(c.values())
            rates = [v.count("pass") / len(v) for v in g.values()]
            res[k] = {"problems": len(g), "samples": n, "pass@1": round(mean(rates), 4),
                      "problems_never_passed": sum(r == 0 for r in rates),
                      "problems_always_passed": sum(r == 1 for r in rates),
                      **{s: round(c[s] / n, 4) for s in ("compile_error", "fail", "timeout", "no_code")}}
        out["train_pass_rate"][tag] = res

    base = dict(zip(fsm_ve, ThreadPoolExecutor(6).map(stub_baseline, fsm_ve.values())))
    ss = [s for s in rows("results/rl-500.samples.jsonl") if s["name"] in fsm_ve]
    failed = [s for s in ss if s["status"] == "fail"]
    with ThreadPoolExecutor(6) as ex:
        sims = list(ex.map(lambda s: simulate(s["code"], fsm_ve[s["name"]]["test"], fsm_ve[s["name"]]["ref"]), failed))
    m = [(s["name"], 1 - r.mismatches / r.samples) for s, r in zip(failed, sims) if r.samples]
    out["verilogeval_fsm_rl500"] = {
        "problems": len(fsm_ve), "samples": len(ss), "status": dict(Counter(s["status"] for s in ss)),
        "match_fraction_hist": hist([x for _, x in m]), "match_fraction_median": round(median(x for _, x in m), 3),
        "constant_output_baseline_median": round(median(base.values()), 3),
        "constant_output_baseline_hist": hist(list(base.values())),
        "failing_samples_no_better_than_constant": sum(x <= base[n] + 1e-9 for n, x in m),
        "failing_samples_with_match_fraction": len(m)}
    Path("results/fsm_diagnosis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
