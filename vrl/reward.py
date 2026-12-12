"""Rewards for GRPO.

correctness: 1.0 if the testbench passes, 0.1 if it compiles but fails, 0.0 otherwise.
area (week 5): only for passing designs, a bonus for using fewer LUTs+FFs than the reference design,
clipped to [-area_weight, +area_weight]. Gating on correctness stops the model trading function for size.
optimization (area stage v3): the prompt includes a correct reference to rewrite smaller; see score_opt.
dense (FSM round): a failing design also earns for matching more samples than a constant design; see score_dense.
"""
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .equiv import check_equiv
from .extract import extract_verilog
from .sim import simulate
from .synth import synthesize, SynthResult


def _size(s: SynthResult) -> int:
    return s.luts + s.ffs


def score_one(text: str, test: str, ref: str, ref_size: int | None = None, area_weight: float = 0.0) -> dict:
    code = extract_verilog(text)
    sim = simulate(code, test, ref)
    if sim.passed:
        r = 1.0
    elif sim.status in ("fail", "timeout"):
        r = 0.1
    else:
        r = 0.0
    out = {"reward": r, "status": sim.status, "size": None}
    if sim.passed and area_weight > 0 and ref_size:
        syn = synthesize(code)
        if syn is not None:
            size = _size(syn)
            out["size"] = size
            gain = (ref_size - size) / max(ref_size, 1)
            out["reward"] += area_weight * max(-1.0, min(1.0, gain))
    return out


def _text(completion) -> str:
    # TRL passes plain strings for text datasets and [{"role": ..., "content": ...}] for chat datasets.
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion


def score_opt(text: str, test: str, ref: str, ref_size: int | None, bonus_weight: float = 0.5,
              verify: bool = True) -> dict:
    """Optimization task (area stage v3: rewrite a given correct design smaller).

    0 if it does not compile, 0.1 if it fails the testbench, 1.0 if it passes at the reference size or bigger,
    1.0 + bonus_weight * relative reduction if it passes and is smaller (the bonus is at most bonus_weight).

    Reward-hacking guard: a smaller design must also be proven equivalent to the reference (vrl.equiv); a generated
    testbench may not exercise everything, so dropping untested logic would otherwise pay. If equivalence is not
    proven (counterexample, timeout, error) the sample is a plain pass: 1.0, no size bonus, no positive rank bonus
    ("unverified": True, "equiv": the check's result).
    """
    code = extract_verilog(text)
    sim = simulate(code, test, ref)
    if not sim.passed:
        return {"reward": 0.1 if sim.status in ("fail", "timeout") else 0.0, "status": sim.status, "size": None,
                "code": code}
    out = {"reward": 1.0, "status": sim.status, "size": None, "code": code}
    syn = synthesize(code)
    if syn is not None:
        out["size"] = _size(syn)
        if ref_size and out["size"] < ref_size:
            eq = check_equiv(code, ref) if verify else {"equivalent": True, "result": "skipped"}
            out["equiv"] = eq["result"]
            if eq["equivalent"]:
                out["reward"] += min(bonus_weight, bonus_weight * (ref_size - out["size"]) / ref_size)
            else:
                out["unverified"] = True
    return out


_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)


def normalize_code(code: str) -> str:
    """Code with comments and all whitespace removed: two designs that differ only in layout compare equal."""
    return re.sub(r"\s+", "", _COMMENT.sub("", code or ""))


def score_opt2(text: str, test: str, ref: str, ref_size: int | None, input_code: str, input_size: int | None,
               bonus_weight: float = 0.5, ref_bonus: float = 0.2, verify: bool = True) -> dict:
    """Optimization reward v2 (area stage v4): size is measured against the design given in the prompt.

    no code or compile error 0; fails the testbench 0.1; passes but is a copy of the given design (same text once
    comments and whitespace are removed) 0.4; passes, not a copy, not smaller than the given design 0.7; passes,
    smaller and proven equivalent to the reference 1.0 + bonus_weight x relative reduction vs the given design
    (at most bonus_weight), + ref_bonus if it is also no bigger than the reference. A smaller design that is not
    proven equivalent (counterexample, timeout, error) pays 0.7 and is marked "unverified". Copies take no part
    in the rank term (see rank_bonus), so copying stays a flat 0.4 below any honest rewrite.
    """
    code = extract_verilog(text)
    sim = simulate(code, test, ref)
    if not sim.passed:
        return {"reward": 0.1 if sim.status in ("fail", "timeout") else 0.0, "status": sim.status, "size": None,
                "code": code}
    if normalize_code(code) == normalize_code(input_code):
        return {"reward": 0.4, "status": sim.status, "size": input_size, "code": code, "copy": True}
    out = {"reward": 0.7, "status": sim.status, "size": None, "code": code}
    syn = synthesize(code)
    if syn is None:
        return out
    out["size"] = size = _size(syn)
    if input_size and size < input_size:
        eq = check_equiv(code, ref) if verify else {"equivalent": True, "result": "skipped"}
        out["equiv"] = eq["result"]
        if eq["equivalent"]:
            out["reward"] = 1.0 + min(bonus_weight, bonus_weight * (input_size - size) / input_size)
            if ref_size and size <= ref_size:
                out["reward"] += ref_bonus
                out["at_ref"] = True
        else:
            out["unverified"] = True
    return out


def rank_bonus(groups: list[list[int]], results: list[dict], amount: float = 0.2) -> list[float]:
    """Within each group of samples for one prompt: among passing samples with a known size, +amount to the
    smallest and -amount to the largest, when their sizes differ. GRPO advantages are relative within a group,
    so this makes any size difference between correct samples count. Smaller designs that were not proven
    equivalent ("unverified") and copies of the given design take no part: they get neither bonus nor penalty."""
    extra = [0.0] * len(results)
    for idx in groups:
        sized = [i for i in idx if results[i]["status"] == "pass" and results[i]["size"] is not None
                 and not results[i].get("unverified") and not results[i].get("copy")]
        if len(sized) < 2:
            continue
        lo, hi = min(results[i]["size"] for i in sized), max(results[i]["size"] for i in sized)
        if lo == hi:
            continue
        for i in sized:
            if results[i]["size"] == lo:
                extra[i] += amount
            elif results[i]["size"] == hi:
                extra[i] -= amount
    return extra


def make_opt_reward_fn(workers: int = 8, bonus_weight: float = 0.5, rank_amount: float = 0.2,
                       hacking_log: str = "results/reward_hacking.md", counts_file: str = "results/opt_reward_counts.json",
                       version: int = 1):
    """GRPO reward for the optimization task (see score_opt and rank_bonus). Samples of one prompt are grouped by
    their prompt, so the rank term does not depend on how TRL orders the batch.

    Every smaller-but-unproven sample is appended to hacking_log (problem id, sizes, check result, code), and
    running totals (smaller samples, bonuses paid, bonuses denied by reason) go to counts_file and the log."""
    pool = ThreadPoolExecutor(max_workers=workers)
    counts = {"samples": 0, "passed": 0, "copies": 0, "smaller": 0, "bonus_paid": 0, "at_ref": 0, "bonus_denied": 0,
              "denied_by": {}}
    # Training restarts at every periodic eval: keep counting from where the last session stopped.
    if counts_file and Path(counts_file).exists():
        try:
            counts.update(json.loads(Path(counts_file).read_text()))
        except (OSError, ValueError):
            pass
    lock = threading.Lock()

    def log_denied(pid, ref_size, r):
        p = Path(hacking_log)
        new = not p.exists()
        with lock, open(p, "a") as f:
            if new:
                f.write("# Reward hacking log\n\nSamples that passed the testbench and synthesized smaller than the "
                        "reference but were not proven equivalent (Yosys miter + SAT), so they got no size bonus.\n\n")
            f.write(f"## {time.strftime('%Y-%m-%d %H:%M')} {pid}: size {r['size']} vs given design {ref_size} "
                    f"({r.get('equiv')})\n\n```verilog\n{r['code'].strip()}\n```\n\n")

    def reward_fn(prompts, completions, test, ref, ref_size=None, id=None, input_code=None, input_size=None, **kwargs):
        sizes = ref_size if ref_size is not None else [None] * len(completions)
        ids = id if id is not None else [""] * len(completions)
        if version == 2:
            futs = [pool.submit(score_opt2, _text(c), t, r, s, ic, isz, bonus_weight)
                    for c, t, r, s, ic, isz in zip(completions, test, ref, sizes, input_code, input_size)]
            sizes = input_size  # the hacking log reports sizes against the given design
        else:
            futs = [pool.submit(score_opt, _text(c), t, r, s, bonus_weight)
                    for c, t, r, s in zip(completions, test, ref, sizes)]
        results = [f.result() for f in futs]
        groups: dict[str, list[int]] = {}
        for i, p in enumerate(prompts):
            groups.setdefault(repr(p), []).append(i)
        extra = rank_bonus(list(groups.values()), results, rank_amount)
        with lock:
            counts["samples"] += len(results)
            for r in results:
                counts["passed"] += r["status"] == "pass"
                counts["copies"] += bool(r.get("copy"))
                counts["at_ref"] += bool(r.get("at_ref"))
                if "equiv" in r:
                    counts["smaller"] += 1
                    if r.get("unverified"):
                        counts["bonus_denied"] += 1
                        counts["denied_by"][r["equiv"]] = counts["denied_by"].get(r["equiv"], 0) + 1
                    else:
                        counts["bonus_paid"] += 1
            snapshot = json.dumps(counts)
        for r, pid, rs in zip(results, ids, sizes):
            if r.get("unverified"):
                log_denied(pid, rs, r)
        Path(counts_file).write_text(snapshot)
        print(f"[opt-reward] {snapshot}", flush=True)
        return [r["reward"] + e for r, e in zip(results, extra)]

    reward_fn.__name__ = "verilog_opt_reward"
    return reward_fn


_baselines: dict[str, float] = {}


def constant_baseline(test: str, ref: str, max_enum_bits: int = 3) -> float:
    """Best fraction of testbench samples matched by a design whose outputs never change: all zeros, all ones and,
    when there are at most max_enum_bits output bits, every constant. 0.5 if it cannot be measured. Cached."""
    key = hashlib.sha1((test + "\0" + ref).encode()).hexdigest()
    if key in _baselines:
        return _baselines[key]
    from dataset.tbgen import read_interface  # needs Yosys; only the dense reward uses it
    best = None
    try:
        itf = read_interface(ref, "RefModule")
        bits = sum(p.width for p in itf.outputs)
        values = range(1 << bits) if bits <= max_enum_bits else (0, (1 << bits) - 1)
        ports = ", ".join(f"{p.direction} [{p.width - 1}:0] {p.name}" for p in itf.ports)
        outs = ", ".join(p.name for p in itf.outputs)
        for v in values:
            s = simulate(f"module TopModule ({ports});\n  assign {{{outs}}} = {bits}'d{v};\nendmodule\n", test, ref)
            if s.samples:
                best = max(best or 0.0, 1 - s.mismatches / s.samples)
    except Exception:  # unreadable interface, Yosys timeout
        pass
    _baselines[key] = b = 0.5 if best is None else best
    return b


def score_dense(text: str, test: str, ref: str, span: float = 0.5) -> dict:
    """Reward with a signal for near-misses.

    pass 1.0; no code or compile error 0; compiles but fails 0.1 + span * max(0, (m - b) / (1 - b)), where m is the
    fraction of testbench samples that match and b is what the best constant design matches on the same testbench, so
    tying the outputs off earns nothing extra. A timeout or a missing result line earns 0.1. Always below a pass.
    """
    sim = simulate(extract_verilog(text), test, ref)
    out = {"status": sim.status, "match": None, "baseline": None}
    if sim.passed:
        return {**out, "reward": 1.0, "match": 1.0}
    if sim.status not in ("fail", "timeout"):
        return {**out, "reward": 0.0}
    out["reward"] = 0.1
    if sim.samples:
        m, b = 1 - sim.mismatches / sim.samples, constant_baseline(test, ref)
        out.update(match=round(m, 4), baseline=round(b, 4))
        if b < 1:
            out["reward"] += span * max(0.0, (m - b) / (1 - b))
    return out


def make_dense_reward_fn(workers: int = 8, log_file: str | None = None):
    """GRPO reward from score_dense. One JSON line per batch goes to log_file (problem id, status, match, reward)."""
    pool = ThreadPoolExecutor(max_workers=workers)

    def reward_fn(prompts, completions, test, ref, id=None, **kwargs):
        res = list(pool.map(score_dense, [_text(c) for c in completions], test, ref))
        if log_file:
            ids = id if id is not None else [""] * len(res)
            with open(log_file, "a") as f:
                f.write(json.dumps([[i, r["status"], r["match"], r["baseline"], round(r["reward"], 3)]
                                    for i, r in zip(ids, res)]) + "\n")
        return [r["reward"] for r in res]

    reward_fn.__name__ = "verilog_dense_reward"
    return reward_fn


def make_reward_fn(area_weight: float = 0.0, workers: int = 8):
    """Build a TRL/Unsloth GRPO reward function. Dataset rows need `test`, `ref` and (for area) `ref_size`."""
    pool = ThreadPoolExecutor(max_workers=workers)

    def reward_fn(prompts, completions, test, ref, ref_size=None, **kwargs):
        sizes = ref_size if ref_size is not None else [None] * len(completions)
        futs = [pool.submit(score_one, _text(c), t, r, s, area_weight)
                for c, t, r, s in zip(completions, test, ref, sizes)]
        return [f.result()["reward"] for f in futs]

    reward_fn.__name__ = "verilog_reward" if area_weight == 0 else "verilog_area_reward"
    return reward_fn
