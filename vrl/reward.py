"""Rewards for GRPO.

correctness: 1.0 if the testbench passes, 0.1 if it compiles but fails, 0.0 otherwise.
area (week 5): only for passing designs, a bonus for using fewer LUTs+FFs than the reference design,
clipped to [-area_weight, +area_weight]. Gating on correctness stops the model trading function for size.
optimization (area stage v3): the prompt includes a correct reference to rewrite smaller; see score_opt.
"""
from concurrent.futures import ThreadPoolExecutor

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


def score_opt(text: str, test: str, ref: str, ref_size: int | None, bonus_weight: float = 0.5) -> dict:
    """Optimization task (area stage v3: rewrite a given correct design smaller).

    0 if it does not compile, 0.1 if it fails the testbench, 1.0 if it passes at the reference size or bigger,
    1.0 + bonus_weight * relative reduction if it passes and is smaller (the bonus is at most bonus_weight).
    """
    code = extract_verilog(text)
    sim = simulate(code, test, ref)
    if not sim.passed:
        return {"reward": 0.1 if sim.status in ("fail", "timeout") else 0.0, "status": sim.status, "size": None}
    out = {"reward": 1.0, "status": sim.status, "size": None}
    syn = synthesize(code)
    if syn is not None:
        out["size"] = _size(syn)
        if ref_size and out["size"] < ref_size:
            out["reward"] += min(bonus_weight, bonus_weight * (ref_size - out["size"]) / ref_size)
    return out


def rank_bonus(groups: list[list[int]], results: list[dict], amount: float = 0.2) -> list[float]:
    """Within each group of samples for one prompt: among passing samples with a known size, +amount to the
    smallest and -amount to the largest, when their sizes differ. GRPO advantages are relative within a group,
    so this makes any size difference between correct samples count."""
    extra = [0.0] * len(results)
    for idx in groups:
        sized = [i for i in idx if results[i]["status"] == "pass" and results[i]["size"] is not None]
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


def make_opt_reward_fn(workers: int = 8, bonus_weight: float = 0.5, rank_amount: float = 0.2):
    """GRPO reward for the optimization task (see score_opt and rank_bonus). Samples of one prompt are grouped by
    their prompt, so the rank term does not depend on how TRL orders the batch."""
    pool = ThreadPoolExecutor(max_workers=workers)

    def reward_fn(prompts, completions, test, ref, ref_size=None, **kwargs):
        sizes = ref_size if ref_size is not None else [None] * len(completions)
        futs = [pool.submit(score_opt, _text(c), t, r, s, bonus_weight)
                for c, t, r, s in zip(completions, test, ref, sizes)]
        results = [f.result() for f in futs]
        groups: dict[str, list[int]] = {}
        for i, p in enumerate(prompts):
            groups.setdefault(repr(p), []).append(i)
        extra = rank_bonus(list(groups.values()), results, rank_amount)
        return [r["reward"] + e for r, e in zip(results, extra)]

    reward_fn.__name__ = "verilog_opt_reward"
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
