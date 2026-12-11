"""Rewards for GRPO.

correctness: 1.0 if the testbench passes, 0.1 if it compiles but fails, 0.0 otherwise.
area (week 5): only for passing designs, a bonus for using fewer LUTs+FFs than the reference design,
clipped to [-area_weight, +area_weight]. Gating on correctness stops the model trading function for size.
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
