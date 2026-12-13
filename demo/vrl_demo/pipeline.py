"""Score one model response the way training does, plus what the demo shows: code, compile/test result,
waveform and Xilinx 7-series LUT/FF counts."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from vrl.extract import extract_verilog
from vrl.sim import simulate
from vrl.synth import synthesize

from . import hdl
from .examples import Example
from .wave import render_svg

_HINT = re.compile(r"^Hint: Output '([^']+)' has (\d+) mismatches\. First mismatch occurred at time (\d+)\.$", re.M)


@dataclass
class Evaluation:
    status: str                      # pass | fail | compile_error | timeout | no_code | compiles
    code: str | None = None
    top: str | None = None
    mismatches: int | None = None
    samples: int | None = None
    hints: list[tuple[str, int, int]] = field(default_factory=list)   # (output, mismatches, first time ns)
    log: str = ""
    synth: dict | None = None        # luts, ffs, carry, dsp, bram, cells, depth
    wave_svg: str = ""
    wave_start: int = 0
    reference: bool = False          # graded against a reference design?

    @property
    def compiled(self) -> bool:
        return self.status in ("pass", "fail", "compiles", "timeout")

    def to_dict(self):
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["hints"] = [tuple(h) for h in d.get("hints", [])]
        return cls(**d)


def evaluate(response: str, example: Example | None) -> Evaluation:
    code = extract_verilog(response or "")
    if not code:
        # Small models sometimes skip the fence; fall back to any module ... endmodule.
        m = re.findall(r"(module\s+\w+.*?endmodule)", response or "", re.S)
        code = m[-1].strip() if m else None
    if not code:
        return Evaluation("no_code", log="No Verilog module found in the response.")
    graded = example is not None and example.has_ref
    itf, ilog = hdl.interface(code, prefer="TopModule")
    if graded:
        ref, tb = example.ref, example.testbench
        sim = simulate(code, tb, ref)          # the project's harness: same flags and pass rule as training
        ev = Evaluation(sim.status, code, "TopModule", sim.mismatches, sim.samples, log=sim.log, reference=True)
        ev.hints = [(o, int(n), int(t)) for o, n, t in _HINT.findall(sim.log)]
        wave_itf = example.interface
    else:
        if itf is None:
            return Evaluation("compile_error", code, log=ilog or "Yosys could not elaborate the design.")
        ref, tb = "", hdl.testbench(itf, with_ref=False)
        wave_itf = itf
        ev = Evaluation("compiles", code, itf.top)
    if ev.status in ("compile_error", "no_code"):
        return ev
    run = hdl.run_for_waves(code, tb, ref)
    if not graded:
        ev.status = {"ok": "compiles"}.get(run.status, run.status)
        ev.log = run.log
    if run.vcd:
        # Show the window around the first mismatch, so a failure is visible without scrolling.
        first = min((t for _, _, t in ev.hints), default=None)
        start = max(0, first // 10 - 8) if first is not None else 0
        ev.wave_start = start
        ev.wave_svg = render_svg(run.vcd, [p.name for p in wave_itf.inputs], [p.name for p in wave_itf.outputs],
                                 wave_itf.clock, graded, hdl.WAVE_CYCLES, start_cycle=start)
    top = itf.top if itf else "TopModule"
    ev.top = top
    s = synthesize(code, top=top)
    ev.synth = s.to_dict() if s else None
    return ev


@lru_cache(maxsize=64)
def reference_synth(example_id: str) -> dict | None:
    from .examples import BY_ID
    e = BY_ID[example_id]
    if not e.ref:
        return None
    s = synthesize(e.ref, top="RefModule")
    return s.to_dict() if s else None
