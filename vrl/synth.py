"""Hardware-quality metrics from Yosys, targeting Xilinx 7-series (same family as the Zynq-7020).

Returns LUT / flip-flop / carry / DSP / BRAM counts and the longest combinational path (in cells),
or None if Yosys can't synthesize the design.
"""
import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path

_LTP = re.compile(r"Longest topological path in \S+ \(length=(\d+)\)")


@dataclass
class SynthResult:
    luts: int
    ffs: int
    carry: int
    dsp: int
    bram: int
    cells: int
    depth: int | None

    def to_dict(self):
        return asdict(self)


def synthesize(verilog: str, top: str = "TopModule", timeout: float = 120.0) -> SynthResult | None:
    with tempfile.TemporaryDirectory(prefix="vrl_syn_") as td:
        t = Path(td)
        (t / "d.sv").write_text(verilog)
        script = (f"read_verilog -sv d.sv; synth_xilinx -family xc7 -top {top} -flatten; "
                  f"tee -q -o stat.json stat -json; tee -q -o ltp.txt ltp -noff")
        try:
            r = subprocess.run(["yosys", "-q", "-p", script], cwd=td, capture_output=True, text=True,
                               timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
        if r.returncode != 0 or not (t / "stat.json").exists():
            return None
        try:
            stat = json.loads((t / "stat.json").read_text())
        except json.JSONDecodeError:
            return None
        mods = stat.get("modules", {})
        design = stat.get("design") or (next(iter(mods.values())) if mods else {})
        types: dict = design.get("num_cells_by_type", {})

        def count(pred):
            return sum(v for k, v in types.items() if pred(k.lstrip("\\$")))

        ltp = (t / "ltp.txt").read_text() if (t / "ltp.txt").exists() else ""
        m = _LTP.search(ltp)
        return SynthResult(
            luts=count(lambda k: re.fullmatch(r"LUT[1-6](_2)?|INV", k) is not None),  # INV is a LUT1 on 7-series
            ffs=count(lambda k: re.fullmatch(r"FD[A-Z]*", k) is not None),
            carry=count(lambda k: k.startswith("CARRY")),
            dsp=count(lambda k: k.startswith("DSP")),
            bram=count(lambda k: k.startswith("RAMB")),
            cells=int(design.get("num_cells", 0)),
            depth=int(m.group(1)) if m else None,
        )
