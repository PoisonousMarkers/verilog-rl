"""Functional check with Icarus Verilog, matching the official VerilogEval flow:
iverilog -Wall -Winfloop -Wno-timescale -g2012 -s tb  <candidate> <test> <ref>, then run with a 30 s timeout,
pass iff the testbench prints 'Mismatches: 0 in N samples'.

Model-written Verilog is run in a throwaway temp directory with a timeout. Icarus has no shell-escape
system task by default, but the code can still use file I/O, so never run this as root.
"""
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

IVERILOG_FLAGS = ["-Wall", "-Winfloop", "-Wno-timescale", "-g2012", "-s", "tb"]
_MISMATCH = re.compile(r"^Mismatches: (\d+) in (\d+) samples$", re.M)


@dataclass
class SimResult:
    status: str            # pass | fail | compile_error | timeout | no_code
    mismatches: int | None = None
    samples: int | None = None
    log: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "pass"


def simulate(candidate: str | None, test: str, ref: str, timeout: float = 30.0,
             compile_timeout: float = 30.0) -> SimResult:
    if not candidate:
        return SimResult("no_code")
    with tempfile.TemporaryDirectory(prefix="vrl_sim_") as td:
        t = Path(td)
        (t / "cand.sv").write_text(candidate)
        (t / "test.sv").write_text(test)
        (t / "ref.sv").write_text(ref)
        try:
            c = subprocess.run(["iverilog", *IVERILOG_FLAGS, "-o", "sim", "cand.sv", "test.sv", "ref.sv"],
                               cwd=td, capture_output=True, text=True, timeout=compile_timeout)
        except subprocess.TimeoutExpired:
            return SimResult("timeout", log="compile timeout")
        if c.returncode != 0 or not (t / "sim").exists():
            return SimResult("compile_error", log=(c.stdout + c.stderr)[-4000:])
        try:
            r = subprocess.run(["vvp", "-n", "sim"], cwd=td, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return SimResult("timeout", log="simulation timeout")
        out = r.stdout + r.stderr
        if "TIMEOUT" in out:
            return SimResult("timeout", log=out[-4000:])
        m = _MISMATCH.search(out)
        if not m:
            return SimResult("fail", log=out[-4000:])
        mis, n = int(m.group(1)), int(m.group(2))
        return SimResult("pass" if mis == 0 else "fail", mis, n, out[-2000:])
