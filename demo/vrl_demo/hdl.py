"""Hardware helpers for the demo: find the top module and its ports (via Yosys), generate a
self-checking random-stimulus testbench, and run a simulation that keeps the VCD for the waveform.

Pass/fail itself goes through the project's own harness (vrl.sim.simulate, same flags and pass rule
as training and evaluation); this module only adds what the demo needs on top of it.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from vrl.sim import IVERILOG_FLAGS

_MODULE = re.compile(r"^\s*module\s+([A-Za-z_]\w*)", re.M)
CLOCK_NAMES = {"clk", "clock", "i_clk", "clk_i", "aclk"}
_RESET = re.compile(r"^(a?rst|a?reset|areset|sreset|rst_?n|a?resetn|a?reset_n|nrst|n_rst|rst_i|i_rst|rstn)$", re.I)


@dataclass
class Port:
    name: str
    direction: str  # input | output | inout
    width: int


@dataclass
class Interface:
    top: str
    ports: list[Port] = field(default_factory=list)

    @property
    def inputs(self):
        return [p for p in self.ports if p.direction == "input"]

    @property
    def outputs(self):
        return [p for p in self.ports if p.direction == "output"]

    @property
    def clock(self) -> str | None:
        for p in self.inputs:
            if p.width == 1 and p.name.lower() in CLOCK_NAMES:
                return p.name
        return None

    @property
    def reset(self) -> tuple[str, bool] | None:
        """(name, active_low) of a reset input, if one is recognisable by name."""
        for p in self.inputs:
            if p.width == 1 and _RESET.match(p.name):
                n = p.name.lower()
                return p.name, (n.endswith("n") or n.startswith("n"))
        return None


def module_names(code: str) -> list[str]:
    return _MODULE.findall(code or "")


def interface(code: str, prefer: str = "TopModule", timeout: float = 30.0) -> tuple[Interface | None, str]:
    """Elaborate with Yosys and return the top module's ports (in declaration order), or (None, log)."""
    names = module_names(code)
    if not names:
        return None, "no module found in the response"
    top_arg = f"-top {prefer}" if prefer in names else "-auto-top"
    with tempfile.TemporaryDirectory(prefix="vrl_if_") as td:
        t = Path(td)
        (t / "d.sv").write_text(code)
        try:
            r = subprocess.run(["yosys", "-q", "-p", f"read_verilog -sv d.sv; hierarchy {top_arg}; proc; write_json -compat-int ports.json"],
                               cwd=td, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None, "yosys timed out reading the design"
        if r.returncode != 0 or not (t / "ports.json").exists():
            return None, (r.stdout + r.stderr)[-3000:]
        mods = json.loads((t / "ports.json").read_text()).get("modules", {})
    top = next((n for n, m in mods.items() if str(m.get("attributes", {}).get("top", "0")) not in ("0", "00000000000000000000000000000000")), None)
    if top is None:
        top = prefer if prefer in mods else names[-1]
    m = mods.get(top, {})
    # Yosys lists ports alphabetically; restore source order so the testbench and waveform read naturally.
    order = {n: i for i, n in enumerate(_port_order(code, top))}
    ports = [Port(n, d["direction"], len(d["bits"])) for n, d in m.get("ports", {}).items()]
    ports.sort(key=lambda p: order.get(p.name, 10_000))
    clean = top.lstrip("\\")
    if clean.startswith("$paramod"):
        clean = clean.split("\\")[-1]
    return Interface(clean, ports), ""


def _port_order(code: str, top: str) -> list[str]:
    m = re.search(rf"module\s+{re.escape(top)}\b(.*?)\);", code, re.S)
    if not m:
        return []
    header = re.sub(r"//.*|/\*.*?\*/", "", m.group(1), flags=re.S)
    return re.findall(r"[A-Za-z_]\w*", header)


# ---------------------------------------------------------------------------------------------
# Testbench

CYCLES = 1000         # stimulus cycles for the pass/fail check
WAVE_CYCLES = 24      # cycles kept in the waveform


def _rand_expr(width: int) -> str:
    words = (width + 31) // 32
    parts = ", ".join(["$random(vrl_seed)"] * words)
    return f"{{{parts}}}" if words > 1 else "$random(vrl_seed)"


def _active(rst: tuple[str, bool], on: bool) -> str:
    _, low = rst
    return "1'b0" if (on == low) else "1'b1"


def testbench(itf: Interface, with_ref: bool, cycles: int = CYCLES, seed: int = 1,
              ref_name: str = "RefModule") -> str:
    """A testbench in the VerilogEval format: top module `tb`, prints 'Mismatches: N in M samples'.

    Inputs change at each falling edge with seeded random values (resets held for 2 cycles, then
    pulsed now and then). Outputs are compared at the next falling edge; an X in the reference is a
    don't-care, same as VerilogEval. Without a reference the bench only drives the design.
    """
    clk = itf.clock or "vrl_clk"
    rst = itf.reset
    L = ["`timescale 1ns/1ps", "module tb;", f"  reg {clk} = 1'b0;", f"  always #5 {clk} = ~{clk};",
         "  integer vrl_i, vrl_mism = 0, vrl_samples = 0, vrl_seed = %d;" % seed]
    for p in itf.inputs:
        if p.name == clk:
            continue
        L.append(f"  reg {_rng(p.width)}{p.name};")
    for p in itf.outputs:
        L.append(f"  wire {_rng(p.width)}{p.name};")
        if with_ref:
            L.append(f"  wire {_rng(p.width)}{p.name}__ref;")
            L.append(f"  integer {p.name}__mism = 0, {p.name}__first = -1;")
    conn = ", ".join(f".{p.name}({p.name})" for p in itf.ports if p.direction != "inout")
    L.append(f"  {itf.top} dut ({conn});")
    if with_ref:
        rconn = ", ".join(f".{p.name}({p.name}__ref)" if p.direction == "output" else f".{p.name}({p.name})"
                          for p in itf.ports if p.direction != "inout")
        L.append(f"  {ref_name} vrl_ref ({rconn});")
    L.append("  initial begin")
    for p in itf.inputs:
        if p.name != clk:
            L.append(f"    {p.name} = 0;")
    if rst:
        L.append(f"    {rst[0]} = {_active(rst, True)};")
    L.append(f"    for (vrl_i = 0; vrl_i < {cycles}; vrl_i = vrl_i + 1) begin")
    L.append(f"      @(negedge {clk});")
    if with_ref:
        L.append("      if (vrl_i > 0) begin")
        L.append("        vrl_samples = vrl_samples + 1;")
        outs_ref = ", ".join(f"{p.name}__ref" for p in itf.outputs)
        outs_dut = ", ".join(p.name for p in itf.outputs)
        if itf.outputs:
            L.append(f"        if (!({{{outs_ref}}} === ({{{outs_ref}}} ^ {{{outs_dut}}} ^ {{{outs_ref}}}))) vrl_mism = vrl_mism + 1;")
        for p in itf.outputs:
            L.append(f"        if (!({p.name}__ref === ({p.name}__ref ^ {p.name} ^ {p.name}__ref))) begin "
                     f"{p.name}__mism = {p.name}__mism + 1; if ({p.name}__first < 0) {p.name}__first = $time; end")
        L.append("      end")
    else:
        L.append("      vrl_samples = vrl_samples + 1;")
    for p in itf.inputs:
        if p.name == clk or (rst and p.name == rst[0]):
            continue
        L.append(f"      {p.name} = {_rand_expr(p.width)};")
    if rst:
        L.append(f"      {rst[0]} = (vrl_i < 2 || ($random(vrl_seed) & 63) == 0) ? {_active(rst, True)} : {_active(rst, False)};")
    L.append("    end")
    if with_ref:
        for p in itf.outputs:
            L.append(f"    if ({p.name}__mism > 0) $display(\"Hint: Output '{p.name}' has %0d mismatches. First mismatch occurred at time %0d.\", {p.name}__mism, {p.name}__first);")
            L.append(f"    else $display(\"Hint: Output '{p.name}' has no mismatches.\");")
        L.append("    $display(\"Mismatches: %0d in %0d samples\", vrl_mism, vrl_samples);")
    else:
        L.append("    $display(\"Simulated %0d cycles\", vrl_samples);")
    L.append("    $finish;")
    L.append("  end")
    L.append(f"  initial begin #({cycles * 10 + 1000}); $display(\"TIMEOUT\"); $finish; end")
    L.append("endmodule")
    return "\n".join(L) + "\n"


def _rng(w: int) -> str:
    return f"[{w - 1}:0] " if w > 1 else ""


_DUMPER = """module vrl_dump;
  initial begin $dumpfile("wave.vcd"); $dumpvars(1, tb); end
endmodule
"""


@dataclass
class WaveRun:
    status: str          # ok | compile_error | timeout | no_code
    vcd: str = ""
    log: str = ""


def run_for_waves(candidate: str, tb: str, ref: str = "", timeout: float = 20.0) -> WaveRun:
    if not candidate:
        return WaveRun("no_code")
    with tempfile.TemporaryDirectory(prefix="vrl_wave_") as td:
        t = Path(td)
        (t / "cand.sv").write_text(candidate)
        (t / "test.sv").write_text(tb)
        (t / "ref.sv").write_text(ref or "")
        (t / "dump.sv").write_text(_DUMPER)
        flags = [f for f in IVERILOG_FLAGS]
        try:
            c = subprocess.run(["iverilog", *flags, "-s", "vrl_dump", "-o", "sim", "cand.sv", "test.sv", "ref.sv", "dump.sv"],
                               cwd=td, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return WaveRun("timeout", log="compile timeout")
        if c.returncode != 0 or not (t / "sim").exists():
            return WaveRun("compile_error", log=(c.stdout + c.stderr)[-4000:])
        try:
            r = subprocess.run(["vvp", "-n", "sim"], cwd=td, capture_output=True, text=True, timeout=timeout)
            out = r.stdout + r.stderr
        except subprocess.TimeoutExpired:
            out = "TIMEOUT"
        vcd = (t / "wave.vcd").read_text(errors="replace") if (t / "wave.vcd").exists() else ""
        status = "timeout" if "TIMEOUT" in out else "ok"
        return WaveRun(status, vcd[:8_000_000], ((c.stdout + c.stderr) + out)[-4000:])
