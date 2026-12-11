"""Turn a (description, reference Verilog) pair into a VerilogEval-style RL problem.

Given reference code, this:
  1. picks the top module, renames it to RefModule and suffixes every other module with `_ref`
     (so a candidate TopModule may define submodules with the original names without clashing),
  2. reads the interface with Yosys (`proc; flatten`), finds the clock from the flip-flops' clock pins
     and asynchronous resets from $adff cells, and guesses synchronous resets from port names,
  3. writes a self-checking testbench with top module `tb` that instantiates RefModule and TopModule,
     drives both with the same random stimulus and prints `Mismatches: N in M samples`, exactly the
     line vrl/sim.py parses. Outputs where the reference is X are don't-care, like VerilogEval.

Stimulus: combinational designs get every input combination when the inputs total <= 12 bits,
otherwise 1500 random vectors (1/8 all-zero, 1/8 all-one per port). Sequential designs get 3 reset
cycles, then 1000 cycles of random inputs applied on the falling edge, a 1-in-24 chance of a reset
pulse each cycle, and a comparison after each input change and after each rising edge.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_MODDEF = re.compile(r"\b(module|macromodule)\s+([A-Za-z_][A-Za-z0-9_$]*)")
_RESET_NAME = re.compile(r"^(n_?)?(a?rst|a?reset|areset|arst|clr|clear|rstb|rst_b|srst|sreset|sync_reset|async_reset)"
                         r"(_?n|_?b|_?l|_ni|_low)?$", re.I)
_CLOCK_NAME = re.compile(r"^(clk|clock|i_clk|clk_i|sys_clk|clk_in|aclk|pclk|hclk)$", re.I)
_BANNED = re.compile(r"\$(finish|stop|fopen|fwrite|fdisplay|readmem[hb]|dumpfile|dumpvars|system|fscanf|fgets|"
                     r"random|urandom|time|realtime|stime)\b|`include|\bimport\s+\"DPI|\bforce\b|\bfork\b")


@dataclass
class Port:
    name: str
    direction: str  # input | output | inout
    width: int


@dataclass
class Interface:
    ports: list[Port]
    clock: str | None = None
    resets: dict[str, int] = field(default_factory=dict)  # name -> active level (1 = active high)
    async_resets: set[str] = field(default_factory=set)
    params: dict[str, str] = field(default_factory=dict)
    n_ff_bits: int = 0
    has_latch: bool = False

    @property
    def inputs(self):
        return [p for p in self.ports if p.direction == "input"]

    @property
    def outputs(self):
        return [p for p in self.ports if p.direction == "output"]


class Reject(Exception):
    pass


def strip_comments(code: str) -> str:
    return _COMMENT.sub("", code)


def module_names(code: str) -> list[str]:
    return [m.group(2) for m in _MODDEF.finditer(strip_comments(code))]


def pick_top(code: str, hint: str | None = None) -> str:
    names = module_names(code)
    if not names:
        raise Reject("no module")
    if len(set(names)) != len(names):
        raise Reject("duplicate module definitions")
    if hint and hint in names:
        return hint
    body = strip_comments(code)
    tops = [n for n in names if not any(re.search(rf"\b{re.escape(n)}\b\s*(#\s*\(|[A-Za-z_])", _module_body(body, o))
                                        for o in names if o != n)]
    if len(tops) != 1:
        raise Reject(f"ambiguous top {tops}")
    return tops[0]


def _module_body(code: str, name: str) -> str:
    m = re.search(rf"\bmodule\s+{re.escape(name)}\b(.*?)\bendmodule\b", code, re.S)
    return m.group(1) if m else ""


def rename_modules(code: str, top: str, top_new: str, suffix: str | None) -> str:
    """Rename `top` to `top_new` and (if suffix) every other module X to X+suffix, definitions and instances."""
    out = code
    for n in module_names(code):
        new = top_new if n == top else (n + suffix if suffix else n)
        if new != n:
            out = re.sub(rf"(?<![A-Za-z0-9_$`]){re.escape(n)}(?![A-Za-z0-9_$])", new, out)
    return out


def _yosys_json(code: str, top: str, workdir: Path, timeout: float = 60) -> dict:
    (workdir / "d.sv").write_text(code)
    script = f"read_verilog -sv d.sv; hierarchy -check -top {top}; proc; flatten; opt_clean; write_json d.json"
    r = subprocess.run(["yosys", "-q", "-p", script], cwd=workdir, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0 or not (workdir / "d.json").exists():
        raise Reject("yosys parse: " + (r.stderr or r.stdout)[-300:].strip())
    return json.loads((workdir / "d.json").read_text())


def read_interface(code: str, top: str = "RefModule") -> Interface:
    with tempfile.TemporaryDirectory(prefix="tbgen_") as td:
        j = _yosys_json(code, top, Path(td))
    mod = j["modules"].get(top)
    if mod is None:
        raise Reject("top missing after yosys")
    ports, bit2port = [], {}
    for name, p in mod["ports"].items():
        if p["direction"] == "inout":
            raise Reject("inout port")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise Reject("escaped port name")
        ports.append(Port(name, p["direction"], len(p["bits"])))
        for b in p["bits"]:
            if isinstance(b, int):
                bit2port[b] = name
    if not any(p.direction == "output" for p in ports):
        raise Reject("no outputs")
    itf = Interface(ports=ports)
    pdv = mod.get("parameter_default_values") or {}
    for k, v in pdv.items():
        itf.params[k] = _param_str(v)
    clocks, ff_bits = {}, 0
    for c in mod.get("cells", {}).values():
        t = c["type"]
        if t in ("$dlatch", "$adlatch", "$dlatchsr", "$sr"):
            itf.has_latch = True
        if t in ("$mem", "$mem_v2", "$memwr", "$memwr_v2", "$memrd", "$memrd_v2"):
            ck = c["connections"].get("CLK") or c["connections"].get("WR_CLK") or []
            for b in ck:
                if isinstance(b, int) and b in bit2port:
                    clocks[bit2port[b]] = 1
        if t in ("$dff", "$adff", "$dffe", "$adffe", "$sdff", "$sdffe", "$sdffce", "$dffsr", "$dffsre", "$aldff", "$aldffe"):
            ff_bits += int(c["parameters"].get("WIDTH", "1"), 2) if isinstance(c["parameters"].get("WIDTH"), str) else 1
            ck = c["connections"]["CLK"][0]
            if not isinstance(ck, int) or ck not in bit2port:
                raise Reject("derived/gated clock")
            clocks[bit2port[ck]] = 1
            if t in ("$adff", "$adffe"):
                ar = c["connections"]["ARST"][0]
                if not isinstance(ar, int) or ar not in bit2port:
                    raise Reject("derived async reset")
                pol = _bin(c["parameters"].get("ARST_POLARITY", "1"))
                itf.resets[bit2port[ar]] = pol
                itf.async_resets.add(bit2port[ar])
            if t in ("$dffsr", "$dffsre", "$aldff", "$aldffe"):
                raise Reject("set/reset or async-load flip-flops")
    itf.n_ff_bits = ff_bits
    if len(clocks) > 1:
        raise Reject(f"multiple clocks {sorted(clocks)}")
    if clocks:
        itf.clock = next(iter(clocks))
        if any(p.name == itf.clock and p.width != 1 for p in ports):
            raise Reject("wide clock")
    else:
        for p in ports:
            if p.direction == "input" and _CLOCK_NAME.match(p.name) and p.width == 1:
                itf.clock = p.name  # clock port with no flops: still toggle it like a clock
    if itf.clock:
        for p in itf.inputs:
            if p.name != itf.clock and p.name not in itf.resets and p.width == 1 and _RESET_NAME.match(p.name):
                low = re.search(r"(^n_?|_?n$|_?b$|_?l$|_ni$|_low$|rstb$)", p.name, re.I) is not None
                itf.resets[p.name] = 0 if low else 1
    return itf


def _bin(v) -> int:
    if isinstance(v, int):
        return v
    try:
        return int(str(v), 2)
    except ValueError:
        return 1


def _param_str(v) -> str:
    s = str(v)
    if re.fullmatch(r"[01]{32}", s):
        n = int(s, 2)
        return str(n - (1 << 32) if n >= 1 << 31 else n)
    if re.fullmatch(r"[01xz]+", s):
        return f"{len(s)}'b{s}"
    return s


def _rand_expr(w: int) -> str:
    n = (w + 31) // 32
    parts = ", ".join(["$random(tb_seed)"] * n)
    return f"{{{parts}}}" if n > 1 else "$random(tb_seed)"


def _drive(p: Port, ind: str) -> str:
    return (f"{ind}case ($random(tb_seed) & 7)\n"
            f"{ind}  0: {p.name} = {p.width}'d0;\n"
            f"{ind}  1: {p.name} = {{{p.width}{{1'b1}}}};\n"
            f"{ind}  default: {p.name} = {_rand_expr(p.width)};\n"
            f"{ind}endcase")


def make_testbench(itf: Interface, seed: int = 1, cycles: int = 1000, comb_vectors: int = 1500,
                   exhaustive_bits: int = 12, reset_odds: int = 24) -> str:
    ins = [p for p in itf.inputs if p.name != itf.clock]
    data_ins = [p for p in ins if p.name not in itf.resets]
    outs = itf.outputs
    L = ["`timescale 1 ps/1 ps", "", "module tb();", ""]
    for p in itf.inputs:
        rng = f"[{p.width - 1}:0] " if p.width > 1 else ""
        init = " = 1'b0" if p.name == itf.clock else ""
        L.append(f"  reg {rng}{p.name}{init};")
    for p in outs:
        rng = f"[{p.width - 1}:0] " if p.width > 1 else ""
        L.append(f"  wire {rng}{p.name}_ref;")
        L.append(f"  wire {rng}{p.name}_dut;")
    L += ["", "  integer tb_seed = %d;" % seed, "  integer tb_mismatches = 0;", "  integer tb_samples = 0;", "  integer tb_i;"]
    for p in outs:
        L.append(f"  integer tb_err_{p.name} = 0;")
    L.append("")
    conn_ref = ", ".join([f".{p.name}({p.name})" for p in itf.inputs] + [f".{p.name}({p.name}_ref)" for p in outs])
    conn_dut = ", ".join([f".{p.name}({p.name})" for p in itf.inputs] + [f".{p.name}({p.name}_dut)" for p in outs])
    L += [f"  RefModule good1 ({conn_ref});", f"  TopModule top_module1 ({conn_dut});", ""]
    if itf.clock:
        L.append(f"  always #5 {itf.clock} = ~{itf.clock};")
    ref_cat = "{" + ", ".join(f"{p.name}_ref" for p in outs) + "}"
    dut_cat = "{" + ", ".join(f"{p.name}_dut" for p in outs) + "}"
    L += ["", "  task tb_check;", "    begin", "      tb_samples = tb_samples + 1;",
          f"      if ({ref_cat} !== ({ref_cat} ^ {dut_cat} ^ {ref_cat})) tb_mismatches = tb_mismatches + 1;"]
    for p in outs:
        L.append(f"      if ({p.name}_ref !== ({p.name}_ref ^ {p.name}_dut ^ {p.name}_ref)) tb_err_{p.name} = tb_err_{p.name} + 1;")
    L += ["    end", "  endtask", ""]

    L += ["  initial begin"]
    for p in ins:
        if p.name in itf.resets:
            L.append(f"    {p.name} = 1'b{itf.resets[p.name]};")
        else:
            L.append(f"    {p.name} = {p.width}'d0;")
    if itf.clock:
        if itf.resets:
            L += ["    repeat (3) begin", f"      @(negedge {itf.clock});"]
            L += [_drive(p, "      ") for p in data_ins]
            L += ["      #1 tb_check;", f"      @(posedge {itf.clock}); #1 tb_check;", "    end"]
        L += [f"    for (tb_i = 0; tb_i < {cycles}; tb_i = tb_i + 1) begin", f"      @(negedge {itf.clock});"]
        L += [_drive(p, "      ") for p in data_ins]
        for r, lvl in itf.resets.items():
            L.append(f"      {r} = (({{$random(tb_seed)}} % {reset_odds}) == 0) ? 1'b{lvl} : 1'b{1 - lvl};")
        L += ["      #1 tb_check;", f"      @(posedge {itf.clock}); #1 tb_check;", "    end"]
    else:
        total = sum(p.width for p in ins)
        if 0 < total <= exhaustive_bits:
            cat = "{" + ", ".join(p.name for p in ins) + "}"
            L += [f"    for (tb_i = 0; tb_i < {1 << total}; tb_i = tb_i + 1) begin",
                  f"      {cat} = tb_i;", "      #5 tb_check;", "    end"]
        elif total == 0:
            L += ["    #5 tb_check;"]
        else:
            L += [f"    for (tb_i = 0; tb_i < {comb_vectors}; tb_i = tb_i + 1) begin"]
            L += [_drive(p, "      ") for p in ins]
            L += ["      #5 tb_check;", "    end"]
    for p in outs:
        L.append(f"    if (tb_err_{p.name}) $display(\"Hint: Output '{p.name}' has %0d mismatches.\", tb_err_{p.name});")
    L += ['    $display("Mismatches: %1d in %1d samples", tb_mismatches, tb_samples);', "    $finish;", "  end", "",
          "  initial begin", "    #10000000;", '    $display("TIMEOUT");', "    $finish;", "  end", "endmodule", ""]
    return "\n".join(L)


def interface_text(itf: Interface) -> str:
    lines = []
    for p in itf.ports:
        d = "input " if p.direction == "input" else "output"
        lines.append(f" - {d} {p.name}" + (f" ({p.width} bits)" if p.width > 1 else ""))
    return "\n".join(lines)


def stub_module(itf: Interface, value: str = "0") -> str:
    """A TopModule with the right ports whose outputs are constant: the testbench must reject it."""
    decl = []
    for p in itf.ports:
        rng = f"[{p.width - 1}:0] " if p.width > 1 else ""
        decl.append(f"  {p.direction} {rng}{p.name}")
    body = [f"  assign {p.name} = {{{p.width}{{1'b{value}}}}};" for p in itf.outputs]
    return "module TopModule (\n" + ",\n".join(decl) + "\n);\n" + "\n".join(body) + "\nendmodule\n"


def banned(code: str) -> str | None:
    m = _BANNED.search(strip_comments(code))
    return m.group(0) if m else None
