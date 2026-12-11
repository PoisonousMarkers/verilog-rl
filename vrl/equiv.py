"""Formal equivalence check of a candidate TopModule against the reference RefModule, with Yosys.

Guards the optimization reward against reward hacking: a design can come out smaller and still pass a generated
testbench by dropping logic the testbench never exercises. Before a smaller design earns a size bonus it must be
proven equivalent to the reference:

    miter -equiv -flatten -make_assert RefModule TopModule miter
    sat -verify -prove-asserts -set-init-zero -seq 20 -timeout 20 miter     (designs with registers: bounded, 20 cycles)
    sat -verify -prove-asserts -timeout 20 miter                             (combinational)

Anything not proven (counterexample, timeout, Yosys error) counts as not equivalent. Results are cached by a hash
of both designs.
"""
import hashlib
import re
import subprocess
import tempfile
import threading
from pathlib import Path

_SEQ = re.compile(r"\balways_ff\b|\balways\s*@\s*\(\s*(pos|neg)edge\b")
_MOD = re.compile(r"\bmodule\s+(\\?[A-Za-z_][\w$]*)")
_cache: dict[str, dict] = {}
_lock = threading.Lock()


def _rename_ref_submodules(ref: str) -> str:
    """The candidate may define helper modules with the same names as the reference's; suffix the reference's."""
    for name in set(_MOD.findall(ref)) - {"RefModule"}:
        ref = re.sub(rf"(?<![\w$]){re.escape(name)}(?![\w$])", f"{name}__ref", ref)
    return ref


def check_equiv(code: str, ref: str, seq_depth: int = 20, timeout: int = 20) -> dict:
    """Returns {"equivalent": bool, "result": "proven" | "counterexample" | "timeout" | "error", "sequential": bool}."""
    key = hashlib.sha1((code + "\0" + ref + f"\0{seq_depth}\0{timeout}").encode()).hexdigest()
    with _lock:
        if key in _cache:
            return _cache[key]
    sequential = bool(_SEQ.search(code) or _SEQ.search(ref))
    sat = (f"sat -verify -prove-asserts -set-init-zero -seq {seq_depth} -timeout {timeout} miter" if sequential
           else f"sat -verify -prove-asserts -timeout {timeout} miter")
    script = ("read_verilog -sv ref.sv; read_verilog -sv top.sv; "
              "hierarchy -check; proc; flatten; memory; opt_clean; async2sync; "
              "miter -equiv -flatten -make_assert RefModule TopModule miter; hierarchy -top miter; " + sat)
    with tempfile.TemporaryDirectory(prefix="vrl_eq_") as td:
        (Path(td) / "ref.sv").write_text(_rename_ref_submodules(ref))
        (Path(td) / "top.sv").write_text(code)
        try:
            r = subprocess.run(["yosys", "-p", script], cwd=td, capture_output=True, text=True, timeout=3 * timeout + 30)
            log = r.stdout + r.stderr
            if r.returncode == 0 and "no model found: SUCCESS" in log:
                res = "proven"
            elif "Interrupted SAT solver: TIMEOUT" in log or "proof did time out" in log:
                res = "timeout"
            elif "proof did fail" in log or "model found: FAIL" in log:
                res = "counterexample"
            else:
                res = "error"
        except subprocess.TimeoutExpired:
            res = "timeout"
    out = {"equivalent": res == "proven", "result": res, "sequential": sequential}
    with _lock:
        _cache[key] = out
    return out
