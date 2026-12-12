"""Formal equivalence check of a candidate TopModule against the reference RefModule, with Yosys.

Guards the optimization reward against reward hacking: a design can come out smaller and still pass a generated
testbench by dropping logic the testbench never exercises. Before a smaller design earns a size bonus it must be
proven equivalent to the reference:

    miter -equiv -flatten -make_assert RefModule TopModule miter
    sat -verify -prove-asserts -timeout 20 miter                             (combinational: a full proof)
    sat -verify -prove-asserts -set-init-zero -seq 20 -timeout 20 miter     (designs with registers: bounded)
    sat -verify -prove-asserts -tempinduct -set-init-zero -seq 1 -maxsteps 20 -timeout 20 miter
                                                                             (then: try to prove it for all time)

What the result means:
  "proven"          equivalent for all inputs and all time: a combinational proof, or for a design with registers
                    the bounded check passed and temporal induction closed the proof.
  "bounded"         design with registers; no difference in the first `seq_depth` cycles from the all-zero state,
                    but induction did not close. This is NOT a proof: two designs that first differ at cycle 40
                    (say, a counter compared against 40) come out "bounded" at the default depth of 20.
  "counterexample"  a difference was found.   "timeout" / "error"  no answer.

`equivalent` is True for "proven" and, unless `strict`, for "bounded" (the behaviour every earlier result in
results/ was produced with, when both were reported as "proven"). `proof` is "full" or "bounded" when equivalent.
Report the two separately: only "proven" is a formal equivalence proof. Results are cached by a hash of both
designs.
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


def check_equiv(code: str, ref: str, seq_depth: int = 20, timeout: int = 20, strict: bool = False) -> dict:
    """Returns {"equivalent": bool, "result": "proven" | "bounded" | "counterexample" | "timeout" | "error",
    "sequential": bool, "proof": "full" | "bounded" | None}. With strict, only "proven" counts as equivalent."""
    key = hashlib.sha1((code + "\0" + ref + f"\0{seq_depth}\0{timeout}\0{strict}").encode()).hexdigest()
    with _lock:
        if key in _cache:
            return _cache[key]
    sequential = bool(_SEQ.search(code) or _SEQ.search(ref))
    sat = (f"sat -verify -prove-asserts -set-init-zero -seq {seq_depth} -timeout {timeout} miter" if sequential
           else f"sat -verify -prove-asserts -timeout {timeout} miter")
    prep = ("read_verilog -sv ref.sv; read_verilog -sv top.sv; "
            "hierarchy -check; proc; flatten; memory; opt_clean; async2sync; "
            "miter -equiv -flatten -make_assert RefModule TopModule miter; hierarchy -top miter; ")
    script = prep + sat
    induct = prep + (f"sat -verify -prove-asserts -tempinduct -set-init-zero -seq 1 -maxsteps {seq_depth} "
                     f"-timeout {timeout} miter")
    with tempfile.TemporaryDirectory(prefix="vrl_eq_") as td:
        (Path(td) / "ref.sv").write_text(_rename_ref_submodules(ref))
        (Path(td) / "top.sv").write_text(code)
        try:
            r = subprocess.run(["yosys", "-p", script], cwd=td, capture_output=True, text=True, timeout=3 * timeout + 30)
            log = r.stdout + r.stderr
            if r.returncode == 0 and "no model found: SUCCESS" in log:
                res = "proven"
                if sequential:
                    # The bounded check passed. It only becomes a proof if induction closes.
                    res = "bounded"
                    try:
                        r2 = subprocess.run(["yosys", "-p", induct], cwd=td, capture_output=True, text=True,
                                            timeout=3 * timeout + 30)
                        if r2.returncode == 0 and "Induction step proven: SUCCESS" in r2.stdout + r2.stderr:
                            res = "proven"
                    except subprocess.TimeoutExpired:
                        pass
            elif "Interrupted SAT solver: TIMEOUT" in log or "proof did time out" in log:
                res = "timeout"
            elif "proof did fail" in log or "model found: FAIL" in log:
                res = "counterexample"
            else:
                res = "error"
        except subprocess.TimeoutExpired:
            res = "timeout"
    ok = res == "proven" or (res == "bounded" and not strict)
    out = {"equivalent": ok, "result": res, "sequential": sequential,
           "proof": ("full" if res == "proven" else "bounded") if ok else None}
    with _lock:
        _cache[key] = out
    return out
