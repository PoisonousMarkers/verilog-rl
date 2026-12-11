"""Build and verify one RL problem with the project's own harness (vrl/sim.py, vrl/synth.py)."""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vrl.sim import simulate  # noqa: E402
from vrl.synth import synthesize  # noqa: E402

from dataset.tbgen import (Reject, banned, interface_text, make_testbench, pick_top,  # noqa: E402
                           read_interface, rename_modules, stub_module)

HEADER = ("I would like you to implement a module named TopModule with the following interface. "
          "All input and output ports are one bit unless otherwise specified.")


def _clean_desc(desc: str, top: str) -> str:
    """Point the description at TopModule. A quoted or code-formatted name is always replaced; a bare word
    only when it looks like an identifier (has '_', a digit or inner capitals), so a module named `NOT`
    or `adder` doesn't turn ordinary English into 'TopModule'."""
    d = desc.strip()
    d = re.sub(rf"([`'\"]){re.escape(top)}\1", r"\1TopModule\1", d)
    d = re.sub(rf"\b(module|named|called|name)(\s+){re.escape(top)}(?![A-Za-z0-9_])", r"\1\2TopModule", d)
    if re.search(r"[_0-9]|[a-z][A-Z]", top):
        d = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(top)}(?![A-Za-z0-9_])", "TopModule", d)
    return d.strip()


def _clean_desc_v1(desc: str, top: str) -> str:
    d = desc.strip()
    d = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(top)}(?![A-Za-z0-9_])", "TopModule", d)
    return d.strip()


def make_spec(desc: str, top: str, itf) -> str:
    parts = [HEADER, interface_text(itf)]
    if itf.params:
        parts.append("Keep the default parameter values: " +
                     ", ".join(f"{k} = {v}" for k, v in itf.params.items()) + ".")
    parts.append(_clean_desc(desc, top))
    return "\n\n".join(parts) + "\n"


def build(item: dict, do_synth: bool = True) -> dict:
    """item: {id, source, desc, code, top (optional)} -> dataset row, or raises Reject."""
    code = item["code"]
    b = banned(code)
    if b:
        raise Reject(f"banned construct {b}")
    top = pick_top(code, item.get("top"))
    if top in ("top_module", "TopModule", "RefModule", "tb"):
        raise Reject(f"top named {top} (HDLBits/VerilogEval style or reserved)")
    ref = rename_modules(code, top, "RefModule", "_ref").strip() + "\n"
    top_code = rename_modules(code, top, "TopModule", None).strip() + "\n"
    itf = read_interface(ref, "RefModule")
    names = {p.name for p in itf.ports}
    if any(n.startswith("tb_") for n in names) or any(f"{o.name}_{s}" in names for o in itf.outputs for s in ("ref", "dut")):
        raise Reject("port names clash with testbench names")
    if itf.has_latch:
        raise Reject("latch inferred")
    seed = int(hashlib.sha1(item["id"].encode()).hexdigest()[:6], 16) | 1
    tb = make_testbench(itf, seed=seed)
    s = simulate(top_code, tb, ref, timeout=20)
    if not s.passed:
        raise Reject(f"reference fails own testbench: {s.status} {s.log[-200:]!r}")
    for v in "01":
        st = simulate(stub_module(itf, v), tb, ref, timeout=20)
        if st.passed:
            raise Reject(f"constant-{v} stub passes (degenerate outputs)")
        if st.status == "compile_error":
            raise Reject("stub does not compile against testbench")
    row = {
        "id": item["id"],
        "source": item["source"],
        "top": top,
        "spec": make_spec(item["desc"], top, itf),
        "test": tb,
        "ref": ref,
        "code": top_code,
        "ref_size": 0,
        "kind": "seq" if itf.clock and itf.n_ff_bits else "comb",
        "n_inputs": len(itf.inputs),
        "n_outputs": len(itf.outputs),
        "io_bits": sum(p.width for p in itf.ports),
        "ff_bits_rtl": itf.n_ff_bits,
        "samples": s.samples,
        "iface_key": sorted([p.name, p.direction, p.width] for p in itf.ports),
    }
    if do_synth:
        syn = synthesize(top_code, timeout=120)
        if syn is not None:
            row["ref_size"] = syn.luts + syn.ffs
            row["ref_synth"] = syn.to_dict()
        else:
            row["ref_synth"] = None
    return row
