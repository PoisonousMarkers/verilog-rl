"""Synthetic finite-state-machine problems: spec, reference, testbench, deterministic SFT / RL / held-out split.

    python -m dataset.gen_fsm --n 2400 --workers 8

Every problem starts from one Machine (a transition table), and the spec text, the reference and the solution are
all written from that table, so they cannot disagree. Families:

  table, arrows, prose   a random Moore or Mealy machine, 2-8 states, given as a transition table, as arrows
                         (A --x=1--> B) or as a list of sentences
  detector               bit-pattern detector (3-5 bits, overlapping or not, Moore or Mealy), behaviour only
  behaviour              run-length filter, modulo counter of ones, saturating position tracker, behaviour only
  next_state             only the combinational next-state logic (binary codes or one-hot)
  timer                  machines with states that last a fixed number of cycles (counter inside the state)

Resets: synchronous or asynchronous, active high or low; optionally a clock enable and a requested encoding.

Rejected: machines with unreachable or equivalent states, an output bit that never changes, an input that does not
matter, and anything dataset.problem.build rejects (the reference must pass its own testbench, constant outputs
must fail it). In next_state problems the reference drives X for state codes that cannot occur, which the testbench
treats as don't-care.

The spec templates are written from general knowledge of how FSMs are described. VerilogEval prompts were not
consulted to write them and no template was changed because of a VerilogEval result. VerilogEval is used in one
way only: problems that overlap it are dropped (text and code n-grams as in scripts/check_data.py, same-interface
equivalence as in scripts/verilogeval_twins.py, and `machine_hit`, which ignores port names).

Split: problems are grouped by `sig`, the canonical form of the machine (minimal, states renumbered from the reset
state), so a held-out machine never appears in training under other names, wording or reset style. Groups go by
hash to val (200), RL (1,000) and SFT (the rest).
Output: data/fsm_sft.jsonl, data/fsm_rl.jsonl, data/val_fsm.jsonl; report results/data_fsm.json.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from dataset.problem import build
from dataset.tbgen import Reject, read_interface, stub_module
from vrl.sim import simulate

FAMILIES = {"table": 22, "arrows": 17, "prose": 17, "detector": 14, "behaviour": 8, "next_state": 12, "timer": 10}


@dataclass
class Machine:
    names: list[str]
    reset: int
    nxt: list[list[int]]          # nxt[state][x], x = the input bits as a number (first input = MSB)
    out: list[list[int]]          # out[state][x]; a Moore machine has the same value for every x
    in_bits: int
    out_bits: int
    moore: bool
    hold: dict[int, int] = field(default_factory=dict)   # state -> cycles it lasts (inputs ignored meanwhile)

    @property
    def n(self):
        return len(self.names)


# ---------------------------------------------------------------- machines

def canonical(m: Machine) -> str:
    """The machine from its reset state, states renumbered in breadth-first order."""
    order, queue = {m.reset: 0}, [m.reset]
    for s in queue:
        for t in m.nxt[s]:
            if t not in order:
                order[t] = len(order)
                queue.append(t)
    rows = [([order[t] for t in m.nxt[s]], m.out[s], m.hold.get(s, 0)) for s in queue]
    return json.dumps([m.in_bits, m.out_bits, rows])


def check_machine(m: Machine) -> str | None:
    """Why this machine is degenerate, or None."""
    seen, todo = {m.reset}, [m.reset]
    while todo:
        for t in m.nxt[todo.pop()]:
            if t not in seen:
                seen.add(t)
                todo.append(t)
    if len(seen) != m.n:
        return "unreachable state"
    cls = [repr((m.out[s], m.hold.get(s, 0))) for s in range(m.n)]
    for _ in range(m.n):  # partition refinement
        cls = [repr((cls[s], [cls[t] for t in m.nxt[s]])) for s in range(m.n)]
        ids = {c: i for i, c in enumerate(sorted(set(cls)))}
        cls = [str(ids[c]) for c in cls]
    if len(set(cls)) != m.n:
        return "equivalent states"
    for b in range(m.out_bits):
        if len({o >> b & 1 for row in m.out for o in row}) < 2:
            return "constant output bit"
    for b in range(m.in_bits):
        if all(m.nxt[s][x] == m.nxt[s][x ^ 1 << b] and m.out[s][x] == m.out[s][x ^ 1 << b]
               for s in range(m.n) for x in range(1 << m.in_bits)):
            return "unused input"
    if any(s in m.nxt[s] for s in m.hold):
        return "timed state loops on itself"
    return None


WORDS = ["IDLE", "ARM", "LOAD", "RUN", "HOLD", "CHECK", "SEND", "ACK", "DRAIN", "RETRY", "DONE", "PREP", "SCAN", "PARK"]


def state_names(rng, n):
    style = rng.choice(["letters", "letters", "s", "s", "words", "st"])
    if style == "letters":
        k = rng.choice([0, 0, 0, 15])
        return [chr(65 + k + i) for i in range(n)]
    if style == "s":
        return [f"S{i}" for i in range(n)]
    if style == "st":
        return [f"ST{i}" for i in range(n)]
    return rng.sample(WORDS, n)


def random_machine(rng, n=None, in_bits=None, moore=None, out_bits=None) -> Machine:
    while True:
        k = n or rng.choice([2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8])
        ib = in_bits or rng.choice([1, 1, 1, 2])
        ob = out_bits or rng.choice([1, 1, 1, 2])
        mo = rng.random() < 0.6 if moore is None else moore
        nxt = []
        for _ in range(k):
            dests = [rng.randrange(k) for _ in range(rng.choice([2, 2, 3]))]
            if ib == 2 and rng.random() < 0.5:      # depends on one of the two inputs only
                b = rng.randrange(2)
                nxt.append([dests[x >> b & 1] for x in range(4)])
            else:
                nxt.append([rng.choice(dests) for _ in range(1 << ib)])
        if mo:
            out = [[rng.randrange(1 << ob)] * (1 << ib) for _ in range(k)]
        else:
            p = rng.choice([0.25, 0.4])
            out = [[sum((rng.random() < p) << b for b in range(ob)) for _ in range(1 << ib)] for _ in range(k)]
        m = Machine(state_names(rng, k), rng.choice([0, 0, 0, rng.randrange(k)]), nxt, out, ib, ob, mo)
        if check_machine(m) is None:
            return m


def detector_machine(pattern: str, overlap: bool, moore: bool) -> Machine:
    L = len(pattern)

    def step(matched: str, bit: str) -> int:   # longest suffix of matched+bit that is a prefix of the pattern
        s = matched + bit
        return next(k for k in range(min(L, len(s)), -1, -1) if s.endswith(pattern[:k]))

    n = L + 1 if moore else L
    nxt, out = [], []
    for s in range(n):
        base = pattern[:s] if s < L or overlap else ""
        row, orow = [], []
        for bit in "01":
            t = step(base, bit)
            orow.append(int(t == L))
            if not moore and t == L:
                # Mealy: the match is reported now; keep only what a later match may reuse.
                t = next(k for k in range(L - 1, -1, -1) if pattern.endswith(pattern[:k])) if overlap else 0
            row.append(t)
        nxt.append(row)
        out.append([int(s == L)] * 2 if moore else orow)
    return Machine([f"S{i}" for i in range(n)], 0, nxt, out, 1, 1, moore)


def filter_machine(up: int, down: int) -> Machine:
    """Output rises after `up` ones in a row and falls after `down` zeros in a row."""
    n = up + down
    nxt = [[0, s + 1] for s in range(up)] + [[(up + i + 1) % n, up] for i in range(down)]
    return Machine([f"S{i}" for i in range(n)], 0, nxt, [[int(s >= up)] * 2 for s in range(n)], 1, 1, True)


def mod_machine(k: int, r: int) -> Machine:
    """Output high while the number of ones seen so far is r modulo k."""
    return Machine([f"S{i}" for i in range(k)], 0, [[s, (s + 1) % k] for s in range(k)],
                   [[int(s == r)] * 2 for s in range(k)], 1, 1, True)


def position_machine(k: int, start: int, both: str) -> Machine:
    """Inputs (dec, inc); position 0..k-1, saturating; outputs (at 0, at k-1). both: hold | inc when both are 1."""
    nxt = [[s, min(s + 1, k - 1), max(s - 1, 0), s if both == "hold" else min(s + 1, k - 1)] for s in range(k)]
    return Machine([f"P{i}" for i in range(k)], start, nxt, [[(s == 0) * 2 + (s == k - 1)] * 4 for s in range(k)],
                   2, 2, True)


# ---------------------------------------------------------------- ports

@dataclass
class Ports:
    clk: str
    rst: str
    rst_async: bool
    rst_low: bool
    ins: list[tuple[str, int]]
    outs: list[tuple[str, int]]
    en: str | None = None

    def in_names(self):   # one expression per input bit, MSB first
        return [n if w == 1 else f"{n}[{i}]" for n, w in self.ins for i in range(w - 1, -1, -1)]

    def in_cat(self):
        return self.ins[0][0] if len(self.ins) == 1 else "{" + ", ".join(n for n, _ in self.ins) + "}"


def pick_ports(rng, m: Machine, ins=None, outs=None, en=False) -> Ports:
    asy, low = rng.random() < 0.5, rng.random() < 0.35
    if low:
        rst = rng.choice(["aresetn", "arst_n", "rst_n", "reset_n"] if asy else ["rst_n", "resetn", "reset_n"])
    else:
        rst = rng.choice(["areset", "arst", "reset", "rst"] if asy else ["reset", "rst", "srst"])
    if ins is None:
        if m.in_bits == 1:
            ins = [(rng.choice(["x", "in", "w", "din", "a", "d", "go", "bit_in"]), 1)]
        elif rng.random() < 0.5:
            ins = [(rng.choice(["x", "w", "in", "sel", "cmd"]), 2)]
        else:
            ins = [(n, 1) for n in rng.choice([("a", "b"), ("x", "y"), ("r", "s"), ("req", "ack"), ("up", "dn")])]
    if outs is None:
        if m.out_bits == 1:
            outs = [(rng.choice(["z", "out", "q", "found", "active", "dout"]), 1)]
        elif rng.random() < 0.5:
            outs = [(rng.choice(["z", "out", "q", "mode"]), 2)]
        else:
            outs = [(n, 1) for n in rng.choice([("z1", "z0"), ("p", "q"), ("out1", "out2"), ("grant", "busy")])]
    return Ports(rng.choice(["clk", "clk", "clk", "clock"]), rst, asy, low, ins, outs, "en" if en else None)


# ---------------------------------------------------------------- Verilog

def lit_expr(truth: list[int], names: list[str]) -> str:
    """Boolean expression over one or two input bits (MSB first) for a truth table indexed by their value."""
    if len(set(truth)) == 1:
        return f"1'b{truth[0]}"
    if len(names) == 1:
        return names[0] if truth[1] else f"~{names[0]}"
    a, b = names
    t = tuple(truth)
    simple = {(0, 0, 1, 1): a, (1, 1, 0, 0): f"~{a}", (0, 1, 0, 1): b, (1, 0, 1, 0): f"~{b}",
              (0, 1, 1, 0): f"({a} ^ {b})", (1, 0, 0, 1): f"~({a} ^ {b})"}
    if t in simple:
        return simple[t]

    def lits(x):
        return a if x & 2 else f"~{a}", b if x & 1 else f"~{b}"
    if sum(t) == 1:
        return "(" + " & ".join(lits(t.index(1))) + ")"
    return "(" + " | ".join(lits(3 ^ t.index(0))) + ")"


def codes(m: Machine, onehot: bool, perm=None) -> tuple[int, list[int]]:
    if onehot:
        return m.n, [1 << i for i in range(m.n)]
    return max(1, (m.n - 1).bit_length()), list(perm or range(m.n))


def vec(w: int) -> str:
    return f"[{w - 1}:0] " if w > 1 else ""


def header(ports) -> list[str]:
    return ["module fsm_core (", ",\n".join(f"    {d} {vec(w)}{n}" for d, n, w in ports), ");", ""]


def params(m: Machine, w: int, code: list[int]) -> str:
    pad = ",\n" + " " * 15
    return f"    localparam {vec(w)}" + pad.join(f"{m.names[s]} = {w}'b{code[s]:0{w}b}" for s in range(m.n)) + ";"


def one_input(row: list[int], names: list[str]):
    """(index of the single input bit this row depends on, its bit position), or None."""
    for i in range(len(names)):
        b = len(names) - 1 - i
        others = [o for o in range(len(names)) if o != b]
        if all(row[x] == row[x ^ (1 << o)] for x in range(len(row)) for o in others):
            return i, b
    return None


def next_stmt(m: Machine, s: int, p: Ports, ind: str) -> list[str]:
    row, names, S = m.nxt[s], p.in_names(), m.names
    if s in m.hold:
        return [f"{ind}if (cnt == {m.hold[s] - 1}) next = {S[row[0]]};"]
    if len(set(row)) == 1:
        return [f"{ind}next = {S[row[0]]};"]
    dep = one_input(row, names)
    if dep:
        i, b = dep
        return [f"{ind}next = {names[i]} ? {S[row[1 << b]]} : {S[row[0]]};"]
    return [f"{ind}case ({p.in_cat()})"] + \
           [f"{ind}    2'b{x:02b}: next = {S[row[x]]};" for x in range(4)] + [f"{ind}endcase"]


def case_body(m: Machine, p: Ports) -> list[str]:
    L = []
    for s in range(m.n):
        st = next_stmt(m, s, p, " " * 16)
        if len(st) == 1:
            L.append(f"            {m.names[s]}: {st[0].strip()}")
        else:
            L += [f"            {m.names[s]}:"] + st
    return L + [f"            default: next = {m.names[m.reset]};", "        endcase", "    end"]


def out_assigns(m: Machine, p: Ports, st="state") -> list[tuple[str, str]]:
    """[(target, expression)] for every output bit."""
    names, exprs = p.in_names(), []
    for b in range(m.out_bits - 1, -1, -1):
        if m.moore:
            on = [s for s in range(m.n) if m.out[s][0] >> b & 1]
            off = [s for s in range(m.n) if s not in on]
            some = " || ".join(f"({st} == {m.names[s]})" for s in (on if len(on) <= len(off) else off))
            exprs.append(some if len(on) <= len(off) else f"!({some})")
        else:
            terms = []
            for s in range(m.n):
                t = [m.out[s][x] >> b & 1 for x in range(1 << m.in_bits)]
                if any(t):
                    e = lit_expr(t, names)
                    terms.append(f"({st} == {m.names[s]})" if e == "1'b1" else f"(({st} == {m.names[s]}) && {e})")
            exprs.append(" || ".join(terms))
    targets = [n if w == 1 else f"{n}[{i}]" for n, w in p.outs for i in range(w - 1, -1, -1)]
    return list(zip(targets, exprs))


def emit(m: Machine, p: Ports, onehot=False) -> str:
    """Two-process style: next-state logic, state register, output logic."""
    w, code = codes(m, onehot)
    ports = [("input", p.clk, 1), ("input", p.rst, 1)] + ([("input", p.en, 1)] if p.en else []) + \
            [("input", n, k) for n, k in p.ins] + [("output", n, k) for n, k in p.outs]
    L = header(ports) + [params(m, w, code), "", f"    reg {vec(w)}state, next;"]
    if m.hold:
        cw = max(1, (max(m.hold.values()) - 1).bit_length())
        L.append(f"    reg {vec(cw)}cnt;  // cycles spent in the current state")
    L += ["", "    // next-state logic", "    always_comb begin", "        next = state;", "        case (state)"]
    L += case_body(m, p) + [""]
    edge = f" or {'negedge' if p.rst_low else 'posedge'} {p.rst}" if p.rst_async else ""
    cond = f"!{p.rst}" if p.rst_low else p.rst
    els = f"else if ({p.en})" if p.en else "else"
    L += ["    // state register", f"    always @(posedge {p.clk}{edge}) begin"]
    if m.hold:
        L += [f"        if ({cond}) begin", f"            state <= {m.names[m.reset]};", "            cnt <= 0;",
              f"        end {els} begin", "            state <= next;",
              "            cnt <= (next == state) ? cnt + 1'b1 : 0;", "        end"]
    else:
        L += [f"        if ({cond}) state <= {m.names[m.reset]};", f"        {els} state <= next;"]
    L += ["    end", "", "    // outputs"] + [f"    assign {t} = {e};" for t, e in out_assigns(m, p)]
    return "\n".join(L + ["", "endmodule", ""])


def emit_next_state(m: Machine, p: Ports, sname, nname, onehot, perm, with_out, ref=False) -> str:
    """Combinational next-state logic. ref: drive X for state codes that cannot occur (don't-care)."""
    w, code = codes(m, onehot, perm)
    ports = [("input", sname, w)] + [("input", n, k) for n, k in p.ins] + [("output", nname, w)] + \
            ([("output", n, k) for n, k in p.outs] if with_out else [])
    L = header(ports)
    tgt = "nx" if ref else nname
    if ref:
        legal = " || ".join(f"({sname} == {w}'b{c:0{w}b})" for c in code)
        L += [f"    wire legal = {legal};", f"    wire {vec(w)}nx;", f"    assign {nname} = legal ? nx : {w}'bx;"]
    if onehot:
        for t in range(m.n):
            terms = []
            for s in range(m.n):
                tr = [int(m.nxt[s][x] == t) for x in range(1 << m.in_bits)]
                if any(tr):
                    e = lit_expr(tr, p.in_names())
                    terms.append(f"{sname}[{s}]" if e == "1'b1" else f"({sname}[{s}] & {e})")
            L.append(f"    assign {tgt}[{t}] = {' | '.join(terms) or zero()};")
        outs = [(n, " | ".join(f"{sname}[{s}]" for s in range(m.n) if m.out[s][0] >> b & 1))
                for (n, _), b in zip(p.outs, range(m.out_bits - 1, -1, -1))] if with_out else []
    else:
        L += [params(m, w, code), f"    reg {vec(w)}next;", f"    assign {tgt} = next;", "", "    always_comb begin",
              f"        next = {m.names[m.reset]};", f"        case ({sname})"] + case_body(m, p)
        outs = out_assigns(m, p, sname) if with_out else []
    L += [f"    assign {t} = " + (f"legal ? ({e}) : 1'bx;" if ref else f"{e};") for t, e in outs]
    return "\n".join(L + ["", "endmodule", ""])


def zero() -> str:
    return "1'b0"


# ---------------------------------------------------------------- spec text

def fields(ports: list[tuple[str, int]], v: int) -> str:
    """'a=1, b=0' or \"x=2'b10\" for a value spread over ports, first port = MSBs."""
    parts, pos = [], sum(w for _, w in ports)
    for n, w in ports:
        pos -= w
        k = v >> pos & ((1 << w) - 1)
        parts.append(f"{n}={w}'b{k:0{w}b}" if w > 1 else f"{n}={k}")
    return ", ".join(parts)


def arcs(m, p, s):
    """[(condition or None, destination)] for state s, merging input values that lead to the same place."""
    row = m.nxt[s]
    if s in m.hold or len(set(row)) == 1:
        return [(None, row[0])]
    names = p.in_names()
    dep = one_input(row, names)
    if dep and all(w == 1 for _, w in p.ins):
        i, b = dep
        return [(f"{names[i]}=0", row[0]), (f"{names[i]}=1", row[1 << b])]
    return [(fields(p.ins, x), t) for x, t in enumerate(row)]


def describe_table(rng, m, p) -> str:
    X, S = range(1 << m.in_bits), m.names
    names = [n for n, _ in p.ins]
    cat = ("" if all(len(n) == 1 for n in names) else ",").join(names)
    on = ",".join(n for n, _ in p.outs)
    entry = "next" if m.moore else "next / out"
    head = ["state"] + [f"{entry} ({cat}={x:0{m.in_bits}b})" for x in X] + ([on] if m.moore else [])
    rows = [[S[s]] + [S[m.nxt[s][x]] + ("" if m.moore else f" / {m.out[s][x]:0{m.out_bits}b}") for x in X]
            + ([f"{m.out[s][0]:0{m.out_bits}b}"] if m.moore else []) for s in range(m.n)]
    if rng.random() < 0.3:
        txt = "\n".join(", ".join(r) for r in [head] + rows)
    else:
        ws = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
        lines = ["| " + " | ".join(c.ljust(w) for c, w in zip(r, ws)) + " |" for r in [head] + rows]
        lines.insert(1, "|" + "|".join("-" * (w + 2) for w in ws) + "|")
        txt = "\n".join(lines)
    lead = rng.choice(["The behaviour is given by this state table.", "State transition table:",
                       "The machine follows the table below."])
    if m.moore:
        tail = rng.choice([f"The last column is the output ({on}) while the machine is in that state.",
                           f"This is a Moore machine: {on} depends only on the current state (last column)."])
    else:
        tail = (f"Each entry is 'next state / output', where the output is {on}. This is a Mealy machine: the output "
                "depends on the current state and the current input, without waiting for the clock.")
    if len(p.ins) == 2:
        tail += f" Input values are written as {names[0]} then {names[1]}."
    if len(p.outs) == 2:
        tail += f" Output values are written as {p.outs[0][0]} then {p.outs[1][0]}."
    return f"{lead}\n\n{txt}\n\n{tail}"


def moore_outputs(rng, m, p) -> str:
    S = m.names
    if rng.randrange(3) == 0 or any(w > 1 for _, w in p.outs):
        return "Outputs by state: " + "; ".join(f"{S[s]}: {fields(p.outs, m.out[s][0])}" for s in range(m.n)) + "."
    L = []
    for i, (n, _) in enumerate(p.outs):
        b = m.out_bits - 1 - i
        on = [S[s] for s in range(m.n) if m.out[s][0] >> b & 1]
        where = on[0] if len(on) == 1 else ", ".join(on[:-1]) + " and " + on[-1]
        L.append(rng.choice([f"{n} is 1 in state{'s' if len(on) > 1 else ''} {where} and 0 in every other state.",
                             f"{n} is high only while the machine is in {' or '.join(on)}."]))
    return " ".join(L)


def describe_arrows(rng, m, p) -> str:
    S, L, long = m.names, [], rng.random() < 0.7

    def arrow(s, label, t):
        return f"  {S[s]} --{label}--> {S[t]}" if long else f"  {S[s]} -> {S[t]} : {label}"
    for s in range(m.n):
        if m.moore:
            L += [arrow(s, c or "always", t) for c, t in arcs(m, p, s)]
        else:
            L += [arrow(s, f"{fields(p.ins, x)} / {fields(p.outs, m.out[s][x])}", t) for x, t in enumerate(m.nxt[s])]
    lead = rng.choice(["Transitions:", "The state diagram has these arcs:", "State transitions:"])
    txt = lead + "\n\n" + "\n".join(L) + "\n\n"
    if m.moore:
        if rng.random() < 0.5:
            return txt + moore_outputs(rng, m, p)
        return txt + "Moore outputs:\n\n" + "\n".join(f"  {S[s]}: {fields(p.outs, m.out[s][0])}" for s in range(m.n))
    return txt + ("The part after the slash is the output while that input is applied in that state (Mealy output: it "
                  "follows the input immediately, without waiting for a clock edge).")


def describe_prose(rng, m, p) -> str:
    S, L = m.names, []
    for s in range(m.n):
        a = arcs(m, p, s)
        lead = rng.choice([f"In state {S[s]}", f"From {S[s]}", f"When in {S[s]}"])

        def go(t, s=s):
            return f"stay in {S[t]}" if t == s else f"go to {S[t]}"
        if s in m.hold:
            L.append(f"{S[s]} lasts exactly {m.hold[s]} clock cycles, whatever the input does, and is followed by "
                     f"{S[a[0][1]]}.")
        elif len(a) == 1:
            L.append(f"{lead}, always {go(a[0][1])}.")
        elif len(a) == 2:
            (c0, t0), (c1, t1) = a if rng.random() < 0.5 else a[::-1]
            L.append(f"{lead}, {go(t0)} if {c0}; {rng.choice(['otherwise', f'if {c1}'])} {go(t1)}.")
        else:
            L.append(f"{lead}: " + "; ".join(f"if {c}, {go(t)}" for c, t in a) + ".")
        if not m.moore:
            on = [(x, o) for x, o in enumerate(m.out[s]) if o]
            if on:
                L[-1] += f" In {S[s]} the output is " + "; ".join(
                    f"{fields(p.outs, o)} while {fields(p.ins, x)}" for x, o in on)
                L[-1] += f"; otherwise {fields(p.outs, 0)}." if len(on) < len(m.out[s]) else "."
            else:
                L[-1] += f" In {S[s]} the output is always {fields(p.outs, 0)}."
    bullets = rng.random() < 0.5
    txt = "\n".join(("- " if bullets else "") + x for x in L) if bullets or m.n > 4 else " ".join(L)
    if m.moore:
        return f"The machine has {m.n} states: {', '.join(S)}.\n\n{txt}\n\n{moore_outputs(rng, m, p)}"
    return (f"The machine has {m.n} states: {', '.join(S)}. Its output is combinational in the state and the input "
            f"(Mealy).\n\n{txt}")


def strip_outputs(fn, text: str) -> str:
    """Transitions only: remove the output column or paragraph written by a describe_* function (Moore)."""
    if fn is describe_table:
        lead, tab, tail = text.split("\n\n")
        if tab.startswith("|"):
            rows = ["|".join(r.split("|")[:-2]) + "|" for r in tab.split("\n")]
        else:
            rows = [", ".join(r.split(", ")[:-1]) for r in tab.split("\n")]
        m = re.search(r"Input values are written as [^.]*\.", tail)
        return lead + "\n\n" + "\n".join(rows) + ("\n\n" + m.group(0) if m else "")
    if "\n\nMoore outputs:" in text:
        return text.split("\n\nMoore outputs:")[0]
    return text.rsplit("\n\n", 1)[0]


def reset_text(rng, m, p, target=None) -> str:
    kind = "asynchronous" if p.rst_async else "synchronous"
    lvl = "low" if p.rst_low else "high"
    to = target or f"state {m.names[m.reset]}"
    when = "immediately, without waiting for the clock (asynchronous reset)" if p.rst_async else \
        f"at the next rising edge of {p.clk} (synchronous reset)"
    t = rng.choice([f"{p.rst} is an active-{lvl} {kind} reset that puts the machine in {to}.",
                    f"Reset: {p.rst}, {kind}, active {lvl}, to {to}.",
                    f"When {p.rst} is {int(not p.rst_low)} the machine is reset to {to} {when}."])
    if p.en:
        t += rng.choice([f" The machine only advances on clock edges where {p.en} is 1; when {p.en} is 0 it holds its "
                         "state (reset still works).",
                         f" {p.en} is a clock enable: while it is 0 nothing changes, except that reset still works."])
    return t


def assemble(rng, m, p, body, kind=None, onehot=False, target=None) -> str:
    what = kind or ("Moore" if m.moore else "Mealy") + " " + rng.choice(["state machine", "finite state machine", "FSM"])
    intro = rng.choice([f"Build a {what}.", f"Design the following {what}.", f"Write a {what} clocked by {p.clk}.",
                        f"This module is a {what}."])
    tail = [rng.choice([f"State changes happen on the rising edge of {p.clk}.",
                        f"Everything is clocked on the positive edge of {p.clk}."]), reset_text(rng, m, p, target)]
    if onehot:
        tail.append(rng.choice(["Use a one-hot state encoding.", "Encode the states one-hot, one flip-flop per state."]))
    if rng.random() < 0.3:
        return f"{intro} {' '.join(tail)}\n\n{body}"
    return f"{intro}\n\n{body}\n\n{' '.join(tail)}"


# ---------------------------------------------------------------- families

def make_detector(rng, meta):
    L = rng.choice([3, 3, 4, 4, 4, 5])
    pat = "".join(rng.choice("01") for _ in range(L))
    overlap, moore = rng.random() < 0.6, rng.random() < 0.5
    m = detector_machine(pat, overlap, moore)
    p = pick_ports(rng, m, outs=[(rng.choice(["found", "match", "z", "out", "hit"]), 1)])
    i, o = p.ins[0][0], p.outs[0][0]
    seq = rng.choice([pat, ", ".join(pat), f"{L}'b{pat}"])
    when = (f"{o} is a Moore output: it is 1 for the one clock cycle that follows the rising edge at which the last bit "
            "of the pattern was sampled." if moore else
            f"{o} is a Mealy output: it is 1 in the same cycle in which the last bit of the pattern is present on {i}, "
            "before the clock edge that samples it.")
    ov = rng.choice(["Matches may overlap: the end of one match can be the start of the next.",
                     "Overlapping occurrences all count."] if overlap else
                    ["Matches do not overlap: after a match, start looking from scratch with the next bit.",
                     "Bits used in one match cannot be reused for another."])
    lead = rng.choice([f"One bit arrives on {i} every clock cycle. Detect the sequence {seq} (first bit on the left).",
                       f"Watch the serial input {i}, sampled once per clock, for the pattern {seq}, leftmost bit first."])
    meta.update(pattern=pat, overlap=overlap)
    return m, p, assemble(rng, m, p, f"{lead} {when} {ov} {o} is 0 otherwise.", kind="sequence detector",
                          target=rng.choice(["its initial state, with no bits received",
                                             "the state where nothing has been seen"]))


def make_behaviour(rng, meta):
    k = meta["behaviour"] = rng.choice(["filter", "filter", "mod", "position", "position"])
    if k == "filter":
        up, down = rng.randint(1, 4), rng.randint(1, 4)
        m = filter_machine(up, down)
        p = pick_ports(rng, m, outs=[(rng.choice(["clean", "level", "out", "stable"]), 1)])
        i, o = p.ins[0][0], p.outs[0][0]

        def run(n, b):
            return f"{i} has been {b} at {n} rising edges in a row" if n > 1 else f"{i} is {b} at a rising edge"
        body = (f"{o} is a filtered copy of {i}, which is sampled at every rising clock edge. While {o} is 0 it becomes 1 as "
                f"soon as {run(up, 1)}; while {o} is 1 it goes back to 0 as soon as {run(down, 0)}. A sample with the other "
                f"value starts the count again. {o} depends only on registered state.")
        return m, p, assemble(rng, m, p, body, kind="noise filter", target=f"the state with {o}=0 and no samples counted")
    if k == "mod":
        q = rng.randint(2, 7)
        r = rng.randrange(q)
        m = mod_machine(q, r)
        p = pick_ports(rng, m)
        i, o = p.ins[0][0], p.outs[0][0]
        cond = f"while that count is a multiple of {q} (zero included)" if r == 0 else \
            f"while that count leaves remainder {r} when divided by {q}"
        body = (f"Count the ones received on {i}, which is sampled at every rising clock edge, since the last reset. {o} is 1 "
                f"{cond}, and 0 otherwise. {o} is a function of the state only.")
        return m, p, assemble(rng, m, p, body, kind="small state machine", target="the state for a count of zero")
    q, both = rng.randint(3, 8), rng.choice(["hold", "inc"])
    start = rng.choice([0, q - 1, q // 2])
    m = position_machine(q, start, both)
    a, b = rng.choice([("left", "right"), ("dec", "inc"), ("down", "up"), ("back", "fwd")])
    lo, hi = rng.choice([("at_min", "at_max"), ("empty", "full"), ("bottom", "top")])
    p = pick_ports(rng, m, ins=[(a, 1), (b, 1)], outs=[(lo, 1), (hi, 1)])
    body = (f"Track a position from 0 to {q - 1}. At each rising clock edge, {b}=1 moves it up by one and {a}=1 moves it down "
            "by one; it stops at the ends instead of wrapping. "
            + ("If both are 1 it does not move." if both == "hold" else f"If both are 1, {b} wins.")
            + f" {lo} is 1 when the position is 0 and {hi} is 1 when it is {q - 1}.")
    return m, p, assemble(rng, m, p, body, kind="position tracker", target=f"position {start}")


def make_timer(rng, meta):
    k = meta["timer"] = rng.choice(["pulse", "pulse", "phases", "phases", "timed", "timed", "timed"])
    if k == "pulse":
        n, done, i = rng.randint(2, 12), rng.random() < 0.6, rng.choice(["start", "go", "trig"])
        if done:
            m = Machine(["IDLE", "BUSY", "DONE"], 0, [[0, 1], [2, 2], [0, 0]], [[0] * 2, [2] * 2, [1] * 2], 1, 2, True, {1: n})
            outs = [("busy", 1), ("done", 1)]
            after = (f"After that, done is 1 for one cycle (busy is already 0 and {i} is still ignored), and then the machine "
                     "waits again.")
        else:
            m = Machine(["IDLE", "BUSY"], 0, [[0, 1], [0, 0]], [[0] * 2, [1] * 2], 1, 1, True, {1: n})
            outs = [(rng.choice(["busy", "pulse", "active"]), 1)]
            after = "After that the machine waits again, so at least one cycle of 0 separates two pulses."
        p = pick_ports(rng, m, ins=[(i, 1)], outs=outs)
        body = (f"The machine waits until {i} is 1 at a rising clock edge. {outs[0][0]} is then 1 for exactly {n} clock cycles, "
                f"starting right after that edge; {i} is ignored during this time. {after}")
        return m, p, assemble(rng, m, p, body, kind="pulse generator", target="the waiting state")
    if k == "phases":
        q = rng.randint(2, 4)
        ds, vals = [rng.randint(1, 9) for _ in range(q)], rng.sample(range(4), q)
        names = rng.choice([["GREEN", "YELLOW", "RED", "WALK"], ["P0", "P1", "P2", "P3"], ["FILL", "WASH", "RINSE", "SPIN"]])[:q]
        m = Machine(names, 0, [[(s + 1) % q] for s in range(q)], [[v] for v in vals], 0, 2, True, dict(enumerate(ds)))
        p = pick_ports(rng, m, ins=[], outs=[(rng.choice(["phase", "light", "mode"]), 2)], en=rng.random() < 0.6)
        lines = "\n".join(f"  {nm}: {d} clock cycle{'s' if d > 1 else ''}, {p.outs[0][0]} = 2'b{v:02b}"
                          for nm, d, v in zip(names, ds, vals))
        body = (f"The machine cycles forever through its phases in this order:\n\n{lines}\n\nAfter {names[-1]} it starts again "
                f"with {names[0]}." + (" Cycles with en=0 do not count towards a phase." if p.en else ""))
        return m, p, assemble(rng, m, p, body, kind="phase sequencer", target=f"the first cycle of {names[0]}")
    m = random_machine(rng, n=rng.choice([3, 4, 5]), in_bits=1, moore=True)
    t = rng.randrange(m.n)
    m.nxt[t] = [rng.choice([s for s in range(m.n) if s != t])] * 2
    m.hold = {t: rng.randint(2, 10)}
    p = pick_ports(rng, m)
    if check_machine(m):
        raise Reject(check_machine(m))
    return m, p, assemble(rng, m, p, describe_prose(rng, m, p))


def make_next_state(rng, meta):
    onehot, with_out = rng.random() < 0.5, rng.random() < 0.5
    m = random_machine(rng, n=rng.choice([3, 4, 5, 6, 7, 8]), moore=True)
    p = pick_ports(rng, m)
    if any(w > 1 for _, w in p.outs):
        p.outs = [("z1", 1), ("z0", 1)]
    sname, nname = rng.choice([("state", "next_state"), ("cur", "nxt"), ("ps", "ns")])
    w, _ = codes(m, onehot)
    perm = None if onehot or rng.random() < 0.6 else rng.sample(range(1 << w), m.n)
    code = codes(m, onehot, perm)[1]
    fn = rng.choice([describe_arrows, describe_prose, describe_table])
    body = fn(rng, m, p)
    if not with_out:
        body = strip_outputs(fn, body)
        m.out = [[0] * (1 << m.in_bits)] * m.n
    if onehot:
        enc = (f"{sname} and {nname} are one-hot: " + "; ".join(f"{m.names[s]} is bit {s}" for s in range(m.n))
               + f". Exactly one bit of {sname} is 1 at any time.")
    else:
        enc = "State codes: " + "; ".join(f"{m.names[s]} = {w}'b{code[s]:0{w}b}" for s in range(m.n)) + "."
        if m.n < 1 << w:
            enc += f" Other codes never occur on {sname}."
    what = "next state and the outputs" if with_out else "next state"
    lead = rng.choice([
        f"Write only the combinational part of a state machine: from the current state ({sname}) and the input, compute the "
        f"{what}. The state register is somewhere else, so there is no clock here.",
        f"This is the next-state logic of a Moore machine. The flip-flops are outside this module; {nname} must follow "
        f"{sname} and the input combinationally."])
    desc = f"{lead}\n\n{body}\n\n{enc} The current state is {sname}, the next state is {nname}."
    args = (m, p, sname, nname, onehot, perm, with_out)
    meta.update(onehot=onehot, with_out=with_out)
    return m, desc, emit_next_state(*args), emit_next_state(*args, ref=True)


def make(family: str, rng: random.Random) -> dict:
    """{desc, code, sig, machine, meta, ref (next_state only)}; raises Reject on a degenerate draw."""
    meta = {"family": family}
    if family == "next_state":
        m, desc, code, ref = make_next_state(rng, meta)
        return {"desc": desc, "code": code, "ref": ref, "sig": "ns:" + canonical(m), "machine": m,
                "meta": {**meta, "states": m.n, "in_bits": m.in_bits}}
    onehot = False
    if family in ("table", "arrows", "prose"):
        m = random_machine(rng)
        p = pick_ports(rng, m, en=rng.random() < 0.1)
        onehot = rng.random() < 0.2
        body = {"table": describe_table, "arrows": describe_arrows, "prose": describe_prose}[family](rng, m, p)
        desc = assemble(rng, m, p, body, onehot=onehot)
    else:
        m, p, desc = {"detector": make_detector, "behaviour": make_behaviour, "timer": make_timer}[family](rng, meta)
    why = check_machine(m)
    if why:
        raise Reject(why)
    meta.update(states=m.n, in_bits=m.in_bits, moore=m.moore, reset_async=p.rst_async, reset_low=p.rst_low,
                en=bool(p.en), onehot=onehot)
    return {"desc": desc, "code": emit(m, p, onehot), "sig": canonical(m), "machine": m, "meta": meta}


# ---------------------------------------------------------------- VerilogEval overlap that ignores port names

_VE: list | None = None


def _ve_clocked(root: str):
    """VerilogEval problems with flip-flops: (name, interface, test, ref)."""
    global _VE
    if _VE is None:
        _VE = []
        for f in sorted(Path(root).glob("*_prompt.txt")):
            name = f.name[: -len("_prompt.txt")]
            ref = (Path(root) / f"{name}_ref.sv").read_text()
            try:
                itf = read_interface(ref, "RefModule")
            except Reject:
                continue
            test = (Path(root) / f"{name}_test.sv").read_text()
            # Without a reset some references stay X (don't-care) under our simulator, so anything passes: no evidence.
            if itf.clock and itf.n_ff_bits and not any(simulate(stub_module(itf, v), test, ref).passed for v in "01"):
                _VE.append((name, itf, test, ref))
    return _VE


def permuted(m: Machine, pi, po) -> Machine:
    """The same machine with its input bits and output bits reordered."""
    def move(v, perm):
        return sum((v >> i & 1) << perm[i] for i in range(len(perm)))
    X = range(1 << m.in_bits)
    return Machine([f"S{i}" for i in range(m.n)], m.reset, [[r[move(x, pi)] for x in X] for r in m.nxt],
                   [[move(r[move(x, pi)], po) for x in X] for r in m.out], m.in_bits, m.out_bits, m.moore)


def machine_hit(m: Machine, root: str) -> str | None:
    """Does this machine, under some assignment of its inputs and outputs to the ports, pass a VerilogEval testbench?"""
    for name, itf, test, ref in _ve_clocked(root):
        data = [q for q in itf.inputs if q.name != itf.clock and q.name not in itf.resets]
        if len(itf.resets) > 1 or sum(q.width for q in data) != m.in_bits or \
                sum(q.width for q in itf.outputs) != m.out_bits:
            continue
        rst = next(iter(itf.resets), None)
        p = Ports(itf.clock, rst or "no_rst", rst in itf.async_resets, itf.resets.get(rst, 1) == 0,
                  [(d.name, d.width) for d in data], [(o.name, o.width) for o in itf.outputs])
        for pi in itertools.permutations(range(m.in_bits)):
            for po in itertools.permutations(range(m.out_bits)):
                code = emit(permuted(m, pi, po), p).replace("module fsm_core", "module TopModule")
                if rst is None:   # no reset port: start in the reset state
                    code = code.replace("    input no_rst,\n", "").replace("if (no_rst)", "if (1'b0)").replace(
                        "endmodule", f"    initial state = S{m.reset};\nendmodule")
                if simulate(code, test, ref, timeout=20).passed:
                    return name
    return None


# ---------------------------------------------------------------- rows and split

def job(args):
    i, family, seed, ve_root = args
    rng = random.Random(f"fsm-{seed}-{i}")
    try:
        d = make(family, rng)
        row = build({"id": f"fsm_{i:05d}", "source": "synthetic_fsm", "desc": d["desc"], "code": d["code"],
                     "top": "fsm_core"})
        if "ref" in d:   # don't-care reference for next_state problems
            row["ref"] = d["ref"].replace("module fsm_core", "module RefModule")
            itf = read_interface(row["code"].replace("module TopModule", "module RefModule"), "RefModule")
            s = simulate(row["code"], row["test"], row["ref"])
            if not s.passed:
                raise Reject(f"solution fails the don't-care reference: {s.status}")
            if any(simulate(stub_module(itf, v), row["test"], row["ref"]).passed for v in "01"):
                raise Reject("constant stub passes")
        elif not d["machine"].hold:
            hit = machine_hit(d["machine"], ve_root)
            if hit:
                raise Reject(f"same machine as VerilogEval {hit}")
    except Reject as e:
        return {"i": i, "family": family, "reject": str(e)[:160]}
    n = d["meta"]["states"]
    row.update(name=row["id"], sig=hashlib.sha1(d["sig"].encode()).hexdigest()[:16], fsm=d["meta"],
               difficulty="easy" if n <= 3 else "medium" if n <= 5 else "hard")
    return {"i": i, "family": family, "row": row}


def split_rows(rows: list[dict], n_val: int, n_rl: int) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["sig"]].append(r)
    out = {"val": [], "rl": [], "sft": []}
    for sig in sorted(groups, key=lambda s: hashlib.sha256(s.encode()).hexdigest()):
        g = groups[sig]
        side = "val" if len(out["val"]) + len(g) <= n_val else "rl" if len(out["rl"]) + len(g) <= n_rl else "sft"
        out[side] += g
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-rl", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--draws", type=int, default=3600, help="problems to draw before filtering")
    ap.add_argument("--max-per-machine", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--verilog-eval", default=str(Path.home() / "verilog-eval" / "dataset_spec-to-rtl"))
    ap.add_argument("--out-dir", default="data")
    a = ap.parse_args()

    from scripts.check_data import ngrams, norm_code, norm_text  # same overlap rule as the data gate
    from scripts.val_twins import find_twins
    from scripts.verilogeval_twins import verilogeval_pool
    pool = verilogeval_pool(Path(a.verilog_eval))
    spec_ng = set().union(*(ngrams(norm_text(p["spec"]), 12) for p in pool))
    code_ng = set().union(*(ngrams(norm_code(p["ref"]), 20) for p in pool))

    fams = [f for f, w in FAMILIES.items() for _ in range(w)]
    pick = random.Random(a.seed)
    jobs = [(i, pick.choice(fams), a.seed, a.verilog_eval) for i in range(a.draws)]
    rows, rejects, per_sig, specs = [], Counter(), Counter(), set()
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(job, jobs, chunksize=8):
            if "reject" in res:
                rejects[res["reject"] if "VerilogEval" in res["reject"] else res["reject"].split(":")[0]] += 1
                continue
            r = res["row"]
            if ngrams(norm_text(r["spec"]), 12) & spec_ng:
                rejects["spec shares a 12-word run with VerilogEval"] += 1
            elif ngrams(norm_code(r["code"]), 20) & code_ng:
                rejects["code shares a 20-token run with a VerilogEval reference"] += 1
            elif per_sig[r["sig"]] >= a.max_per_machine:
                rejects["machine already used max-per-machine times"] += 1
            elif r["spec"] in specs:
                rejects["duplicate spec"] += 1
            else:
                per_sig[r["sig"]] += 1
                specs.add(r["spec"])
                rows.append(r)
    tw = find_twins(rows, pool, {p["id"]: "verilogeval" for p in pool}, a.workers)
    rejects["same-interface equivalence with VerilogEval"] += len(tw)
    rows = [r for r in rows if r["id"] not in tw][: a.n]
    split = split_rows(rows, a.n_val, a.n_rl)
    sigs = {k: {r["sig"] for r in v} for k, v in split.items()}
    assert not (sigs["val"] & (sigs["rl"] | sigs["sft"])) and not (sigs["rl"] & sigs["sft"])
    for k, f in (("sft", "fsm_sft.jsonl"), ("rl", "fsm_rl.jsonl"), ("val", "val_fsm.jsonl")):
        with open(Path(a.out_dir) / f, "w") as fh:
            for r in sorted(split[k], key=lambda r: r["id"]):
                fh.write(json.dumps(r) + "\n")
    report = {"drawn": a.draws, "kept": len(rows), "rejects": dict(rejects.most_common()),
              "split": {k: len(v) for k, v in split.items()}, "machines": {k: len(v) for k, v in sigs.items()},
              "family": {k: dict(Counter(r["fsm"]["family"] for r in v)) for k, v in split.items()},
              "states": {k: {str(s): c for s, c in sorted(Counter(r["fsm"]["states"] for r in v).items())}
                         for k, v in split.items()},
              "difficulty": {k: dict(Counter(r["difficulty"] for r in v)) for k, v in split.items()}}
    Path("results/data_fsm.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
