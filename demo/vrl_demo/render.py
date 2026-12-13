"""HTML for the result cards: Verilog highlighting, status chips, LUT/FF stats, waveform."""
from __future__ import annotations

import html
import re

from .pipeline import Evaluation

_KW = set("""module endmodule input output inout wire reg logic integer parameter localparam assign always
always_ff always_comb always_latch begin end if else case casez casex endcase default for while repeat
forever initial posedge negedge or and not generate endgenerate genvar function endfunction task endtask
signed unsigned typedef enum struct packed int bit byte automatic return unique priority""".split())
_TOK = re.compile(r"""(?P<com>//[^\n]*|/\*.*?\*/)|(?P<str>"(?:\\.|[^"\\])*")|(?P<num>\d*'[sS]?[bBoOdDhH][0-9a-fA-FxXzZ_?]+|\b\d[\d_]*\b)|(?P<sys>\$\w+)|(?P<dir>`\w+)|(?P<id>[A-Za-z_]\w*)""", re.S)


def highlight(code: str) -> str:
    out, pos = [], 0
    for m in _TOK.finditer(code):
        out.append(html.escape(code[pos:m.start()]))
        kind, txt = m.lastgroup, m.group(0)
        if kind == "id":
            cls = "kw" if txt in _KW else None
        else:
            cls = kind
        out.append(f'<span class="v-{cls}">{html.escape(txt)}</span>' if cls else html.escape(txt))
        pos = m.end()
    out.append(html.escape(code[pos:]))
    lines = "".join(out).split("\n")
    return "".join(f'<span class="ln">{l}</span>\n' for l in lines).rstrip("\n")


STATUS = {
    "pass": ("ok", "Tests pass"),
    "fail": ("bad", "Tests fail"),
    "compile_error": ("bad", "Does not compile"),
    "timeout": ("bad", "Timed out"),
    "no_code": ("bad", "No Verilog in answer"),
    "compiles": ("info", "Compiles · simulates"),
}


def _chip(cls: str, main: str, sub: str = "") -> str:
    s = f'<span class="chip-sub">{html.escape(sub)}</span>' if sub else ""
    return f'<div class="chip chip-{cls}"><span class="chip-main">{html.escape(main)}</span>{s}</div>'


def _stat(label: str, val, ref=None, hint: str = "") -> str:
    v = "–" if val is None else str(val)
    r = f'<span class="stat-ref">ref {ref}</span>' if ref is not None else ""
    return f'<div class="stat" title="{html.escape(hint)}"><span class="stat-val">{v}</span><span class="stat-label">{label}</span>{r}</div>'


def header(slot, state: str, seconds: float | None = None, cached: bool = False) -> str:
    badge = '<span class="badge badge-warn" title="No RL checkpoint is configured yet, so this column runs the base weights.">placeholder · base weights</span>' if slot.placeholder else ""
    kind = '<span class="badge badge-rl">RL</span>' if slot.key == "rl" else '<span class="badge badge-base">BASE</span>'
    t = ""
    if state == "done":
        t = f'<span class="timing">{"cached · " if cached else ""}{seconds:.1f}s</span>' if seconds is not None else ""
    else:
        t = f'<span class="timing pulse">{state}</span>'
    return (f'<div class="card-head"><div class="card-title">{kind}<span class="name">{html.escape(slot.label)}</span>{badge}</div>'
            f'{t}</div><div class="card-model">{html.escape(slot.detail)}</div>')


def streaming_card(slot, text: str, state: str) -> str:
    body = html.escape(text) if text else '<span class="muted">waiting for first tokens…</span>'
    return (f'<div class="card">{header(slot, state)}'
            f'<div class="section-label">Model output (streaming)</div><pre class="raw">{body}<span class="caret"></span></pre></div>')


def empty_card(slot) -> str:
    return (f'<div class="card card-empty">{header(slot, "idle")}'
            f'<div class="empty-msg">Pick an example or write a spec, then press <b>Generate</b>.</div></div>')


def result_card(slot, ev: Evaluation, response: str, seconds: float | None, ref_synth: dict | None,
                cached: bool = False) -> str:
    cls, label = STATUS.get(ev.status, ("bad", ev.status))
    if ev.status in ("pass", "fail") and ev.samples:
        sub = f"{ev.samples - (ev.mismatches or 0)}/{ev.samples} cycles match"
    elif ev.status == "compiles":
        sub = "no reference for a custom spec"
    else:
        sub = ""
    chips = _chip(cls, label, sub)
    s = ev.synth or {}
    rs = ref_synth or {}
    stats = ""
    if ev.compiled:
        stats = ('<div class="stats">'
                 + _stat("LUTs", s.get("luts"), rs.get("luts"), "Xilinx 7-series LUT1–LUT6 after Yosys synth_xilinx")
                 + _stat("FFs", s.get("ffs"), rs.get("ffs"), "flip-flops")
                 + _stat("CARRY4", s.get("carry"), rs.get("carry"), "carry-chain blocks")
                 + _stat("Depth", s.get("depth"), rs.get("depth"), "longest combinational path, in cells")
                 + "</div>")
        if not ev.synth:
            stats += '<div class="muted small">Yosys could not synthesize this design.</div>'
    hints = ""
    if ev.hints:
        hints = '<div class="hints">' + "".join(
            f'<div>Output <code>{html.escape(o)}</code>: {n} mismatching cycles, first at cycle {t // 10}</div>'
            for o, n, t in ev.hints) + "</div>"
    code = f'<div class="section-label">Verilog</div><pre class="vcode">{highlight(ev.code)}</pre>' if ev.code else ""
    wave = ""
    if ev.wave_svg:
        cap = "random stimulus; shaded = differs from the reference" if ev.reference else "random stimulus"
        if ev.wave_start:
            cap += f"; zoomed to the first mismatch (cycle {ev.wave_start + 8})"
        wave = (f'<div class="section-label">Waveform <span class="muted">· {cap}</span></div>'
                f'<div class="wave-wrap">{ev.wave_svg}</div>')
    log = ""
    if ev.log.strip() and ev.status != "pass":
        log = f'<details class="log" {"open" if ev.status == "compile_error" else ""}><summary>Simulator log</summary><pre>{html.escape(ev.log.strip())}</pre></details>'
    raw = f'<details class="log"><summary>Full model response</summary><pre>{html.escape(response)}</pre></details>'
    return (f'<div class="card card-{cls}">{header(slot, "done", seconds, cached)}{chips}{stats}{hints}'
            f'{code}{wave}{log}{raw}</div>')


def _size(ev: Evaluation | None):
    if ev and ev.synth:
        return ev.synth["luts"] + ev.synth["ffs"]
    return None


def summary(rl_slot, base_slot, rl: Evaluation | None, base: Evaluation | None, example, ref_synth,
            placeholder_note: bool = True) -> str:
    if rl is None or base is None:
        return ""
    def ok(e):
        return e.status == "pass" if e.reference else e.status == "compiles"
    a, b = ok(rl), ok(base)
    sa, sb = _size(rl), _size(base)
    graded = rl.reference
    word = "pass" if graded else "compile"
    if a and b:
        if sa is not None and sb is not None and sa != sb:
            win, lose, ws, ls = (rl_slot, base_slot, sa, sb) if sa < sb else (base_slot, rl_slot, sb, sa)
            pct = 100 * (ls - ws) / max(ls, 1)
            msg = f"Both {word}. <b>{html.escape(win.label)}</b> is smaller: {ws} vs {ls} LUTs+FFs ({pct:.0f}% less logic)."
        else:
            msg = f"Both {word} and use the same amount of logic ({sa} LUTs+FFs)." if sa is not None else f"Both {word}."
        tone = "ok"
    elif a or b:
        w = rl_slot if a else base_slot
        msg = f"Only <b>{html.escape(w.label)}</b> {'passes the tests' if graded else 'compiles'}."
        tone = "ok" if a else "warn"
    else:
        msg = "Neither answer passes." if graded else "Neither answer compiles."
        tone = "bad"
    ref = ""
    if ref_synth:
        ref = f'<span class="muted"> · hand-written reference: {ref_synth["luts"] + ref_synth["ffs"]} LUTs+FFs</span>'
    note = ""
    if rl_slot.placeholder and placeholder_note:
        note = '<div class="muted small">The RL column is running the base weights until a trained checkpoint is configured, so the two columns match when decoding is greedy.</div>'
    return f'<div class="summary summary-{tone}">{msg}{ref}{note}</div>'
