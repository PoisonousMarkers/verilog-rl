"""Minimal VCD reader and a WaveDrom-style SVG renderer (no JS needed, so it works anywhere)."""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field


@dataclass
class Signal:
    name: str
    width: int
    changes: list[tuple[int, str]] = field(default_factory=list)  # (time, value bits as str)

    def value_at(self, t: int) -> str:
        v = "x" * self.width
        for ct, cv in self.changes:
            if ct > t:
                break
            v = cv
        return v


def parse_vcd(text: str, scope: str = "tb") -> tuple[dict[str, Signal], int, float]:
    """Signals declared directly in `scope`, the end time, and the timescale in ns per tick."""
    sigs_by_id: dict[str, list[Signal]] = {}
    out: dict[str, Signal] = {}
    stack: list[str] = []
    tscale = 1.0
    t = 0
    end = 0
    tokens = iter(text.split())
    in_defs = True
    for tok in tokens:
        if in_defs:
            if tok == "$timescale":
                spec = []
                for x in tokens:
                    if x == "$end":
                        break
                    spec.append(x)
                m = re.match(r"(\d+)\s*(\w+)", " ".join(spec))
                if m:
                    mult = {"s": 1e9, "ms": 1e6, "us": 1e3, "ns": 1.0, "ps": 1e-3, "fs": 1e-6}.get(m.group(2), 1.0)
                    tscale = int(m.group(1)) * mult
            elif tok == "$scope":
                _kind, name = next(tokens), next(tokens)
                stack.append(name)
                next(tokens)
            elif tok == "$upscope":
                stack.pop()
                next(tokens)
            elif tok == "$var":
                parts = []
                for x in tokens:
                    if x == "$end":
                        break
                    parts.append(x)
                _typ, width, ident, name = parts[0], int(parts[1]), parts[2], parts[3]
                if stack == [scope]:
                    s = out.get(name) or Signal(name, width)
                    out[name] = s
                    sigs_by_id.setdefault(ident, []).append(s)
            elif tok == "$enddefinitions":
                next(tokens)
                in_defs = False
            continue
        c = tok[0]
        if c == "#":
            t = int(tok[1:])
            end = max(end, t)
        elif c in "01xzXZ" and len(tok) > 1:
            for s in sigs_by_id.get(tok[1:], []):
                _push(s, t, tok[0].lower())
        elif c in "bB":
            ident = next(tokens)
            for s in sigs_by_id.get(ident, []):
                _push(s, t, tok[1:].lower().rjust(s.width, tok[1].lower() if tok[1].lower() in "xz" else "0"))
        elif c in "rR":
            next(tokens)
        # $dumpvars / $end / $dumpoff markers are skipped
    return out, end, tscale


def _push(s: Signal, t: int, v: str):
    if s.changes and s.changes[-1][0] == t:
        s.changes[-1] = (t, v)
    elif not s.changes or s.changes[-1][1] != v:
        s.changes.append((t, v))


def _fmt(v: str, width: int) -> str:
    if "x" in v:
        return "x"
    if "z" in v:
        return "z"
    n = int(v, 2)
    if width <= 4:
        return str(n)
    return f"{n:X}" if width > 8 else f"{n:02X}"


# ---------------------------------------------------------------------------------------------

LABEL_W = 118
CYC_W = 26
ROW_H = 26
WAVE_H = 15

C_HI = "#7dd3fc"     # 1-bit high/low trace
C_BUS = "#a78bfa"
C_REF = "#64748b"
C_X = "#f87171"
C_Z = "#fbbf24"
C_CLK = "#94a3b8"
C_MISMATCH = "rgba(248,113,113,0.22)"


def render_svg(vcd: str, inputs: list[str], outputs: list[str], clock: str | None,
               with_ref: bool, cycles: int, period_ns: float = 10.0, start_cycle: int = 0) -> str:
    sigs, end, tscale = parse_vcd(vcd)
    if not sigs:
        return ""
    tick_per_ns = 1.0 / tscale
    t0 = start_cycle * period_ns * tick_per_ns
    t_end = t0 + cycles * period_ns * tick_per_ns
    width_px = cycles * CYC_W

    def x_of(t: float) -> float:
        return LABEL_W + (min(max(t, t0), t_end) - t0) / (t_end - t0) * width_px

    rows: list[tuple[str, Signal | None, str, Signal | None]] = []   # (label, signal, kind, compare_to)
    if clock and clock in sigs:
        rows.append((clock, sigs[clock], "clk", None))
    for n in inputs:
        if n in sigs and n != clock:
            rows.append((n, sigs[n], "in", None))
    for n in outputs:
        if n in sigs:
            ref = sigs.get(f"{n}__ref") if with_ref else None
            rows.append((n, sigs[n], "out", ref))
            if ref is not None:
                rows.append((f"{n} expected", ref, "ref", None))

    H = len(rows) * ROW_H + 30
    W = LABEL_W + width_px + 12
    el = [f'<svg class="wave" width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" '
          f'font-family="JetBrains Mono, ui-monospace, monospace" font-size="11">']
    # cycle grid
    for i in range(cycles + 1):
        x = LABEL_W + i * CYC_W
        el.append(f'<line x1="{x}" y1="18" x2="{x}" y2="{H - 4}" stroke="#1e293b" stroke-width="1"/>')
        if i % 4 == 0 and i < cycles:
            el.append(f'<text x="{x + 3}" y="12" fill="#475569" font-size="9">{start_cycle + i}</text>')
    for r, (label, s, kind, cmp) in enumerate(rows):
        y0 = 24 + r * ROW_H
        mid = y0 + WAVE_H / 2
        color = {"clk": C_CLK, "in": C_HI, "out": "#34d399", "ref": C_REF}[kind]
        lab_col = "#cbd5e1" if kind != "ref" else "#64748b"
        el.append(f'<text x="{LABEL_W - 10}" y="{mid + 4}" text-anchor="end" fill="{lab_col}">{html.escape(label)}</text>')
        # mismatch shading
        if cmp is not None:
            for a, b in _mismatch_spans(s, cmp, t0, t_end):
                el.append(f'<rect x="{x_of(a):.1f}" y="{y0 - 3}" width="{max(x_of(b) - x_of(a), 2):.1f}" '
                          f'height="{WAVE_H + 6}" fill="{C_MISMATCH}" rx="2"/>')
        segs = _segments(s, t0, t_end)
        if s.width == 1:
            el.append(_bit_path(segs, y0, color, x_of))
        else:
            el.extend(_bus(segs, y0, C_BUS if kind != "ref" else C_REF, x_of, s.width, kind == "out"))
    el.append("</svg>")
    return "".join(el)


def _segments(s: Signal, t0: float, t_end: float) -> list[tuple[float, float, str]]:
    segs = []
    ch = [(t0, s.value_at(t0))] + [c for c in s.changes if t0 < c[0] < t_end]
    for i, (t, v) in enumerate(ch):
        t2 = ch[i + 1][0] if i + 1 < len(ch) else t_end
        segs.append((t, t2, v))
    return segs


def _mismatch_spans(dut: Signal, ref: Signal, t0: float, t_end: float):
    times = sorted({t0, *[t for t, _ in dut.changes], *[t for t, _ in ref.changes]})
    times = [t for t in times if t0 <= t < t_end] + [t_end]
    spans = []
    for a, b in zip(times, times[1:]):
        rv, dv = ref.value_at(a), dut.value_at(a)
        bad = any(r in "01" and r != d for r, d in zip(rv, dv))
        if bad:
            if spans and spans[-1][1] == a:
                spans[-1] = (spans[-1][0], b)
            else:
                spans.append((a, b))
    return spans


def _bit_path(segs, y0, color, x_of) -> str:
    hi, lo = y0, y0 + WAVE_H
    d = []
    parts = []
    for t1, t2, v in segs:
        x1, x2 = x_of(t1), x_of(t2)
        if v in ("x", "z"):
            fill = C_X if v == "x" else C_Z
            parts.append(f'<rect x="{x1:.1f}" y="{hi}" width="{x2 - x1:.1f}" height="{WAVE_H}" fill="{fill}" opacity="0.25"/>')
            y = (hi + lo) / 2
        else:
            y = hi if v == "1" else lo
        d.append(f"{'M' if not d else 'L'}{x1:.1f},{y} L{x2:.1f},{y}")
    return "".join(parts) + f'<path d="{" ".join(d)}" fill="none" stroke="{color}" stroke-width="1.6" stroke-linejoin="round"/>'


def _bus(segs, y0, color, x_of, width, bright) -> list[str]:
    el = []
    k = 3
    for t1, t2, v in segs:
        x1, x2 = x_of(t1), x_of(t2)
        if x2 - x1 < 1:
            continue
        top, bot, mid = y0, y0 + WAVE_H, y0 + WAVE_H / 2
        stroke = C_X if "x" in v else (C_Z if "z" in v else color)
        pts = f"{x1:.1f},{mid} {x1 + k:.1f},{top} {x2 - k:.1f},{top} {x2:.1f},{mid} {x2 - k:.1f},{bot} {x1 + k:.1f},{bot}"
        el.append(f'<polygon points="{pts}" fill="{stroke}" fill-opacity="{0.16 if bright else 0.08}" stroke="{stroke}" stroke-width="1.2"/>')
        label = _fmt(v, width)
        if (x2 - x1) > 8 * len(label) + 6:
            el.append(f'<text x="{(x1 + x2) / 2:.1f}" y="{mid + 4}" text-anchor="middle" fill="#e2e8f0">{label}</text>')
    return el
