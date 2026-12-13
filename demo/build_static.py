"""Build a static page (no server, no model) from the gallery cache: every gallery problem with the saved
answers of both models, rendered with the same cards as the live app. Suitable for a free static Hugging Face
Space or GitHub Pages.

    RL_MODEL=<hub id> python demo/build_static.py            # writes dist/static/index.html (+ Space README)
The model variables must match the ones used for precompute.py, because the cache is keyed by weights.
"""
import argparse
import html
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if (p / "vrl").is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from vrl_demo import render  # noqa: E402
from vrl_demo.cache import ResultCache  # noqa: E402
from vrl_demo.examples import EXAMPLES  # noqa: E402
from vrl_demo.models import GenParams, slot_configs  # noqa: E402
from vrl_demo.pipeline import reference_synth  # noqa: E402

REPO = "https://github.com/PoisonousMarkers/verilog-rl"

PAGE_CSS = """
body { margin: 0; background: var(--vr-bg); color: var(--vr-text);
       font-family: Inter, system-ui, -apple-system, "Segoe UI", sans-serif; }
.page { max-width: 1500px; margin: 0 auto; padding: 8px 28px 40px; }
.note { color: var(--vr-muted); font-size: 13.5px; line-height: 1.6; margin: 14px 0 0; max-width: 900px; }
.note a, .footer a { color: var(--vr-info); }
.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin: 22px 0 0; }
.tab { background: var(--vr-panel-2); border: 1px solid var(--vr-border); border-radius: 10px; padding: 9px 13px;
       color: var(--vr-text); font: inherit; font-size: 13px; cursor: pointer; text-align: left; }
.tab:hover { border-color: var(--vr-accent); }
.tab[aria-selected="true"] { border-color: var(--vr-accent); background: #1a1f3d; }
.tab .tag { color: var(--vr-muted); font-size: 11.5px; margin-left: 6px; }
.tab .dots { margin-left: 8px; letter-spacing: 2px; }
.dot-ok { color: var(--vr-ok); } .dot-bad { color: var(--vr-bad); } .dot-info { color: var(--vr-info); }
.panel[hidden] { display: none; }
.spec { background: #0a1020; border: 1px solid var(--vr-border); border-radius: 12px; padding: 14px 16px;
        margin: 16px 0 0; white-space: pre-wrap; font: 13px/1.55 "JetBrains Mono", ui-monospace, monospace;
        color: #cbd5e1; }
.spec-label { color: var(--vr-muted); font-size: 12px; text-transform: uppercase; letter-spacing: .08em;
              margin: 18px 0 0; font-weight: 600; }
.cards { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; margin-top: 14px; }
@media (max-width: 900px) { .cards { grid-template-columns: 1fr; } .hero h1 { font-size: 30px; } }
.score { display: flex; gap: 12px; flex-wrap: wrap; margin: 18px 0 0; }
.score div { background: var(--vr-panel); border: 1px solid var(--vr-border); border-radius: 12px;
             padding: 10px 16px; font-size: 14px; color: var(--vr-muted); }
.score b { color: var(--vr-text); font-size: 20px; margin-right: 6px; }
"""

JS = """
const tabs = [...document.querySelectorAll('.tab')], panels = [...document.querySelectorAll('.panel')];
function show(id) {
  tabs.forEach(t => t.setAttribute('aria-selected', t.dataset.id === id));
  panels.forEach(p => p.hidden = p.dataset.id !== id);
}
tabs.forEach(t => t.addEventListener('click', () => { show(t.dataset.id); history.replaceState(null, '', '#' + t.dataset.id); }));
const want = location.hash.slice(1);
show(tabs.some(t => t.dataset.id === want) ? want : tabs[0].dataset.id);
"""

SPACE_README = """---
title: Verilog RL demo
emoji: 🔌
colorFrom: purple
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: RL-tuned vs base LLM writing Verilog, checked by a simulator
---

Saved results from the [verilog-rl]({repo}) demo: a 1.5B code model trained with GRPO to write Verilog that
passes simulation, next to the base model it started from. Every answer was simulated with Icarus Verilog and
synthesized with Yosys. Built by `demo/build_static.py` in the repository.
"""


def ok(ev) -> bool:
    return ev.status == "pass" if ev.reference else ev.status == "compiles"


def dot(ev) -> str:
    cls = render.STATUS.get(ev.status, ("bad", ""))[0]
    return f'<span class="dot-{cls}">●</span>'


def build(first: str | None) -> str:
    slots = slot_configs()
    rl, base = slots["rl"], slots["base"]
    cache = ResultCache(HERE / "cache" / "results.json", os.environ.get("VRL_BACKEND", "transformers"))
    params = GenParams(temperature=0.0, max_new_tokens=int(os.environ.get("VRL_MAX_TOKENS", "1024")))
    examples = sorted(EXAMPLES, key=lambda e: e.id != first) if first else list(EXAMPLES)
    tabs, panels, n_rl, n_base, n = [], [], 0, 0, 0
    for e in examples:
        a, b = cache.get(rl, e, params), cache.get(base, e, params)
        if not a or not b:
            raise SystemExit(f"no cached result for {e.id}: run precompute.py with the same model variables")
        ref = reference_synth(e.id) if e.has_ref else None
        ea, eb = a["evaluation"], b["evaluation"]
        if e.has_ref:
            n, n_rl, n_base = n + 1, n_rl + ok(ea), n_base + ok(eb)
        tabs.append(f'<button class="tab" role="tab" data-id="{e.id}">{html.escape(e.title)}'
                    f'<span class="tag">{html.escape(e.tag)}</span><span class="dots" title="RL-tuned, base">'
                    f'{dot(ea)}{dot(eb)}</span></button>')
        panels.append(
            f'<section class="panel" data-id="{e.id}" hidden><div class="spec-label">Spec given to both models</div>'
            f'<div class="spec">{html.escape(e.spec)}</div>'
            f'{render.summary(rl, base, ea, eb, e, ref, True)}<div class="cards">'
            f'{render.result_card(rl, ea, a["response"], a["seconds"], ref)}'
            f'{render.result_card(base, eb, b["response"], b["seconds"], ref)}</div></section>')
    css = (HERE / "static" / "style.css").read_text()
    return f"""<!doctype html>
<html lang="en" class="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Verilog RL demo</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono&display=swap" rel="stylesheet">
<style>{css}{PAGE_CSS}</style></head>
<body><div class="page">
<div class="hero">
  <div class="eyebrow">Reinforcement learning · hardware design</div>
  <h1>A small model learns <span class="grad">Verilog</span> that <span class="grad2">passes the simulator</span></h1>
  <p>A 1.5B-parameter code model fine-tuned with GRPO on a single 8 GB GPU, rewarded by a real simulator
  (Icarus Verilog). Below, the RL-tuned model and the model it started from answer the same specs. Every
  answer was compiled, checked against a reference design on 1,000 random cycles, drawn as a waveform and
  synthesized to LUTs and flip-flops (Yosys, Xilinx 7-series).</p>
  <p class="note">These are saved first-try answers (greedy decoding, nothing cherry-picked), failures
  included. To type your own spec, run the live app from the <a href="{REPO}">project repo</a>; weights:
  <a href="https://huggingface.co/{html.escape(rl.model)}">{html.escape(rl.model)}</a>.</p>
</div>
<div class="score"><div><b>{n_rl} / {n}</b>{html.escape(rl.label)} passes</div>
<div><b>{n_base} / {n}</b>{html.escape(base.label)} passes</div></div>
<div class="tabs" role="tablist">{''.join(tabs)}</div>
{''.join(panels)}
<div class="footer">
  Pass/fail uses the same Icarus flags and pass rule as training and VerilogEval. Size is
  <code>synth_xilinx -family xc7</code> in Yosys. These gallery problems were written for the demo and are not
  part of any benchmark; nine examples are an illustration, not a measurement. On the held-out VerilogEval v2
  benchmark the chance that a single answer is correct (pass@1) is 10.3% for the base model, 20.9% after
  supervised fine-tuning and 24.1% after GRPO, averaged over three training seeds. Details are in the
  <a href="{REPO}">project repo</a>.
</div>
</div><script>{JS}</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "dist" / "static"))
    ap.add_argument("--first", help="example id to show first")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(build(a.first))
    (out / "README.md").write_text(SPACE_README.format(repo=REPO))
    print(f"Static page ready in {out}")


if __name__ == "__main__":
    main()
