"""Verilog RL demo: type a hardware spec, watch the RL-tuned and base models answer side by side, and
see each answer compiled, tested, simulated and synthesized for a Xilinx 7-series FPGA.

    python app.py                       # http://localhost:7860
    VRL_BACKEND=mock python app.py      # no model, canned answers (UI development)
See README.md for checkpoints and deployment.
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):          # repo layout (demo/ next to vrl/) or a flat Space bundle
    if (p / "vrl").is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402
from html import escape as html_escape  # noqa: E402

from vrl_demo import render  # noqa: E402
from vrl_demo.cache import ResultCache  # noqa: E402
from vrl_demo.examples import EXAMPLES, match, mock_answers  # noqa: E402
from vrl_demo.models import GenParams, make_backend, slot_configs  # noqa: E402
from vrl_demo.pipeline import Evaluation, evaluate, reference_synth  # noqa: E402

SLOTS = slot_configs()
BACKEND = make_backend(mock_answers())
CACHE = ResultCache(HERE / "cache" / "results.json", BACKEND.name)
MAX_SPEC_CHARS = 4000

def _run_slot(slot, spec, params, example, q):
    t0 = time.time()
    text = ""
    try:
        for text in BACKEND.stream(slot, spec, params, example.id if example else None):
            q.put((slot.key, "text", text))
    except Exception as e:  # noqa: BLE001
        q.put((slot.key, "error", f"{type(e).__name__}: {e}"))
        return
    gen_s = time.time() - t0
    q.put((slot.key, "eval", text))
    ev = evaluate(text, example)
    q.put((slot.key, "done", (text, ev, gen_s)))


def generate(spec: str, temperature: float, max_tokens: int, use_cache: bool):
    spec = (spec or "").strip()
    if not spec:
        raise gr.Error("Write a hardware spec first, or pick an example.")
    if len(spec) > MAX_SPEC_CHARS:
        raise gr.Error(f"Please keep the spec under {MAX_SPEC_CHARS} characters.")
    example = match(spec)
    params = GenParams(temperature=float(temperature), max_new_tokens=int(max_tokens))
    ref_syn = reference_synth(example.id) if example and example.has_ref else None
    slots = [SLOTS["rl"], SLOTS["base"]]
    html = {s.key: render.streaming_card(s, "", "starting…") for s in slots}
    evs: dict[str, Evaluation] = {}

    def out():
        return html["rl"], html["base"], render.summary(SLOTS["rl"], SLOTS["base"], evs.get("rl"), evs.get("base"),
                                                      example, ref_syn, BACKEND.name != "mock")

    # Cached results for gallery examples (greedy decoding only) make the page instant on a CPU Space.
    todo = []
    for s in slots:
        hit = CACHE.get(s, example, params) if (use_cache and example) else None
        if hit:
            evs[s.key] = hit["evaluation"]
            html[s.key] = render.result_card(s, hit["evaluation"], hit["response"], hit["seconds"], ref_syn, cached=True)
        else:
            todo.append(s)
    yield out()
    if not todo:
        return

    q: queue.Queue = queue.Queue()
    threads = [threading.Thread(target=_run_slot, args=(s, spec, params, example, q), daemon=True) for s in todo]
    for th in threads:
        th.start()
    pending = {s.key for s in todo}
    last = 0.0
    while pending:
        try:
            key, kind, payload = q.get(timeout=0.5)
        except queue.Empty:
            continue
        s = SLOTS[key]
        if kind == "text":
            html[key] = render.streaming_card(s, payload, "generating…")
            if time.time() - last < 0.08:
                continue
        elif kind == "eval":
            html[key] = render.streaming_card(s, payload, "compiling · simulating · synthesizing…")
        elif kind == "error":
            html[key] = f'<div class="card card-bad">{render.header(s, "done")}<div class="hints">Generation failed: {html_escape(payload)}</div></div>'
            pending.discard(key)
        elif kind == "done":
            text, ev, gen_s = payload
            evs[key] = ev
            html[key] = render.result_card(s, ev, text, gen_s, ref_syn)
            if example:
                CACHE.put(s, example, params, text, ev, gen_s)
            pending.discard(key)
        last = time.time()
        yield out()
    yield out()


def pick_example(evt: gr.SelectData):
    e = EXAMPLES[evt.index]
    return e.spec


def model_blurb() -> str:
    rl, b = SLOTS["rl"], SLOTS["base"]
    note = (" No RL checkpoint is configured yet, so the RL column currently runs the base weights."
            if rl.placeholder else "")
    mode = {"mock": " Running in <b>mock mode</b>: answers are canned, the hardware checks are real."}.get(BACKEND.name, "")
    return (f'<div class="blurb"><b>{rl.label}</b>: <code>{rl.detail}</code> · <b>{b.label}</b>: <code>{b.detail}</code>.'
            f'{note}{mode}</div>')


HERO = """
<div class="hero">
  <div class="eyebrow">Reinforcement learning · hardware design</div>
  <h1>A small model learns <span class="grad">Verilog</span> that <span class="grad2">passes the simulator</span></h1>
  <p>A 1.5B-parameter code model fine-tuned with GRPO on a single 8 GB GPU, rewarded by a real simulator
  (Icarus Verilog). Describe a circuit and compare the RL-tuned model with the model it started from: every
  answer is compiled, checked against a reference design on 1,000 random cycles, drawn as a waveform and
  synthesized to LUTs and flip-flops (Yosys, Xilinx 7-series).</p>
</div>
"""

FOOTER = """
<div class="footer">
  Pass/fail uses the same Icarus flags and pass rule as training and VerilogEval
  (<code>iverilog -g2012</code>, a testbench prints <code>Mismatches: 0 in N samples</code>). Size is
  <code>synth_xilinx -family xc7</code> in Yosys. Gallery problems were written for this demo and are not
  part of the benchmark. Custom specs have no reference design, so they are compiled, simulated with random
  inputs and synthesized, but not graded. On the held-out VerilogEval v2 benchmark the chance that a single
  answer is correct (pass@1) is 10.3% for the base model, 20.9% after supervised fine-tuning and 24.1% after
  GRPO, averaged over three training seeds; one example here is an anecdote, not a benchmark. Details are in the
  <a href="https://github.com/PoisonousMarkers/verilog-rl" target="_blank">project repo</a>.
</div>
"""


def build() -> gr.Blocks:
    with gr.Blocks(title="Verilog RL · live demo", fill_width=True) as demo:
        gr.HTML(HERO)
        with gr.Row(equal_height=False, elem_classes="top-row"):
            with gr.Column(scale=5, elem_classes="input-col"):
                spec = gr.Textbox(label="Hardware spec", lines=9, max_lines=20, elem_id="spec",
                                  placeholder="Describe a module named TopModule: its ports and what it should do…",
                                  value=EXAMPLES[1].spec)
                with gr.Row():
                    go = gr.Button("Generate", variant="primary", elem_id="go", scale=3)
                    clear = gr.Button("Clear", scale=1)
                with gr.Accordion("Decoding settings", open=False):
                    temperature = gr.Slider(0, 1.2, value=0.0, step=0.05, label="Temperature (0 = greedy, reproducible)")
                    max_tokens = gr.Slider(128, 2048, value=1024, step=64, label="Max new tokens")
                    use_cache = gr.Checkbox(True, label="Use cached results for gallery examples (greedy only)")
            with gr.Column(scale=4, elem_classes="gallery-col"):
                gr.HTML('<div class="section-title">Try a problem</div>')
                gallery = gr.Dataset(components=["textbox"], label=None, elem_id="gallery",
                                     samples=[[f"{e.title} · {e.tag}"] for e in EXAMPLES], samples_per_page=12,
                                     layout="gallery")
                gr.HTML(model_blurb())
        summary = gr.HTML(elem_id="summary")
        with gr.Row(equal_height=False, elem_classes="cards"):
            rl_out = gr.HTML(render.empty_card(SLOTS["rl"]), elem_id="rl-card")
            base_out = gr.HTML(render.empty_card(SLOTS["base"]), elem_id="base-card")
        gr.HTML(FOOTER)

        gallery.select(pick_example, None, spec)
        ev_args = dict(fn=generate, inputs=[spec, temperature, max_tokens, use_cache],
                       outputs=[rl_out, base_out, summary], concurrency_limit=int(os.environ.get("VRL_CONCURRENCY", "1")))
        go.click(**ev_args)
        clear.click(lambda: ("", render.empty_card(SLOTS["rl"]), render.empty_card(SLOTS["base"]), ""),
                    None, [spec, rl_out, base_out, summary])
    return demo


CSS = (HERE / "static" / "style.css").read_text()
THEME = gr.themes.Base(primary_hue="violet", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
                       font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"])

# Always render in dark mode (the cards are designed for it).
HEAD = """<script>(function(){const u=new URL(location.href);if(u.searchParams.get('__theme')!=='dark'){u.searchParams.set('__theme','dark');location.replace(u.href);}})();</script>"""

if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)  # so "Running on local URL" reaches log files promptly
    if os.environ.get("VRL_WARM", "1") == "1" and BACKEND.name == "transformers":
        print("Loading models…", flush=True)
        BACKEND.warm([SLOTS["rl"], SLOTS["base"]])
    build().queue(max_size=32).launch(theme=THEME, css=CSS, head=HEAD, server_name=os.environ.get("HOST", "0.0.0.0"),
                                      server_port=int(os.environ.get("PORT", "7860")))
