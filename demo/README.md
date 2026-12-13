# Live demo: RL-tuned vs base model

A web page where you type a hardware spec and watch two models answer side by side: the RL-tuned checkpoint
and the base model it started from. Each answer is checked the same way the training reward checks it:

| Shown per answer | How |
|---|---|
| Verilog, streamed as it is generated | `vrl.prompting` chat prompt, `vrl.extract` to pull out the module |
| Compiles / tests pass | `vrl.sim.simulate`, the training harness (Icarus, VerilogEval flags and pass rule), on 1,000 random cycles against a reference design |
| Waveform | the same testbench re-run with a VCD dump, drawn as SVG; cycles that differ from the reference are shaded, and the view jumps to the first mismatch |
| LUTs, FFs, CARRY4, logic depth | `vrl.synth.synthesize` (Yosys `synth_xilinx -family xc7`), next to the reference design's numbers |

The gallery has 9 problems written for the demo (not from VerilogEval, so the benchmark stays clean). Custom specs
have no reference design: they are compiled, simulated with random inputs (clock and reset found by name) and
synthesized, but not graded.

## Run it

Needs `iverilog` and `yosys` on the PATH (WSL: `sudo apt-get install -y iverilog yosys`, already done by
`setup/wsl_setup.sh`).

```bash
cd ~/verilog-rl
uv venv .venv-demo --python 3.12 && source .venv-demo/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu     # or a CUDA build
uv pip install -r demo/requirements.txt
python demo/app.py                       # http://localhost:7860
```

A separate venv keeps the training environment (pinned vLLM/Unsloth) untouched. Useful variants:

```bash
VRL_BACKEND=mock python demo/app.py      # no model: canned answers, real simulation and synthesis (UI work)
CUDA_VISIBLE_DEVICES= python demo/app.py # force CPU, e.g. while training owns the GPU
```

On CPU the 1.5B model writes about 5 to 15 tokens per second per column, so a live answer takes a minute or
two. Gallery answers are cached (see below), so they appear instantly.

## Swap in the trained model

The RL column reads its weights from environment variables. Until one is set it runs the base weights and
shows a "placeholder" badge.

| Variable | Meaning | Default |
|---|---|---|
| `RL_ADAPTER` | LoRA adapter directory or Hub repo (e.g. `runs/main/checkpoint-800`), merged at load time | unset |
| `RL_MODEL` | or: full RL-tuned model (merged weights), HF id or path | unset |
| `RL_BASE_MODEL` | base the adapter applies to | `BASE_MODEL` |
| `BASE_MODEL` | right-hand column | `Qwen/Qwen2.5-Coder-1.5B-Instruct` |
| `RL_LABEL`, `BASE_LABEL` | column titles | `RL-tuned`, `Base model` |
| `VRL_BACKEND` | `transformers`, `openai` or `mock` | `transformers` |
| `VRL_DEVICE` | `cpu` or `cuda` | CUDA if available |

```bash
RL_ADAPTER=runs/main/checkpoint-800 python demo/app.py
```

**Serving from vLLM instead** (fast, one GPU for both columns), with the `openai` backend:

```bash
vllm serve Qwen/Qwen2.5-Coder-1.5B-Instruct --enable-lora --lora-modules rl=runs/main/checkpoint-800 --gpu-memory-utilization 0.5
VRL_BACKEND=openai OPENAI_BASE_URL=http://localhost:8000/v1 \
  BASE_SERVED_NAME=Qwen/Qwen2.5-Coder-1.5B-Instruct RL_SERVED_NAME=rl RL_ADAPTER=runs/main/checkpoint-800 \
  python demo/app.py
```

(`RL_ADAPTER` here only labels the column.)

## Cached gallery results

Greedy answers to gallery problems are stored in `demo/cache/results.json`, keyed by backend, weights and
max tokens, so a slow CPU deployment still shows the gallery instantly; a "cached" tag marks them. Fill the
cache ahead of time with the same environment variables as the app:

```bash
RL_ADAPTER=runs/main/checkpoint-800 python demo/precompute.py
```

and commit `demo/cache/results.json`. Live greedy runs on gallery problems are added to it as they happen.
Untick "Use cached results" in Decoding settings to force a live run.

## Static gallery (free hosting)

`build_static.py` turns the gallery cache into one self-contained HTML page: every gallery problem with both
models' saved answers, drawn with the same cards as the live app. No server and no model, so it can be hosted
as a free static Hugging Face Space or on GitHub Pages. This is what
[the public gallery](https://huggingface.co/spaces/PoisonousMarkers/verilog-rl-demo) runs.

```bash
RL_MODEL=PoisonousMarkers/verilog-rl-qwen2.5-coder-1.5b-grpo python demo/build_static.py   # writes dist/static/
hf upload PoisonousMarkers/verilog-rl-demo dist/static . --repo-type space
```

Use the same model variables as for `precompute.py`, because the cache is keyed by weights.

## Deploy the live app to Hugging Face Spaces

As of December 2026, Hugging Face hosts Gradio and Docker Spaces only for PRO accounts (static Spaces are free),
so the live app needs PRO there, or any other container host.

The Space uses the Docker SDK so Icarus 12 and Yosys 0.33 match the training machine and the numbers in the
main README.

```bash
bash demo/build_space.sh                 # writes dist/space/ (app, vrl/, Dockerfile, Space README)
cd dist/space
git init -b main && git add -A && git commit -m "Deploy demo"
git remote add origin https://huggingface.co/spaces/<your-user>/verilog-rl-demo
git push -u origin main --force
```

Create the Space first on huggingface.co (SDK: Docker, hardware: CPU basic is free). Then, in the Space's
settings, add variables `RL_ADAPTER=<your-user>/<adapter-repo>` once the adapter is on the Hub. CPU basic
works with the cache; a small GPU (T4) makes live answers take seconds. The same image runs anywhere:

```bash
docker build -t verilog-rl-demo -f demo/Dockerfile .
docker run -p 7860:7860 verilog-rl-demo
```

## Files

| Path | What it does |
|---|---|
| `app.py` | Gradio page: input, gallery, two streaming columns, verdict bar |
| `vrl_demo/models.py` | Backends (transformers, OpenAI-compatible, mock) and the swappable column config |
| `vrl_demo/pipeline.py` | Scores one answer: extract, harness simulation, waveform run, synthesis |
| `vrl_demo/hdl.py` | Ports via Yosys, self-checking random testbench generator, VCD simulation run |
| `vrl_demo/wave.py` | VCD parser and SVG waveform renderer |
| `vrl_demo/examples.py` | Gallery problems and reference designs |
| `vrl_demo/render.py` | HTML cards and Verilog highlighting |
| `precompute.py` | Fills the gallery cache |
| `build_static.py` | Static gallery page from the cache |
| `build_space.sh`, `Dockerfile` | Live deployment |
| `hub/MODEL_CARD.md` | Model card published with the weights |

Tests: `python -m pytest tests/test_demo.py` (CPU, mock model).

Model-written Verilog is only simulated with Icarus and synthesized with Yosys, in temporary directories with
timeouts. Icarus has no shell escape, but the code can use file I/O, so run the demo as an unprivileged user
(the Docker image does).
