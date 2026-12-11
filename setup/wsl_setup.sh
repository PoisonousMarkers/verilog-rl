#!/usr/bin/env bash
# One-time setup inside WSL2 Ubuntu 24.04. Run from the repo root:  bash setup/wsl_setup.sh
set -euo pipefail

echo "== GPU check (uses your normal Windows NVIDIA driver; do NOT install a Linux driver in WSL) =="
if ! nvidia-smi; then
  echo "nvidia-smi failed. Update the NVIDIA driver on Windows, run 'wsl --update' in PowerShell, then retry."
  exit 1
fi

echo "== System packages: Icarus Verilog, Yosys, Verilator, build tools =="
sudo apt-get update
sudo apt-get install -y iverilog yosys verilator build-essential python3-dev git curl util-linux

echo "== Python 3.12 environment with uv =="
if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 .venv
source .venv/bin/activate
# vLLM pins its own CUDA PyTorch build; installing both together lets the resolver pick compatible versions.
# vLLM pinned to 0.34.0: 0.35 dropped its native Qwen2 model (vllm PR #66821) and serves Qwen2 through its
# Transformers backend, which cannot trace Unsloth's patched attention ("Layer 0 (full_attention) does not
# dispatch through the Transformers attention interface"). 0.34.0 keeps torch 2.14.0.
uv pip install unsloth vllm==0.34.0
uv pip install datasets

echo "== VerilogEval v2 benchmark =="
[ -d "$HOME/verilog-eval" ] || git clone --depth 1 https://github.com/NVlabs/verilog-eval.git "$HOME/verilog-eval"

echo "== Versions =="
iverilog -V 2>&1 | head -1; yosys -V
python - <<'PY'
import torch, vllm, unsloth, trl
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
print("vllm", vllm.__version__, "trl", trl.__version__, "unsloth", unsloth.__version__)
PY
echo "Setup done. Next: python -m scripts.check_refs --verilog-eval ~/verilog-eval"
