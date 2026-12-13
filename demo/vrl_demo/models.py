"""Model backends. The demo shows two slots side by side: "rl" (the RL-tuned checkpoint) and "base".

Pick a backend and checkpoints with environment variables (see README):

  VRL_BACKEND     transformers (default) | openai | mock
  BASE_MODEL      HF id or local path, default Qwen/Qwen2.5-Coder-1.5B-Instruct
  RL_MODEL        HF id or local path of the RL-tuned model (merged weights), or
  RL_ADAPTER      a LoRA adapter dir / HF repo, applied on top of RL_BASE_MODEL (default BASE_MODEL)
  RL_LABEL, BASE_LABEL   display names
  OPENAI_BASE_URL, OPENAI_API_KEY, BASE_SERVED_NAME, RL_SERVED_NAME   for `openai` (e.g. a vLLM server)

If no RL checkpoint is configured, the RL slot runs the base weights and the UI says so.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Iterator

from vrl.prompting import chat_messages

DEFAULT_BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


@dataclass
class SlotConfig:
    key: str              # "rl" | "base"
    label: str
    model: str            # weights to load (HF id or path)
    adapter: str | None   # LoRA dir / repo, or None
    placeholder: bool     # True when the RL slot has no RL checkpoint yet
    served_name: str | None = None

    @property
    def detail(self) -> str:
        if self.adapter:
            return f"{self.model} + LoRA {self.adapter}"
        return self.model


def slot_configs() -> dict[str, SlotConfig]:
    env = os.environ.get
    base = env("BASE_MODEL", DEFAULT_BASE)
    rl_model, rl_adapter = env("RL_MODEL"), env("RL_ADAPTER")
    placeholder = not (rl_model or rl_adapter or env("RL_SERVED_NAME"))
    rl = SlotConfig("rl", env("RL_LABEL", "RL-tuned"), rl_model or env("RL_BASE_MODEL", base),
                    rl_adapter if not rl_model else None, placeholder, env("RL_SERVED_NAME"))
    b = SlotConfig("base", env("BASE_LABEL", "Base model"), base, None, False, env("BASE_SERVED_NAME"))
    return {"rl": rl, "base": b}


@dataclass
class GenParams:
    temperature: float = 0.0
    max_new_tokens: int = 1024
    top_p: float = 0.95
    seed: int = 0


class Backend:
    name = "?"

    def stream(self, slot: SlotConfig, spec: str, p: GenParams, example_id: str | None = None) -> Iterator[str]:
        """Yield the growing response text."""
        raise NotImplementedError

    def warm(self, slots: list[SlotConfig]):
        pass


# ---------------------------------------------------------------------------------------------

class TransformersBackend(Backend):
    """Plain transformers (+peft). Runs on CPU or one GPU; each slot holds its own weights so the two
    can generate concurrently. A LoRA adapter is merged in at load time."""
    name = "transformers"

    def __init__(self):
        self._models: dict[str, tuple] = {}
        self._lock = threading.Lock()

    def _load(self, slot: SlotConfig):
        key = f"{slot.model}|{slot.adapter}"
        with self._lock:
            if key in self._models:
                return self._models[key]
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            dev = os.environ.get("VRL_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.bfloat16 if dev != "cpu" or os.environ.get("VRL_CPU_BF16") else torch.float32
            tok = AutoTokenizer.from_pretrained(slot.model)
            model = AutoModelForCausalLM.from_pretrained(slot.model, dtype=dtype)
            if slot.adapter:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, slot.adapter).merge_and_unload()
            model.to(dev).eval()
            self._models[key] = (tok, model, dev)
            return self._models[key]

    def warm(self, slots):
        for s in slots:
            self._load(s)

    def stream(self, slot, spec, p, example_id=None):
        import torch
        from transformers import TextIteratorStreamer
        tok, model, dev = self._load(slot)
        ids = tok.apply_chat_template(chat_messages(spec), add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True)
        ids = {k: v.to(dev) for k, v in ids.items()}
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=600)
        kw = dict(**ids, streamer=streamer, max_new_tokens=p.max_new_tokens, pad_token_id=tok.eos_token_id)
        if p.temperature > 0:
            kw.update(do_sample=True, temperature=p.temperature, top_p=p.top_p)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        err: list[BaseException] = []

        def run():
            try:
                torch.manual_seed(p.seed)
                with torch.inference_mode():
                    model.generate(**kw)
            except BaseException as e:  # surface errors to the UI instead of hanging the stream
                err.append(e)
                streamer.end()

        th = threading.Thread(target=run, daemon=True)
        th.start()
        text = ""
        for piece in streamer:
            text += piece
            yield text
        th.join()
        if err:
            raise err[0]


class OpenAIBackend(Backend):
    """Any OpenAI-compatible chat endpoint, e.g. a local vLLM server:
        vllm serve Qwen/Qwen2.5-Coder-1.5B-Instruct --enable-lora --lora-modules rl=runs/main/checkpoint-800
    then BASE_SERVED_NAME=Qwen/Qwen2.5-Coder-1.5B-Instruct RL_SERVED_NAME=rl."""
    name = "openai"

    def __init__(self):
        self.url = os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1").rstrip("/") + "/chat/completions"
        self.key = os.environ.get("OPENAI_API_KEY", "EMPTY")

    def stream(self, slot, spec, p, example_id=None):
        body = {"model": slot.served_name or slot.model, "messages": chat_messages(spec), "stream": True,
                "max_tokens": p.max_new_tokens, "temperature": p.temperature, "top_p": p.top_p, "seed": p.seed}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        text = ""
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                delta = json.loads(data)["choices"][0].get("delta", {}).get("content") or ""
                if delta:
                    text += delta
                    yield text


class MockBackend(Backend):
    """No model: replays canned answers so the UI and the hardware pipeline can be developed and tested
    without a GPU. For gallery examples the RL slot answers with the reference design and the base slot
    with a plausible but worse one; for free-form specs both get a small generic design."""
    name = "mock"

    def __init__(self, canned: dict[str, dict[str, str]] | None = None):
        self.canned = canned or {}

    def stream(self, slot, spec, p, example_id=None):
        ans = self.canned.get(example_id or "", {}).get(slot.key)
        if ans is None:
            ans = _GENERIC[slot.key]
        text = ""
        for i in range(0, len(ans), 24):
            text = ans[: i + 24]
            time.sleep(0.015)
            yield text
        yield ans


_GENERIC = {
    "rl": "Here is a compact implementation.\n\n```verilog\nmodule TopModule (\n  input  clk,\n  input  reset,\n  input  [7:0] d,\n  output reg [7:0] q\n);\n  always @(posedge clk)\n    if (reset) q <= 8'd0;\n    else       q <= d;\nendmodule\n```\n",
    "base": "Sure! Below is the Verilog code.\n\n```verilog\nmodule TopModule (\n  input clk,\n  input reset,\n  input [7:0] d,\n  output [7:0] q\n);\n  reg [7:0] r;\n  always @(posedge clk) begin\n    if (reset == 1'b1) begin\n      r <= 8'b00000000;\n    end else begin\n      r <= d;\n    end\n  end\n  assign q = r;\nendmodule\n```\n\nThis module registers the input `d` on each rising clock edge.",
}


def make_backend(canned=None) -> Backend:
    kind = os.environ.get("VRL_BACKEND", "transformers").lower()
    if kind == "mock":
        return MockBackend(canned)
    if kind == "openai":
        return OpenAIBackend()
    return TransformersBackend()
