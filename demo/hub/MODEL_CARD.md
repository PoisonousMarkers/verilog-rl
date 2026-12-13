---
license: apache-2.0
base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct
library_name: transformers
pipeline_tag: text-generation
language:
- en
tags:
- verilog
- rtl
- hardware
- reinforcement-learning
- grpo
---

# verilog-rl: Qwen2.5-Coder-1.5B tuned with GRPO to write Verilog

Qwen2.5-Coder-1.5B-Instruct after supervised fine-tuning and then GRPO, where the reward is whether the
generated module passes an Icarus Verilog simulation against a testbench. Trained on a single 8 GB RTX 4060.
These are merged weights (the "rl-500" checkpoint, picked on a validation set, not on the benchmark).

- Code, data pipeline and full results: [github.com/PoisonousMarkers/verilog-rl](https://github.com/PoisonousMarkers/verilog-rl)
- Demo gallery, next to the base model: [PoisonousMarkers/verilog-rl-demo](https://huggingface.co/spaces/PoisonousMarkers/verilog-rl-demo)

## Results

pass@1 is the chance that a single sample is correct. Means over three training seeds; brackets are 95%
bootstrap intervals over problems. This repository holds the first seed.

| | Base | SFT | SFT + GRPO |
|---|---:|---:|---:|
| VerilogEval v2, 152 held-out problems | 10.3% [7.0, 14.0] | 20.9% [16.0, 26.1] | **24.1%** [18.7, 29.7] |
| Validation, 64 problems | 14.5% [9.5, 20.1] | 47.2% [37.3, 57.2] | **52.4%** [41.6, 63.1] |

Read with care: GRPO makes right answers more frequent on problems already within reach; it does not solve
new kinds of problems, and state machines remain weak. Training for smaller designs gave no gain. VerilogEval
was never used for training or checkpoint selection.

## Use

The model expects VerilogEval-style specs that ask for a module named `TopModule`.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "PoisonousMarkers/verilog-rl-qwen2.5-coder-1.5b-grpo"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)
spec = ("I would like you to implement a module named TopModule with the following interface. "
        "All input and output ports are one bit unless otherwise specified.\n\n"
        " - input  in (8 bits)\n - output out (4 bits)\n\n"
        "The module should output the number of '1' bits in the 8-bit input vector.")
messages = [
    {"role": "system", "content": "You are an expert digital hardware engineer. Write synthesizable "
     "SystemVerilog-2012 that is correct first and uses as little logic as possible."},
    {"role": "user", "content": spec + "\n\nRespond with the complete implementation of module TopModule "
     "in a single ```verilog code block. Do not include a testbench."},
]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
print(tok.decode(model.generate(**ids, max_new_tokens=512)[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

This is the prompt format used in training (`vrl/prompting.py` in the repository). Generated Verilog is unverified until you
simulate it.
