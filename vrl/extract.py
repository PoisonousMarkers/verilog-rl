"""Pull Verilog code out of a model response."""
import re

_FENCE = re.compile(r"```(?:systemverilog|verilog|sv|v)?\s*\n(.*?)```", re.S | re.I)
_MODULE = re.compile(r"(module\s+TopModule\b.*?endmodule)", re.S)


def extract_verilog(text: str) -> str | None:
    blocks = [b for b in _FENCE.findall(text) if "module" in b]
    # Prefer the last fenced block that defines TopModule, then any fenced block.
    for b in reversed(blocks):
        if re.search(r"module\s+TopModule\b", b):
            return b.strip()
    if blocks:
        return blocks[-1].strip()
    m = _MODULE.findall(text)
    return m[-1].strip() if m else None
