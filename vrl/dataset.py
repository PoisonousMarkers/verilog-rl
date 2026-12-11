"""Load VerilogEval v2 spec-to-rtl problems from a local clone of NVlabs/verilog-eval."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Problem:
    name: str          # e.g. Prob004_vector2
    prompt: str        # natural-language spec (asks for module TopModule)
    ref: str           # reference solution, module RefModule
    test: str          # testbench, top module `tb`, instantiates RefModule and TopModule


def load_verilogeval(root: str | Path, subset: str = "dataset_spec-to-rtl") -> list[Problem]:
    d = Path(root) / subset
    if not d.is_dir():
        raise FileNotFoundError(f"{d} not found: clone https://github.com/NVlabs/verilog-eval first")
    problems = []
    for p in sorted(d.glob("*_prompt.txt")):
        name = p.name[: -len("_prompt.txt")]
        problems.append(Problem(
            name=name,
            prompt=p.read_text(),
            ref=(d / f"{name}_ref.sv").read_text(),
            test=(d / f"{name}_test.sv").read_text(),
        ))
    return problems


def ref_as_top(p: Problem) -> str:
    """The reference solution renamed to TopModule (used to validate the harness and as the area baseline)."""
    return p.ref.replace("module RefModule", "module TopModule", 1)
