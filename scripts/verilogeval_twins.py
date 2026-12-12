"""Functional twins between the held-out sets (val_rl, val_area) and VerilogEval v2 spec-to-rtl.

Same definition as scripts/val_twins.py: same port names, directions and widths, and the references pass the
equivalence check (vrl.equiv: "proven", or "bounded" for designs with registers). The data gate
(scripts/check_data.py) already removed training problems that overlap VerilogEval by text; this checks function. It also checks VerilogEval against the training problems.

    python -m scripts.verilogeval_twins          # CPU only; needs Yosys

Writes results/verilogeval_twins.json: per set, the counts and the twins ({val name: [[VerilogEval problem, check]]}).
"""
import argparse
import json
from pathlib import Path

from scripts.val_twins import find_twins, iface_key, load


def verilogeval_pool(root: Path) -> list[dict]:
    out = []
    for p in sorted(root.glob("*_prompt.txt")):
        pid = p.name[: -len("_prompt.txt")]
        ref = root / f"{pid}_ref.sv"
        if ref.exists():
            out.append({"id": pid, "spec": p.read_text(), "ref": ref.read_text()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verilog-eval", default=str(Path.home() / "verilog-eval" / "dataset_spec-to-rtl"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results/verilogeval_twins.json")
    a = ap.parse_args()
    pool = verilogeval_pool(Path(a.verilog_eval))
    side = {r["id"]: "verilogeval" for r in pool}
    val_rl = load("data/val_rl.clean.jsonl")
    val_area = load("data/val_area.jsonl")
    out = {"note": "see scripts/verilogeval_twins.py", "verilogeval_problems": len(pool),
           "verilogeval_with_port_list": sum(iface_key(r["spec"]) != "[]" for r in pool)}
    for name, rows, names in (("val_rl", val_rl, [f"row{i}" for i in range(len(val_rl))]),
                              ("val_area", val_area, [r["name"] for r in val_area])):
        tw = find_twins(rows, pool, side, a.workers)
        out[name] = {"problems": len(rows), "with_twin": len(tw),
                     "twins": {n: [[x[0], x[2]] for x in tw[r["id"]]] for n, r in zip(names, rows) if r["id"] in tw}}
        print(name, len(rows), "problems,", len(tw), "with a VerilogEval twin")
    # The other direction: VerilogEval problems with a twin among the training problems (RL references and SFT
    # solutions), which would make VerilogEval scores optimistic.
    rl = [r for r in load("data/train_rl.split.jsonl")]
    sft = [{"id": r["id"], "spec": r["spec"], "ref": r["code"]} for r in load("data/train_sft.split.jsonl")]
    side = {**{r["id"]: "rl" for r in rl}, **{r["id"]: "sft" for r in sft}}
    tw = find_twins(pool, rl + sft, side, a.workers)
    out["verilogeval_vs_train"] = {"problems": len(pool), "with_twin": len(tw),
                                   "twin_in_sft": sum(any(x[1] == "sft" for x in v) for v in tw.values()),
                                   "twin_in_rl": sum(any(x[1] == "rl" for x in v) for v in tw.values()),
                                   "twins": tw}
    print("VerilogEval", len(pool), "problems,", len(tw), "with a training twin")
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
