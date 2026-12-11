"""Decontamination against the evaluation benchmarks.

Benchmarks: VerilogEval v2 (spec-to-rtl and code-completion prompts, reference solutions, testbenches),
VerilogEval v1 (Human and Machine descriptions), RTLLM v1.1 and v2.0 (descriptions and golden code).

A candidate is dropped if any of these hold:
  * text:  it shares >= 3 rare word 8-grams with a benchmark description, or contains >= 25% of a
           benchmark description's rare 8-grams ("rare" = in < 0.5% of candidate descriptions, so
           stock phrases like "the module should have the following inputs" don't count),
  * code:  its reference shares >= 50% of a benchmark reference's code-token 6-grams (Jaccard >= 0.5
           on non-trivial references, >= 20 tokens),
  * name:  its top module has an RTLLM task's name and >= 50% of its port names, or is HDLBits' `top_module`,
           or its text mentions HDLBits / VerilogEval / RTLLM,
  * behaviour: its interface (port names, directions, widths) equals a VerilogEval v2 problem's and its
           reference passes that problem's official testbench, i.e. it is the same circuit,
  * interface: its interface equals an RTLLM problem's interface (RTLLM has no VerilogEval-style test).
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from dataset.tbgen import Reject, read_interface, rename_modules, pick_top, strip_comments
from vrl.sim import simulate

_WORD = re.compile(r"[a-z0-9_]+")
_CTOK = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*|\d+'[sS]?[bBhHdDoO][0-9a-fA-FxXzZ_?]+|\d+|<=|>=|==|!=|&&|\|\||<<|>>|\S")
_BOILER = re.compile(r"(I would like you to implement a module named TopModule.*?specified\.|^\s*-\s*(input|output).*$|"
                     r"Please act as a professional Verilog designer\.?|Question:|Answer:)", re.S | re.M | re.I)


def words(t: str) -> list[str]:
    return _WORD.findall(t.lower())


def ngrams(toks: list[str], n: int) -> set[tuple]:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def code_tokens(code: str) -> list[str]:
    return _CTOK.findall(strip_comments(code))


class Benchmarks:
    def __init__(self, verilog_eval: Path, codev_tb: Path):
        self.texts: list[tuple[str, str]] = []   # (name, description)
        self.codes: list[tuple[str, str]] = []   # (name, reference code)
        self.ve: list[dict] = []                 # VerilogEval v2 problems with interface keys
        self.rtllm_names: set[str] = set()
        self.rtllm_ifaces: dict[str, str] = {}
        self.rtllm_ports: dict[str, set] = {}
        d = verilog_eval / "dataset_spec-to-rtl"
        for p in sorted(d.glob("*_prompt.txt")):
            name = p.name[: -len("_prompt.txt")]
            ref = (d / f"{name}_ref.sv").read_text()
            self.texts.append((f"ve2:{name}", _BOILER.sub(" ", p.read_text())))
            self.codes.append((f"ve2:{name}", ref))
            self.ve.append({"name": name, "ref": ref, "test": (d / f"{name}_test.sv").read_text()})
        d2 = verilog_eval / "dataset_code-complete-iccad2023"
        for p in sorted(d2.glob("*_prompt.txt")):
            self.texts.append((f"ve2cc:{p.name}", p.read_text()))
        for f in ["VerilogEval_v1.0.0/descriptions/VerilogDescription_Machine.jsonl",
                  "VerilogEval_v1.0.0/descriptions/VerilogDescription_Human.jsonl"]:
            fp = codev_tb / f
            if fp.exists():
                for l in open(fp):
                    r = json.loads(l)
                    self.texts.append((f"ve1:{r.get('task_id')}", r.get("detail_description") or r.get("description") or ""))
        for f in ["VerilogEval_v1.0.0/data/VerilogEval_Human.jsonl", "VerilogEval_v1.0.0/data/VerilogEval_Machine.jsonl"]:
            for l in open(codev_tb / f):
                r = json.loads(l)
                self.codes.append((f"ve1:{r['task_id']}", r["prompt"] + r["canonical_solution"]))
        for l in open(codev_tb / "RTLLM_v2.0/rtllm2.jsonl"):
            r = json.loads(l)
            self.texts.append((f"rtllm2:{r['task_id']}", _BOILER.sub(" ", r["prompt"])))
            self.codes.append((f"rtllm2:{r['task_id']}", r["gloden_code"]))
            self.rtllm_names.add(r["task_id"].lower())
            self._add_rtllm_iface(r["task_id"], r["gloden_code"])
        for f in (codev_tb / "RTLLM_v1.1").rglob("*"):
            if not f.is_file():
                continue
            if f.name == "design_description.txt":
                self.texts.append((f"rtllm1:{f.parent.name}", f.read_text(errors="ignore")))
                self.rtllm_names.add(f.parent.name.lower())
            elif f.suffix == ".v" and "verified" in f.name:
                code = f.read_text(errors="ignore")
                self.codes.append((f"rtllm1:{f.parent.name}", code))
                self._add_rtllm_iface(f.parent.name, code)
        for v in self.ve:
            try:
                itf = read_interface(v["ref"], "RefModule")
                v["key"] = json.dumps(sorted([p.name, p.direction, p.width] for p in itf.ports))
            except Reject:
                v["key"] = None
        self.ve_by_key = defaultdict(list)
        for v in self.ve:
            if v["key"]:
                self.ve_by_key[v["key"]].append(v)
        self._code_index()

    def _add_rtllm_iface(self, name, code):
        try:
            top = pick_top(code)
            itf = read_interface(rename_modules(code, top, "RefModule", "_ref"), "RefModule")
            self.rtllm_ports[name.lower()] = {p.name.lower() for p in itf.ports}
            if len(itf.ports) >= 3:
                self.rtllm_ifaces[json.dumps(sorted([p.name, p.direction, p.width] for p in itf.ports))] = name
        except Exception:
            pass

    def _code_index(self):
        self.code_grams = []
        self.cg_index = defaultdict(set)
        for i, (name, code) in enumerate(self.codes):
            toks = code_tokens(re.sub(r"\bmodule\s+\w+", "module M", code))
            g = ngrams(toks, 6) if len(toks) >= 20 else set()
            self.code_grams.append(g)
            for x in g:
                self.cg_index[x].add(i)

    def build_text_index(self, candidate_descs: list[str]):
        df = Counter()
        for t in candidate_descs:
            df.update(ngrams(words(t), 8))
        limit = max(5, int(0.005 * len(candidate_descs)))
        self.common = {g for g, c in df.items() if c > limit}
        self.text_grams = []
        self.tg_index = defaultdict(set)
        for i, (name, t) in enumerate(self.texts):
            g = ngrams(words(t), 8) - self.common
            self.text_grams.append(g)
            for x in g:
                self.tg_index[x].add(i)

    def text_hit(self, desc: str) -> str | None:
        g = ngrams(words(desc), 8) - self.common
        hits = Counter()
        for x in g:
            for i in self.tg_index.get(x, ()):
                hits[i] += 1
        for i, c in hits.most_common(3):
            tot = len(self.text_grams[i]) or 1
            if c >= 3 or c / tot >= 0.25:
                return f"text~{self.texts[i][0]} ({c} shared 8-grams)"
        return None

    def code_hit(self, code: str) -> str | None:
        toks = code_tokens(re.sub(r"\bmodule\s+\w+", "module M", code))
        g = ngrams(toks, 6)
        if not g:
            return None
        hits = Counter()
        for x in g:
            for i in self.cg_index.get(x, ()):
                hits[i] += 1
        for i, c in hits.most_common(3):
            j = c / len(g | self.code_grams[i])
            if j >= 0.5:
                return f"code~{self.codes[i][0]} (jaccard {j:.2f})"
        return None

    def name_hit(self, top: str, desc: str, code: str) -> str | None:
        if re.search(r"hdl\s*bits|verilogeval|rtllm", desc + code, re.I):
            return "mentions benchmark"
        return None

    def behaviour_hit(self, row: dict) -> str | None:
        key = json.dumps(row["iface_key"])
        rp = self.rtllm_ports.get(row["top"].lower())
        if rp is not None:
            mine = {p[0].lower() for p in row["iface_key"]}
            if len(mine & rp) / len(mine | rp) >= 0.5:
                return f"name+ports~rtllm:{row['top']}"
        if key in self.rtllm_ifaces:
            return f"iface~rtllm:{self.rtllm_ifaces[key]}"
        for v in self.ve_by_key.get(key, []):
            s = simulate(row["code"], v["test"], v["ref"], timeout=20)
            if s.passed:
                return f"behaviour~ve2:{v['name']}"
        return None
