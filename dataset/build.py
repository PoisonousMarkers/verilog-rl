"""Build the RL / SFT training sets from the raw source files.

    python -I dataset/build.py --raw dataset_raw --verilog-eval ~/verilog-eval \
        --codev-tb <CodeV-R1 clone>/test/testbench --out data --workers 4

Stages: load sources -> cheap filters (length, banned constructs, exact dedupe) -> text/code/name
decontamination -> per-problem build in parallel (Yosys interface, generated testbench, reference must
pass its own testbench through vrl/sim.py, constant-output stubs must fail, behavioural check against
VerilogEval testbenches, Yosys ref_size) -> near-duplicate removal -> splits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset.decontam import Benchmarks, code_tokens, ngrams  # noqa: E402
from dataset.problem import build  # noqa: E402
from dataset.tbgen import Reject, pick_top, strip_comments  # noqa: E402

MAX_SPEC_CHARS = 2200   # ~ 600 Qwen tokens of English + interface list (prompt budget is 768 incl. template)
MAX_REF_CHARS = 2400    # ~ 800 Qwen tokens of Verilog
MIN_REF_CHARS = 60
MAX_REF_SIZE = 3000     # LUT+FF; bigger designs are slow to synthesize in the reward loop and far beyond a 1.5B model


_FENCE = re.compile(r"```(?:verilog|systemverilog|v|sv)?\s*\n(.*?)```", re.S | re.I)


def _code_from_answer(text: str) -> str | None:
    m = re.search(r"<answer>(.*?)</answer>", text, re.S)
    t = m.group(1) if m else text
    blocks = [b for b in _FENCE.findall(t) if "module" in b]
    if blocks:
        return blocks[-1]
    m = re.search(r"\bmodule\b.*\bendmodule\b", t, re.S)
    return m.group(0) if m else None


def _user_text(prompt) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, (list, tuple)):
        us = [m.get("content", "") for m in prompt if isinstance(m, dict) and m.get("role") == "user"]
        return us[-1] if us else ""
    return ""


def _clean_question(q: str) -> str:
    """Strip answer-format boilerplate that sources put around the actual task text."""
    q = re.sub(r"<\|im_(start|end)\|>\w*", "", q)
    q = re.split(r"\n\s*(Enclose your code with|Please (enclose|put|wrap|provide) your|Make sure your input and output"
                 r" interface has the same names|Your (final )?answer should be|Format your|You should (first )?think)",
                 q, flags=re.I)[0]
    q = re.sub(r"^\s*(Please act as a professional Verilog designer\.?|Question:)\s*", "", q, flags=re.I)
    return q.strip()


# ---------------------------------------------------------------- sources
def _gz_lines(path: Path):
    import gzip
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8", errors="replace") as fh:
        for l in fh:
            try:
                yield json.loads(l)
            except json.JSONDecodeError:
                continue


def load_codev_rl(raw: Path) -> list[dict]:
    """CodeV-R1 RL split: GitHub reference code (ground_truth) + DeepSeek-written spec, equivalence-filtered."""
    import pyarrow.parquet as pq
    items = []
    for split in ("train", "val"):
        f = raw / f"codev_r1_rl_{split}.parquet"
        if not f.exists():
            continue
        for r in pq.read_table(f, columns=["problem_id", "prompt", "ground_truth"]).to_pylist():
            gt = r["ground_truth"]
            code = gt[-1]["content"] if isinstance(gt, list) and gt else (gt if isinstance(gt, str) else None)
            q = _clean_question(_user_text(r.get("prompt")))
            if code and q:
                items.append({"id": f"codev_rl_{r['problem_id']}", "source": "codev-r1-rl", "desc": q, "code": code})
    return items


def load_codev_sft(raw: Path) -> list[dict]:
    """CodeV-R1 SFT split (compacted): spec + the final Verilog of DeepSeek-R1's answer."""
    f = raw / "codev_sft_compact.jsonl.gz"
    items = []
    if f.exists():
        for i, r in enumerate(_gz_lines(f)):
            q, code = _clean_question(r.get("prompt") or ""), r.get("code") or ""
            if code and q:
                items.append({"id": f"codev_sft_{i}", "source": "codev-r1-sft", "desc": q, "code": code})
    return items


def load_verithoughts(raw: Path) -> list[dict]:
    """VeriThoughts train set (compacted): question + ground-truth module; keep rows whose generated
    answer was formally verified equivalent to the ground truth (so question and reference agree)."""
    f = raw / "verithoughts_compact.jsonl.gz"
    items, seen = [], set()
    if f.exists():
        for i, r in enumerate(_gz_lines(f)):
            if r.get("verified") is not True:
                continue
            q, code = _clean_question(r.get("question") or ""), r.get("ground_truth") or ""
            key = hashlib.sha1((q + code).encode()).hexdigest()
            if q and code and key not in seen:
                seen.add(key)
                items.append({"id": f"verithoughts_{i}", "source": "verithoughts", "desc": q, "code": code})
    return items


# ---------------------------------------------------------------- helpers
def norm_code_hash(code: str) -> str:
    toks = code_tokens(re.sub(r"\bmodule\s+\w+", "module M", code))
    return hashlib.sha1(" ".join(toks).encode()).hexdigest()


def _worker(args):
    item, = args
    t = time.time()
    try:
        row = build(item, do_synth=True)
        hit = BENCH.behaviour_hit(row)
        if hit:
            return item["id"], None, "decontam:" + hit, time.time() - t
        return item["id"], row, None, time.time() - t
    except Reject as e:
        return item["id"], None, str(e)[:120], time.time() - t
    except Exception as e:  # noqa: BLE001
        return item["id"], None, "error:" + repr(e)[:120], time.time() - t


BENCH: Benchmarks | None = None


def _init(ve, ctb):
    global BENCH
    BENCH = Benchmarks(Path(ve), Path(ctb))


def difficulty(row: dict) -> str:
    s = row["ref_size"]
    loc = len([l for l in strip_comments(row["ref"]).splitlines() if l.strip()])
    score = s + 0.5 * loc + (10 if row["kind"] == "seq" else 0)
    return "easy" if score < 25 else ("medium" if score < 80 else "hard")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--verilog-eval", required=True)
    ap.add_argument("--codev-tb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="build_work")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sources", default="codev-r1-rl,verithoughts,codev-r1-sft")
    ap.add_argument("--max-per-source", type=int, default=0)
    ap.add_argument("--val-size", type=int, default=100)
    a = ap.parse_args()
    raw, out, work = Path(a.raw), Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    srcs = a.sources.split(",")
    loaders = {"codev-r1-rl": load_codev_rl, "verithoughts": load_verithoughts, "codev-r1-sft": load_codev_sft}
    items = []
    for s in srcs:
        got = loaders[s](raw)
        for it in got:
            it["code"] = re.sub(r"\n\s*\n+", "\n\n", strip_comments(it["code"])).strip() + "\n"
        if a.max_per_source:
            random.Random(0).shuffle(got)
            got = got[: a.max_per_source]
        print(f"loaded {s}: {len(got)}", flush=True)
        items += got

    stats = Counter()
    bench = Benchmarks(Path(a.verilog_eval), Path(a.codev_tb))
    bench.build_text_index([it["desc"] for it in items])
    kept, seen_code, seen_desc = [], set(), set()
    drops = open(work / "drops.jsonl", "w")
    for it in items:
        reason = None
        code = it["code"]
        if not (MIN_REF_CHARS <= len(code) <= MAX_REF_CHARS):
            reason = "ref length"
        elif len(it["desc"]) > MAX_SPEC_CHARS - 300:
            reason = "spec length"
        else:
            try:
                top = pick_top(code)
            except Reject as e:
                top, reason = None, str(e)
            if top:
                h, hd = norm_code_hash(code), hashlib.sha1(it["desc"].strip().lower().encode()).hexdigest()
                if h in seen_code or hd in seen_desc:
                    reason = "duplicate"
                else:
                    reason = (bench.name_hit(top, it["desc"], code) or bench.text_hit(it["desc"]) or bench.code_hit(code))
                    if reason:
                        reason = "decontam:" + reason
                    seen_code.add(h)
                    seen_desc.add(hd)
        if reason:
            stats[(it["source"], reason.split(":")[0] if reason.startswith("decontam") else reason[:40])] += 1
            drops.write(json.dumps({"id": it["id"], "reason": reason}) + "\n")
        else:
            kept.append(it)
    print(f"after cheap filters + decontam: {len(kept)} / {len(items)}", flush=True)

    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.verilog_eval, a.codev_tb)) as ex:
        futs = {ex.submit(_worker, (it,)): it for it in kept}
        for n, f in enumerate(as_completed(futs), 1):
            it = futs[f]
            iid, row, reason, dt = f.result()
            if row:
                if len(row["spec"]) > MAX_SPEC_CHARS:
                    reason = "spec length after interface"
                elif row["ref_size"] > MAX_REF_SIZE:
                    reason = "ref_size > %d LUT+FF" % MAX_REF_SIZE
                else:
                    rows.append(row)
            if reason:
                key = reason.split("~")[0] if reason.startswith("decontam") else re.sub(r"[`'\"].*", "", reason)[:40]
                stats[(it["source"], key)] += 1
                drops.write(json.dumps({"id": iid, "reason": reason}) + "\n")
            if n % 200 == 0:
                print(f"  {n}/{len(kept)} built, {len(rows)} ok, {time.time() - t0:.0f}s", flush=True)
    drops.close()

    # near-duplicate removal on (interface, behaviour-agnostic) code 6-gram Jaccard >= 0.8 within the set
    rows.sort(key=lambda r: r["id"])
    idx, final = {}, []
    for r in rows:
        g = ngrams(code_tokens(r["code"]), 6)
        cand = Counter()
        for x in g:
            for j in idx.get(x, ()):
                cand[j] += 1
        dup = any(c / max(1, len(g | final[j][1])) >= 0.8 for j, c in cand.most_common(3))
        if dup:
            stats[(r["source"], "near-duplicate")] += 1
            continue
        for x in g:
            idx.setdefault(x, []).append(len(final))
        final.append((r, g))
    rows = [r for r, _ in final]
    for r in rows:
        r["difficulty"] = difficulty(r)

    rng = random.Random(3407)
    rng.shuffle(rows)
    val, train = rows[: a.val_size], rows[a.val_size:]
    rl_keys = ["id", "source", "spec", "test", "ref", "ref_size", "difficulty", "kind", "ref_synth", "samples"]
    with open(out / "train_rl.jsonl", "w") as f:
        for r in train:
            f.write(json.dumps({k: r.get(k) for k in rl_keys}) + "\n")
    with open(out / "val_rl.jsonl", "w") as f:
        for r in val:
            f.write(json.dumps({k: r.get(k) for k in rl_keys}) + "\n")
    with open(out / "train_sft.jsonl", "w") as f:
        for r in train:
            f.write(json.dumps({"id": r["id"], "source": r["source"], "spec": r["spec"], "code": r["code"]}) + "\n")
    summary = {
        "train": len(train), "val": len(val),
        "by_source": Counter(r["source"] for r in rows),
        "by_difficulty": Counter(r["difficulty"] for r in rows),
        "by_kind": Counter(r["kind"] for r in rows),
        "ref_size_zero": sum(1 for r in rows if not r["ref_size"]),
        "drops": {f"{s} | {k}": v for (s, k), v in sorted(stats.items(), key=lambda x: -x[1])},
    }
    (out / "dataset_stats.json").write_text(json.dumps(summary, indent=2, default=dict))
    print(json.dumps(summary, indent=2, default=dict))


if __name__ == "__main__":
    main()
