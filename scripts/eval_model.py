"""Baseline / checkpoint evaluation on VerilogEval v2 (spec-to-rtl).

Generates n samples per problem with vLLM, checks them with Icarus, and for passing designs
synthesizes with Yosys to compare size against the reference design.

    python -m scripts.eval_model --model Qwen/Qwen2.5-Coder-1.5B-Instruct --tag base-1.5b
    python -m scripts.eval_model --model Qwen/Qwen2.5-Coder-1.5B-Instruct --lora runs/x/checkpoint-200 --tag rl-200

Problems whose own reference solution fails the harness (see scripts/check_refs.py) are skipped.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median

from vrl.dataset import Problem, load_verilogeval
from vrl.extract import extract_verilog
from vrl.metrics import pass_at_k
from vrl.prompting import chat_messages
from vrl.sim import simulate
from vrl.synth import synthesize


def score(job):
    name, text, test, ref, want_synth = job
    code = extract_verilog(text)
    sim = simulate(code, test, ref)
    syn = synthesize(code) if (sim.passed and want_synth) else None
    return {"name": name, "status": sim.status, "size": (syn.luts + syn.ffs) if syn else None,
            "luts": syn.luts if syn else None, "code": code}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None, help="LoRA adapter dir (e.g. a training checkpoint)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--verilog-eval", default=str(Path.home() / "verilog-eval"))
    ap.add_argument("--ref-stats", default="data/ref_stats.jsonl")
    ap.add_argument("--data", default=None, help="evaluate on a JSONL (spec, test, ref, ref_size) instead of VerilogEval")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--gpu-mem", type=float, default=0.6, help="fraction of VRAM for vLLM; keep <=0.7 on a shared 8 GB card")
    ap.add_argument("--quantization", default=None, help="e.g. bitsandbytes, to fit 3B+ models in 8 GB")
    ap.add_argument("--max-num-seqs", type=int, default=64, help="concurrent sequences when a LoRA is loaded")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-synth", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    refs = {}
    if a.data:
        # Held-out JSONL (spec, test, ref, ref_size), e.g. data/val_rl.jsonl, instead of VerilogEval.
        rows = [json.loads(l) for l in open(a.data) if l.strip()]
        probs = [Problem(name=r.get("name") or f"row{i}", prompt=r["spec"], ref=r["ref"], test=r["test"])
                 for i, r in enumerate(rows)]
        refs = {p.name: {"status": "pass", "synth": {"luts": int(r.get("ref_size") or 0), "ffs": 0}}
                for p, r in zip(probs, rows)}
    else:
        if Path(a.ref_stats).exists():
            refs = {r["name"]: r for r in map(json.loads, open(a.ref_stats))}
        probs = [p for p in load_verilogeval(a.verilog_eval)
                 if not refs or refs.get(p.name, {}).get("status") == "pass"]
    if a.limit:
        probs = probs[: a.limit]
    print(f"{len(probs)} problems x {a.n} samples")

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm_kwargs = dict(model=a.model, gpu_memory_utilization=a.gpu_mem, max_model_len=4096, seed=0)
    if a.quantization:
        llm_kwargs["quantization"] = a.quantization
    if a.lora:
        # Size the LoRA buffers to the adapter's real rank (vLLM reserves them per sequence slot) and cap
        # concurrent sequences: with rank 64 and the default slot count, a 1.5B model on 0.6 of 8 GB had
        # no memory left for the KV cache.
        rank = json.loads((Path(a.lora) / "adapter_config.json").read_text()).get("r", 16)
        llm_kwargs.update(enable_lora=True, max_lora_rank=next(r for r in (8, 16, 32, 64, 128, 256) if r >= rank),
                          max_loras=1, max_num_seqs=a.max_num_seqs)
    llm = LLM(**llm_kwargs)
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=0.95, max_tokens=a.max_tokens, seed=0)
    lora = LoRARequest("adapter", 1, a.lora) if a.lora else None

    t0 = time.time()
    outs = llm.chat([chat_messages(p.prompt) for p in probs], sp, lora_request=lora, use_tqdm=True)
    gen_s = time.time() - t0

    jobs = [(p.name, c.text, p.test, p.ref, not a.no_synth) for p, o in zip(probs, outs) for c in o.outputs]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(score, jobs, chunksize=4))

    by = {}
    for r in rows:
        by.setdefault(r["name"], []).append(r)
    p1 = mean(pass_at_k(len(v), sum(x["status"] == "pass" for x in v), 1) for v in by.values())
    pk = mean(pass_at_k(len(v), sum(x["status"] == "pass" for x in v), a.n) for v in by.values())
    status_counts = {}
    for r in rows:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1

    # Size vs reference, on passing designs only (lower is better; 1.0 = same as reference).
    ratios = []
    for r in rows:
        ref = refs.get(r["name"], {}).get("synth")
        if r["size"] is not None and ref and (ref["luts"] + ref["ffs"]) > 0:
            ratios.append(r["size"] / (ref["luts"] + ref["ffs"]))

    summary = {"tag": a.tag, "model": a.model, "lora": a.lora, "data": a.data or "VerilogEval-v2 spec-to-rtl",
               "problems": len(probs), "n": a.n,
               "temperature": a.temperature, "pass@1": round(p1, 4), f"pass@{a.n}": round(pk, 4),
               "status_counts": status_counts,
               "size_ratio_median": round(median(ratios), 3) if ratios else None,
               "size_ratio_mean": round(mean(ratios), 3) if ratios else None,
               "generation_seconds": round(gen_s, 1)}
    out = Path("results"); out.mkdir(exist_ok=True)
    with open(out / f"{a.tag}.samples.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / f"{a.tag}.summary.json").write_text(json.dumps(summary, indent=2))
    # Per-problem [passes, samples]: small enough to commit, and enough for error bars (scripts/bootstrap_ci.py).
    (out / f"{a.tag}.counts.json").write_text(json.dumps(
        {name: [sum(x["status"] == "pass" for x in v), len(v)] for name, v in by.items()}, sort_keys=True))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
