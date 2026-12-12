"""Final tables and figures for the write-up (week 6).

    python -m scripts.final_results

Writes results/final_results.md plus
  results/final_headline.csv   base -> SFT -> RL (and distillation) on VerilogEval (n=5) and val_rl (n=20, all and
                               twin-free), pass@1 with 95% bootstrap intervals over problems
  results/final_size.csv       val_area (n=20): pass@1, size/ref mean (all, and designs <= 3x ref) and median,
                               % smaller raw / equivalence-checked / full proof
  results/final_best_of_n.csv  best-of-n on val_area, n = 1, 5, 20, beats-reference all checks vs full proof only
  results/final_compute.csv    GPU wall-clock hours per stage and peak VRAM
  results/figures/headline.png, results/figures/best_of_n.png
Everything is computed from files in results/ (counts, samples, summaries, equiv and best_of_n JSONs) and, for the
compute table, logs/ and runs/ on the training PC.
"""
import csv
import json
import re
import statistics
from datetime import datetime
from pathlib import Path

from scripts.bootstrap_ci import load_counts, pass1_ci, subset_names

R = Path("results")


def summ(tag):
    return json.loads((R / f"{tag}.summary.json").read_text())


def headline():
    rows = []
    twin_free = subset_names("val_rl")
    for label, ve, val in [("Base Qwen2.5-Coder-1.5B-Instruct", "base-1.5b", "base-val-n20"),
                           ("SFT", "sft-1.5b", "sft-val-n20"),
                           ("SFT + GRPO (rl-500)", "rl-500", "rl-500-val-n20"),
                           ("+ distillation round 2", "distill2", "distill2-val-n20")]:
        v = pass1_ci(load_counts(ve))
        a = pass1_ci(load_counts(val))
        c = pass1_ci(load_counts(val), twin_free)
        s = summ(ve)
        rows.append({"model": label, "ve_tag": ve, "ve_pass@1": v["pass@1"], "ve_lo": v["lo"], "ve_hi": v["hi"],
                     "ve_pass@5": s.get("pass@5"), "val_tag": val, "val_pass@1": a["pass@1"], "val_lo": a["lo"],
                     "val_hi": a["hi"], "val_pass@20": summ(val).get("pass@20"),
                     "val_twinfree_pass@1": c["pass@1"], "val_twinfree_lo": c["lo"], "val_twinfree_hi": c["hi"],
                     "val_twinfree_problems": c["problems"]})
    return rows


def size_rows():
    rows_by = {r["name"]: r for r in map(json.loads, open("data/val_area.jsonl"))}
    out = []
    for label, tag in [("SFT", "sft-varea-n20"), ("rl-500", "rl-500-varea-n20"), ("area v1 final", "area-final-varea-n20"),
                       ("area v2 step 100 (selected)", "area2-100-varea-n20"), ("area v2 final", "area2-final-varea-n20"),
                       ("distill r1", "distill1-varea-n20"), ("distill r2", "distill2-varea-n20")]:
        if not (R / f"{tag}.samples.jsonl").exists():
            continue
        ss = [json.loads(l) for l in open(R / f"{tag}.samples.jsonl")]
        r = [s["size"] / rows_by[s["name"]]["ref_size"] for s in ss
             if s["status"] == "pass" and s.get("size") is not None and s["name"] in rows_by]
        trim = [x for x in r if x <= 3]
        eq = json.loads((R / f"{tag}.equiv.json").read_text()) if (R / f"{tag}.equiv.json").exists() else {}
        n = eq.get("passing") or len(r)
        out.append({"model": label, "tag": tag, "pass@1": summ(tag)["pass@1"], "passing_samples": len(r),
                    "size_ratio_mean": round(statistics.mean(r), 4), "size_ratio_mean_le3x": round(statistics.mean(trim), 4),
                    "size_ratio_median": statistics.median(r), "outliers_gt3x": len(r) - len(trim),
                    "smaller_raw": eq.get("frac_smaller_raw"), "smaller_checked": eq.get("frac_smaller_verified"),
                    "smaller_full_proof": round(eq["smaller_full_proof"] / n, 4) if "smaller_full_proof" in eq else None})
    return out


def best_of_n_rows():
    out = []
    for label, tag in [("rl-500", "rl-500-varea-n20"), ("distill r1", "distill1-varea-n20"), ("distill r2", "distill2-varea-n20")]:
        f = R / f"{tag}.best_of_n.json"
        if not f.exists():
            continue
        b = json.loads(f.read_text())
        for n in (1, 5, 20):
            x = b[f"n={n}"]
            out.append({"model": label, "n": n, "solved": x["pass"], "beats_ref_all_checks": x["beats_ref"],
                        "beats_ref_full_proof": x.get("beats_ref_full_proof"), "pick_size_ratio_median": x["size_ratio_median"]})
    return out


def compute_rows():
    """Training wall-clock from the per-session trainer logs (start in the file name, end = last write) and eval
    generation time from the summaries; peak VRAM from runs/<run>/session_stats.json (trainer process, torch)."""
    stage_logs = {"SFT": "sft", "GRPO (correctness)": "grpo", "area v1": "grpo-area", "area v2": "grpo-area2",
                  "area v3 (stopped)": "grpo-area3"}
    stage_evals = {"SFT": r"^sft", "GRPO (correctness)": r"^(rl-|grpo)", "area v1": r"^area-", "area v2": r"^area2-",
                   "area v3 (stopped)": r"^(area3-|rl-500-opt)", "distillation r1": r"^(distill1|distill-r1|bloatgen)",
                   "distillation r2": r"^(distill2|distill-r2)"}
    runs = {"SFT": "sft", "GRPO (correctness)": "grpo", "area v1": "grpo-area", "area v2": "grpo-area2",
            "area v3 (stopped)": "grpo-area3", "distillation r1": "distill-r1", "distillation r2": "distill-r2"}
    gen = {}
    for f in R.glob("*.summary.json"):
        s = json.loads(f.read_text())
        gen[s["tag"]] = s.get("generation_seconds") or 0
    out = []
    for stage, run in runs.items():
        train_h = 0.0
        if stage in stage_logs:
            for lg in Path("logs").glob(f"{stage_logs[stage]}-2*.log"):
                start = datetime.strptime(re.search(r"(\d{8}-\d{6})", lg.name).group(1), "%Y%m%d-%H%M%S")
                train_h += (datetime.fromtimestamp(lg.stat().st_mtime) - start).total_seconds() / 3600
        st = Path("runs") / run / "session_stats.json"
        d = json.loads(st.read_text()) if st.exists() else {}
        if stage not in stage_logs:
            train_h = d.get("hours_this_session") or 0.0
        ev = sum(v for t, v in gen.items() if re.search(stage_evals[stage], t)) / 3600
        out.append({"stage": stage, "steps": d.get("global_step"), "train_hours": round(train_h, 2),
                    "eval_generation_hours": round(ev, 2), "peak_vram_trainer_gb": d.get("peak_vram_gb_reserved")})
    out.append({"stage": "total", "steps": None, "train_hours": round(sum(r["train_hours"] for r in out), 2),
                "eval_generation_hours": round(sum(r["eval_generation_hours"] for r in out), 2),
                "peak_vram_trainer_gb": max((r["peak_vram_trainer_gb"] or 0) for r in out)})
    return out


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def figures(head, bon):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    labels = ["Base", "SFT", "SFT+GRPO", "+distill r2"]
    groups = [("VerilogEval v2 (156 → 152 problems, n=5)", "ve"), ("val_rl (97, n=20)", "val"),
              ("val_rl twin-free (64, n=20)", "val_twinfree")]
    colors = ["#9aa5b1", "#5b8def", "#1f4fbf", "#7b61c9"]
    w = 0.2
    for i, (r, lab, col) in enumerate(zip(head, labels, colors)):
        xs = [g + (i - 1.5) * w for g in range(len(groups))]
        ys = [r[f"{k}_pass@1"] * 100 for _, k in groups]
        lo = [(r[f"{k}_pass@1"] - r[f"{k}_lo"]) * 100 for _, k in groups]
        hi = [(r[f"{k}_hi"] - r[f"{k}_pass@1"]) * 100 for _, k in groups]
        ax.bar(xs, ys, w, label=lab, color=col, yerr=[lo, hi], capsize=3, error_kw={"lw": 1})
    ax.set_xticks(range(len(groups)), [g for g, _ in groups], fontsize=8)
    ax.set_ylabel("pass@1 (%)")
    ax.set_title("Qwen2.5-Coder-1.5B on spec-to-RTL: pass@1 with 95% bootstrap intervals", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/figures/headline.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    for model, col in [("rl-500", "#1f4fbf"), ("distill r2", "#7b61c9")]:
        pts = [r for r in bon if r["model"] == model]
        ns = [r["n"] for r in pts]
        ax.plot(ns, [r["beats_ref_all_checks"] * 100 for r in pts], "o-", color=col, label=f"{model}: equivalence-checked")
        ax.plot(ns, [r["beats_ref_full_proof"] * 100 for r in pts], "o--", color=col, alpha=0.6, label=f"{model}: full proof only")
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 20], ["1", "5", "20"])
    ax.set_xlabel("samples per problem (n)")
    ax.set_ylabel("problems with a smaller design (%)")
    ax.set_ylim(0, None)
    ax.minorticks_off()
    ax.set_title("val_area: best-of-n beats the reference (oracle search)", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/figures/best_of_n.png")
    plt.close(fig)


def main():
    head, size, bon, comp = headline(), size_rows(), best_of_n_rows(), compute_rows()
    write_csv(R / "final_headline.csv", head)
    write_csv(R / "final_size.csv", size)
    write_csv(R / "final_best_of_n.csv", bon)
    write_csv(R / "final_compute.csv", comp)
    figures(head, bon)
    for name, rows in (("headline", head), ("size", size), ("best_of_n", bon), ("compute", comp)):
        print("==", name)
        for r in rows:
            print(json.dumps(r))


if __name__ == "__main__":
    main()
