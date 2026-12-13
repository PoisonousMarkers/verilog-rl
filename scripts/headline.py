"""Headline table and chart over all training seeds: base -> SFT -> SFT + GRPO.

    python -m scripts.headline      # results/headline_seeds.json and results/figures/headline.png

Bar = mean over the training seeds. Interval = 95% bootstrap over problems of that mean (each problem's pass rate is
first averaged over the seeds), so it says how much the score depends on which problems are in the set. The seeds
themselves are drawn as dots and given as a range: with so few of them an interval over seeds would mean little.
The base model is not trained, so it has no seeds. Needs only results/*.counts.json, results/seeds.json and, for the
extra seeds, results/grpo-s<seed>_best.json.
"""
import json
from pathlib import Path

from scripts.bootstrap_ci import load_counts, paired_diff, pass1_ci, subset_names
from scripts.fsm_seeds_report import SEEDS, have

R = Path("results")
SETS = [("VerilogEval v2", "verilogeval", 0, "152 problems, held-out benchmark"),
        ("Validation, twin-free", "val_rl_twin_free", 2, "64 problems, same source as training")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"base": "#86b6ef", "sft": "#2a78d6", "rl": "#104281"}   # ordered stages, so one hue light to dark
LABELS = {"base": "Base", "sft": "SFT", "rl": "SFT + GRPO"}


def pool(tags):
    """Per-problem counts added over seeds (every seed has the same number of samples per problem)."""
    out = {}
    for t in tags:
        for k, (c, n) in load_counts(t).items():
            p = out.setdefault(k, [0, 0])
            p[0] += c
            p[1] += n
    return out


def seed_tags():
    out = {}
    for s, t in SEEDS.items():
        rl = t["rl"]
        if rl is None:
            f = R / f"grpo-s{s}_best.json"
            if not f.exists():
                continue
            rl = (f"rl-s{s}-best", f"rl-s{s}-best-n20", f"rl-s{s}-{json.loads(f.read_text())['step']}-val-n20")
        if have(rl[0]) and have(rl[2]):
            out[s] = {"sft": t["sft"], "rl": rl}
    return out


def table():
    tags = seed_tags()
    out = {"seeds": list(tags)}
    for _, key, i, _ in SETS:
        names = subset_names("val_rl") if key == "val_rl_twin_free" else None
        row = {"base": pass1_ci(load_counts(("base-1.5b", None, "base-val-n20")[i]), names)}
        for m in ("sft", "rl"):
            ts = [t[m][i] for t in tags.values()]
            row[m] = {**pass1_ci(pool(ts), names), "per_seed": [pass1_ci(load_counts(t), names)["pass@1"] for t in ts]}
        row["rl-sft"] = paired_diff(pool([t["sft"][i] for t in tags.values()]), pool([t["rl"][i] for t in tags.values()]), names)
        out[key] = row
    return out


def chart(tab, path="results/figures/headline.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "text.color": INK})
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=200, facecolor="white")
    w = 0.26
    for g, (title, key, _, sub) in enumerate(SETS):
        for j, m in enumerate(("base", "sft", "rl")):
            v = tab[key][m]
            x, y = g + (j - 1) * (w + 0.015), v["pass@1"] * 100
            ax.bar(x, y, w, color=COLORS[m], label=LABELS[m] if g == 0 else None, zorder=2)
            ax.errorbar(x, y, yerr=[[y - v["lo"] * 100], [v["hi"] * 100 - y]], color=INK, lw=1.3, capsize=4, zorder=3)
            seeds = v.get("per_seed", [])
            for k, s in enumerate(seeds):
                ax.plot(x + (k - (len(seeds) - 1) / 2) * 0.055, s * 100, "o", ms=6, mfc="white", mec=INK, mew=1.1, zorder=4,
                        label="One training seed" if (g, m, k) == (0, "sft", 0) else None)
            ax.text(x, v["hi"] * 100 + 1.2, f"{y:.1f}%", ha="center", va="bottom", fontsize=12,
                    fontweight="bold" if m == "rl" else "normal")
    ax.set_xticks(range(len(SETS)), [f"{t}\n{s}" for t, _, _, s in SETS])
    ax.tick_params(length=0, labelcolor=INK)
    ax.tick_params(axis="y", labelcolor=MUTED)
    ax.set_ylim(0, 75)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.set_title("Chance that one generated design is correct (pass@1)", loc="left", fontsize=13.5, fontweight="bold", pad=30)
    hs, ls = ax.get_legend_handles_labels()
    order = [ls.index(x) for x in (*LABELS.values(), "One training seed")]
    ax.legend([hs[i] for i in order], [ls[i] for i in order], loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=4, frameon=False, fontsize=11, handlelength=1.1,
              columnspacing=1.4, borderaxespad=0.2)
    fig.text(0.01, 0.012, f"Bars: mean of {len(tab['seeds'])} training seeds (base is untrained). Lines: 95% bootstrap "
             "interval over problems.", fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path)


if __name__ == "__main__":
    t = table()
    (R / "headline_seeds.json").write_text(json.dumps(t, indent=1))
    print(json.dumps(t, indent=1))
    chart(t)
