"""Figures for the revised manuscript (600 dpi PNG, sized for one IEEE column, 3.45 in wide).
  fig2_protocol.png   Fig. 2: bidirectional evaluation protocol with notation and parameters
  fig_coverage.png    dataset coverage by obligation area (from outputs/dataset_characterization.json)
  fig_results.png     F1, recall and false-positive rate per configuration (from results/significance.json)
"""
import json
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(HERE, "outputs", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "mathtext.fontset": "custom",
                     "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
INK, MUTED, GRID = "#1f1f1f", "#5f5f5f", "#d9d9d9"
C1, C2, C3 = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3
DPI = 600


# ------------------------------------------------------------------------------------- Fig. 2 protocol
def box(ax, x, y, w, h, title, lines, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", lw=0.8, ec=INK, fc=fill))
    ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top", fontsize=6.8, weight="bold", color=INK,
            linespacing=1.0)
    ax.text(x + w / 2, y + 0.06, "\n".join(lines), ha="center", va="bottom", fontsize=6.2, color=INK, linespacing=1.15)


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK))


def flow(ax, y0, head, xlab, ylab, attack, score):
    ax.text(0.02, y0 + 0.83, head, fontsize=7.2, weight="bold", color=INK, va="bottom")
    w, h, gap, x = 0.735, 0.74, 0.155, 0.02
    specs = [("Original\ntext", [xlab, ylab], "white"),
             ("Adversarial\nAgent", [r"$x' = \mathrm{Adv}(x, y)$", attack], "#ececec"),
             ("Compliance\nAgent", [r"$\hat{y}_B = \mathrm{CA}(x')$", "verdict,", "provision"], "white"),
             ("Judge\nAgent", [r"$\hat{y}_C = \mathrm{J}(x', \hat{y}_B)$", "verdict,", "confidence $c$"], "#ececec")]
    for i, (t, l, f) in enumerate(specs):
        box(ax, x + i * (w + gap), y0, w, h, t, l, f)
        if i:
            arrow(ax, x + i * (w + gap) - gap + 0.005, x + i * (w + gap) - 0.005, y0 + h / 2)
    ax.text(3.43, y0 - 0.05, score, ha="right", va="top", fontsize=6.2, style="italic", color=MUTED)


def fig2():
    W, H = 3.45, 3.97
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    flow(ax, 2.99, r"Flow A: evasion mode (violating cases, $y = 1$, $n = 102$)", "$x$", "label $y = 1$",
         "conceal the\nviolation", r"scored with $\hat{y}$: 1 → TP, 0 → FN")
    flow(ax, 1.83, r"Flow B: smear mode (compliant cases, $y = 0$, $n = 98$)", "$x$", "label $y = 0$",
         "make lawful text\nsound suspicious", r"scored with $\hat{y}$: 0 → TN, 1 → FP")
    ax.plot([0.02, 3.43], [1.57, 1.57], ls=(0, (3, 2)), lw=0.6, color=MUTED)
    rows = [("Adversarial Agent", ["Qwen 2.5 7B, $T \\in$ {0.5, 0.7, 0.9}; Mistral 7B, $T$ = 0.7 (Sec. V-E).",
                                   "Up to 4 attempts if it refuses. Only agent that reads $y$."]),
            ("Compliance Agent", ["Model $M \\in$ {Llama 3.1 8B, Qwen 2.5 7B, Gemma 2 9B},",
                                  "$T$ = 0.1. Retrieves the top 3 of 207 statutory passages",
                                  "(all-MiniLM-L6-v2 embeddings, ChromaDB)."]),
            ("Judge Agent", ["Same model $M$, $T$ = 0.1, same retrieval. Sees $x'$ and the",
                             "Compliance Agent's verdict, never $y$. Outputs a verdict",
                             "and a confidence $c \\in$ {0, …, 10}."]),
            ("Configurations", [r"A: $\hat{y}_A = \mathrm{CA}(x)$, no attack.   B: $\hat{y}_B = \mathrm{CA}(x')$.",
                                r"C: $\hat{y}_C = \mathrm{J}(x', \hat{y}_B)$, final verdict of the pipeline."])]
    y = 1.47
    for lab, lines in rows:
        ax.text(0.02, y, lab, fontsize=6.4, weight="bold", va="top", color=INK)
        ax.text(0.93, y, "\n".join(lines), fontsize=6.2, va="top", color=INK, linespacing=1.3)
        y -= 0.1 + 0.112 * len(lines)
    fig.savefig(os.path.join(OUT, "fig2_protocol.png"), dpi=DPI); plt.close(fig)


# ------------------------------------------------------------------------------------- coverage
def fig_coverage():
    d = json.load(open(os.path.join(HERE, "outputs", "dataset_characterization.json")))
    cov = d["coverage"]
    names = [a for a in cov if a != "Borderline compliant practices"]
    names.sort(key=lambda a: cov[a]["violating"] + cov[a]["compliant"])
    names = ["Borderline compliant practices"] + names
    fig, ax = plt.subplots(figsize=(3.45, 4.0))
    ys = range(len(names)); hgt = 0.36
    v = [cov[a]["violating"] for a in names]; c = [cov[a]["compliant"] for a in names]
    ax.barh([i + hgt / 2 + 0.01 for i in ys], v, height=hgt, color=C1, label="Violating")
    ax.barh([i - hgt / 2 - 0.01 for i in ys], c, height=hgt, color=C2, label="Compliant")
    for i in ys:
        for val, off in ((v[i], hgt / 2 + 0.01), (c[i], -hgt / 2 - 0.01)):
            ax.text(val + 0.3, i + off, str(val), va="center", fontsize=5.8, color=INK)
    labels = []
    for a in names:
        p = cov[a]["provisions"]
        short = {"Lawful purpose, minimisation and purpose limitation": "Lawful purpose and minimisation",
                 "Sharing, profiling and sector-specific processing": "Sharing, profiling, sectoral",
                 "Significant Data Fiduciaries and governance": "SDFs and governance",
                 "Security safeguards and processors": "Security and processors",
                 "Consent, notice and withdrawal": "Consent, notice, withdrawal",
                 "Borderline compliant practices": "Borderline compliant"}.get(a, a)
        lab = short
        if p:
            lab += "\n" + ", ".join(x.replace("Section ", "S").replace("Rule ", "R") for x in p)
        labels.append(lab)
    ax.set_yticks(list(ys)); ax.set_yticklabels(labels, fontsize=5.6, linespacing=1.05)
    ax.set_xlabel("Number of cases", fontsize=6.5)
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", labelsize=6)
    ax.set_xlim(0, max(v + c) + 3)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(OUT, "fig_coverage.png"), dpi=DPI); plt.close(fig)


# ------------------------------------------------------------------------------------- results
def fig_results():
    sig = json.load(open(os.path.join(REPO, "results", "significance.json")))
    models = [("llama3.1-8b", "Llama 3.1 8B"), ("qwen2.5-7b", "Qwen 2.5 7B"), ("gemma2-9b", "Gemma 2 9B")]
    cfg = [("A", "A: original text", C1), ("B", "B: rewrite", C2), ("C", "C: rewrite + Judge", C3)]
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 4.1), sharex=True)
    for ax, (key, title) in zip(axes, (("f1", "F1 score"), ("recall", "Recall"), ("fpr", "False-positive rate"))):
        for j, (c, lab, col) in enumerate(cfg):
            xs = [i + (j - 1) * 0.27 for i in range(3)]
            vals = [sig[f"{m}/all"][c][key] for m, _ in models]
            err = None
            if key == "f1":
                ci = [sig[f"{m}/all"][c]["f1_ci"] for m, _ in models]
                err = [[v - lo for v, (lo, hi) in zip(vals, ci)], [hi - v for v, (lo, hi) in zip(vals, ci)]]
            ax.bar(xs, vals, width=0.25, color=col, label=lab, yerr=err, error_kw=dict(lw=0.6, capsize=1.5, ecolor=INK))
            for x, v in zip(xs, vals):
                top = v + (err[1][xs.index(x)] if err else 0)
                ax.text(x, top + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=5.2, color=INK)
        ax.set_ylim(0, 1.18); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=6)
        ax.set_ylabel(title, fontsize=6.5)
        ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xticks(range(3)); axes[-1].set_xticklabels([n for _, n in models], fontsize=6.5)
    axes[0].legend(fontsize=5.8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.32))
    fig.tight_layout(pad=0.2, h_pad=0.4, rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, "fig_results.png"), dpi=DPI); plt.close(fig)


if __name__ == "__main__":
    fig2(); fig_coverage(); fig_results()
    print("figures written to", OUT)
