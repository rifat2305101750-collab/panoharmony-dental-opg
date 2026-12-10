"""Paper figures from finished runs (no GPU, no data): masked-vs-naive forest plot and local recalibration curves.

usage: PANO_RUNS=<runs dir> python -I panoharmony/results_figures.py
  -> paper/figures/fig_masked_forest.{png,pdf}, fig_local_recal.{png,pdf}
needs <runs>/comparisons.json (compare.py) and det/all_masked/eval/conformal_alpha0.10.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT, RUNS

OUT = ROOT / "paper" / "figures"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1-4 of the dataviz default palette
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NAME = {"bd_h1": "BD-H1", "mopg7": "MOPG-7", "dentex": "DENTEX", "bd_c3": "BD-C3"}
GROUPS = [("all", "Trained on all three; tested on BD-C3"), ("ho_bd_h1", "BD-H1 held out"),
          ("ho_dentex", "DENTEX held out"), ("ho_mopg7", "MOPG-7 held out")]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def forest():
    rows = json.loads((RUNS / "comparisons.json").read_text())
    labels, y, items = [], 0, []
    for prefix, title in GROUPS:
        ext = [r for r in rows if r["b"] == f"{prefix}_masked"
               and (r["source"] == "bd_c3" or (prefix != "all" and r["source"] == prefix[3:]))]
        if not ext:
            continue
        labels.append((y, title, True))
        y += 1
        for r in sorted(ext, key=lambda r: (r["source"] != "bd_c3", r["source"], r["finding"]), reverse=True):
            items.append((y, r))
            labels.append((y, f"{NAME[r['source']]}: {r['finding'].replace('_', ' ')}", False))
            y += 1
        y += 0.5
    fig, ax = plt.subplots(figsize=(4.6, 0.19 * y + 0.6))
    ax.axvline(0, color=INK2, lw=0.8)
    for yy, r in items:
        sig = r["lo"] > 0 or r["hi"] < 0
        ax.plot([r["lo"], r["hi"]], [yy, yy], color=SERIES[0], lw=1.5, solid_capstyle="round")
        ax.plot(r["delta"], yy, "o", ms=5, mfc=SERIES[0] if sig else "white", mec=SERIES[0], mew=1.5)
    ax.set_yticks([l[0] for l in labels], [l[1] for l in labels])
    for t, l in zip(ax.get_yticklabels(), labels):
        t.set_fontweight("bold" if l[2] else "normal")
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("ΔAUROC, masked − naive loss (95% CI)\nfilled: interval excludes 0")
    save(fig, "fig_masked_forest")


def local_recal(run="all_masked", site="bd_c3"):
    d = json.loads((RUNS / "det" / run / "eval" / "conformal_alpha0.10.json").read_text())["local_n"]
    curves = {k.split("/")[1]: v for k, v in d.items() if k.startswith(site + "/")}
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4), sharex=True)
    for ax, key, title in zip(axes, ("mean_sensitivity", "mean_specificity"), ("Sensitivity", "Specificity")):
        for color, (finding, curve) in zip(SERIES, sorted(curves.items())):
            n = sorted(int(k) for k in curve)
            v = [curve[str(k)][key] for k in n]
            ax.plot(n, v, color=color, lw=2, solid_capstyle="round", label=finding.replace("_", " "))
            ax.plot(n, v, "o", ms=5, color=color, mec="white", mew=1.5)
        if key == "mean_sensitivity":
            ax.axhline(0.9, color=INK2, lw=0.8)
            ax.text(n[0], 0.88, "90% target", ha="left", va="top", color=INK2)
            ax.legend(frameon=False, loc="lower left")
        ax.set_xscale("log")
        ax.set_xticks(n, [str(k) for k in n])
        ax.minorticks_off()
        ax.set_ylim(0, 1.02)
        ax.set_title(title, loc="left", color=INK, fontsize=8, fontweight="bold")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.supxlabel(f"Labelled local radiographs used for recalibration ({NAME[site]}, log scale)", fontsize=8, color=INK)
    save(fig, "fig_local_recal")


THESIS = {"caries": "Cavities", "periapical": "Infection", "impacted": "Wisdom", "broken": "Damage"}


def thesis_roc():
    """Corrected thesis Fig. 7: ROC curves from probabilities, plus TP/FN/FP/TN at the validation-tuned thresholds."""
    from sklearn.metrics import roc_auc_score, roc_curve
    runs = [("convnext_tiny_224x224_provided_s0", "(a) 224×224, published split"),
            ("convnext_tiny_384x768_provided_s0", "(b) 384×768, published split"),
            ("convnext_tiny_384x768_clean_s0", "(c) 384×768, leakage-free split")]
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.8), sharey=True)
    for ax, (run, title) in zip(axes, runs):
        d = np.load(RUNS / "cls" / run / "probs.npz")
        test = json.loads((RUNS / "cls" / run / "metrics.json").read_text())["test"]
        names = [k for k in test if not k.startswith("_")]
        print(f"\n{title} (n={len(d['test_y'])}): class, TP, FN, FP, TN at the tuned threshold")
        for c, (color, name) in enumerate(zip(SERIES, names)):
            y, p = d["test_y"][:, c], d["test_p"][:, c]
            fpr, tpr, _ = roc_curve(y, p)
            ax.plot(fpr, tpr, color=color, lw=2, label=f"{THESIS[name]} {roc_auc_score(y, p):.3f}")
            pred = p >= test[name]["threshold"]
            print(f"  {THESIS[name]:9s} {int((pred & (y == 1)).sum()):4d} {int((~pred & (y == 1)).sum()):4d} "
                  f"{int((pred & (y == 0)).sum()):4d} {int((~pred & (y == 0)).sum()):4d}")
        ax.plot([0, 1], [0, 1], color=GRID, lw=0.8)
        ax.set_title(title, loc="left", fontsize=7.5, fontweight="bold", color=INK)
        ax.set_xlabel("False positive rate")
        ax.legend(frameon=False, loc="lower right", title="AUROC", title_fontsize=7.5, fontsize=7.5)
        ax.set_aspect("equal")
    axes[0].set_ylabel("True positive rate")
    save(fig, "fig_thesis_roc", ROOT / "thesis_figures")


def save(fig, name, out=OUT):
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    print("wrote", out / f"{name}.pdf")


if __name__ == "__main__":
    forest()
    local_recal()
    thesis_roc()
