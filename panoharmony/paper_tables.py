"""Table bodies for the paper, written from the run files so no number is copied by hand.

usage: PANO_TAXONOMY=v2 PANO_RUNS=<runs dir> python -I panoharmony/paper_tables.py  ->  paper/tables/*.tex
main.tex holds the table floats (caption, label) and \\input{tables/<name>} for the tabular; the whole tabular lives in
the generated file because \\input between rows breaks \\midrule.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, RUNS

OUT = ROOT / "paper" / "tables"
SRC = ["bd_h1", "mopg7", "dentex", "bd_c3"]
NAME = {"bd_h1": "BD-H1", "mopg7": "MOPG-7", "dentex": "DENTEX", "bd_c3": "BD-C3"}
RUNS_ORDER = [("only_bd_h1", "BD-H1 only"), ("only_mopg7", "MOPG-7 only"), ("only_dentex", "DENTEX only"),
              ("all_naive", "All three, naive"), ("all_masked", "All three, masked"),
              ("ho_bd_h1_naive", "Without BD-H1, naive"), ("ho_bd_h1_masked", "Without BD-H1, masked"),
              ("ho_mopg7_naive", "Without MOPG-7, naive"), ("ho_mopg7_masked", "Without MOPG-7, masked"),
              ("ho_dentex_naive", "Without DENTEX, naive"), ("ho_dentex_masked", "Without DENTEX, masked")]
HELD = {"all_masked": "bd_c3", "ho_bd_h1_masked": "bd_h1", "ho_mopg7_masked": "mopg7", "ho_dentex_masked": "dentex"}


def detection():
    """Macro image-level AUROC (centre-hit mAP) per run and test dataset; external tests in italics."""
    rows = []
    for run, label in RUNS_ORDER:
        m = json.loads((RUNS / "det" / run / "eval" / "metrics.json").read_text())
        cells = []
        for s in SRC:
            r = m["results"].get(s, {}).get("_macro")
            cell = f"{r['img_AUROC']:.3f} ({r['AP_hit']:.3f})" if r else "--"
            cells.append(cell if s in m["train_sources"] else f"\\textit{{{cell}}}")
        rows.append(f"{label} & " + " & ".join(cells) + r" \\" + ("\n\\midrule" if run in ("only_dentex", "all_masked") else ""))
    return [r"\begin{tabular}{lllll}", r"\toprule", r"Training data, loss & BD-H1 & MOPG-7 & DENTEX & BD-C3 \\",
            r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]


def conformal():
    """Cross-site thresholds at the held-out dataset, and local recalibration with 50 / 100 local radiographs."""
    rows = []
    for run, src in HELD.items():
        d = json.loads((RUNS / "det" / run / "eval" / "conformal_alpha0.10.json").read_text())
        for k, v in d["cross_site"].items():
            if not k.startswith(src + "/"):
                continue
            loc = d["local_n"].get(k, {})
            ln = [f"{loc[n]['mean_sensitivity']:.2f} / {loc[n]['mean_specificity']:.2f}" if n in loc else "--"
                  for n in ("50", "100")]
            dag = "$^\\dagger$" if int(d["alpha"] * (v["n_cal_pos"] + 1)) == 0 else ""
            rows.append(f"{NAME[src]} & {k.split('/')[1].replace('_', ' ')} & {v['n_cal_pos']}{dag} & "
                        f"{v['sensitivity']:.2f} / {v['specificity']:.2f} & {ln[0]} & {ln[1]} \\\\")
    return [r"\begin{tabular}{llrlll}", r"\toprule",
            r" & & Calibration & Thresholds from & \multicolumn{2}{l}{Recalibrated on local radiographs} \\",
            r"Unseen dataset & Finding & positives & training datasets & $n=50$ & $n=100$ \\",
            r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]


def per_finding(src):
    """Supplementary: image-level AUROC (centre-hit AP) per finding on one test dataset, every run."""
    m = {run: json.loads((RUNS / "det" / run / "eval" / "metrics.json").read_text()) for run, _ in RUNS_ORDER}
    finds = list(dict.fromkeys(k for x in m.values() for k in x["results"].get(src, {}) if not k.startswith("_")))
    rows = []
    for run, label in RUNS_ORDER:
        res = m[run]["results"].get(src, {})
        cells = [f"{res[f]['img_AUROC']:.3f} ({res[f]['AP_hit']:.2f})" if f in res else "--" for f in finds]
        rows.append(f"{label}{'' if src in m[run]['train_sources'] else '$^*$'} & " + " & ".join(cells) + r" \\")
    head = " & ".join(f.replace("_", " ") for f in finds)
    return [r"\begin{tabular}{l" + "l" * len(finds) + "}", r"\toprule", f"Training data, loss & {head} \\\\",
            r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]


XAI_RUNS = [("convnext_tiny_224x224_provided_s0", r"ConvNeXt-Tiny, 224$\times$224, published split"),
            ("convnext_tiny_384x768_clean_s0", r"ConvNeXt-Tiny, 384$\times$768"),
            ("resnet50_384x768_clean_s0", r"ResNet50, 384$\times$768"),
            ("tf_efficientnetv2_s_384x768_clean_s0", r"EfficientNetV2-S, 384$\times$768")]
FINDINGS = ("caries", "periapical", "impacted", "broken")


def xai(methods=("GradCAM",)):
    """Explanation audit: pointing game, with energy in the lesion boxes as a multiple of their area share (1 = random),
    and border energy (0.36 = random). Main text: Grad-CAM; supplement: every method."""
    rows = []
    for run, label in XAI_RUNS:
        audit = json.loads((RUNS / "cls" / run / "xai_audit.json").read_text())
        auroc = json.loads((RUNS / "cls" / run / "metrics.json").read_text())["test"]["_macro"]["AUROC"]
        for m in methods:
            a = audit[m]
            cells = [f"{a[f]['pointing']:.2f} ({a[f]['energy_in'] / a[f]['box_area']:.1f}$\\times$)" for f in FINDINGS]
            border = sum(a[f]["border"] for f in FINDINGS) / len(FINDINGS)
            name = label if len(methods) == 1 else f"{label}, {m}"
            rows.append(f"{name} & {auroc:.3f} & " + " & ".join(cells) + f" & {border:.2f} \\\\")
    return [r"\begin{tabular}{llllllr}", r"\toprule",
            r"Model & AUROC & Caries & Periapical & Impacted & Broken & Border \\", r"\midrule",
            *rows, r"\bottomrule", r"\end{tabular}"]


def comparisons():
    """Supplementary: every paired masked-vs-naive comparison (compare.py output)."""
    pool = lambda a: "all three" if a == "all_naive" else "without " + NAME[a.removeprefix("ho_").removesuffix("_naive")]
    rows = [f"{pool(r['a'])} & {NAME[r['source']]} & {r['finding'].replace('_', ' ')} & {r['pos']} & "
            f"${r['delta']:+.3f}$ [${r['lo']:+.3f}$, ${r['hi']:+.3f}$] & {r['p']:.3f} \\\\"
            for r in json.loads((RUNS / "comparisons.json").read_text())]
    return [r"\begin{tabular}{lllrll}", r"\toprule",
            r"Training pool & Test dataset & Finding & Positives & $\Delta$AUROC [95\% CI] & $p$ \\", r"\midrule",
            *rows, r"\bottomrule", r"\end{tabular}"]


def seeds():
    """Supplementary: masked minus naive (all three datasets) for two training seeds, each with its paired bootstrap CI.
    comparisons_s1.json = compare.py output for all_naive_s1 vs all_masked_s1."""
    load = lambda f: {(r["source"], r["finding"]): r for r in json.loads((RUNS / f).read_text()) if r["a"].startswith("all_")}
    s0, s1 = load("comparisons.json"), load("comparisons_s1.json")
    cell = lambda r: f"${r['delta']:+.3f}$ [${r['lo']:+.3f}$, ${r['hi']:+.3f}$]"
    rows = [f"{NAME[src]}{'' if src != 'bd_c3' else '$^*$'} & {f.replace('_', ' ')} & {cell(s0[(src, f)])} & {cell(s1[(src, f)])} \\\\"
            for src, f in s0 if (src, f) in s1]
    return [r"\begin{tabular}{llll}", r"\toprule", r"Test dataset & Finding & Seed 0 & Seed 1 \\", r"\midrule",
            *rows, r"\bottomrule", r"\end{tabular}"]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tables = [("detection", detection), ("conformal", conformal), ("xai", xai),
              ("xai_all", lambda: xai(("GradCAM", "GradCAM++", "HiResCAM", "EigenCAM")))] + [
        (f"per_finding_{s}", lambda s=s: per_finding(s)) for s in SRC]
    if (RUNS / "comparisons.json").exists():
        tables.append(("comparisons", comparisons))
    if (RUNS / "comparisons_s1.json").exists():
        tables.append(("seeds", seeds))
    for name, f in tables:
        (OUT / f"{name}.tex").write_text("\n".join(f()) + "\n", encoding="utf-8")
        print("wrote", OUT / f"{name}.tex")
