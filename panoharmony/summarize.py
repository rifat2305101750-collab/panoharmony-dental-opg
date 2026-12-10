"""Collect all results into runs/RESULTS.md (paper tables)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import AVAILABLE, CLASSES, RUNS

f3 = lambda x: "–" if x is None or x != x else f"{x:.3f}"


def cls_table():
    rows = ["| Model | Input | Split | Test images | macro AUROC | macro AP | macro F1 | Sens | Spec | Exact-match acc |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    per = []
    for m in sorted((RUNS / "cls").glob("*/metrics.json")):
        d = json.loads(m.read_text())
        t, a = d["test"], d["args"]
        mm = t["_macro"]
        rows.append(f"| {a['model']} | {a['size'][0]}×{a['size'][1]} | {a['split_scheme']} | {t['_n_test']} | {f3(mm['AUROC'])} | "
                    f"{f3(mm['AP'])} | {f3(mm['F1'])} | {f3(mm['sensitivity'])} | {f3(mm['specificity'])} | "
                    f"{f3(t['_exact_match_accuracy'])} |")
        for k, v in t.items():
            if not k.startswith("_"):
                per.append(f"| {a['model']} | {k} | {v['n_pos']} | {f3(v['AUROC'])} [{f3(v['AUROC_lo'])}–{f3(v['AUROC_hi'])}] | "
                           f"{f3(v['AP'])} | {f3(v['F1'])} | {f3(v['sensitivity'])} | {f3(v['specificity'])} |")
    hdr = ["", "| Model | Class | Test positives | AUROC [95% CI] | AP | F1 | Sens | Spec |", "|---|---|---|---|---|---|---|---|"]
    xai = ["", "Explainability audit (random heat-map: energy-in-box = box area, border = 0.36):", "",
           "| Run | Method | Class | n | Pointing game | Energy in box (random) | Border energy |", "|---|---|---|---|---|---|---|"]
    for p in sorted((RUNS / "cls").glob("*/xai_audit.json")):
        for meth, per_cls in json.loads(p.read_text()).items():
            for c, s in per_cls.items():
                xai.append(f"| {p.parent.name} | {meth} | {c} | {s['n']} | {f3(s['pointing'])} | "
                           f"{f3(s['energy_in'])} ({f3(s['box_area'])}) | {f3(s['border'])} |")
    return rows + hdr + per + xai


def det_tables():
    runs = {p.parents[1].name: json.loads(p.read_text()) for p in (RUNS / "det").glob("*/eval/metrics.json")}
    srcs = ("bd_h1", "mopg7", "dentex", "bd_c3")
    out = []
    for key, label in (("AP50", "mAP50 (IoU 0.5)"), ("AP_hit", "centre-hit mAP (box-size independent)"),
                       ("img_AUROC", "image-level AUROC")):
        out += ["", f"**{label}**", "", "| Run | Train sources | " + " | ".join(srcs) + " |", "|---|---|---|---|---|---|"]
        for name in sorted(runs):
            r = runs[name]
            cells = [f"{f3(r['results'].get(s, {}).get('_macro', {}).get(key))}{'' if s in r['train_sources'] else '*'}"
                     for s in srcs]
            out.append(f"| {name} | {'+'.join(r['train_sources'])} | " + " | ".join(cells) + " |")
    out += ["", "`*` = source never seen in training (external test).", "",
            "| Run | Test source | Class | GT boxes | AP50 [95% CI] | Centre-hit AP [95% CI] | AP50-95 | Image AUROC |",
            "|---|---|---|---|---|---|---|---|"]
    for name in sorted(runs):
        for s, res in runs[name]["results"].items():
            for c, v in res.items():
                if not c.startswith("_"):
                    out.append(f"| {name} | {s} | {c} | {v['n_gt']} | {f3(v['AP50'])} [{f3(v['AP50_lo'])}–{f3(v['AP50_hi'])}] | "
                               f"{f3(v.get('AP_hit'))} [{f3(v.get('AP_hit_lo'))}–{f3(v.get('AP_hit_hi'))}] | "
                               f"{f3(v['AP50_95'])} | {f3(v['img_AUROC'])} |")
    return out


def conformal_table():
    out = ["| Run | Setting | Source/class | Cal. positives | Test positives | Sensitivity | Specificity | Flagged |",
           "|---|---|---|---|---|---|---|---|"]
    local = ["| Run | Held-out source/class | " + " | ".join(f"n={n}" for n in (10, 25, 50, 100, 200)) + " |", "|---|---|---|---|---|---|---|"]
    for p in sorted((RUNS / "det").glob("*/eval/conformal_alpha0.10.json")):
        d, name = json.loads(p.read_text()), p.parents[1].name
        for part in ("in_domain", "cross_site"):
            for k, v in d[part].items():
                # k = floor(alpha (n+1)) = 0: no threshold below "flag everything" carries the guarantee
                cal = f"{v['n_cal_pos']}" + ("†" if int(d["alpha"] * (v["n_cal_pos"] + 1)) == 0 else "")
                out.append(f"| {name} | {part} | {k} | {cal} | {v['n_pos']} | {f3(v['sensitivity'])} | {f3(v['specificity'])} | {f3(v['flag_rate'])} |")
        for k, curve in d["local_n"].items():
            local.append(f"| {name} | {k} | " + " | ".join(
                f"{f3(curve[str(n)]['mean_sensitivity'])} / {f3(curve[str(n)]['mean_specificity'])} ({f3(curve[str(n)]['p_meets_target'])})"
                if str(n) in curve else "–" for n in (10, 25, 50, 100, 200)) + " |")
    ece = ["| Run | Source/class | ECE raw | ECE after Platt |", "|---|---|---|---|"]
    for p in sorted((RUNS / "det").glob("all_*/eval/conformal_alpha0.10.json")):
        for k, v in json.loads(p.read_text())["calibration"].items():
            ece.append(f"| {p.parents[1].name} | {k} | {f3(v['ece_raw'])} | {f3(v['ece_platt'])} |")
    return out + ["", "† too few calibration positives for the 90 % guarantee (needs ≥ 9): every image is flagged.", "",
                  "Local recalibration with n labelled images from the held-out site: mean sensitivity / mean specificity "
                  "(probability of reaching the 90 % target).", ""] + local + [
        "", "Expected calibration error of image-level scores on the test set (Platt scaling fitted on the "
        "calibration pool):", ""] + ece


def comparison_table():
    p = RUNS / "comparisons.json"
    if not p.exists():
        return ["(run compare.py to fill this section)"]
    out = ["| A → B | Test source | Finding | Positives | ΔAUROC [95% CI] | p |", "|---|---|---|---|---|---|"]
    for r in json.loads(p.read_text()):
        out.append(f"| {r['a']} → {r['b']} | {r['source']} | {r['finding']} | {r['pos']} | "
                   f"{r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p']:.3f} |")
    return out


def main():
    md = ["# Results (auto-generated by panoharmony/summarize.py)", "",
          f"Classes: {', '.join(CLASSES)}. Annotated per source: "
          + "; ".join(f"{s}: {', '.join(CLASSES[c] for c in v)}" for s, v in AVAILABLE.items()), "",
          "## 1. Thesis classifier (BD-H1, leakage-free split, thresholds tuned on validation)", "", *cls_table(), "",
          "## 2. Detection: in-domain and external (leave-one-source-out)", "", *det_tables(), "",
          "## 3. Conformal sensitivity guarantee (target 90 %)", "", *conformal_table(), "",
          "## 4. Masked vs naive loss: paired image-level ΔAUROC (bootstrap)", "", *comparison_table(), ""]
    (RUNS / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
