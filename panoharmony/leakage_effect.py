"""How much does duplicate leakage inflate a classifier's test score? Same model, same test set: compare AUROC on
test images that have a near-copy in the training split ("leaked") with those that do not ("clean").

usage: python -I panoharmony/leakage_effect.py RUNS_DIR cls_run [cls_run ...]
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from train_classifier import NAMES


def macro(y, p, f):
    ok = [c for c in range(y.shape[1]) if 0 < y[:, c].sum() < len(y)]
    return float(np.mean([f(y[:, c], p[:, c]) for c in ok]))


def main():
    runs = Path(sys.argv[1])
    rows = {r["uid"]: r for r in csv.DictReader(open(runs / "manifest.csv")) if r["source"] == "bd_h1"}
    train = {r["cluster"] for r in rows.values() if r["meta"] == "train"}  # the dataset's own (published) split
    rng = np.random.default_rng(0)
    for run in sys.argv[2:]:
        d = np.load(runs / "cls" / run / "probs.npz")
        leaked = np.array([rows[f[:-4]]["cluster"] in train for f in d["test_files"]])
        y, p = d["test_y"], d["test_p"]
        print(f"{run}: {len(y)} test images, {leaked.sum()} leaked, {(~leaked).sum()} clean")
        for c, n in enumerate(NAMES):
            a, b = (roc_auc_score(y[m, c], p[m, c]) for m in (leaked, ~leaked))
            print(f"   {n:12s} AUROC leaked {a:.3f} (pos {int(y[leaked, c].sum())}) | clean {b:.3f} (pos {int(y[~leaked, c].sum())})")
        for name, f in (("macro AUROC", roc_auc_score), ("macro AP", average_precision_score)):
            diffs = []
            for _ in range(2000):
                i = rng.choice(np.flatnonzero(leaked), leaked.sum())
                j = rng.choice(np.flatnonzero(~leaked), (~leaked).sum())
                diffs.append(macro(y[i], p[i], f) - macro(y[j], p[j], f))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            print(f"   {name}: leaked {macro(y[leaked], p[leaked], f):.3f} vs clean {macro(y[~leaked], p[~leaked], f):.3f}"
                  f"  difference {macro(y[leaked], p[leaked], f) - macro(y[~leaked], p[~leaked], f):+.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
