"""Paired comparison of two detector runs on the same test images: delta image-level AUROC (B - A) per source and
finding, with a paired-bootstrap 95% CI and two-sided p-value.

usage: python -I panoharmony/compare.py RUNS_DIR runA runB [runA2 runB2 ...]   (pairs, e.g. ho_dentex_naive ho_dentex_masked)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from sklearn.metrics import roc_auc_score

from common import AVAILABLE, CLASSES


def paired_delta(y, sa, sb, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = roc_auc_score(y, sb) - roc_auc_score(y, sa)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            boots.append(roc_auc_score(y[i], sb[i]) - roc_auc_score(y[i], sa[i]))
    boots = np.array(boots)
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    return d, *np.percentile(boots, [2.5, 97.5]), p


def main():
    runs, pairs = Path(sys.argv[1]), list(zip(sys.argv[2::2], sys.argv[3::2]))
    out = []
    print(f"{'A -> B':42s} {'test':7s} {'finding':12s} {'pos':>4s} {'AUROC A':>7s} {'AUROC B':>7s} {'delta [95% CI]':>24s} {'p':>6s}")
    for a, b in pairs:
        ea, eb = runs / "det" / a / "eval", runs / "det" / b / "eval"
        trained = set().union(*(AVAILABLE[s] for s in json.loads((ea / "metrics.json").read_text())["train_sources"]))
        for f in sorted(ea.glob("scores_*_test.npz")):
            src = f.stem[len("scores_"):-len("_test")]
            da, db = np.load(f), np.load(eb / f.name)
            assert (da["files"] == db["files"]).all(), "runs were evaluated on different images"
            for c in sorted(set(AVAILABLE[src]) & trained):
                y = da["labels"][:, c]
                if 0 < y.sum() < len(y):
                    d, lo, hi, p = paired_delta(y, da["scores"][:, c], db["scores"][:, c])
                    out.append(dict(a=a, b=b, source=src, finding=CLASSES[c], pos=int(y.sum()), delta=d, lo=lo, hi=hi, p=p))
                    print(f"{a + ' -> ' + b:42s} {src:7s} {CLASSES[c]:12s} {int(y.sum()):4d} "
                          f"{roc_auc_score(y, da['scores'][:, c]):7.3f} {roc_auc_score(y, db['scores'][:, c]):7.3f} "
                          f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] {p:6.3f}")
    (runs / "comparisons.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
