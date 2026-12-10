"""Site-adaptive conformal sensitivity guarantees on image-level detector scores.

For each class: threshold = k-th smallest calibration-positive score, k = floor(alpha * (n_pos + 1)).
If calibration and test are exchangeable, a new positive X-ray is missed with probability <= alpha.

Reports (alpha = 0.10 -> target sensitivity 90 %):
  in_domain  : calibrate on a training source's val split, test on its test split
  cross_site : calibrate on the pooled val splits of the training sources, test on a held-out source
  local_n    : recalibrate with n labelled X-rays from the held-out site (random draws), test on the rest
plus Platt-scaled probabilities and ECE (expected calibration error) before/after.

usage: python -I panoharmony/conformal.py --eval-dir runs/det/<run>/eval --train-sources ... --test-sources ...
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from sklearn.linear_model import LogisticRegression

from common import AVAILABLE, CLASSES


def threshold(pos_scores, alpha):
    k = int(np.floor(alpha * (len(pos_scores) + 1)))
    return 0.0 if k == 0 else float(np.sort(pos_scores)[k - 1])  # k == 0: guarantee needs flagging everything


def outcome(scores, labels, lam):
    flag = scores >= lam
    pos = labels == 1
    return dict(sensitivity=float(flag[pos].mean()) if pos.any() else np.nan,
                specificity=float((~flag[~pos]).mean()) if (~pos).any() else np.nan,
                flag_rate=float(flag.mean()), n_pos=int(pos.sum()), n=int(len(labels)))


def ece(p, y, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def platt(cal_s, cal_y, test_s):
    lg = lambda s: np.log(np.clip(s, 1e-4, 1 - 1e-4) / (1 - np.clip(s, 1e-4, 1 - 1e-4)))[:, None]
    if cal_y.min() == cal_y.max():
        return test_s
    return LogisticRegression(C=1e4).fit(lg(cal_s), cal_y).predict_proba(lg(test_s))[:, 1]


def load(eval_dir, src, split):
    f = Path(eval_dir) / f"scores_{src}_{split}.npz"
    if not f.exists():
        return None
    d = np.load(f)
    return d["scores"], d["labels"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--train-sources", nargs="+", required=True)
    ap.add_argument("--test-sources", nargs="+", required=True)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--n-local", type=int, nargs="+", default=[10, 25, 50, 100, 200])
    ap.add_argument("--repeats", type=int, default=500)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    trained = set().union(*(AVAILABLE[s] for s in args.train_sources))
    out = {"alpha": args.alpha, "in_domain": {}, "cross_site": {}, "local_n": {}, "calibration": {}}

    cal = {s: load(args.eval_dir, s, "val") for s in args.train_sources}
    for src in args.test_sources:
        test = load(args.eval_dir, src, "test")
        if test is None:
            continue
        ts, tl = test
        held_out = src not in args.train_sources
        for c in sorted(set(AVAILABLE[src]) & trained):
            name = f"{src}/{CLASSES[c]}"
            # calibration pool: the source's own val (in-domain) or the training sources' val (cross-site)
            pool = [cal[s] for s in ([src] if not held_out else args.train_sources) if cal[s] is not None and c in AVAILABLE[s]]
            if not pool:
                continue
            cs = np.concatenate([p[0][:, c] for p in pool])
            cy = np.concatenate([p[1][:, c] for p in pool])
            lam = threshold(cs[cy == 1], args.alpha)
            (out["cross_site" if held_out else "in_domain"])[name] = dict(threshold=lam, n_cal_pos=int(cy.sum()),
                                                                           **outcome(ts[:, c], tl[:, c], lam))
            out["calibration"][name] = dict(ece_raw=ece(ts[:, c], tl[:, c]),
                                            ece_platt=ece(platt(cs, cy, ts[:, c]), tl[:, c]))
            if held_out:
                # local recalibration: n labelled X-rays from the new site (val + test pooled), test on the rest
                local = [load(args.eval_dir, src, sp) for sp in ("val", "test")]
                ls = np.concatenate([x[0][:, c] for x in local if x is not None])
                ly = np.concatenate([x[1][:, c] for x in local if x is not None])
                curve = {}
                for n in args.n_local:
                    if n >= len(ls) - 20:
                        continue
                    res = []
                    for _ in range(args.repeats):
                        perm = rng.permutation(len(ls))
                        a, b = perm[:n], perm[n:]
                        res.append(outcome(ls[b], ly[b], threshold(ls[a][ly[a] == 1], args.alpha)))
                    sens = np.array([r["sensitivity"] for r in res])
                    curve[n] = dict(mean_sensitivity=float(np.nanmean(sens)),
                                    p_meets_target=float(np.nanmean(sens >= 1 - args.alpha)),
                                    mean_flag_rate=float(np.mean([r["flag_rate"] for r in res])),
                                    mean_specificity=float(np.nanmean([r["specificity"] for r in res])))
                out["local_n"][name] = curve

    path = Path(args.eval_dir) / f"conformal_alpha{args.alpha:.2f}.json"
    path.write_text(json.dumps(out, indent=2))
    for part in ("in_domain", "cross_site"):
        for k, v in out[part].items():
            print(f"{part:10s} {k:25s} sens {v['sensitivity']:.3f}  spec {v['specificity']:.3f}  "
                  f"flag {v['flag_rate']:.3f}  (n_pos {v['n_pos']})")
    for k, curve in out["local_n"].items():
        print("local", k, {n: round(v["mean_sensitivity"], 3) for n, v in curve.items()})


if __name__ == "__main__":
    main()
