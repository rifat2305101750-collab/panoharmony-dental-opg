"""Source-aware detection evaluation.

AP is computed per test source only for classes that source annotates (and the model was trained on),
so a class a dataset never labels can neither be rewarded nor punished. Also saves image-level
per-class scores (max box confidence) for calibration / conformal analysis.

Example:
    python -I panoharmony/evaluate.py --weights runs/det/masked_all/weights/last.pt \
        --train-sources bd_h1 mopg7 dentex --test-sources bd_h1 mopg7 dentex bd_c3
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from common import AVAILABLE, CLASSES, UNIFIED

IOUS = np.linspace(0.5, 0.95, 10)


def load_split(src, split):
    imgs = sorted((UNIFIED / src / "images" / split).glob("*.jpg"))
    gts = []
    for im in imgs:
        lb = UNIFIED / src / "labels" / split / f"{im.stem}.txt"
        a = np.loadtxt(lb, ndmin=2) if lb.exists() and lb.stat().st_size else np.zeros((0, 5))
        xy = a[:, 1:3] - a[:, 3:5] / 2
        gts.append(np.concatenate([a[:, :1], xy, xy + a[:, 3:5]], 1))  # cls, x1, y1, x2, y2 (normalized)
    return imgs, gts


def cap_per_class(p, k):
    """Keep the k most confident boxes of each class. COCO's maxDets is per image AND class; Ultralytics' max_det is
    shared by all classes, so a model that fires many boxes of one class pushes out (zero-scores) the others."""
    p = p[np.argsort(-p[:, 1], kind="stable")]
    rank = np.zeros(len(p), int)
    for c in np.unique(p[:, 0]):
        rank[p[:, 0] == c] = np.arange((p[:, 0] == c).sum())
    return p[rank < k]


def predict(model, imgs, imgsz, bs=16, per_class=100, max_det=1000):
    out, full = [], 0
    for i in range(0, len(imgs), bs):  # Ultralytics runs a list source as ONE batch (443 images -> OOM)
        for r in model.predict([str(p) for p in imgs[i:i + bs]], imgsz=imgsz, conf=0.001, iou=0.6, max_det=max_det,
                               verbose=False, half=True):
            b = r.boxes
            full += len(b) >= max_det
            out.append(cap_per_class(np.concatenate([b.cls.cpu().numpy()[:, None], b.conf.cpu().numpy()[:, None],
                                                     b.xyxyn.cpu().numpy()], 1), per_class) if len(b) else np.zeros((0, 6)))
    print(f"images that hit the {max_det}-box cap: {full}/{len(imgs)}", flush=True)
    return out


def iou(a, b):
    """IoU between (n,4) and (m,4) xyxy boxes; normalized coords give the same IoU as pixels."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), 2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], 1)
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-12)


def center_hit(a, b):
    """(n,m) True where the centre of box a_i lies in b_j or the centre of b_j lies in a_i.
    Invariant to annotation granularity (a lesion box inside a whole-tooth box still hits)."""
    inside = lambda pts, boxes: ((pts[:, None, 0] >= boxes[None, :, 0]) & (pts[:, None, 0] <= boxes[None, :, 2])
                                 & (pts[:, None, 1] >= boxes[None, :, 1]) & (pts[:, None, 1] <= boxes[None, :, 3]))
    ca, cb = (a[:, :2] + a[:, 2:]) / 2, (b[:, :2] + b[:, 2:]) / 2
    return inside(ca, b) | inside(cb, a).T


def match(pred, gt, c):
    """Greedy COCO-style matching for class c. Returns (conf (n,), tp (n, len(IOUS) + 1), n_gt);
    the last tp column uses the centre-hit criterion instead of an IoU threshold."""
    p, g = pred[pred[:, 0] == c], gt[gt[:, 0] == c]
    p = p[np.argsort(-p[:, 1], kind="stable")]
    tp = np.zeros((len(p), len(IOUS) + 1), bool)
    if len(p) and len(g):
        ious = iou(p[:, 2:], g[:, 1:])
        crits = [ious >= thr for thr in IOUS] + [center_hit(p[:, 2:], g[:, 1:])]
        for t, ok in enumerate(crits):
            used = np.zeros(len(g), bool)
            for i in range(len(p)):
                cand = np.where(~used & ok[i])[0]
                if len(cand):
                    j = cand[np.argmax(ious[i, cand])]
                    used[j] = tp[i, t] = True
    return p[:, 1], tp, len(g)


def ap(conf, tp, n_gt):
    """COCO 101-point interpolated AP for one class and one IoU threshold."""
    if n_gt == 0:
        return np.nan
    if len(conf) == 0:
        return 0.0
    o = np.argsort(-conf, kind="stable")
    tpc = np.cumsum(tp[o])
    rec = tpc / n_gt
    prec = np.maximum.accumulate((tpc / np.arange(1, len(o) + 1))[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.where(idx < len(prec), prec[np.minimum(idx, len(prec) - 1)], 0).mean())


def evaluate_class(per_img, n_boot, rng):
    """per_img: list of (conf, tp, n_gt) per image. Returns AP50, AP50-95, centre-hit AP and bootstrap 95% CIs."""
    conf = np.concatenate([x[0] for x in per_img])
    tp = np.concatenate([x[1] for x in per_img]) if conf.size else np.zeros((0, len(IOUS) + 1), bool)
    n_gt = sum(x[2] for x in per_img)
    out = {"AP50": ap(conf, tp[:, 0], n_gt), "AP_hit": ap(conf, tp[:, -1], n_gt),
           "AP50_95": float(np.nanmean([ap(conf, tp[:, t], n_gt) for t in range(len(IOUS))])), "n_gt": int(n_gt)}
    boots = {"AP50": [], "AP_hit": []}
    for _ in range(n_boot):
        sel = [per_img[i] for i in rng.integers(0, len(per_img), len(per_img))]
        n = sum(x[2] for x in sel)
        if n:
            c = np.concatenate([x[0] for x in sel])
            for k, col in (("AP50", 0), ("AP_hit", -1)):
                boots[k].append(ap(c, np.concatenate([x[1][:, col] for x in sel]), n))
    for k, v in boots.items():
        out[f"{k}_lo"], out[f"{k}_hi"] = (float(x) for x in (np.percentile(v, [2.5, 97.5]) if v else (np.nan, np.nan)))
    return out


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--weights", required=True)
    ap_.add_argument("--train-sources", nargs="+", required=True)
    ap_.add_argument("--test-sources", nargs="+", required=True)
    ap_.add_argument("--splits", nargs="+", default=["val", "test"])
    ap_.add_argument("--imgsz", type=int, default=800)
    ap_.add_argument("--n-boot", type=int, default=1000)
    ap_.add_argument("--out", default=None)
    args = ap_.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    trained = set().union(*(AVAILABLE[s] for s in args.train_sources))
    out_dir = Path(args.out or Path(args.weights).parents[1] / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    report = {"weights": args.weights, "train_sources": args.train_sources, "classes": CLASSES, "results": {}}

    for src in args.test_sources:
        for split in args.splits:
            imgs, gts = load_split(src, split)
            if not imgs:
                continue
            preds = predict(model, imgs, args.imgsz)
            # image-level score per class = highest box confidence (0 if no box)
            scores = np.zeros((len(imgs), len(CLASSES)))
            labels = np.zeros((len(imgs), len(CLASSES)), int)
            for i, (p, g) in enumerate(zip(preds, gts)):
                for c in range(len(CLASSES)):
                    s = p[p[:, 0] == c, 1]
                    scores[i, c] = s.max() if s.size else 0.0
                    labels[i, c] = int((g[:, 0] == c).any())
            # every box (image index, cls, conf, x1, y1, x2, y2 normalized) so new metrics need no GPU
            boxes = np.concatenate([np.c_[np.full(len(p), i), p] for i, p in enumerate(preds)] or [np.zeros((0, 7))])
            np.savez_compressed(out_dir / f"scores_{src}_{split}.npz", scores=scores, labels=labels,
                                files=np.array([p.name for p in imgs]), boxes=boxes)
            if split != "test":
                continue
            res = {}
            for c in sorted(set(AVAILABLE[src]) & trained):
                r = evaluate_class([match(p, g, c) for p, g in zip(preds, gts)], args.n_boot, rng)
                y = labels[:, c]
                r["img_pos"] = int(y.sum())
                r["img_AUROC"] = float(roc_auc_score(y, scores[:, c])) if 0 < y.sum() < len(y) else np.nan
                r["img_AP"] = float(average_precision_score(y, scores[:, c])) if y.sum() else np.nan
                res[CLASSES[c]] = r
            res["_macro"] = {k: float(np.nanmean([v[k] for v in res.values()]))
                             for k in ("AP50", "AP_hit", "AP50_95", "img_AUROC")}
            res["_n_images"] = len(imgs)
            report["results"][src] = res
            print(src, json.dumps({k: (round(v["AP50"], 3) if k != "_n_images" else v) for k, v in res.items()}),
                  flush=True)

    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
