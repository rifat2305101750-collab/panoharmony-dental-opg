"""Thesis fix: image-level multi-label classifier on BD-H1 with leakage-free splits, wide input, correct metrics.

Labels per X-ray = which of caries / periapical (infection) / third_molar (wisdom) / broken it contains.
Thresholds are tuned on validation, metrics (AUROC from probabilities, AP, F1, sensitivity, specificity,
bootstrap CIs) are reported on test.

usage: python -I panoharmony/train_classifier.py --model convnext_tiny
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import timm
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from common import AVAILABLE, CLASSES, RUNS, UNIFIED

SRC = "bd_h1"
CLS = AVAILABLE[SRC]  # unified ids used as the 4 classifier outputs
NAMES = [CLASSES[c] for c in CLS]


def split_files(scheme):
    """clean: our duplicate-aware split. provided: the dataset's own (post-augmentation) split, as in the thesis."""
    if scheme == "clean":
        return {s: sorted((UNIFIED / SRC / "images" / s).glob("*.jpg")) for s in ("train", "val", "test")}
    out = {"train": [], "val": [], "test": []}
    with open(UNIFIED / "manifest.csv") as f:
        for r in csv.DictReader(f):
            if r["source"] == SRC:
                folder = "excluded" if r["excluded"] == "1" else r["split"]
                out[{"train": "train", "valid": "val", "test": "test"}[r["meta"]]].append(
                    UNIFIED / SRC / "images" / folder / f"{r['uid']}.jpg")
    return out


class OPG(Dataset):
    def __init__(self, files, size, train):
        self.imgs = files
        self.y = np.zeros((len(self.imgs), len(CLS)), np.float32)
        for i, im in enumerate(self.imgs):
            lb = im.parents[2] / "labels" / im.parent.name / f"{im.stem}.txt"
            present = {int(l.split()[0]) for l in lb.read_text().splitlines() if l.strip()} if lb.exists() else set()
            self.y[i] = [c in present for c in CLS]
        aug = [T.RandomHorizontalFlip(), T.RandomAffine(3, translate=(0.03, 0.03), scale=(0.95, 1.05)),
               T.ColorJitter(0.2, 0.2)] if train else []
        self.tf = T.Compose([T.Resize(size), *aug, T.Grayscale(3), T.ToTensor(),
                             T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        with Image.open(self.imgs[i]) as im:
            return self.tf(im.convert("L")), self.y[i]


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.sigmoid(model(x.to(dev)).float()).cpu().numpy())
    return np.concatenate(out)


def tune_thresholds(y, p):
    th = []
    for c in range(y.shape[1]):
        prec, rec, t = precision_recall_curve(y[:, c], p[:, c])
        f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
        th.append(float(t[np.argmax(f1)]))
    return np.array(th)


def report(y, p, th, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    pred = (p >= th).astype(int)
    res = {}
    for c, name in enumerate(NAMES):
        yt, pt, pc = y[:, c], p[:, c], pred[:, c]
        boots = []
        for _ in range(n_boot):
            i = rng.integers(0, len(yt), len(yt))
            if 0 < yt[i].sum() < len(i):
                boots.append(roc_auc_score(yt[i], pt[i]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        res[name] = dict(n_pos=int(yt.sum()), AUROC=roc_auc_score(yt, pt), AUROC_lo=lo, AUROC_hi=hi,
                         AP=average_precision_score(yt, pt), F1=f1_score(yt, pc),
                         sensitivity=float((pc[yt == 1] == 1).mean()), specificity=float((pc[yt == 0] == 0).mean()),
                         accuracy=float((pc == yt).mean()), threshold=float(th[c]))
    res["_macro"] = {k: float(np.mean([res[n][k] for n in NAMES])) for k in ("AUROC", "AP", "F1", "sensitivity",
                                                                            "specificity", "accuracy")}
    res["_exact_match_accuracy"] = float((pred == y).all(1).mean())
    res["_n_test"] = int(len(y))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="convnext_tiny")
    ap.add_argument("--size", type=int, nargs=2, default=[384, 768], help="H W")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-scheme", choices=["clean", "provided"], default="clean")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = "cuda"
    out = RUNS / "cls" / f"{args.model}_{args.size[0]}x{args.size[1]}_{args.split_scheme}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    files = split_files(args.split_scheme)
    tr, va, te = OPG(files["train"], args.size, True), OPG(files["val"], args.size, False), OPG(files["test"], args.size, False)
    mk = lambda ds, sh: DataLoader(ds, args.batch, shuffle=sh, num_workers=args.workers, pin_memory=True,
                                   persistent_workers=args.workers > 0, drop_last=sh)
    tl, vl, tel = mk(tr, True), mk(va, False), mk(te, False)
    pos = tr.y.sum(0)
    pos_weight = torch.tensor(np.clip((len(tr) - pos) / np.maximum(pos, 1), 1, 10), device=dev)

    model = timm.create_model(args.model, pretrained=True, num_classes=len(CLS)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best, hist = -1, []
    for ep in range(args.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in tl:
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(model(x.to(dev, non_blocking=True)).float(), y.to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        pv = predict(model, vl, dev)
        val_map = float(np.mean([average_precision_score(va.y[:, c], pv[:, c]) for c in range(len(CLS))]))
        hist.append(dict(epoch=ep, train_loss=tot / len(tl), val_macro_AP=val_map, sec=time.time() - t0))
        print(json.dumps(hist[-1]), flush=True)
        if val_map > best:  # model selection on validation only
            best = val_map
            torch.save(model.state_dict(), out / "best.pt")

    model.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    pv, pt = predict(model, vl, dev), predict(model, tel, dev)
    th = tune_thresholds(va.y, pv)
    res = report(te.y, pt, th)
    np.savez_compressed(out / "probs.npz", val_p=pv, val_y=va.y, test_p=pt, test_y=te.y,
                        test_files=np.array([p.name for p in te.imgs]))
    (out / "metrics.json").write_text(json.dumps(dict(args=vars(args), history=hist, test=res), indent=2, default=float))
    print(json.dumps(res["_macro"]), "exact-match", round(res["_exact_match_accuracy"], 3), flush=True)


if __name__ == "__main__":
    main()
