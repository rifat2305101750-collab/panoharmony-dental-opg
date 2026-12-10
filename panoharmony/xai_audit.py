"""Quantitative explainability audit of the image-level classifiers against ground-truth lesion boxes.

For every test X-ray that truly contains class c, a heat-map for c is scored by:
  pointing  : the hottest pixel lies inside a ground-truth box of class c
  energy_in : share of heat-map energy inside the class-c boxes (energy-based pointing game)
  box_area  : share of the image those boxes cover (what a random heat-map would score on energy_in)
  border    : share of energy in the outer 10 % frame of the image (shortcut check: no teeth there)

usage: python -I panoharmony/xai_audit.py --run runs/cls/convnext_tiny_384x768_clean_s0 --model convnext_tiny
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import timm
import torch
from PIL import Image
from pytorch_grad_cam import EigenCAM, GradCAM, GradCAMPlusPlus, HiResCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from train_classifier import CLS, NAMES, OPG, split_files

METHODS = {"GradCAM": GradCAM, "GradCAM++": GradCAMPlusPlus, "HiResCAM": HiResCAM, "EigenCAM": EigenCAM}


def target_layer(model, name):
    if name.startswith("convnext"):
        return model.stages[-1]
    if name.startswith("resnet"):
        return model.layer4
    return model.conv_head  # efficientnet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-images", type=int, default=400)
    args = ap.parse_args()
    run = Path(args.run)
    cfg = json.loads((run / "metrics.json").read_text())["args"]
    size = cfg["size"]

    model = timm.create_model(args.model, pretrained=False, num_classes=len(CLS))
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu"))
    model = model.cuda().eval()
    ds = OPG(split_files(cfg["split_scheme"])["test"], size, False)
    H, W = size
    frame = np.ones((H, W), bool)
    frame[int(0.1 * H):int(0.9 * H), int(0.1 * W):int(0.9 * W)] = False

    rows = {m: {n: [] for n in NAMES} for m in METHODS}
    cams = {m: cls(model=model, target_layers=[target_layer(model, args.model)]) for m, cls in METHODS.items()}
    # random sample: test files are sorted by class folder, so the first N would all be "Cavities" images
    for i in np.random.default_rng(0).permutation(len(ds))[:args.max_images]:
        x, y = ds[i]
        im = ds.imgs[i]
        lab = im.parents[2] / "labels" / im.parent.name / f"{im.stem}.txt"
        boxes = np.loadtxt(lab, ndmin=2) if lab.exists() and lab.stat().st_size else np.zeros((0, 5))
        for k, c in enumerate(CLS):
            if not y[k]:
                continue
            mask = np.zeros((H, W), bool)
            for _, xc, yc, bw, bh in boxes[boxes[:, 0] == c]:
                mask[int((yc - bh / 2) * H):int(np.ceil((yc + bh / 2) * H)),
                     int((xc - bw / 2) * W):int(np.ceil((xc + bw / 2) * W))] = True
            for m, cam in cams.items():
                g = cam(input_tensor=x[None].cuda(), targets=[ClassifierOutputTarget(k)])[0]
                e = g.sum() + 1e-9
                rows[m][NAMES[k]].append(dict(pointing=bool(mask.flat[g.argmax()]), energy_in=float(g[mask].sum() / e),
                                              box_area=float(mask.mean()), border=float(g[frame].sum() / e)))
    summary = {m: {n: {k: float(np.mean([r[k] for r in v])) for k in ("pointing", "energy_in", "box_area", "border")}
                   | {"n": len(v)} for n, v in per.items() if v} for m, per in rows.items()}
    (run / "xai_audit.json").write_text(json.dumps(summary, indent=2))
    for m, per in summary.items():
        for n, s in per.items():
            print(f"{m:10s} {n:12s} n={s['n']:3d} pointing {s['pointing']:.2f}  energy_in {s['energy_in']:.2f} "
                  f"(random {s['box_area']:.2f})  border {s['border']:.2f}")


if __name__ == "__main__":
    main()
