"""Train a YOLO detector on harmonized sources, optionally with the availability-masked class loss.

Example:
    python -I panoharmony/train.py --name masked_all --sources bd_h1 mopg7 dentex --masked
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import yaml
from ultralytics import YOLO
from ultralytics.nn import tasks
from ultralytics.utils.loss import v8DetectionLoss

from common import AVAILABLE, CLASSES, LABEL_MAPS, RUNS, UNIFIED, source_of


class MaskedDetectionLoss(v8DetectionLoss):
    """YOLO loss whose class BCE ignores classes the image's source never annotates (no false 'background')."""

    folder_mask = False  # --folder-mask: BD-H1 "Wisdom"-folder images annotate only Wisdom (see key)

    def __init__(self, model):
        super().__init__(model)
        avail = dict(AVAILABLE, bd_h1_wisdom_folder=[LABEL_MAPS["bd_h1"]["Wisdom"]])
        self.source_masks = {
            s: torch.tensor([float(c in a) for c in range(self.nc)], device=self.device) for s, a in avail.items()
        }

    def key(self, f):
        # BD-H1 labels follow its folders: 2,166 of 2,167 Wisdom-folder images carry a Wisdom box, almost none another finding
        s = source_of(f)
        return "bd_h1_wisdom_folder" if self.folder_mask and s == "bd_h1" and "_Wisdom_" in Path(f).name else s

    def get_assigned_targets_and_loss(self, preds, batch, **kwargs):
        # reuses Ultralytics' class_weights hook: (bs, 1, nc) broadcasts over anchors
        self.class_weights = torch.stack([self.source_masks[self.key(f)] for f in batch["im_file"]]).unsqueeze(1)
        return super().get_assigned_targets_and_loss(preds, batch, **kwargs)


def write_data_yaml(name, sources):
    cfg = {
        "path": str(UNIFIED),
        "train": [f"{s}/train_one.txt" for s in sources],  # one image per duplicate cluster
        "val": [f"{s}/images/val" for s in sources],
        "names": dict(enumerate(CLASSES)),
    }
    path = RUNS / "data_yamls" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--sources", nargs="+", required=True, choices=sorted(AVAILABLE))
    ap.add_argument("--masked", action="store_true", help="availability-masked class loss")
    ap.add_argument("--folder-mask", action="store_true",
                    help="masked loss that also treats BD-H1 Wisdom-folder images as annotating only Wisdom")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=1.0, help="train on a fraction (smoke tests)")
    args = ap.parse_args()

    if args.masked or args.folder_mask:
        MaskedDetectionLoss.folder_mask = args.folder_mask
        tasks.DetectionModel.init_criterion = lambda self: MaskedDetectionLoss(self)

    data = write_data_yaml(args.name, args.sources)
    YOLO(args.model).train(
        data=str(data),
        project=str(RUNS / "det"),
        name=args.name,
        exist_ok=True,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        seed=args.seed,
        fraction=args.fraction,
        # mosaic would mix tiles from different sources and break the per-image availability mask;
        # it is off for every method so comparisons stay fair
        mosaic=0.0,
        mixup=0.0,
        close_mosaic=0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.3,
        degrees=3.0,
        translate=0.05,
        scale=0.25,
        fliplr=0.5,
        cos_lr=True,
        val=False,  # last.pt is evaluated for every method: the standard validator counts unannotated classes as FPs
        plots=False,
        amp=True,
        deterministic=False,
        verbose=False,
    )


if __name__ == "__main__":
    main()
