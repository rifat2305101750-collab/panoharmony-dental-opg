"""Self-check: the availability mask reaches the YOLO class loss (per image, by source)."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from ultralytics.nn.tasks import DetectionModel

from common import AVAILABLE, LABEL_MAPS
from train import MaskedDetectionLoss

model = DetectionModel("yolo11n.yaml", nc=5, verbose=False)
model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
crit = MaskedDetectionLoss(model)
imgs = torch.zeros(2, 3, 64, 64)
preds = model(imgs)
batch = {"batch_idx": torch.tensor([0.0]), "cls": torch.tensor([[0.0]]), "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
         "im_file": ("/x/data/unified/mopg7/images/train/a.jpg", "/x/data/unified/dentex/images/train/b.jpg")}
loss_masked, _ = crit(preds, batch)
w = crit.class_weights.squeeze(1)
assert w[0].tolist() == [float(c in AVAILABLE["mopg7"]) for c in range(5)], w
assert w[1].tolist() == [float(c in AVAILABLE["dentex"]) for c in range(5)], w

# folder-aware mask: a BD-H1 Wisdom-folder image annotates only Wisdom; other BD-H1 folders keep the source mask
crit.folder_mask = True
crit(preds, {**batch, "im_file": ("/x/data/unified/bd_h1/images/train/bd_h1_Wisdom_7.jpg",
                                  "/x/data/unified/bd_h1/images/train/bd_h1_Cavities_7.jpg")})
w = crit.class_weights.squeeze(1)
assert w[0].tolist() == [float(c == LABEL_MAPS["bd_h1"]["Wisdom"]) for c in range(5)], w
assert w[1].tolist() == [float(c in AVAILABLE["bd_h1"]) for c in range(5)], w
crit.folder_mask = False

crit.source_masks = {s: torch.ones(5) for s in AVAILABLE}  # no masking -> larger class loss on the same predictions
loss_full, _ = crit(preds, batch)
assert loss_full[1] > loss_masked[1], (loss_full, loss_masked)
print("masked-loss self-check OK", [round(float(x), 3) for x in (loss_masked[1], loss_full[1])])
