"""Printable sheet for a dentist: are BD-H1 "Wisdom" boxes impacted teeth? (decides the Wisdom -> impacted mapping)

50 boxes from 50 different radiographs (one per duplicate group), drawn at random with a fixed seed.
BD-H1 distributes its Wisdom images only as 640x640 squashes; they are shown stretched back to the usual 1.85:1 panoramic
shape (median of the full-resolution BD-H1 images in the same zip).

usage: python -I panoharmony/dentist_sheet.py [--n 50]
  -> dentist_review/BD-H1_Wisdom_review.pdf, dentist_review/items.csv (answer key + empty rating column)
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from PIL import Image

from common import RAW, ROOT

MANIFEST = ROOT / "kaggle_results" / "final" / "runs" / "manifest.csv"
OUT = ROOT / "dentist_review"
WISDOM = 3  # class index in the dataset's own data.yaml: ['Cavities', 'Damage', 'Infection', 'Wisdom']
ASPECT = 1.85
BOX = "#eb6834"
OPTIONS = ["Impacted (fully or partially)", "Erupted, not impacted", "Not a third molar", "Cannot tell"]


def boxes(label_file, cls):
    """Boxes (x1, y1, x2, y2, normalized) of one class from a YOLO file that mixes box and polygon lines."""
    out = []
    for line in Path(label_file).read_text().splitlines():
        p = line.split()
        if not p or int(p[0]) != cls:
            continue
        v = list(map(float, p[1:]))
        if len(v) == 4:
            out.append((v[0] - v[2] / 2, v[1] - v[3] / 2, v[0] + v[2] / 2, v[1] + v[3] / 2))
        elif len(v) >= 6 and len(v) % 2 == 0:
            out.append((min(v[0::2]), min(v[1::2]), max(v[0::2]), max(v[1::2])))
    return out


def sample(n, rng):
    """One image per duplicate group among BD-H1 images that carry a Wisdom box, then one Wisdom box per image."""
    groups = defaultdict(list)
    for r in csv.DictReader(open(MANIFEST)):
        if r["source"] == "bd_h1" and int(r["n_impacted"]) > 0:  # taxonomy v2: n_impacted counts Wisdom boxes
            groups[r["cluster"]].append(r)
    # labels and the 640x640 images live in the Roboflow folder as "<uid stem>_jpg.rf.<hash>.jpg"
    det = {p.name.split("_jpg.rf.")[0]: p for p in (RAW / "bd_h1" / "extracted").glob("*/Object detection/*/images/*.jpg")}
    items = []
    for c in rng.permutation(sorted(groups, key=int)):
        r = groups[c][rng.integers(len(groups[c]))]
        img = det[r["uid"].removeprefix("bd_h1_")]
        b = boxes(img.parents[1] / "labels" / f"{img.stem}.txt", WISDOM)
        if b:
            items.append(dict(r, image=img, box=b[rng.integers(len(b))]))
        if len(items) == n:
            return items
    raise SystemExit(f"only {len(items)} usable images")


def draw_item(fig, gs_row, k, it):
    im = Image.open(it["image"]).convert("L")
    W, H = round(640 * ASPECT), 640
    a = np.asarray(im.resize((W, H), Image.LANCZOS))
    x1, y1, x2, y2 = it["box"][0] * W, it["box"][1] * H, it["box"][2] * W, it["box"][3] * H
    ax = fig.add_subplot(gs_row[0])
    ax.imshow(a, cmap="gray")
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=BOX, lw=1.2))
    ax.set_axis_off()
    ax.set_title(f"Item {k}", loc="left", fontsize=9, fontweight="bold")
    # enlarged view: the box with one box-size of context on every side (at least 180 px)
    s = max(x2 - x1, y2 - y1, 60) * 1.5
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    ax = fig.add_subplot(gs_row[1])
    ax.imshow(a, cmap="gray", interpolation="lanczos")
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=BOX, lw=1.5))
    ax.set_xlim(max(cx - s, 0), min(cx + s, W))
    ax.set_ylim(min(cy + s, H), max(cy - s, 0))
    ax.set_axis_off()
    ax = fig.add_subplot(gs_row[2])
    ax.set_axis_off()
    ax.text(0, 0.95, "\n".join(f"☐  {o}" for o in OPTIONS), va="top", fontsize=8.5, linespacing=1.9)
    ax.text(0, 0.12, "Comment: ______________________", fontsize=8.5)


def cover(pdf, n):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.92, "Are these “Wisdom” boxes impacted teeth?", fontsize=17, fontweight="bold")
    fig.text(0.08, 0.88, "Annotation check for a public panoramic radiograph dataset (BD-H1, Mendeley wxv6h9p39g)",
             fontsize=10, color="#52514e")
    body = (
        f"Each of the {n} items shows one box that the dataset's annotators labelled “Wisdom”: on the whole\n"
        "panoramic radiograph (left) and enlarged (middle). The items come from {n} different radiographs.\n\n"
        "For each item, please tick ONE option for the tooth inside the box:\n\n"
        "   ☐  Impacted (fully or partially): the tooth has not erupted, or only partly, into its normal\n"
        "        position (covered by bone or soft tissue, or blocked by the neighbouring tooth).\n"
        "   ☐  Erupted, not impacted: a third molar in normal position.\n"
        "   ☐  Not a third molar (the box is on another tooth).\n"
        "   ☐  Cannot tell from this image.\n\n"
        "Please note:\n"
        "   •  The dataset distributes these radiographs only at low resolution (640 × 640 pixels, squeezed).\n"
        "       We stretched them back to the usual panoramic shape; fine detail is limited.\n"
        "   •  Some radiographs are mirrored, slightly rotated or speckled with noise: the dataset contains\n"
        "       augmented copies. Please judge the tooth, not the image quality.\n"
        "   •  It takes about 10 minutes. There are no right answers; “Cannot tell” is a valid answer.\n\n"
        "Your answers decide whether this dataset's “Wisdom” label can be merged with the “impacted tooth”\n"
        "label of other datasets in our study. You will be acknowledged in the paper if you wish.").replace("{n}", str(n))
    fig.text(0.08, 0.83, body, fontsize=10, va="top", linespacing=1.55)
    fig.text(0.08, 0.30, "Reviewer: ______________________________     Qualification: ______________________\n\n"
             "Date: ____________________     Years of experience reading panoramic radiographs: ________",
             fontsize=10, va="top", linespacing=1.6)
    fig.text(0.08, 0.06, "Study contact: Amzad Hossen Rifat, Department of CSE, Daffodil International University",
             fontsize=8.5, color="#52514e")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--per-page", type=int, default=5)
    a = ap.parse_args()
    items = sample(a.n, np.random.default_rng(0))
    OUT.mkdir(exist_ok=True)
    with PdfPages(OUT / "BD-H1_Wisdom_review.pdf") as pdf:
        cover(pdf, a.n)
        for p in range(0, a.n, a.per_page):
            fig = plt.figure(figsize=(8.27, 11.69))
            gs = fig.add_gridspec(a.per_page, 3, width_ratios=[1.85, 0.95, 1.25], left=0.04, right=0.98, top=0.97,
                                  bottom=0.03, hspace=0.25, wspace=0.06)
            for i, it in enumerate(items[p:p + a.per_page]):
                draw_item(fig, [gs[i, j] for j in range(3)], p + i + 1, it)
            pdf.savefig(fig)
            plt.close(fig)
    with open(OUT / "items.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "uid", "folder", "published_split", "duplicate_group", "box_x1", "box_y1", "box_x2", "box_y2",
                    "image", "rating", "comment"])
        for k, it in enumerate(items, 1):
            w.writerow([k, it["uid"], it["uid"].split("_")[2], it["meta"], it["cluster"],
                        *(f"{v:.4f}" for v in it["box"]), it["image"].relative_to(RAW).as_posix(), "", ""])
    print("wrote", OUT / "BD-H1_Wisdom_review.pdf", "and items.csv;", len({it["cluster"] for it in items}), "groups")


if __name__ == "__main__":
    # self-check: the label parser keeps box and polygon lines of the requested class only
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        t = Path(d) / "x.txt"
        t.write_text("3 0.5 0.5 0.2 0.4\n3 0.1 0.2 0.3 0.25 0.2 0.4\n0 0.5 0.5 0.1 0.1\n")
        got = boxes(t, 3)
        assert len(got) == 2 and np.allclose(got[0], (0.4, 0.3, 0.6, 0.7)) and np.allclose(got[1], (0.1, 0.2, 0.3, 0.4)), got
    main()
