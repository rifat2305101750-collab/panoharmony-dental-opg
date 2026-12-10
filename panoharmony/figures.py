"""Paper figures that need only the prepared data (no trained models).

usage: python -I panoharmony/figures.py   ->  paper/figures/fig_duplicates.{png,pdf}
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import RAW, ROOT, UNIFIED
from dedup import orb, prep, ransac_matches

LINE = "#2a78d6"  # categorical slot 1 of the dataviz default palette
OUT = ROOT / "paper" / "figures"


def pick(pairs, src, target=300):
    """Verified pair of a source whose inlier count is closest to target (typical, not the most extreme case)."""
    a, b, n = min((p for p in pairs if p[0].startswith(src) and p[1].startswith(src)), key=lambda p: abs(int(p[2]) - target))
    return a, b, int(n)


def main():
    raw = {r["uid"]: RAW / r["raw_path"] for r in csv.DictReader(open(UNIFIED / "manifest.csv"))}
    pairs = list(csv.reader(open(UNIFIED / "duplicate_pairs.csv")))[1:]
    panels = [(*pick(pairs, "bd_h1"), "Mendeley four-disease set: offline-augmented copy"),
              (*pick(pairs, "mopg7"), "MOPG-7: same patient, two images"),
              (*pick(pairs, "bd_c3"), "Phone-camera set: same film photographed twice"),
              ("bd_h1_Cavities_1002", "bd_h1_Cavities_329", None, "Different patients, identical burned-in text")]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 2.1 * len(panels)))
    for ax, (a, b, n, title) in zip(axes, panels):
        ia, ib = prep(raw[a]), prep(raw[b])
        m = ransac_matches(orb(raw[a]), orb(raw[b]))
        h = max(ia.shape[0], ib.shape[0])
        canvas = np.full((h, ia.shape[1] + ib.shape[1] + 20), 255, np.uint8)
        canvas[:ia.shape[0], :ia.shape[1]] = ia
        canvas[:ib.shape[0], ia.shape[1] + 20:] = ib
        ax.imshow(canvas, cmap="gray", vmin=0, vmax=255)
        k = 0
        if m is not None:
            src, dst, ok = m
            k = int(ok.sum())
            idx = np.flatnonzero(ok)
            for i in rng.choice(idx, min(60, idx.size), replace=False) if idx.size else []:
                ax.plot([src[i, 0], dst[i, 0] + ia.shape[1] + 20], [src[i, 1], dst[i, 1]], color=LINE, lw=0.6, alpha=0.8)
        ax.set_title(f"{title} — {k if n is None else n} verified matches", fontsize=8, loc="left")
        ax.axis("off")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_duplicates.{ext}", dpi=300)
    print("wrote", OUT / "fig_duplicates.png", [p[:3] for p in panels])


if __name__ == "__main__":
    main()
