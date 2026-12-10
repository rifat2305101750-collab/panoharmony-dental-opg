"""Build the harmonized, leakage-aware dataset: data/unified/<source>/{images,labels}/{train,val,test}.

Steps: read originals only -> map labels to the unified taxonomy -> find near-duplicates
(DINOv2 + pHash candidates confirmed by ORB/RANSAC, see dedup.py; catches rotated, zoomed, flipped,
brightness-changed copies) -> split by duplicate cluster
(70/10/20 unless the source ships a split) -> drop test images that duplicate any training image
-> write grayscale JPEGs (longest side 1280 px) and YOLO labels -> write manifest + audit report.

usage: python -I panoharmony/prepare_data.py [--sources bd_h1 bd_c3 mopg7 dentex]
"""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import imagehash
import numpy as np
import yaml
from PIL import Image, ImageOps

from common import AVAILABLE, CLASSES, LABEL_MAPS, RAW, UNIFIED
from dedup import candidate_pairs, embed, inliers, orb

MAX_SIDE = 1280
SPLIT = (0.7, 0.1, 0.2)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}  # MOPG-7 mixes jpg, jpeg and bmp


# ---------------------------------------------------------------- readers
# Each reader yields dicts: uid, path, boxes [(unified_cls, x1, y1, x2, y2) normalized], split (or None), meta


def yolo_boxes(txt, label_map):
    """YOLO label lines -> (cls, x1, y1, x2, y2). A line is either a box (cls xc yc w h) or, in Roboflow exports,
    a polygon (cls x1 y1 x2 y2 ... xn yn), which becomes its bounding box (half of BD-H1's Infection labels)."""
    boxes = []
    for line in Path(txt).read_text(errors="ignore").splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c = label_map.get(int(float(p[0])))
        if c is None:
            continue
        v = list(map(float, p[1:]))
        if len(v) == 4:
            xc, yc, w, h = v
            boxes.append((c, xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
        elif len(v) >= 6 and len(v) % 2 == 0:
            xs, ys = v[0::2], v[1::2]
            boxes.append((c, min(xs), min(ys), max(xs), max(ys)))
    return boxes


def read_bd_c3():
    d = RAW / "bd_c3"
    for img in sorted(d.glob("*.jpg"), key=lambda p: int(p.stem)):
        txt = img.with_suffix(".txt")
        if not txt.exists() or txt.read_text(errors="ignore").lstrip().startswith("{"):
            continue  # 178 has no label in the release; "{" = a server error page saved by a failed download
        yield dict(uid=f"bd_c3_{img.stem}", path=img, boxes=yolo_boxes(txt, LABEL_MAPS["bd_c3"]),
                   split="test", meta="")


def read_mopg7():
    d = next((RAW / "mopg7").rglob("labels_yolo")).parent
    for split in ("train", "val", "test"):
        for img in sorted(p for p in (d / "images" / split).iterdir() if p.suffix.lower() in IMG_EXT):
            txt = d / "labels_yolo" / split / f"{img.stem}.txt"
            stem = img.stem.lower()
            center = ("ibnsina" if stem.startswith("ibn") else "niramoy" if stem.startswith("nir")
                      else "healthcity" if stem.startswith("h") else "sonia")
            yield dict(uid=f"mopg7_{img.stem}", path=img, boxes=yolo_boxes(txt, LABEL_MAPS["mopg7"]) if txt.exists() else [],
                       split=split, meta=center)


def coco_dentex(js, img_dir):
    d = json.loads(Path(js).read_text())
    anns = defaultdict(list)
    for a in d["annotations"]:
        anns[a["image_id"]].append(a)
    for im in d["images"]:
        w, h = im["width"], im["height"]
        boxes = []
        for a in anns[im["id"]]:
            x, y, bw, bh = a["bbox"]
            boxes.append((LABEL_MAPS["dentex"][a["category_id_3"]], x / w, y / h, (x + bw) / w, (y + bh) / h))
        yield dict(uid=f"dentex_{Path(im['file_name']).stem}", path=Path(img_dir) / im["file_name"], boxes=boxes,
                   split=None, meta="")


def read_dentex():
    tr = next((RAW / "dentex_train").rglob("train_quadrant_enumeration_disease.json"))
    yield from coco_dentex(tr, tr.parent / "xrays")
    val_dir = RAW / "dentex" / "val_extracted"
    if not val_dir.exists():
        zipfile.ZipFile(RAW / "dentex" / "validation_data.zip").extractall(val_dir)
    yield from coco_dentex(RAW / "dentex" / "validation_triple.json", next(val_dir.rglob("xrays")))


def read_bd_h1():
    """Roboflow export of 10,000 images that were augmented from ~4,000 originals BEFORE the provided split.
    We ignore the provided split (kept in meta for the leakage experiment) and re-split by duplicate cluster."""
    root = RAW / "bd_h1" / "extracted"
    if not root.exists():
        zipfile.ZipFile(RAW / "bd_h1" / "bd_h1.zip").extractall(root)
    det = next(root.rglob("data.yaml")).parent
    names = yaml.safe_load((det / "data.yaml").read_text())["names"]
    names = names if isinstance(names, list) else [names[k] for k in sorted(names)]
    label_map = {i: LABEL_MAPS["bd_h1"][n] for i, n in enumerate(names)}
    # the Roboflow detection images are the classification images squashed to 640x640 (verified: corr 1.0),
    # so the normalized boxes apply to the full-resolution classification image of the same name
    full = {p.stem: p for p in root.rglob("Classification/*/*/*.jpg")}
    for split in ("train", "valid", "test"):
        for img in sorted((det / split / "images").glob("*.jpg")):
            base = img.name.split("_jpg.rf.")[0]
            txt = det / split / "labels" / f"{img.stem}.txt"
            yield dict(uid=f"bd_h1_{base}", path=full.get(base, img),
                       boxes=yolo_boxes(txt, label_map) if txt.exists() else [], split=None, meta=split)


READERS = {"bd_h1": read_bd_h1, "bd_c3": read_bd_c3, "mopg7": read_mopg7, "dentex": read_dentex}


# ---------------------------------------------------------------- duplicates


def fingerprint(img):
    g = ImageOps.equalize(img.convert("L"))
    h = lambda im: int(str(imagehash.phash(im)), 16)
    return h(g), h(ImageOps.mirror(g))


def find_clusters(recs, max_bits=10, min_inliers=30):
    """Union-find over confirmed near-duplicates. Candidates: DINOv2 nearest neighbours + pHash; a pair is a
    duplicate only if >= min_inliers ORB matches agree on one rotation/scale/shift (same X-ray scored 56-1432,
    different patients 3-14 in our calibration)."""
    n = len(recs)
    paths = [r["path"] for r in recs]
    e, em = embed(paths)
    cands = {(i, j): mir for i, j, mir in candidate_pairs(e, em)}
    hashes = np.array([r["ph"] for r in recs], np.uint64)
    mirrors = np.array([r["ph_m"] for r in recs], np.uint64)
    popcount = getattr(np, "bitwise_count", None) or (  # numpy < 2 (Kaggle images may lag) has no bitwise_count
        lambda x: np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(1))
    for i in range(n):
        d, dm = popcount(hashes[i + 1:] ^ hashes[i]), popcount(mirrors[i + 1:] ^ hashes[i])
        for j in np.nonzero(np.minimum(d, dm) <= max_bits)[0] + i + 1:
            cands.setdefault((i, int(j)), bool(dm[j - i - 1] < d[j - i - 1]))
    print(f"verifying {len(cands)} candidate pairs with ORB+RANSAC", flush=True)
    with ThreadPoolExecutor(8) as ex:
        feats = list(ex.map(orb, paths))
        items = list(cands.items())
        counts = list(ex.map(lambda it: inliers(feats[it[0][0]], orb(paths[it[0][1]], True) if it[1] else feats[it[0][1]]),
                             items))
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    for ((i, j), _), c in zip(items, counts):
        if c >= min_inliers:
            pairs.append((recs[i]["uid"], recs[j]["uid"], c))
            parent[find(i)] = find(j)
    return [find(i) for i in range(n)], pairs


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=list(READERS))
    ap.add_argument("--from-manifest", help="reuse split/excluded/cluster of an earlier run's manifest.csv")
    args = ap.parse_args()

    def load_meta(r):
        try:
            with Image.open(r["path"]) as im:
                im.load()
                r["w"], r["h"] = im.size
                r["ph"], r["ph_m"] = fingerprint(im)
            return r
        except Exception as e:  # unreadable image in the published dataset
            print("skip unreadable", r["path"], e)
            return None

    recs = []
    with ThreadPoolExecutor(8) as ex:
        for src in args.sources:
            got = [r for r in ex.map(load_meta, READERS[src]()) if r is not None]
            for r in got:
                r["src"] = src
            recs += got
            print(src, "originals:", len(got), flush=True)

    if args.from_manifest:  # rebuild the exact splits of an earlier run (models trained on them get evaluated)
        prev = {r["uid"]: r for r in csv.DictReader(open(args.from_manifest))}
        missing = [r["uid"] for r in recs if r["uid"] not in prev]
        assert not missing, f"{len(missing)} images not in {args.from_manifest}, e.g. {missing[:3]}"
        for r in recs:
            p = prev[r["uid"]]
            r["split"], r["excluded"], r["cluster"] = p["split"], p["excluded"] == "1", int(p["cluster"])
        pairs = []
    else:
        cluster, pairs = find_clusters(recs)
        for r, c in zip(recs, cluster):
            r["cluster"] = c

        # split by cluster so near-duplicates never straddle train/test inside a source; the split of a cluster
        # comes from a hash of its first member's id, so it does not change when other sources are added
        first = {}
        for r in recs:
            if r["split"] is None:
                first[r["cluster"]] = min(first.get(r["cluster"], r["uid"]), r["uid"])
        for r in recs:
            if r["split"] is None:
                u = int(hashlib.md5(first[r["cluster"]].encode()).hexdigest(), 16) / 16 ** 32
                r["split"] = "train" if u < SPLIT[0] else "val" if u < SPLIT[0] + SPLIT[1] else "test"

        # a val/test image that duplicates a training image (same or other source) leaks -> excluded; inside
        # val/test each duplicate cluster is kept once (copies are not independent and break exchangeability)
        in_train = {r["cluster"] for r in recs if r["split"] == "train"}
        used = set()
        for r in recs:
            r["excluded"] = r["split"] in ("val", "test") and (r["cluster"] in in_train or r["cluster"] in used)
            if r["split"] in ("val", "test"):
                used.add(r["cluster"])

    # write unified dataset (fresh, so a re-split never leaves stale files behind)
    for src in args.sources:
        shutil.rmtree(UNIFIED / src, ignore_errors=True)

    def write(r):
        folder = "excluded" if r["excluded"] else r["split"]  # kept on disk for the leakage experiment only
        img_out = UNIFIED / r["src"] / "images" / folder / f"{r['uid']}.jpg"
        lab_out = UNIFIED / r["src"] / "labels" / folder / f"{r['uid']}.txt"
        img_out.parent.mkdir(parents=True, exist_ok=True)
        lab_out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(r["path"]) as im:
            g = im.convert("L")
            s = MAX_SIDE / max(g.size)
            if s < 1:
                g = g.resize((round(g.width * s), round(g.height * s)), Image.LANCZOS)
            g.save(img_out, quality=95)
        lines = []
        for c, x1, y1, x2, y2 in r["boxes"]:
            x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
            if x2 - x1 > 1e-4 and y2 - y1 > 1e-4:
                lines.append(f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
        lab_out.write_text("\n".join(lines))

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(write, recs))

    # one training image per duplicate cluster (detector training list; offline-augmented copies add no new X-ray)
    for src in args.sources:
        one = {}
        for r in recs:
            if r["src"] == src and r["split"] == "train":
                one.setdefault(r["cluster"], UNIFIED / src / "images" / "train" / f"{r['uid']}.jpg")
        (UNIFIED / src / "train_one.txt").write_text("\n".join(str(p) for p in sorted(one.values())))

    # manifest + audit
    UNIFIED.mkdir(parents=True, exist_ok=True)
    with open(UNIFIED / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid", "source", "split", "excluded", "cluster", "width", "height", "meta", "raw_path"]
                   + [f"n_{c}" for c in CLASSES])
        for r in recs:
            cnt = Counter(b[0] for b in r["boxes"])
            w.writerow([r["uid"], r["src"], r["split"], int(r["excluded"]), r["cluster"], r["w"], r["h"], r["meta"],
                        str(r["path"].relative_to(RAW))] + [cnt.get(k, 0) for k in range(len(CLASSES))])
    with open(UNIFIED / "duplicate_pairs.csv", "w", newline="") as f:
        csv.writer(f).writerows([("uid_a", "uid_b", "orb_inliers"), *pairs])
    src_of = {r["uid"]: r["src"] for r in recs}
    audit = {
        "originals": Counter(r["src"] for r in recs),
        "duplicate_pairs_within_source": Counter(src_of[a] for a, b, _ in pairs if src_of[a] == src_of[b]),
        "duplicate_pairs_across_sources": Counter(f"{src_of[a]}~{src_of[b]}" for a, b, _ in pairs if src_of[a] != src_of[b]),
        "excluded_duplicates": Counter(f"{r['src']}/{r['split']}" for r in recs if r["excluded"]),
        "split_sizes": Counter(f"{r['src']}/{r['split']}" for r in recs if not r["excluded"]),
        "images_with_class": {c: Counter(r["src"] for r in recs if any(b[0] == k for b in r["boxes"]))
                              for k, c in enumerate(CLASSES)},
        "boxes_per_class": {c: Counter(r["src"] for r in recs for b in r["boxes"] if b[0] == k)
                            for k, c in enumerate(CLASSES)},
        "available_classes": {s: [CLASSES[c] for c in AVAILABLE[s]] for s in args.sources},
        "example_duplicate_pairs": pairs[:50],
    }
    (UNIFIED / "audit.json").write_text(json.dumps(audit, indent=2, default=dict))
    print(json.dumps({k: v for k, v in audit.items() if k != "example_duplicate_pairs"}, indent=1, default=dict))


if __name__ == "__main__":
    main()
