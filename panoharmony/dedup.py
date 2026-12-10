"""Near-duplicate detection robust to the offline augmentations in public dental datasets
(rotation, shift, zoom, flip, brightness): DINOv2 embeddings propose candidate pairs, ORB keypoints +
RANSAC similarity transform confirm them (same X-ray -> many geometrically consistent matches)."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import timm
import torch
from PIL import Image, ImageOps

ORB_WIDTH = 1024


def load_gray(path):
    with Image.open(path) as im:
        return im.convert("L")


def embed(paths, batch=32):
    """L2-normalized DINOv2-small embeddings of each image and of its mirror."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).to(dev).eval()
    mean, std = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    prep = lambda g: ((torch.from_numpy(np.asarray(g.resize((224, 224), Image.BILINEAR), np.float32) / 255)[None]
                       .repeat(3, 1, 1) - mean) / std)
    e, em = [], []
    with torch.no_grad(), ThreadPoolExecutor(8) as pool:
        for i in range(0, len(paths), batch):
            gs = list(pool.map(load_gray, paths[i:i + batch]))
            for out, ims in ((e, gs), (em, [ImageOps.mirror(g) for g in gs])):
                f = m(torch.stack([prep(g) for g in ims]).to(dev)).float()
                out.append(torch.nn.functional.normalize(f, dim=1).cpu())
    return torch.cat(e).numpy(), torch.cat(em).numpy()


def prep(path, mirror=False):
    """Equalized central region, ORB_WIDTH wide: burned-in text (machine name, kV/mA line, R/L markers) sits at
    the borders and is identical across patients, which produced false "duplicates"."""
    g = load_gray(path)
    if mirror:
        g = ImageOps.mirror(g)
    w, h = g.size
    g = g.crop((int(0.1 * w), int(0.1 * h), int(0.9 * w), int(0.87 * h)))
    s = ORB_WIDTH / g.width
    return cv2.equalizeHist(np.asarray(g.resize((ORB_WIDTH, max(1, round(g.height * s))), Image.BILINEAR)))


def orb(path, mirror=False):
    kp, des = cv2.ORB_create(nfeatures=1500).detectAndCompute(prep(path, mirror), None)  # per call: not thread-safe
    return np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32), des


def ransac_matches(fa, fb):
    """(src, dst, inlier mask) of ORB matches under one rotation+scale+shift, or None."""
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(da) < 8 or len(db) < 8:
        return None
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, n in (x for x in knn if len(x) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 8:
        return None
    src, dst = pa[[m.queryIdx for m in good]], pb[[m.trainIdx for m in good]]
    _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=8.0)
    return None if mask is None else (src, dst, mask.ravel() == 1)


def inliers(fa, fb, min_spread=0.3):
    """Number of geometrically consistent ORB matches; 0 when the matched points cover less than min_spread of
    the width (a shared logo, not the same dental arch)."""
    m = ransac_matches(fa, fb)
    if m is None:
        return 0
    src, _, ok = m
    x = src[ok, 0]
    return int(ok.sum()) if x.size and np.ptp(x) >= min_spread * ORB_WIDTH else 0


def candidate_pairs(e, em, k=10, min_cos=0.80):
    """Top-k neighbours by cosine (also against mirrored images). Returns (i, j, mirrored) with i < j."""
    E, EM = torch.from_numpy(e), torch.from_numpy(em)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E, EM = E.to(dev), EM.to(dev)
    out = {}
    for s in range(0, len(E), 2048):
        q = E[s:s + 2048]
        sim, sim_m = q @ E.T, q @ EM.T
        idx = torch.arange(s, s + len(q), device=dev)
        sim[torch.arange(len(q)), idx] = -1
        sim_m[torch.arange(len(q)), idx] = -1
        best = torch.maximum(sim, sim_m)
        val, nb = best.topk(k, dim=1)
        for a, (vs, js) in enumerate(zip(val.cpu().numpy(), nb.cpu().numpy())):
            i = s + a
            for v, j in zip(vs, js):
                if v >= min_cos:
                    key = (min(i, j), max(i, j))
                    out[key] = bool(sim_m[a, j] > sim[a, j]) or out.get(key, False)
    return [(i, j, mir) for (i, j), mir in out.items()]
