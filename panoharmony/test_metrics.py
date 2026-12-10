"""Self-checks for the AP / matching code in evaluate.py. Run: python -I panoharmony/test_metrics.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from evaluate import ap, cap_per_class, match

gt = np.array([[0, 0.1, 0.1, 0.3, 0.3], [0, 0.6, 0.6, 0.8, 0.8]])  # cls, x1, y1, x2, y2

# two perfect predictions -> AP 1 at every IoU threshold
perfect = np.array([[0, 0.9, 0.1, 0.1, 0.3, 0.3], [0, 0.8, 0.6, 0.6, 0.8, 0.8]])
conf, tp, n = match(perfect, gt, 0)
assert n == 2 and tp.all() and ap(conf, tp[:, 0], n) == 1.0

# a duplicate of the same box must count once (second is a false positive)
dup = np.array([[0, 0.9, 0.1, 0.1, 0.3, 0.3], [0, 0.8, 0.1, 0.1, 0.3, 0.3]])
conf, tp, n = match(dup, gt, 0)
assert tp[:, 0].tolist() == [True, False]
assert abs(ap(conf, tp[:, 0], n) - 51 / 101) < 1e-9  # recall reaches 0.5 only

# a box with IoU 0.4 is a miss at IoU 0.5; wrong class is ignored for class 0
weak = np.array([[0, 0.9, 0.1, 0.1, 0.6, 0.3], [1, 0.99, 0.6, 0.6, 0.8, 0.8]])
conf, tp, n = match(weak, gt, 0)
assert len(conf) == 1 and not tp[0, 0] and ap(conf, tp[:, 0], n) == 0.0

# centre-hit ignores box size: a lesion box inside a whole-tooth box is a miss at IoU 0.5 but a hit here
tooth = np.array([[0, 0.40, 0.20, 0.60, 0.80]])
lesion = np.array([[0, 0.9, 0.45, 0.30, 0.55, 0.40]])
conf, tp, n = match(lesion, tooth, 0)
assert not tp[0, 0] and tp[0, -1] and ap(conf, tp[:, -1], n) == 1.0
far = np.array([[0, 0.9, 0.05, 0.05, 0.10, 0.10]])
assert not match(far, tooth, 0)[1][0, -1]

# no ground truth -> undefined (excluded from macro averages); no predictions -> 0
assert np.isnan(ap(np.array([0.5]), np.array([True]), 0))
assert ap(np.array([]), np.array([], bool), 3) == 0.0

# the box cap is per class: many confident class-1 boxes must not push out the only class-0 box
crowd = np.array([[1, 0.9, 0, 0, 1, 1]] * 5 + [[0, 0.1, 0, 0, 1, 1]] + [[1, 0.05, 0, 0, 1, 1]])
kept = cap_per_class(crowd, 3)
assert sorted(kept[:, 0].tolist()) == [0, 1, 1, 1] and kept[kept[:, 0] == 1, 1].min() == 0.9
print("metrics self-check OK")
