"""Self-check: with exchangeable data the conformal threshold keeps sensitivity >= 1 - alpha on average."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from conformal import ece, outcome, threshold

rng = np.random.default_rng(0)
alpha, sens = 0.1, []
for _ in range(2000):
    cal_pos = rng.beta(5, 2, 40)
    test_s = np.r_[rng.beta(5, 2, 200), rng.beta(2, 5, 200)]
    test_y = np.r_[np.ones(200), np.zeros(200)].astype(int)
    sens.append(outcome(test_s, test_y, threshold(cal_pos, alpha))["sensitivity"])
assert np.mean(sens) >= 1 - alpha - 0.005, np.mean(sens)
assert threshold(np.array([0.9, 0.8]), alpha) == 0.0  # too few positives: must flag everything
p = rng.random(10000)
assert ece(p, (rng.random(10000) < p).astype(int)) < 0.03  # calibrated probabilities -> small ECE
print("conformal self-check OK, mean sensitivity", round(float(np.mean(sens)), 3))
