"""Self-check: YOLO label parsing keeps both box and polygon lines (Roboflow mixes them)."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import yolo_boxes

with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "x.txt"
    f.write_text("1 0.5 0.5 0.2 0.4\n"                       # box
                 "0 0.30 0.40 0.36 0.41 0.35 0.47 0.31 0.45\n"  # polygon
                 "3 0.1 0.1\n")                               # malformed -> ignored
    got = yolo_boxes(f, {0: 0, 1: 4, 3: None})
assert len(got) == 2, got
assert got[0][0] == 4 and all(abs(a - b) < 1e-9 for a, b in zip(got[0][1:], (0.4, 0.3, 0.6, 0.7))), got[0]
assert got[1][0] == 0 and all(abs(a - b) < 1e-9 for a, b in zip(got[1][1:], (0.30, 0.40, 0.36, 0.47))), got[1]
print("label-parsing self-check OK")
