"""Shared definitions: unified taxonomy, per-source label maps and label availability."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PANO_DATA", ROOT / "data"))  # on Kaggle: big scratch disk, not the saved output
RAW = DATA / "raw"
UNIFIED = DATA / "unified"
RUNS = Path(os.environ.get("PANO_RUNS", ROOT / "runs"))

CLASSES = ["caries", "periapical", "impacted", "third_molar", "broken"]

# raw class name/id -> unified class id (None = dropped: healthy, crowns, root canals, missing teeth...)
LABEL_MAPS = {
    "bd_h1": {"Cavities": 0, "Infection": 1, "Wisdom": 3, "Damage": 4},  # names from its data.yaml
    "bd_c3": {0: 0, 1: 1, 2: 2, 3: 4, 4: 4, 5: None},  # Caries, Infection, Impacted, Fractured, BDC-BDR, Healthy
    "mopg7": {0: None, 1: None, 2: None, 3: 0, 4: 4, 5: 3, 6: None},  # Missing, Crown, RootCanal, Caries, Broken, Wisdom, Healthy
    "dentex": {0: 2, 1: 0, 2: 1, 3: 0},  # Impacted, Caries, Periapical Lesion, Deep Caries
}

# Which unified classes each source actually annotates. Anything else is "unknown", never "negative".
AVAILABLE = {
    "bd_h1": [0, 1, 3, 4],
    "bd_c3": [0, 1, 2, 4],
    "mopg7": [0, 3, 4],
    "dentex": [0, 1, 2],
}

# v2: BD-H1 "Wisdom" boxes mark impacted/tilted third molars (like DENTEX "Impacted"), not every third molar
# (MOPG-7). Evidence: 1.2 boxes per labelled image vs 1.9, visual check, paired masked-vs-naive tests.
TAXONOMY = os.environ.get("PANO_TAXONOMY", "v1")
if TAXONOMY == "v2":
    LABEL_MAPS["bd_h1"]["Wisdom"] = 2
    AVAILABLE["bd_h1"] = [0, 1, 2, 4]


def source_of(path) -> str:
    """Source name from a path like .../data/unified/<source>/images/<split>/x.jpg."""
    parts = Path(path).parts
    return parts[parts.index("unified") + 1]
