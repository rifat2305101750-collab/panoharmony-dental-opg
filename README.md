# PanoHarmony: multi-source dental OPG experiments

Code and experiment notebooks for detecting dental findings on **panoramic radiographs (OPG)**. The pipeline
combines four public datasets into one leakage-free benchmark.

It covers:

- **Harmonized labels**: one shared taxonomy (`caries`, `periapical`, `impacted`, `third_molar`, `broken`). Each
  dataset maps its own classes onto it.
- **Leakage-free splits**: near-duplicate X-rays are found and kept in the same split. Candidate pairs come from
  DINOv2 embeddings and are confirmed with ORB keypoints and RANSAC, which holds up under the rotation, flip and
  brightness augmentations already baked into the public datasets.
- **Availability-masked training**: a class that a dataset never annotates is treated as *unknown*, not
  *negative*, in the YOLO class loss.
- **Source-aware evaluation**: AP is computed per test dataset, and only for the classes that dataset annotates.
  It is reported in-domain and leave-one-source-out.
- **Conformal sensitivity guarantees**: site-adaptive thresholds on image-level detector scores.
- **Image-level classifiers and an explainability audit**: Grad-CAM heat maps are scored against ground-truth
  lesion boxes (pointing game and energy in box).

## Datasets

| Key | Dataset | Annotated classes |
|---|---|---|
| `bd_h1` | Dental OPG Image dataset (Mendeley `wxv6h9p39g`, v1) | caries, periapical, impacted*, broken |
| `bd_c3` | Dental OPG dataset, original images (Mendeley `c4hhrkxytw`, v4) | caries, periapical, impacted, broken |
| `mopg7` | MOPG-7 (Mendeley `t66ytdrhf2`, v2) | caries, third_molar, broken |
| `dentex` | DENTEX (Hugging Face `ibrahimhamamci/DENTEX`) | caries, periapical, impacted |

\* In taxonomy `v2` (`PANO_TAXONOMY=v2`, used in all notebooks), BD-H1 "Wisdom" boxes map to `impacted`. See
`panoharmony/common.py`.

`panoharmony/get_data.py` downloads all four datasets. They are not stored in this repository.

## Repository layout

```
panoharmony/            Python source (one script per pipeline step)
  common.py             taxonomy, per-source label maps, label availability
  get_data.py, fetch.py, remote_zip.py   dataset download
  dedup.py, prepare_data.py              near-duplicate detection, harmonized splits
  train.py              YOLO detector (optionally availability-masked)
  train_classifier.py   image-level multi-label classifier (BD-H1)
  evaluate.py, compare.py, conformal.py  evaluation, paired bootstrap, conformal thresholds
  xai_audit.py, leakage_effect.py        explainability audit, leakage analysis
  run_experiments.py    resumable multi-GPU experiment queue
  summarize.py, paper_tables.py, figures.py, results_figures.py   results, tables, figures
  test_*.py             self-checks
notebooks/              Kaggle notebooks (2x T4) that ran the experiments, with outputs
results/                results summary (RESULTS.md, first 120 lines) printed by each notebook
```

## Notebooks

| Notebook | What it runs |
|---|---|
| `01_panoharmony-dental-opg-v2-s2` | Detectors, seed 2 (naive / masked / folder-mask / single-source) |
| `02_panoharmony-dental-opg-v2-s1-rest` | Seed 1: hold-out detectors, classifiers, folder-mask |
| `03_panoharmony-dental-opg-v2-s1` | Seed 1: all-source naive vs masked detectors |
| `04_panoharmony-dental-opg-cls-v2-eval` | Seed 0: classifiers and explainability audit |
| `05_panoharmony-dental-opg-v2-eval` | Seed 0: detectors (in-domain and leave-one-source-out) |

Each notebook writes the `panoharmony/` package with `%%writefile` cells, then runs it. The `panoharmony/` folder
in this repo is the newest version of that code, taken from notebook 01.

## Quick start

```bash
pip install -r requirements.txt

# self-checks
python -I panoharmony/test_metrics.py
python -I panoharmony/test_conformal.py
python -I panoharmony/test_masked.py
python -I panoharmony/test_labels.py

# data -> harmonized splits -> experiments -> results
export PANO_TAXONOMY=v2
python -I panoharmony/get_data.py
python -I panoharmony/prepare_data.py
python -I panoharmony/run_experiments.py --gpus 0 1 --epochs 40 --cls-epochs 20 --imgsz 1024 --batch 12 --cls-batch 16
python -I panoharmony/summarize.py      # -> runs/RESULTS.md
```

Environment variables: `PANO_DATA` (data folder, default `./data`), `PANO_RUNS` (outputs, default `./runs`) and
`PANO_TAXONOMY` (`v1` or `v2`).

## Results

The full experiment outputs (`results.zip`, 273 MB) are too large for a GitHub repository and are not included.
The `results/` folder holds the summary tables each notebook printed.
