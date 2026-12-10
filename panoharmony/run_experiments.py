"""Run the full experiment queue on one or more GPUs. Resumable: finished jobs are skipped.

Jobs come in chains (e.g. train -> evaluate -> conformal) that run in order on one GPU; chains are spread
over the GPUs, longest first.

usage: python -I panoharmony/run_experiments.py --gpus 0 1 [--only substring] [--epochs 25] [--imgsz 800]
Logs: <RUNS>/logs/<job>.log ; done markers: <RUNS>/logs/<job>.done
"""
import argparse
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RUNS

PY = [sys.executable, "-I"]
HERE = Path(__file__).resolve().parent
ALL = ["bd_h1", "mopg7", "dentex"]
TEST = ["bd_h1", "mopg7", "dentex", "bd_c3"]


def chains(a):
    out = []
    sfx = f"_s{a.seed}" if a.seed else ""  # seed 0 keeps the original run names
    tc = PY + [str(HERE / "train_classifier.py"), "--epochs", str(a.cls_epochs), "--batch", str(a.cls_batch),
               "--seed", str(a.seed)]
    # the explanation audit runs on the seed-0 classifiers only
    xai = lambda m, tag: [] if a.seed else [(f"xai_{m}_{tag}", PY + [str(HERE / "xai_audit.py"), "--run",
                                                                      str(RUNS / "cls" / f"{m}_{tag}_s0"), "--model", m])]
    # thesis replication (224x224, provided split, correct metrics) and the fixed versions
    out.append([(f"cls_convnext_tiny_224_provided{sfx}", tc + ["--model", "convnext_tiny", "--size", "224", "224",
                                                               "--split-scheme", "provided"]),
                *xai("convnext_tiny", "224x224_provided")])
    out.append([(f"cls_convnext_tiny_wide_provided{sfx}", tc + ["--model", "convnext_tiny", "--split-scheme", "provided"])])
    for m in ("convnext_tiny", "resnet50", "tf_efficientnetv2_s"):
        out.append([(f"cls_{m}_wide_clean{sfx}", tc + ["--model", m, "--split-scheme", "clean"]),
                    *xai(m, "384x768_clean")])

    folds = [("all", ALL)] + [(f"ho_{s}", [x for x in ALL if x != s]) for s in ALL]
    det = [(f"{f}_{v}", srcs, ["--masked"] if v == "masked" else []) for f, srcs in folds for v in ("naive", "masked")]
    det += [(f"only_{s}", [s], []) for s in ALL]
    det += [("all_folder", ALL, ["--folder-mask"])]  # masked + BD-H1 Wisdom-folder images annotate only Wisdom
    for name, srcs, flags in det:
        name += sfx
        w = RUNS / "det" / name / "weights" / "last.pt"
        out.append([
            (f"det_{name}", PY + [str(HERE / "train.py"), "--name", name, "--sources", *srcs, "--epochs", str(a.epochs),
                                  "--imgsz", str(a.imgsz), "--batch", str(a.batch), "--seed", str(a.seed)] + flags),
            (f"eval_{name}", PY + [str(HERE / "evaluate.py"), "--weights", str(w), "--train-sources", *srcs,
                                   "--test-sources", *TEST, "--imgsz", str(a.imgsz)]),
            (f"conf_{name}", PY + [str(HERE / "conformal.py"), "--eval-dir", str(w.parents[1] / "eval"),
                                   "--train-sources", *srcs, "--test-sources", *TEST]),
        ])
    # rough cost order (biggest first) so the GPUs finish together
    cost = lambda ch: next((p for k, p in (("det_all", 3), ("det_ho", 2), ("cls_", 1)) if ch[0][0].startswith(k)), 0)
    return sorted(out, key=cost, reverse=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs="+", default=["0"])
    ap.add_argument("--only", nargs="*", default=[], help="run only jobs whose name contains any of these")
    ap.add_argument("--skip", nargs="*", default=[], help="skip jobs whose name contains any of these")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--cls-epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=800)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--cls-batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="detector seed; non-zero seeds add _s<seed> to run names")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    logs = RUNS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    keep = lambda n: (not a.only or any(o in n for o in a.only)) and not any(s in n for s in a.skip)
    todo = [[j for j in ch if keep(j[0])] for ch in chains(a)]
    todo = [ch for ch in todo if ch]
    if a.dry_run:
        for ch in todo:
            print(" -> ".join(n for n, _ in ch))
        return
    gpus = queue.Queue()
    for g in a.gpus:
        gpus.put(g)

    def run_chain(ch):
        g = gpus.get()
        try:
            for name, cmd in ch:
                if (logs / f"{name}.done").exists():
                    continue
                t0 = time.time()
                print(time.strftime("%H:%M"), f"GPU{g} START", name, flush=True)
                with open(logs / f"{name}.log", "w") as log:
                    rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(HERE.parent),
                                        env={**os.environ, "CUDA_VISIBLE_DEVICES": g}).returncode
                print(time.strftime("%H:%M"), f"GPU{g}", "OK" if rc == 0 else f"FAILED rc={rc}", name,
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
                if rc != 0:
                    break  # later jobs in this chain need this one
                (logs / f"{name}.done").write_text(time.strftime("%Y-%m-%d %H:%M"))
        finally:
            gpus.put(g)

    with ThreadPoolExecutor(len(a.gpus)) as ex:
        list(ex.map(run_chain, todo))


if __name__ == "__main__":
    main()
