"""Download all public datasets into RAW (fast on Kaggle; resumable). Each dataset gets its own folder.

usage: python -I panoharmony/get_data.py
"""
import json
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW
from remote_zip import open_remote_zip

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "Mozilla/5.0 (research download)"}
# Mendeley's public S3 objects (resolved from data.mendeley.com redirects; Cloudflare there may block cloud IPs)
S3 = "https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com"
BD_H1_ZIP = f"{S3}/3f5cfdb6-12bb-4735-80d2-f132b4c9f814"  # wxv6h9p39g v1 "Dental OPG Image dataset.zip"
MOPG7_ZIP = f"{S3}/590ebc9b-1bb6-4913-a8a5-67d9deea0f36"  # t66ytdrhf2 v2 "MOPG-7.zip"
HF = "https://huggingface.co/datasets/ibrahimhamamci/DENTEX/resolve/main/DENTEX"


def fetch(url, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-I", str(HERE / "fetch.py"), url, str(out), "16"], check=True)


def fetch_unzip(url, z, dest):
    """Download + extract once; the zip is deleted afterwards to save scratch disk."""
    if (dest / ".unzipped").exists():
        return
    fetch(url, z)
    zipfile.ZipFile(z).extractall(dest)
    (dest / ".unzipped").touch()
    z.unlink()


def bd_c3():
    """c4hhrkxytw v4 'Original Dataset' (231 images + YOLO labels), one S3 object per file."""
    out = RAW / "bd_c3"
    out.mkdir(parents=True, exist_ok=True)
    files = json.loads((HERE / "bd_c3_files.json").read_text())  # [filename, size, s3_url]

    def dl(f):
        name, size, url = f
        p = out / name
        for attempt in range(6):
            if p.exists() and p.stat().st_size == size:
                return
            try:
                p.write_bytes(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read())
            except Exception:
                time.sleep(5 * (attempt + 1))

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(dl, files))
    print("bd_c3 files:", len(list(out.iterdir())), "of", len(files), flush=True)


def main():
    # BD-H1 (your thesis dataset): full zip, both folders (full-resolution images + Roboflow labels)
    fetch_unzip(BD_H1_ZIP, RAW / "bd_h1" / "bd_h1.zip", RAW / "bd_h1" / "extracted")
    # MOPG-7
    fetch_unzip(MOPG7_ZIP, RAW / "mopg7" / "MOPG-7.zip", RAW / "mopg7")
    # DENTEX: disease-labelled part of the 10.9 GB training zip (range reads) + validation set
    dest = RAW / "dentex_train"
    if not (dest / ".unzipped").exists():
        rz = open_remote_zip(f"{HF}/training_data.zip")
        for i in rz.infolist():
            if "quadrant-enumeration-disease" in i.filename and not i.is_dir():
                rz.extract(i, dest)
        (dest / ".unzipped").touch()
    for f in ("validation_triple.json", "validation_data.zip"):
        if not (RAW / "dentex" / f).exists():
            fetch(f"{HF}/{f}", RAW / "dentex" / f)
    bd_c3()
    print("all data ready", flush=True)


if __name__ == "__main__":
    main()
