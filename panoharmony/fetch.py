"""Parallel HTTP Range download (Mendeley's S3 bucket is slow per connection from Bangladesh).

usage: python -I fetch.py URL OUT_FILE [threads] [chunk_list_file]
"""
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (research download)"}
CHUNK = 8 << 20
CURL = shutil.which("curl") or r"C:\Windows\System32\curl.exe"


def main():
    url, out = sys.argv[1], Path(sys.argv[2])
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=60) as r:
        url, size = r.url, int(r.headers["Content-Length"])
    done_dir = out.with_suffix(out.suffix + ".parts")
    done_dir.mkdir(exist_ok=True)  # one marker per finished chunk, so a rerun resumes
    if not out.exists() or out.stat().st_size != size:
        with open(out, "wb") as f:
            f.truncate(size)
    chunks = [(o, min(o + CHUNK, size) - 1) for o in range(0, size, CHUNK)]
    if len(sys.argv) > 4:  # optional list of chunk indices (from zip_plan.py): fetch only those
        keep = {int(x) for x in Path(sys.argv[4]).read_text().split()}
        chunks = [c for k, c in enumerate(chunks) if k in keep]

    def get(c):
        start, end = c
        marker = done_dir / str(start)
        if marker.exists():
            return 0
        tmp = done_dir / f"{start}.tmp"
        for attempt in range(20):
            try:
                # curl is ~10x faster than urllib on this S3 route
                subprocess.run([CURL, "-s", "-f", "-r", f"{start}-{end}", "-o", str(tmp), url], check=True, timeout=1800)
                data = tmp.read_bytes()
                if len(data) != end - start + 1:
                    raise IOError("short read")
                with open(out, "r+b") as f:
                    f.seek(start)
                    f.write(data)
                marker.touch()
                tmp.unlink()
                return 1
            except Exception:
                time.sleep(min(60, 3 * (attempt + 1)))
        raise RuntimeError(f"chunk {start} failed")

    t0, n = time.time(), 0
    with ThreadPoolExecutor(threads) as ex:
        for k in ex.map(get, chunks):
            n += k
            if n and n % 20 == 0:
                print(f"{n * CHUNK / 1e6:.0f} MB new in {time.time() - t0:.0f}s", flush=True)
    assert all((done_dir / str(s)).exists() for s, _ in chunks), "missing chunks"
    print("DONE", out, size)


if __name__ == "__main__":
    main()
