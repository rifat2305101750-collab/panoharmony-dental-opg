"""Read members of a large remote zip over HTTP Range requests (download only what you need)."""
import io, sys, zipfile, urllib.request
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (research download)"}


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            self.url = r.url  # follow redirects once
            self.size = int(r.headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def open_remote_zip(url):
    return zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=1 << 20))


if __name__ == "__main__":
    # usage: remote_zip.py URL list|extract OUT_DIR [substring-filter]
    url, cmd = sys.argv[1], sys.argv[2]
    z = open_remote_zip(url)
    if cmd == "list":
        for i in z.infolist():
            print(i.file_size, i.filename)
    else:
        out, filt = Path(sys.argv[3]), (sys.argv[4] if len(sys.argv) > 4 else "")
        members = [i for i in z.infolist() if filt in i.filename and not i.is_dir()]
        print(f"extracting {len(members)} members, {sum(i.compress_size for i in members) / 1e9:.2f} GB compressed")
        for k, i in enumerate(members):
            z.extract(i, out)
            if k % 100 == 0:
                print(k, i.filename, flush=True)
        print("DONE")
