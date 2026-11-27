"""Resumable download of a Hugging Face model repo into D:/Cache/models/<org>__<name>.

This PC's Wi-Fi breaks long downloads (the Hugging Face client fails with "error decoding
response body"), so every file is fetched in 32 MB HTTP range requests, each retried until
it arrives whole, and large files are checked against their SHA-256 from the Hub API.

    python tools/fetch_model.py depth-anything/DA3METRIC-LARGE [more repos ...]
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("MODEL_CACHE", "D:/Cache/models"))
CHUNK = 32 << 20


def _get(url: str, start: int | None = None, end: int | None = None, timeout: int = 120
         ) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "model-fetch/1.0"})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def files(repo: str) -> list[dict]:
    for attempt in range(20):
        try:
            return json.loads(_get(f"https://huggingface.co/api/models/{repo}/tree/main"))
        except Exception as e:  # noqa: BLE001
            print("listing failed, retrying:", e, flush=True)
            time.sleep(3 + attempt)
    raise RuntimeError("could not list " + repo)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fetch(repo: str) -> None:
    out_dir = ROOT / repo.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in files(repo):
        if f.get("type") != "file" or f["path"].startswith("."):
            continue
        path, size = f["path"], int(f.get("size", 0))
        oid = (f.get("lfs") or {}).get("oid")
        out = out_dir / path
        url = f"https://huggingface.co/{repo}/resolve/main/{path}"
        for _ in range(3):
            if out.exists() and out.stat().st_size == size and (oid is None or
                                                                sha256(out) == oid):
                print("ok", path, flush=True)
                break
            if out.exists() and out.stat().st_size >= size:
                out.unlink()
            have = out.stat().st_size if out.exists() else 0
            with open(out, "ab") as fh:
                while have < size:
                    end = min(have + CHUNK, size) - 1
                    for attempt in range(60):
                        try:
                            data = _get(url, have, end)
                            if len(data) == end - have + 1:
                                break
                            print(f"short chunk at {have}, retrying", flush=True)
                        except Exception as e:  # noqa: BLE001
                            print(f"{path} @ {have >> 20} MB: {e}; retry {attempt}", flush=True)
                            time.sleep(min(30, 2 + attempt))
                    else:
                        raise RuntimeError(f"giving up on {path}")
                    fh.write(data)
                    fh.flush()
                    have += len(data)
                    print(f"{path}: {have >> 20} / {size >> 20} MB", flush=True)
        else:
            raise RuntimeError(f"{path}: checksum still wrong after 3 full downloads")
    print("done", repo, flush=True)


if __name__ == "__main__":
    for r in sys.argv[1:]:
        fetch(r)
