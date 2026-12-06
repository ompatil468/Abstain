"""Fetch a folder of a Hugging Face dataset with parallel range requests, resumably, checked.

The hub client manages a few KB/s on this laptop's line; eight parallel HTTP range
requests reach about 3.5 MB/s. Each file is fetched in 16 MB pieces into a `.part`
file, with the pieces already written listed beside it, so a stopped run resumes where
it was. A finished file is checked against the SHA-256 the hub publishes for it before
it takes its real name. Stops if the disk would fall under `--keep-free` GB.

    python bench/fetch_parallel.py wikimedia/wikipedia 20231101.en data/wikipedia
    python bench/fetch_parallel.py Qwen/Qwen2.5-3B-Instruct "" models/Qwen2.5-3B-Instruct --model
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PIECE = 16 * 2**20
AGENT = {"User-Agent": "abstain-fetch/1.0"}


KIND = "datasets"  # or "models"; set from the command line


def listing(repo: str, folder: str) -> list[dict]:
    url = f"https://huggingface.co/api/{KIND}/{repo}/tree/main/{folder}".rstrip("/")
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
        entries = json.loads(r.read().decode("utf-8"))
    return sorted((e for e in entries if e.get("type") == "file"), key=lambda e: e["path"])


def resolve(repo: str, path: str) -> str:
    """The storage URL a file redirects to; range requests go straight there."""
    url = f"https://huggingface.co/{'datasets/' if KIND == 'datasets' else ''}{repo}/resolve/main/{path}"
    request = urllib.request.Request(url, headers={**AGENT, "Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=60) as r:
        return r.geturl()


def fetch_piece(url: str, start: int, stop: int) -> bytes:
    request = urllib.request.Request(url, headers={**AGENT, "Range": f"bytes={start}-{stop - 1}"})
    with urllib.request.urlopen(request, timeout=120) as r:
        data = r.read()
    if len(data) != stop - start:
        raise IOError(f"got {len(data)} bytes for a piece of {stop - start}")
    return data


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_file(repo: str, entry: dict, out: Path, workers: int, log) -> None:
    name = Path(entry["path"]).name
    final, part, done_file = out / name, out / (name + ".part"), out / (name + ".pieces.json")
    size, expected = entry["size"], (entry.get("lfs") or {}).get("oid")
    if final.exists() and final.stat().st_size == size:
        log(f"{name}: already here")
        return
    pieces = [(i, i * PIECE, min((i + 1) * PIECE, size)) for i in range((size + PIECE - 1) // PIECE)]
    done = set(json.loads(done_file.read_text())) if done_file.exists() and part.exists() else set()
    if not part.exists():
        with part.open("wb") as f:
            f.truncate(size)
    url = resolve(repo, entry["path"])
    lock, began, got = threading.Lock(), time.time(), 0

    def one(piece):
        nonlocal url
        index, start, stop = piece
        for attempt in range(8):
            try:
                data = fetch_piece(url, start, stop)
                break
            except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:  # a dropped line too
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 403):
                    with lock:
                        url = resolve(repo, entry["path"])  # the signed address expired
                time.sleep(min(60, 2 ** attempt))
        else:
            raise IOError(f"{name}: piece {index} failed eight times")
        with lock:
            with part.open("r+b") as f:
                f.seek(start)
                f.write(data)
            done.add(index)
            done_file.write_text(json.dumps(sorted(done)))
        return len(data)

    todo = [p for p in pieces if p[0] not in done]
    with ThreadPoolExecutor(workers) as pool:
        for future in as_completed([pool.submit(one, p) for p in todo]):
            got += future.result()
    rate = got / max(time.time() - began, 1e-6) / 2**20
    if expected and sha256(part) != expected:
        part.rename(out / (name + ".bad"))
        done_file.unlink()
        raise SystemExit(f"{name}: SHA-256 does not match the hub's; kept as {name}.bad")
    part.rename(final)
    done_file.unlink()
    log(f"{name}: {size / 2**20:,.0f} MB, checked, {rate:.1f} MB/s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("repo")
    parser.add_argument("folder")
    parser.add_argument("out")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--keep-free", type=float, default=6.0, help="GB of disk that must stay free")
    parser.add_argument("--model", action="store_true", help="a model repository, not a dataset")
    args = parser.parse_args()
    global KIND
    KIND = "models" if args.model else "datasets"
    out = Path(args.out) / args.folder
    out.mkdir(parents=True, exist_ok=True)
    entries = listing(args.repo, args.folder)
    total = sum(e["size"] for e in entries)
    started = time.time()

    def log(text):
        print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)

    log(f"{len(entries)} files, {total / 2**30:.2f} GB, into {out}")
    fetched = 0
    for i, entry in enumerate(entries):
        here = (out / Path(entry["path"]).name)
        missing = 0 if here.exists() and here.stat().st_size == entry["size"] else entry["size"]
        free = shutil.disk_usage(out).free
        if missing and free - missing < args.keep_free * 2**30:
            log(f"stopping: {free / 2**30:.1f} GB free, and {Path(entry['path']).name} needs {missing / 2**30:.2f} GB")
            sys.exit(2)
        fetch_file(args.repo, entry, out, args.workers, log)
        fetched += missing  # the time left is judged on what this run fetched, not on what was here
        left = sum(e["size"] for e in entries[i + 1:])
        rate = fetched / max(time.time() - started, 1e-6)
        log(f"  {i + 1}/{len(entries)} files, {left / 2**30:.2f} GB still to fetch"
            + (f"; about {left / rate / 60:.0f} min left" if fetched else ""))
    log("all files fetched and checked")


if __name__ == "__main__":
    main()
