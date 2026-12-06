"""Round 8, part D: index English Wikipedia, each file as soon as it has been fetched and checked.

One process per file, `--workers` at a time, each writing its own shards (named after the file)
and a note of them when done, so a stopped build resumes with the files not yet noted. When all
41 files are indexed, the manifest that makes them one library is written, in file order.

    python bench/round8_wikipedia_build.py [--workers 2]   # -> data/wikipedia/index/
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "src")

FILES = Path("data/wikipedia/20231101.en")
INDEX = Path("data/wikipedia/index")
TOTAL = 41
NAME = re.compile(r"train-(\d{5})-of-(\d{5})\.parquet$")


def log(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def build_one(number: int, path: str) -> tuple[int, list[dict], float]:
    from abstain.wikipedia import index_file

    began = time.time()
    shards = index_file(number, path, INDEX)
    (INDEX / f"f{number:03d}.done.json").write_text(json.dumps(shards), encoding="utf-8")
    return number, shards, time.time() - began


def fetched() -> dict[int, Path]:
    out = {}
    for path in FILES.glob("train-*.parquet"):
        match = NAME.search(path.name)
        if match and int(match.group(2)) == TOTAL:
            out[int(match.group(1))] = path
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--keep-free", type=float, default=3.0, help="GB of disk that must stay free")
    args = parser.parse_args()
    INDEX.mkdir(parents=True, exist_ok=True)
    done = {int(p.name[1:4]): json.loads(p.read_text(encoding="utf-8")) for p in INDEX.glob("f*.done.json")}
    for stale in INDEX.glob("f*-*"):  # shards of a file that was being indexed when a run stopped
        if int(stale.name[1:4]) not in done:
            raise SystemExit(f"{stale} is left from a stopped run; move it aside before building again")
    log(f"{len(done)} of {TOTAL} files already indexed")
    started, running = time.time(), {}
    with ProcessPoolExecutor(args.workers) as pool:
        while len(done) < TOTAL:
            for number, future in list(running.items()):
                if future.done():
                    _, shards, seconds = future.result()
                    done[number] = shards
                    del running[number]
                    passages = sum(s["passages"] for s in shards)
                    log(f"file {number:2d}: {passages:,} passages in {len(shards)} shards, {seconds / 60:.1f} min "
                        f"({len(done)}/{TOTAL} done)")
            waiting = [n for n in sorted(fetched()) if n not in done and n not in running]
            while waiting and len(running) < args.workers:
                free = shutil.disk_usage(INDEX).free / 2**30
                if free < args.keep_free:
                    raise SystemExit(f"stopping: {free:.1f} GB free")
                number = waiting.pop(0)
                running[number] = pool.submit(build_one, number, str(fetched()[number]))
                log(f"file {number:2d}: indexing")
            time.sleep(20)
    from abstain.library import Library

    shards = [s for number in sorted(done) for s in done[number]]
    Library.combine(INDEX, shards)
    manifest = json.loads((INDEX / "library.json").read_text(encoding="utf-8"))
    size = sum(f.stat().st_size for f in INDEX.rglob("*") if f.is_file())
    log(f"library written: {manifest['passages']:,} passages, {manifest['postings']:,} postings, "
        f"{len(shards)} shards, {size / 2**30:.2f} GB, {(time.time() - started) / 60:.0f} min of building")


if __name__ == "__main__":
    main()
