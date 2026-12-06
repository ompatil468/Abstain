"""Stop this project's model jobs if the laptop runs out of free memory: two readings 2 s apart.

    python bench/memory_guard.py --floor 300 --log artifacts/round12/memory_guard.log

Round 11 saw free memory fall to 11 MB while a model loaded beside a browser. This ends the jobs the
watchdog knows (`gpu_watchdog.gpu_jobs`: this project's GPU scripts and its own Ollama) before the
machine starts to thrash; they resume from what is stored. It changes nothing else.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_watchdog  # noqa: E402


class _Memory(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                ("free", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong), ("page_free", ctypes.c_ulonglong),
                ("virtual_total", ctypes.c_ulonglong), ("virtual_free", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]


def free_mb() -> float:
    """Physical memory Windows can hand out now, in MB."""
    memory = _Memory()
    memory.length = ctypes.sizeof(_Memory)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    return memory.free / 2**20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--floor", type=float, default=300.0)
    parser.add_argument("--log", default="artifacts/memory_guard.log")
    args = parser.parse_args()
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(text: str) -> None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")

    log(f"on, floor {args.floor:.0f} MB, now {free_mb():.0f} MB")
    low, lowest, last_note = 0, float("inf"), time.time()
    while True:
        now = free_mb()
        lowest = min(lowest, now)
        low = low + 1 if now < args.floor else 0
        if low >= 2:
            ended = gpu_watchdog.end(gpu_watchdog.gpu_jobs())
            log(f"free {now:.0f} MB twice under {args.floor:.0f}: ended {'; '.join(ended) or 'nothing (none running)'}")
            low = 0
        if time.time() - last_note >= 600:
            last_note = time.time()
            log(f"free {now:.0f} MB, lowest {lowest:.0f} MB")
        time.sleep(2)


if __name__ == "__main__":
    main()
