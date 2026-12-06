"""Run an abstain command at below-normal priority on a few threads.

    python bench/low_priority.py analyze --store artifacts/squad_open.jsonl --device cpu

For doing analysis while a generation run still owns the GPU. Generation is bound
by a single CPU thread, so a second job that takes every core -- or heats the
chassis the GPU shares -- slows it measurably. This keeps the side job polite.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

if os.name == "nt":
    import ctypes

    BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
    kernel32 = ctypes.windll.kernel32
    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
else:
    os.nice(10)

from abstain.cli import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:])
