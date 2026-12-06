"""Finish round 11 unattended: wait for the questions, analyse on the processor, then stop everything.

    python bench/round11_finish.py <generate-pid> <server-pid> <keep-awake-pid> <watchdog-pid> <black-box-pid>

The card is freed as soon as the questions end. If any answers are missing it analyses nothing and
only stops the jobs. Everything it does goes to artifacts/round11/finish.out.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "artifacts" / "round11" / "finish.out"
STORES = {"passage.test.jsonl": 1500, "memory.test.jsonl": 1000}
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def say(text: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")


def alive(pid: str) -> bool:
    done = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
    return pid in done.stdout


def stop(pid: str) -> None:
    subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], capture_output=True)


def touch() -> None:
    subprocess.run([sys.executable, "office/plan.py", "touch"], cwd=ROOT, capture_output=True)


def run(*step: str) -> int:
    env = {**os.environ, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8"}
    with (ROOT / "artifacts" / "round11" / "analyze.out").open("a", encoding="utf-8") as out:
        job = subprocess.Popen([sys.executable, "-u", "bench/round11_second_model.py", *step], cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
        while job.poll() is None:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            touch()
            time.sleep(60)
    say(f"{' '.join(step)} ended with code {job.returncode}")
    return job.returncode


def main() -> None:
    generate, server, awake, watchdog, box = sys.argv[1:6]
    say("waiting for the questions to finish")
    while alive(generate):
        touch()
        time.sleep(60)
    counts = {}
    for name in STORES:
        path = ROOT / "artifacts" / "round11" / "qwen3b" / name
        counts[name] = sum(1 for _ in path.open("rb")) if path.exists() else 0
    complete = all(counts[name] >= total for name, total in STORES.items())
    say(f"questions ended: {counts}, complete: {complete}")
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    for pid in (server, awake, watchdog):
        stop(pid)
    say("server, keep-awake and watchdog stopped; the card is free")
    if complete and run("analyze", "--only", "1.5b") == 0:
        run("analyze")
    elif not complete:
        say("answers are missing, so no analysis ran")
    stop(box)
    touch()
    say("finished; nothing of this project is running")
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


if __name__ == "__main__":
    main()
