"""A second pair of eyes on the GPU's temperature, independent of whatever is using it.

    python bench/gpu_watchdog.py              # ends this project's GPU jobs at 84 C
    python bench/gpu_watchdog.py --limit 82

The generation and analysis runs pause themselves when the card gets warm, and stop
themselves if pausing does not work. This is for the case where that has failed too:
the job is stuck inside one long step, its guard is not being called, or its own
reading is wrong. Every few seconds this reads the temperature and, if it has been at
or above the limit for three readings in a row, or could not be read for a minute, it
ends every python process running one of this project's GPU jobs. Those jobs are
resumable, so nothing is lost but time.

It never starts anything and touches no other program. It imports nothing from the
project, so a fault there cannot take it down as well. What it sees goes to
artifacts/watchdog.log, and its latest reading to artifacts/watchdog.status.json for
the status page.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

# a command line containing one of these is one of this project's GPU jobs
GPU_JOBS = (
    "generate_all.py", "analyze_round4.py", "analyze_fresh.py", "analyze_all.py",
    "choose_method.py", "abstain.cli", "test_backend_integration", "profile_cost.py", "round9_pilot.py",
    "serve_openai.py", "round12_ollama.py",
)
# Ollama, installed beside this project for round 12: its server and the runners it starts hold the card.
OLLAMA_HOME = Path(__file__).resolve().parent.parent.parent / "tools" / "ollama"


def temperature() -> float | None:
    """The GPU's temperature in C, or None if it cannot be read."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        return float(out.splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def gpu_jobs() -> list:
    """Running python processes whose command line names one of this project's GPU jobs, and the
    Ollama server installed beside this project (never another copy of Ollama)."""
    import psutil

    found = []
    for process in psutil.process_iter(["pid", "name", "cmdline", "exe"]):
        try:
            if process.info["pid"] == os.getpid():
                continue
            name = (process.info["name"] or "").lower()
            if name.startswith("ollama") and Path(process.info["exe"] or "").parent == OLLAMA_HOME:
                found.append(process)
                continue
            if "python" not in name:
                continue
            line = " ".join(process.info["cmdline"] or [])
        except (psutil.Error, OSError):
            continue
        if any(job in line for job in GPU_JOBS):
            found.append(process)
    return found


def end(processes) -> list[str]:
    """Kill these processes and their children; what was ended, for the log."""
    import psutil

    ended = []
    for process in processes:
        try:
            line = " ".join(process.cmdline())[-120:]
            family = process.children(recursive=True) + [process]
            for member in family:
                member.kill()
            psutil.wait_procs(family, timeout=10)
            ended.append(f"pid {process.pid} ({line})")
        except (psutil.Error, OSError) as exc:
            ended.append(f"pid {process.pid} could not be ended: {exc}")
    return ended


class Watch:
    """The decision, apart from the clock and the processes, so that it can be tested."""

    def __init__(self, limit: float, *, strikes: int = 3, blind_allowed: int = 4):
        self.limit, self.strikes, self.blind_allowed = limit, strikes, blind_allowed
        self.hot = self.blind = 0
        self.peak = 0.0

    def reading(self, temp: float | None) -> str | None:
        """Take one reading; a reason to end the jobs, or None."""
        if temp is None:
            self.hot, self.blind = 0, self.blind + 1
            if self.blind >= self.blind_allowed:
                return f"the temperature could not be read {self.blind} times running"
            return None
        self.blind, self.peak = 0, max(self.peak, temp)
        self.hot = self.hot + 1 if temp >= self.limit else 0
        if self.hot >= self.strikes:
            return f"{temp:.0f}C, at or above {self.limit:.0f}C for {self.hot} readings running"
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=float, default=84.0, help="GPU C at which the jobs are ended")
    parser.add_argument("--every", type=float, default=15.0, help="seconds between readings")
    parser.add_argument("--out-dir", default="artifacts")
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path, status_path = out / "watchdog.log", out / "watchdog.status.json"
    watch = Watch(args.limit, blind_allowed=max(2, round(60 / args.every)))

    def log(text: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    log(f"watchdog on (pid {os.getpid()}): ends this project's GPU jobs at {args.limit:.0f}C held for "
        f"{watch.strikes} readings, {args.every:.0f}s apart")
    stopped: list[str] = []
    last_note = time.time()
    while True:
        temp = temperature()
        reason = watch.reading(temp)
        if reason:
            jobs = gpu_jobs()
            if jobs:
                ended = end(jobs)
                stopped += ended
                log(f"ENDED THE GPU JOBS: {reason}. " + "; ".join(ended))
            elif watch.hot == watch.strikes or watch.blind == watch.blind_allowed:
                log(f"{reason}, and none of this project's GPU jobs is running: nothing to end")
        if time.time() - last_note >= 600:
            last_note = time.time()
            log(f"watching: {'unreadable' if temp is None else f'{temp:.0f}C'} now, peak {watch.peak:.0f}C, "
                f"{len(gpu_jobs())} GPU job(s) running")
        scratch = status_path.with_suffix(".tmp")
        try:
            scratch.write_text(json.dumps({
                "updated": time.time(), "pid": os.getpid(), "limit": args.limit, "temp": temp,
                "peak": watch.peak, "stopped": stopped[-5:],
            }), encoding="utf-8")
            os.replace(scratch, status_path)
        except OSError:
            pass  # a reader had the file open; the next reading writes a newer one
        time.sleep(args.every)


if __name__ == "__main__":
    main()
