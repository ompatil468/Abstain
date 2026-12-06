"""Record the machine's state every few seconds, so a sudden restart leaves its last moments on disk.

    python bench/black_box.py          # -> artifacts/black_box.csv

Each line is flushed to the disk before the next reading: the laptop has restarted without warning
during long runs, with no crash dump and nothing in the system log. It reads the card through
nvidia-smi and the rest through Windows calls, and changes nothing. The processor's temperature is
not available this way. A failed reading leaves its field empty and never stops the recording.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "artifacts" / "black_box.csv"
HEADER = "time,gpu_c,gpu_w,gpu_mhz,gpu_busy,gpu_mib,cpu_busy,ram_free_mib,on_charger,battery_pct"


class FileTime(ctypes.Structure):
    _fields_ = [("low", ctypes.c_ulong), ("high", ctypes.c_ulong)]

    def value(self) -> int:
        return (self.high << 32) | self.low


class Memory(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                ("free", ctypes.c_ulonglong), ("page_total", ctypes.c_ulonglong), ("page_free", ctypes.c_ulonglong),
                ("virtual_total", ctypes.c_ulonglong), ("virtual_free", ctypes.c_ulonglong), ("extended", ctypes.c_ulonglong)]


class Power(ctypes.Structure):
    _fields_ = [("on_charger", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("percent", ctypes.c_ubyte),
                ("saver", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full_life", ctypes.c_ulong)]


def card() -> list[str]:
    try:
        done = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.gr,utilization.gpu,memory.used",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        fields = [field.strip() for field in done.stdout.strip().splitlines()[0].split(",")]
        return fields if len(fields) == 5 else [""] * 5
    except (OSError, IndexError, subprocess.SubprocessError):
        return [""] * 5


def processor_times() -> tuple[int, int]:
    idle, kernel, user = FileTime(), FileTime(), FileTime()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
    return idle.value(), kernel.value() + user.value()  # kernel time includes idle time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--every", type=float, default=5.0)
    args = parser.parse_args()
    kernel = ctypes.windll.kernel32
    fresh = not OUT.exists()
    with OUT.open("a", encoding="utf-8") as handle:
        if fresh:
            handle.write(HEADER + "\n")
        last_idle, last_total = processor_times()
        while True:
            time.sleep(args.every)
            idle, total = processor_times()
            busy = 100 * (1 - (idle - last_idle) / max(1, total - last_total))
            last_idle, last_total = idle, total
            memory, power = Memory(), Power()
            memory.length = ctypes.sizeof(Memory)
            kernel.GlobalMemoryStatusEx(ctypes.byref(memory))
            kernel.GetSystemPowerStatus(ctypes.byref(power))
            row = [time.strftime("%Y-%m-%d %H:%M:%S"), *card(), f"{busy:.0f}", str(memory.free // 2**20), str(power.on_charger), str(power.percent)]
            handle.write(",".join(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


if __name__ == "__main__":
    main()
