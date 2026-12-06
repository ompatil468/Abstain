"""Keep a laptop GPU out of trouble during long generation runs.

Sustained sampling on a mobile GPU is a different thermal problem from a
benchmark burst: the run is hours long, the chassis is on a desk rather than in a
rack, and the machine is charging the whole time. The driver will protect the
silicon on its own -- this card slows at 97C and cuts out at 100C -- but reaching
those limits means thermal throttling, which silently halves throughput, and a
very hot laptop.

So the run watches its own temperature and stops feeding the GPU when it climbs,
resuming once it has recovered. Pausing costs wall-clock time; throttling costs
the same time and runs hot doing it.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable

__all__ = ["gpu_stats", "ThermalGuard", "TooHot"]

_QUERY = "temperature.gpu,utilization.gpu,power.draw,clocks.current.sm"


def gpu_stats() -> dict[str, float] | None:
    """Current GPU telemetry, or None when there is no NVIDIA GPU to read."""
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None

    fields = [f.strip() for f in out.splitlines()[0].split(",")]

    def num(value: str) -> float:
        try:
            return float(value)
        except ValueError:
            return float("nan")

    keys = ["temperature_c", "utilization_pct", "power_w", "clock_mhz"]
    return dict(zip(keys, (num(f) for f in fields)))


class TooHot(RuntimeError):
    """The GPU would not cool, got far hotter than the guard allows, or could not be
    read. Raised only by a strict guard: the run should stop here, not push on."""


@dataclass
class ThermalGuard:
    """Blocks the caller while the GPU is too hot.

    Hysteresis is the point of the two thresholds: pausing at `pause_at` and only
    resuming at the lower `resume_at` means the run cools properly once instead of
    oscillating across a single limit every few seconds.

    `max_pause_seconds` bounds how long any single cooldown may take, so an
    overnight run cannot be stalled forever by a blocked vent -- it logs loudly and
    continues rather than hanging silently.

    That is the right default for someone watching the run and the wrong one for a
    laptop left alone overnight, where "continuing anyway" means heating a machine
    whose cooling has already failed. A `strict` guard raises `TooHot` instead, in
    three situations: a cooldown that has not worked after `max_pause_seconds`; a
    reading at or above `stop_at`, which a working guard never lets happen; and a
    temperature that cannot be read `max_blind_checks` times running. Runs here are
    resumable, so stopping costs nothing but time.
    """

    # Tuned against a 3050 Ti laptop that settles at 83C under sustained sampling.
    # A pause point below the settling temperature stalls the run every few
    # questions and cools for a minute each time, tripling wall-clock for no
    # thermal benefit; a narrow band just above it keeps cooldowns short. 84C
    # leaves 13C of headroom to this card's 97C throttle and 16C to its 100C
    # shutdown, so the limiter is comfort and sustained-clock stability, not safety.
    pause_at: float = 84.0
    resume_at: float = 78.0
    poll_seconds: float = 5.0
    max_pause_seconds: float = 600.0
    verbose: bool = True
    strict: bool = False
    stop_at: float | None = None
    max_blind_checks: int = 3
    # Injectable so the hysteresis logic is testable without a GPU, and so a run
    # on other hardware can supply its own telemetry source.
    read_stats: Callable[[], dict[str, float] | None] = gpu_stats
    sleep: Callable[[float], None] = time.sleep

    pauses: int = field(default=0, init=False)
    paused_seconds: float = field(default=0.0, init=False)
    peak_temp: float = field(default=0.0, init=False)
    available: bool = field(default=True, init=False)
    blind_checks: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.resume_at >= self.pause_at:
            raise ValueError(
                f"resume_at ({self.resume_at}) must be below pause_at ({self.pause_at}) "
                "for hysteresis to work"
            )
        if self.stop_at is not None and self.stop_at <= self.pause_at:
            raise ValueError(
                f"stop_at ({self.stop_at}) must be above pause_at ({self.pause_at}): "
                "it is the line the pause is there to keep the GPU away from"
            )
        self.available = self.read_stats() is not None

    def _seen(self, temp: float) -> None:
        self.peak_temp = max(self.peak_temp, temp)
        if self.stop_at is not None and temp >= self.stop_at:
            raise TooHot(
                f"{temp:.0f}C is at or above the stop limit of {self.stop_at:.0f}C; "
                "stopping instead of pausing, because pausing has not kept it away from there"
            )

    def _blind(self, when: str) -> None:
        self.available = False
        self.blind_checks += 1
        if self.strict and self.blind_checks >= self.max_blind_checks:
            raise TooHot(
                f"the GPU temperature could not be read {self.blind_checks} times running "
                f"({when}); stopping rather than running blind"
            )

    def check(self) -> dict[str, float] | None:
        """Read the GPU and block until it is cool enough to continue."""
        stats = self.read_stats()
        if stats is None:
            self._blind("before a batch")
            return None

        self.available, self.blind_checks = True, 0
        temp = stats["temperature_c"]
        self._seen(temp)
        if temp < self.pause_at:
            return stats

        self.pauses += 1
        started = time.time()
        if self.verbose:
            print(
                f"  [thermal] {temp:.0f}C >= {self.pause_at:.0f}C - pausing until "
                f"{self.resume_at:.0f}C",
                flush=True,
            )
        # Bound the wait by poll count rather than elapsed wall-clock: the loop only
        # advances by sleeping, so a clock-based deadline never fires if sleeping is
        # cheap, and the guard would spin instead of giving up.
        max_polls = max(1, int(self.max_pause_seconds / max(self.poll_seconds, 1e-3)))
        polls = 0
        while temp >= self.resume_at:
            if polls >= max_polls:
                if self.strict:
                    raise TooHot(
                        f"still {temp:.0f}C after {self.max_pause_seconds / 60:.0f} min of "
                        f"pausing (it should have fallen to {self.resume_at:.0f}C); stopping. "
                        "Check that the vents are clear"
                    )
                print(
                    f"  [thermal] still {temp:.0f}C after "
                    f"{self.max_pause_seconds / 60:.0f} min - continuing anyway; "
                    "check that the vents are clear",
                    flush=True,
                )
                break
            self.sleep(self.poll_seconds)
            polls += 1
            current = self.read_stats()
            if current is None:
                # one lost reading in a cooldown is not a reason to go back to work hot
                self._blind("during a cooldown")
                if self.strict:
                    continue
                break
            self.blind_checks = 0
            temp = current["temperature_c"]
            self._seen(temp)

        waited = time.time() - started
        self.paused_seconds += waited
        if self.verbose:
            print(f"  [thermal] resumed at {temp:.0f}C after {waited:.0f}s", flush=True)
        return self.read_stats()

    def throttled(
        self, every_seconds: float = 4.0, clock: Callable[[], float] = time.monotonic
    ) -> Callable[[], None]:
        """A check cheap enough to call after every small batch.

        Reading the GPU launches a process, which costs more than one forward
        pass of a small model, so a caller that checks after every batch would
        spend most of its time asking. The returned function reads the GPU at
        most once per `every_seconds` and does nothing in between.
        """
        last = [float("-inf")]

        def check() -> None:
            if clock() - last[0] < every_seconds:
                return
            self.check()
            # timed from the end of the check, so a cooldown is not followed by
            # an immediate second reading
            last[0] = clock()

        return check

    def summary(self) -> str:
        if not self.available:
            return "thermal: no NVIDIA GPU detected, no throttling applied"
        return (
            f"thermal: peak {self.peak_temp:.0f}C, {self.pauses} cooldown pause(s) "
            f"totalling {self.paused_seconds / 60:.1f} min"
        )
