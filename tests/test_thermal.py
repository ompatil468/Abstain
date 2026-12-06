import pytest

from abstain.thermal import ThermalGuard, TooHot, gpu_stats


def reader(*temps):
    """A fake telemetry source that walks the given temperatures, then holds the last.

    The guard reads once at construction to detect whether a GPU exists, so the
    first value here is consumed by that probe; `probe=` names it for clarity.
    """
    seq = list(temps)

    def read():
        temp = seq.pop(0) if len(seq) > 1 else seq[0]
        return {"temperature_c": temp, "utilization_pct": 50.0, "power_w": 40.0, "clock_mhz": 1200.0}

    return read


PROBE = 50.0  # consumed by the construction-time availability check


class TestGpuStats:
    def test_returns_none_or_a_full_reading(self):
        stats = gpu_stats()
        if stats is None:
            return
        assert set(stats) == {"temperature_c", "utilization_pct", "power_w", "clock_mhz"}
        assert 0 < stats["temperature_c"] < 120


class TestThermalGuard:
    def test_requires_hysteresis(self):
        with pytest.raises(ValueError, match="hysteresis"):
            ThermalGuard(pause_at=80.0, resume_at=85.0)
        with pytest.raises(ValueError, match="hysteresis"):
            ThermalGuard(pause_at=80.0, resume_at=80.0)

    def test_cool_gpu_does_not_pause(self):
        guard = ThermalGuard(read_stats=reader(PROBE, 60.0), sleep=lambda s: None, verbose=False)
        guard.check()
        assert guard.pauses == 0
        assert guard.peak_temp == 60.0

    def test_hot_gpu_pauses_until_resume_point(self):
        # 90 triggers the pause, then it cools past resume_at=78
        guard = ThermalGuard(
            pause_at=84.0,
            resume_at=78.0,
            read_stats=reader(PROBE, 90.0, 88.0, 82.0, 79.0, 77.0),
            sleep=lambda s: None,
            verbose=False,
        )
        guard.check()
        assert guard.pauses == 1
        assert guard.peak_temp == 90.0

    def test_pause_is_bounded_so_a_run_cannot_hang(self):
        """A blocked vent must not stall an overnight run forever."""
        ticks = {"n": 0}

        def never_cools():
            return {"temperature_c": 95.0, "utilization_pct": 0.0, "power_w": 1.0, "clock_mhz": 1.0}

        def fake_sleep(seconds):
            ticks["n"] += 1
            if ticks["n"] > 1000:
                raise AssertionError("guard did not give up")

        guard = ThermalGuard(
            pause_at=84.0,
            resume_at=78.0,
            poll_seconds=30.0,
            max_pause_seconds=60.0,
            read_stats=never_cools,
            sleep=fake_sleep,
            verbose=False,
        )
        guard.check()
        assert guard.pauses == 1
        assert ticks["n"] < 1000

    def test_missing_gpu_is_a_no_op_not_a_crash(self):
        guard = ThermalGuard(read_stats=lambda: None, verbose=False)
        assert not guard.available
        assert guard.check() is None
        assert "no NVIDIA GPU" in guard.summary()

    def test_summary_reports_peak_and_pauses(self):
        guard = ThermalGuard(
            pause_at=84.0, resume_at=78.0,
            read_stats=reader(PROBE, 90.0, 77.0), sleep=lambda s: None, verbose=False,
        )
        guard.check()
        text = guard.summary()
        assert "peak 90C" in text
        assert "1 cooldown" in text

    def test_defaults_stay_clear_of_the_hardware_throttle(self):
        # this card slows at 97C; the default must leave real headroom
        guard = ThermalGuard(read_stats=lambda: None, verbose=False)
        assert guard.pause_at <= 90.0
        assert guard.pause_at - guard.resume_at >= 3.0


class TestThrottledCheck:
    def test_reads_the_gpu_at_most_once_per_interval(self):
        reads = []

        def read():
            reads.append(1)
            return {"temperature_c": 60.0, "utilization_pct": 50.0, "power_w": 40.0, "clock_mhz": 1200.0}

        now = [0.0]
        guard = ThermalGuard(read_stats=read, sleep=lambda s: None, verbose=False)
        check = guard.throttled(every_seconds=4.0, clock=lambda: now[0])
        reads.clear()  # the construction-time probe

        for _ in range(50):  # fifty batches inside one interval
            check()
            now[0] += 0.05
        assert len(reads) == 1

        now[0] += 4.0
        check()
        assert len(reads) == 2

    def test_still_pauses_when_hot(self):
        now = [0.0]
        guard = ThermalGuard(
            pause_at=80.0, resume_at=72.0,
            read_stats=reader(PROBE, 85.0, 78.0, 71.0), sleep=lambda s: None, verbose=False,
        )
        guard.throttled(clock=lambda: now[0])()
        assert guard.pauses == 1

    def test_interval_is_timed_from_the_end_of_a_cooldown(self):
        now = [0.0]

        def cooling(seconds):
            now[0] += seconds

        guard = ThermalGuard(
            pause_at=80.0, resume_at=72.0, poll_seconds=30.0,
            read_stats=reader(PROBE, 85.0, 71.0, 71.0, 60.0), sleep=cooling, verbose=False,
        )
        check = guard.throttled(every_seconds=4.0, clock=lambda: now[0])
        check()  # pauses for 30 simulated seconds
        assert guard.pauses == 1
        check()  # straight after resuming: inside the interval, so no reading
        assert guard.peak_temp == 85.0
        assert guard.pauses == 1


class TestStrictGuard:
    """Left alone overnight, the run stops when its cooling has failed instead of pushing on."""

    def strict(self, read, **settings):
        settings = {"pause_at": 75.0, "resume_at": 68.0, "stop_at": 86.0, "max_pause_seconds": 60.0,
                    "poll_seconds": 30.0, **settings}
        return ThermalGuard(read_stats=read, sleep=lambda s: None, verbose=False, strict=True, **settings)

    def test_a_normal_cooldown_is_untouched(self):
        guard = self.strict(reader(PROBE, 77.0, 72.0, 67.0))
        guard.check()
        assert guard.pauses == 1 and guard.peak_temp == 77.0

    def test_a_cooldown_that_does_not_work_stops_the_run(self):
        guard = self.strict(reader(PROBE, 78.0))  # holds at 78: a blocked vent
        with pytest.raises(TooHot, match="still 78C after 1 min"):
            guard.check()

    def test_without_strict_the_same_cooldown_gives_up_and_continues(self):
        guard = ThermalGuard(pause_at=75.0, resume_at=68.0, max_pause_seconds=60.0, poll_seconds=30.0,
                             read_stats=reader(PROBE, 78.0), sleep=lambda s: None, verbose=False)
        guard.check()
        assert guard.pauses == 1

    def test_reaching_the_stop_limit_ends_the_run_at_once(self):
        guard = self.strict(reader(PROBE, 87.0))
        with pytest.raises(TooHot, match="stop limit of 86C"):
            guard.check()
        assert guard.pauses == 0  # it did not wait to see whether a pause would help

    def test_climbing_past_the_stop_limit_during_a_pause_ends_the_run(self):
        guard = self.strict(reader(PROBE, 78.0, 82.0, 88.0), max_pause_seconds=600.0)
        with pytest.raises(TooHot, match="88C"):
            guard.check()

    def test_the_stop_limit_works_without_strict_too(self):
        guard = ThermalGuard(pause_at=75.0, resume_at=68.0, stop_at=86.0,
                             read_stats=reader(PROBE, 90.0), sleep=lambda s: None, verbose=False)
        with pytest.raises(TooHot):
            guard.check()

    def test_a_temperature_that_cannot_be_read_stops_the_run_after_three_tries(self):
        readings = iter([{"temperature_c": 60.0, "utilization_pct": 1.0, "power_w": 1.0, "clock_mhz": 1.0}])
        guard = self.strict(lambda: next(readings, None))
        assert guard.check() is None and guard.check() is None  # two blind checks are let through
        with pytest.raises(TooHot, match="could not be read 3 times running"):
            guard.check()

    def test_one_lost_reading_is_forgiven_once_readings_return(self):
        cool = {"temperature_c": 60.0, "utilization_pct": 1.0, "power_w": 1.0, "clock_mhz": 1.0}
        readings = iter([cool, None, None, cool, None, None, cool])
        guard = self.strict(lambda: next(readings, cool))
        for _ in range(6):
            guard.check()
        assert guard.blind_checks == 0 and guard.available

    def test_a_reading_lost_mid_cooldown_does_not_send_it_back_to_work_hot(self):
        hot = {"temperature_c": 78.0, "utilization_pct": 1.0, "power_w": 1.0, "clock_mhz": 1.0}
        cool = {"temperature_c": 66.0, "utilization_pct": 1.0, "power_w": 1.0, "clock_mhz": 1.0}
        readings = iter([cool, hot, None, hot, cool])  # probe, check, lost, still hot, cooled
        slept = []
        guard = ThermalGuard(pause_at=75.0, resume_at=68.0, stop_at=86.0, strict=True, verbose=False,
                             read_stats=lambda: next(readings, cool), sleep=slept.append)
        guard.check()
        assert len(slept) == 3 and guard.pauses == 1  # it waited through the lost reading

    def test_the_stop_limit_has_to_sit_above_the_pause(self):
        with pytest.raises(ValueError, match="stop_at"):
            ThermalGuard(pause_at=80.0, resume_at=72.0, stop_at=80.0)

