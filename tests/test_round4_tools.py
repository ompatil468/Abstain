"""Round 4's two runners: the tripwire experiment and the parts A and B analysis.

Both are bench scripts whose whole point is that each step runs once, by rules
fixed in advance. These tests pin that on synthetic data: no model, no judge.
"""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from abstain import cli
from test_cli import write_store

BENCH = Path(__file__).parent.parent / "bench"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@pytest.fixture
def tripwire(tmp_path, monkeypatch):
    before = {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES")}
    module = load_script("tripwire")
    assert before == {key: os.environ.get(key) for key in before}, "importing it changed the process"
    monkeypatch.setattr(module, "ROUND4", tmp_path)
    monkeypatch.setattr(module, "CHOICE", tmp_path / "tripwire_choice.json")
    monkeypatch.setattr(module, "RESULT", tmp_path / "tripwire_fresh.json")
    return module


def traffic(n, *, wrong, seed, shift=0.0):
    """Scores where a wrong answer scores higher, and `shift` moves the whole distribution."""
    rng = np.random.default_rng(seed)
    losses = (rng.random(n) < wrong).astype(float)
    return rng.normal(shift + 1.5 * losses, 1.0), losses


class TestTripwireExperiment:
    def test_a_change_is_caught_and_most_of_its_wrong_answers_never_go_out(self, tripwire):
        base, other = traffic(3000, wrong=0.1, seed=0), traffic(2000, wrong=0.6, seed=1, shift=-3.0)
        out = tripwire.one_stream(base, other, n_cal=1800, seed=0, block=50, p_alarm=1e-4)
        assert out["shift_at"] == 1200 and not out["false_alarm"]
        assert 1200 < out["tripped_at"] <= 1200 + 150
        frozen, guarded = out["frozen"], out["guarded"]
        # the shifted questions look confident to a frozen threshold, and are mostly wrong
        assert frozen["risk_after"] > 0.3 and frozen["wrong_after"] > 500
        assert guarded["wrong_after"] < 0.1 * frozen["wrong_after"]
        # nothing before the change is touched
        assert (guarded["answered_before"], guarded["wrong_before"]) == (
            frozen["answered_before"], frozen["wrong_before"])
        assert guarded["risk_overall"] < frozen["risk_overall"]

    def test_a_change_that_leaves_the_scores_looking_the_same_goes_straight_past_it(self, tripwire):
        # six in ten answers are now wrong, but the scores sit almost where they sat before
        base, other = traffic(3000, wrong=0.1, seed=0), traffic(2000, wrong=0.6, seed=1, shift=-1.0)
        out = tripwire.one_stream(base, other, n_cal=1800, seed=0, block=50, p_alarm=1e-4)
        assert out["tripped_at"] is None and out["guarded"] == out["frozen"]
        assert out["frozen"]["risk_after"] > 0.3

    def test_everything_after_the_trip_is_refused_and_nothing_before_it(self, tripwire):
        base, other = traffic(3000, wrong=0.1, seed=0), traffic(2000, wrong=0.6, seed=1, shift=-3.0)
        out = tripwire.one_stream(base, other, n_cal=1800, seed=3, block=100, p_alarm=1e-4)
        # a block of 100 decides only when it is full, so the count is a whole number of blocks
        assert out["tripped_at"] % 100 == 0
        assert out["guarded"]["answered_after"] <= out["tripped_at"] - out["shift_at"]

    def test_a_trip_on_unchanged_questions_is_counted_as_a_false_alarm(self, tripwire):
        base = traffic(3000, wrong=0.1, seed=0)
        quiet = [tripwire.one_stream(base, None, n_cal=1800, seed=s, block=50, p_alarm=0.2) for s in range(5)]
        # with an alarm level this loose nearly every run trips, and with no change every trip is false
        assert any(r["tripped_at"] is not None for r in quiet)
        assert all(r["false_alarm"] == (r["tripped_at"] is not None) for r in quiet)
        tripped = next(r for r in quiet if r["false_alarm"])
        assert tripped["guarded"]["answered_before"] < tripped["frozen"]["answered_before"]

    def test_a_promise_that_cannot_be_certified_gives_no_stream(self, tripwire):
        rng = np.random.default_rng(0)
        hopeless = rng.normal(size=600), (rng.random(600) < 0.5).astype(float)
        assert tripwire.one_stream(hopeless, None, n_cal=360, seed=0, block=50, p_alarm=1e-3) is None

    def test_the_summary_counts_false_alarms_apart_from_catches(self, tripwire):
        base, other = traffic(3000, wrong=0.1, seed=0), traffic(2000, wrong=0.6, seed=1, shift=-3.0)
        runs = tripwire.partitions(base, other, n_cal=1800, block=50, p_alarm=1e-4)
        report = tripwire.summarize(runs, shifted=True)
        assert report["partitions"] == len(runs) == tripwire.SPLITS
        assert report["tripped"] == report["false_alarms"] + report["caught_after_the_change"]
        delay = report["questions_after_the_change_until_it_tripped"]
        assert 0 < delay["median"] <= delay["max"]
        assert report["guarded"]["wrong_after"] < report["frozen"]["wrong_after"]
        assert report["guarded"]["wrong_after_worst"] >= report["guarded"]["wrong_after"]
        quiet = tripwire.summarize(tripwire.partitions(base, None, n_cal=1800, block=50, p_alarm=1e-4), shifted=False)
        assert quiet["tripped"] == quiet["false_alarms"] and "caught_after_the_change" not in quiet

    def test_each_step_runs_once(self, tripwire, tmp_path, monkeypatch):
        (tmp_path / "tripwire_choice.json").write_text("{}", encoding="utf-8")
        monkeypatch.setattr("sys.argv", ["tripwire.py", "choose"])
        with pytest.raises(SystemExit, match="runs once"):
            tripwire.main()
        (tmp_path / "tripwire_fresh.json").write_text("{}", encoding="utf-8")
        monkeypatch.setattr("sys.argv", ["tripwire.py", "run"])
        with pytest.raises(SystemExit, match="runs once"):
            tripwire.main()

    def test_the_fresh_sets_are_not_touched_before_the_settings_are_chosen(self, tripwire, monkeypatch):
        monkeypatch.setattr("sys.argv", ["tripwire.py", "run"])
        monkeypatch.setattr(tripwire, "scored", lambda *a, **k: pytest.fail("read the fresh sets"))
        with pytest.raises(SystemExit, match="choose the settings first"):
            tripwire.main()

    def test_the_candidates_are_the_six_the_protocol_names(self, tripwire):
        assert sorted(tripwire.CANDIDATES) == [(50, 1e-4), (50, 1e-3), (100, 1e-4), (100, 1e-3), (200, 1e-4), (200, 1e-3)]
        assert (tripwire.ALPHA, tripwire.DELTA, tripwire.SPLITS) == (0.05, 0.05, 50)


def regroup(path, groups):
    """Give a toy store's questions these types in turn; everything else stays as it was."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = [dict(json.loads(line), group=groups[i % len(groups)]) for i, line in enumerate(lines)]
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class TestRound4Runner:
    """bench/analyze_round4.py end to end on toy stores named like the real ones."""

    SIZES = {
        "sciq_open_fresh2": 900, "sciq_open_train": 250, "sciq_open": 250, "sciq_open_fresh": 250,
        "squad_explain_fresh": 1500, "squad_open_train": 300, "squad_open": 300, "squad_open_fresh": 400,
        # parts D and E
        "sciq_fresh": 600, "sciq_train": 250, "sciq": 250, "squad_closed_train": 250, "squad_closed": 200,
        "squad_closed_fresh": 300, "trivia_train": 300, "trivia_fresh": 500,
    }

    @pytest.fixture
    def runner(self, tmp_path, monkeypatch):
        module = load_script("analyze_round4")
        round4 = tmp_path / "round4"
        monkeypatch.setattr(module, "ARTIFACTS", tmp_path)
        monkeypatch.setattr(module, "FRESH", tmp_path / "fresh")
        monkeypatch.setattr(module, "ROUND4", round4)
        monkeypatch.setattr(module, "CERTIFICATE", round4 / "squad_explain_fresh.calib.json")
        monkeypatch.setattr(module, "EARLIER_EXPLANATION", round4 / "squad_open_fresh_explanation.jsonl")
        monkeypatch.setattr(module, "MIXED", round4 / "mixed_fresh.jsonl")
        monkeypatch.setattr(module, "MIXED_CERTIFICATE", round4 / "mixed_fresh.calib.json")
        monkeypatch.setattr(module, "SCIENCE_MEMORY_CERTIFICATE", round4 / "sciq_fresh.calib.json")
        monkeypatch.setattr(module, "EXPECTED", {"sciq_open_fresh2": 900, "squad_explain_fresh": 1500,
                                                 "trivia_fresh": 500, "trivia_train": 300})
        monkeypatch.setattr(module, "PROMISES", {"sciq_open_fresh2": ["0.05", "0.03", "0.02"],
                                                 "squad_explain_fresh": ["0.001", "0.15", "0.20"],
                                                 "trivia_fresh": ["0.10", "0.20"], "mixed_fresh": ["0.10"]})
        monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
        for i, (name, n) in enumerate(self.SIZES.items()):
            # the science-from-memory set mixes two splits; only its training-split half joins the pool
            write_store(tmp_path / f"{name}.jsonl", n, seed=30 + i, prefix=f"{name}-")
        lines = (tmp_path / "sciq_fresh.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines]
        for i, row in enumerate(rows):
            row["qid"] = f"sciq:{'train' if i % 2 else 'test'}:{i}"
        (tmp_path / "sciq_fresh.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        regroup(tmp_path / "squad_open_fresh.jsonl", ["why", "what", "how", "who", "other"])
        return module

    def test_every_step_runs_once_and_is_not_redone(self, runner, tmp_path, capsys):
        outcome = runner.main(["--no-semantic"])
        plan = runner.steps("fallback", None, True)
        assert list(outcome) == [name for name, _, _ in plan] and len(plan) == 14 + 4 + 6
        assert set(outcome.values()) == {"ok"}, outcome
        round4 = tmp_path / "round4"
        assert all(output.exists() and output.parent == round4 for _, output, _ in plan)

        # part A: fitted on every science-with-passage question already retired
        report = read(round4 / "sciq_open_fresh2_alpha0.03_fallback_report.json")
        assert [Path(s).stem for s in report["train_store"]] == ["sciq_open_train", "sciq_open", "sciq_open_fresh"]
        assert report["one_split"]["split_sizes"]["calibration"] == 540
        # the control: the same score with as few calibration questions as last time
        control = read(round4 / "sciq_open_fresh2_cal529_alpha0.03_fallback_report.json")
        assert control["train_store"] == report["train_store"]
        assert control["one_split"]["split_sizes"] == {"probe_train": 0, "calibration": 529, "test": 371}
        # the control added when that one surprised: last round's score, with few and with all
        for tag, calibration in (("earlier_score_cal529", 529), ("earlier_score", 540)):
            earlier_score = read(round4 / f"sciq_open_fresh2_{tag}_alpha0.03_fallback_report.json")
            assert [Path(s).stem for s in earlier_score["train_store"]] == ["sciq_open_train", "sciq_open"]
            assert earlier_score["one_split"]["split_sizes"]["calibration"] == calibration

        # part B: the first promise is out of reach here, so the certificate is at the next one
        certificate = read(round4 / "squad_explain_fresh.calib.json")
        assert certificate["alpha"] == 0.15 and certificate["n_calibration"] == 1500
        assert "no certificate at 0.1%" in (round4 / "analysis.log").read_text(encoding="utf-8")
        earlier = [json.loads(line) for line in (round4 / "squad_open_fresh_explanation.jsonl").open(encoding="utf-8")]
        assert len(earlier) == 240 and {row["group"] for row in earlier} == {"why", "how", "other"}
        check = read(round4 / "check_squad_explain_fresh_on_squad_open_fresh_explanation.json")
        assert check["n"] == 240 and check["alpha"] == 0.15 and check["store"] == "squad_open_fresh_explanation"
        # part E: fitted on its own training questions; the science certificate is tried on it unchanged
        trivia = read(round4 / "trivia_fresh_alpha0.2_fallback_report.json")
        assert [Path(s).stem for s in trivia["train_store"]] == ["trivia_train"]
        carried = read(round4 / "check_sciq_fresh_on_trivia_fresh.json")
        assert carried["alpha"] == 0.20 and carried["n"] == 500 and carried["store"] == "trivia_fresh"

        # part D: each kind once, marked by kind; science from memory only from the training split
        pool = [json.loads(line) for line in (round4 / "mixed_fresh.jsonl").open(encoding="utf-8")]
        kinds = {kind: sum(row["group"] == kind for row in pool)
                 for kind in ("general_passage", "science_passage", "science_memory")}
        assert kinds == {"general_passage": 400, "science_passage": 250, "science_memory": 300}
        assert all(row["qid"].startswith("sciq:train:") for row in pool if row["group"] == "science_memory")
        assert {row["meta"]["question_type"] for row in pool} <= {"who", "what", "when", "why", "how", "other"}
        mixed = read(round4 / "mixed_fresh_alpha0.1_fallback_report.json")
        assert len(mixed["train_store"]) == 8 and mixed["one_split"]["n_records"] == 950
        by_kind = read(round4 / "mixed_fresh_groups_alpha0.1.json")
        assert {g["group"] for g in by_kind["groups"]} == set(kinds)
        two = read(round4 / "mixed_fresh_groups_merged_alpha0.1.json")
        assert {g["group"]: sorted(g["members"]) for g in two["policy_groups"]} == {
            "has_passage": ["general_passage", "science_passage"], "from_memory": ["science_memory"]}
        general = read(round4 / "mixed_fresh.calib.json")
        assert general["alpha"] == 0.05 and general["n_calibration"] == 950
        removed = read(round4 / "check_mixed_fresh_on_squad_closed_fresh.json")
        assert removed["n"] == 300 and removed["certificate"] == "mixed_fresh.calib.json"
        # nothing lands among the fresh test's files or version 2's
        assert not list(tmp_path.glob("*_report.json")) and not (tmp_path / "fresh").exists()

        capsys.readouterr()
        again = runner.main(["--no-semantic"])
        assert set(again.values()) == {"already done"}
        assert "already done (sciq_open_fresh2_alpha0.05_fallback_report.json)" in capsys.readouterr().out

    def test_the_explanation_store_is_the_original_records_untouched(self, runner, tmp_path):
        runner.main(["--no-semantic", "--only", "as a store"])
        original = {json.loads(line)["qid"]: line.rstrip("\n")
                    for line in (tmp_path / "squad_open_fresh.jsonl").open(encoding="utf-8")}
        kept = (tmp_path / "round4" / "squad_open_fresh_explanation.jsonl").read_text(encoding="utf-8").splitlines()
        assert kept and all(original[json.loads(line)["qid"]] == line for line in kept)

    def test_half_a_question_set_is_not_analysed(self, runner, tmp_path):
        path = tmp_path / "sciq_open_fresh2.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        path.write_text("".join(lines[:450]), encoding="utf-8")  # generation still under way
        outcome = runner.main(["--no-semantic", "--only", "at 0.05"])
        assert outcome["sciq_open_fresh2 at 0.05"] == "skipped"
        assert outcome["sciq_open_fresh2 at 0.05 (cal529)"] == "skipped"
        assert "sciq_open_fresh2 has 450 of 900 questions" in (tmp_path / "round4" / "analysis.log").read_text(
            encoding="utf-8")
        assert not list((tmp_path / "round4").glob("sciq_open_fresh2*"))

    def test_without_a_certificate_there_is_nothing_to_check(self, runner, tmp_path, monkeypatch):
        monkeypatch.setitem(runner.PROMISES, "squad_explain_fresh", ["0.001"])
        outcome = runner.main(["--no-semantic", "--only", "explanation"])
        assert outcome["explanation certificate"] == "ran, but wrote nothing"
        assert outcome["explanation certificate on the fresh test's explanation questions"] == "skipped"
        assert "cannot be certified" in (tmp_path / "round4" / "analysis.log").read_text(encoding="utf-8")

    def test_a_laptop_that_will_not_cool_ends_the_run_there(self, runner, tmp_path, monkeypatch):
        from abstain.thermal import TooHot

        calls = []

        def hot(argv):
            calls.append(argv[0])
            raise TooHot("still 80C after 10 min of pausing")

        monkeypatch.setattr(cli, "main", hot)
        outcome = runner.main(["--no-semantic"])
        # the first step stops everything: no later step is even started
        assert calls == ["analyze"] and list(outcome) == ["sciq_open_fresh2 at 0.05"]
        assert outcome["sciq_open_fresh2 at 0.05"].startswith("stopped for heat")
        assert "STOPPED FOR HEAT" in (tmp_path / "round4" / "analysis.log").read_text(encoding="utf-8")

    def test_the_entailment_model_pauses_earlier_at_night(self, runner):
        runner.main(["--list"])
        assert (cli.ANALYSIS_PAUSE_AT, cli.ANALYSIS_RESUME_AT) == (76.0, 69.0)
        assert cli.ANALYSIS_STOP_AT == 86.0

    def test_listing_runs_nothing(self, runner, tmp_path, capsys):
        assert runner.main(["--list"]) == {}
        assert not (tmp_path / "round4").exists()
        assert "[ ] sciq_open_fresh2 at 0.03 (cal529)" in capsys.readouterr().out

    def test_the_real_plan_is_the_protocols(self):
        module = load_script("analyze_round4")
        assert module.TRAINING["sciq_open_fresh2"] == ["sciq_open_train", "sciq_open", "sciq_open_fresh"]
        assert module.TRAINING["squad_explain_fresh"] == ["squad_open_train", "squad_open"]
        assert module.TRAINING["trivia_fresh"] == ["trivia_train"]
        assert module.TRAINING["mixed_fresh"] == [
            "squad_open_train", "squad_open", "sciq_train", "sciq", "sciq_open_train", "sciq_open",
            "squad_closed_train", "squad_closed"]
        for target in ("squad_explain_fresh", "trivia_fresh", "mixed_fresh", "sciq_fresh"):
            assert not any("fresh" in name for name in module.TRAINING[target]), target
        assert module.PROMISES == {"sciq_open_fresh2": ["0.05", "0.03", "0.02"],
                                   "squad_explain_fresh": ["0.05", "0.075", "0.10"],
                                   "trivia_fresh": ["0.10", "0.20", "0.30", "0.40"],
                                   "mixed_fresh": ["0.05", "0.10"]}
        assert module.EXPECTED == {"sciq_open_fresh2": 4000, "squad_explain_fresh": 3000,
                                   "trivia_fresh": 2500, "trivia_train": 1000}
        assert module.CONTROL_CALIBRATION == 529
        assert module.EARLIER_SCIENCE_TRAINING == ["sciq_open_train", "sciq_open"]
        assert [kind for _, kind, _ in module.KINDS] == ["general_passage", "science_passage", "science_memory"]


class TestWatchdog:
    """bench/gpu_watchdog.py: the decision to end the GPU jobs, apart from clock and processes."""

    @pytest.fixture
    def watchdog(self):
        return load_script("gpu_watchdog")

    def test_a_warm_card_is_left_alone(self, watchdog):
        watch = watchdog.Watch(84.0)
        assert [watch.reading(t) for t in (70, 78, 83, 83.9, 76)] == [None] * 5
        assert watch.peak == 83.9

    def test_three_hot_readings_running_end_the_jobs(self, watchdog):
        watch = watchdog.Watch(84.0)
        assert watch.reading(85) is None and watch.reading(86) is None
        assert "at or above 84C for 3 readings" in watch.reading(84)

    def test_a_single_spike_does_not(self, watchdog):
        watch = watchdog.Watch(84.0)
        assert [watch.reading(t) for t in (85, 86, 80, 85, 86, 79)] == [None] * 6

    def test_it_keeps_saying_so_while_the_card_stays_hot(self, watchdog):
        watch = watchdog.Watch(84.0)
        reasons = [watch.reading(90) for _ in range(5)]
        assert reasons[:2] == [None, None] and all(reasons[2:])

    def test_a_card_that_cannot_be_read_counts_as_a_reason_too(self, watchdog):
        watch = watchdog.Watch(84.0, blind_allowed=4)
        assert [watch.reading(None) for _ in range(3)] == [None] * 3
        assert "could not be read 4 times" in watch.reading(None)
        assert watch.reading(70) is None and watch.blind == 0

    def test_it_only_ever_looks_for_this_projects_gpu_jobs(self, watchdog):
        assert "generate_all.py" in watchdog.GPU_JOBS and "analyze_round4.py" in watchdog.GPU_JOBS
        # the office and this watchdog itself are not on the list
        assert not any("server" in job or "watchdog" in job for job in watchdog.GPU_JOBS)

    def test_of_the_ollamas_running_it_only_ends_the_one_beside_this_project(self, watchdog, monkeypatch):
        import psutil

        class Running:
            def __init__(self, pid, name, exe, cmdline=()):
                self.info = {"pid": pid, "name": name, "exe": exe, "cmdline": list(cmdline)}

        ours = str(watchdog.OLLAMA_HOME / "ollama.exe")
        running = [Running(1, "ollama.exe", ours), Running(2, "ollama.exe", r"D:\Programs\Ollama\ollama.exe"),
                   Running(3, "python.exe", "python.exe", ["python", "-u", "bench/round12_ollama.py", "generate"]),
                   Running(4, "python.exe", "python.exe", ["python", "-u", "bench/memory_guard.py"])]
        monkeypatch.setattr(psutil, "process_iter", lambda attrs=None: iter(running))
        assert [p.info["pid"] for p in watchdog.gpu_jobs()] == [1, 3]

    def test_the_temperature_is_a_number_or_nothing(self, watchdog):
        temp = watchdog.temperature()
        assert temp is None or 0 < temp < 120

