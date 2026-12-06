"""What the fresh test added: pooled training stores, the blocked/kept pair,
merged question groups, and re-checking a saved certificate on new questions.

End to end on synthetic stores, like test_cli.py: no model, no entailment judge.
"""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from abstain import cli
from abstain.experiment import alpha_sweep, blocked_and_kept, repeated_splits
from abstain.scorers import SelfCheck
from test_cli import COMMON, write_store


@pytest.fixture
def stores(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
    return {
        "eval": write_store(tmp_path / "unit.jsonl", 600, seed=1, prefix="e"),
        "train": write_store(tmp_path / "unit_train.jsonl", 500, seed=2, prefix="t"),
        "more": write_store(tmp_path / "unit_more.jsonl", 300, seed=3, prefix="m"),
        "new": write_store(tmp_path / "unit_new.jsonl", 400, seed=4, prefix="n"),
    }


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class TestBlockedAndKept:
    def test_counts_each_side_of_the_decision(self):
        admitted = [True, False, True, False, True]
        losses = [1.0, 1.0, 0.0, 0.0, 0.0]
        blocked, kept = blocked_and_kept(admitted, losses)
        assert blocked == pytest.approx(1 / 2) and kept == pytest.approx(2 / 3)

    def test_refusing_everything_blocks_all_and_keeps_none(self):
        assert blocked_and_kept([False] * 4, [1.0, 0.0, 1.0, 0.0]) == (1.0, 0.0)

    def test_answering_everything_blocks_nothing(self):
        assert blocked_and_kept([True] * 4, [1.0, 0.0, 1.0, 0.0]) == (0.0, 1.0)

    def test_nothing_to_count_is_not_a_number(self):
        blocked, kept = blocked_and_kept([True, False], [0.0, 0.0])
        assert math.isnan(blocked) and kept == 0.5
        blocked, kept = blocked_and_kept([True, False], [1.0, 1.0])
        assert blocked == 0.5 and math.isnan(kept)

    def test_the_pair_accounts_for_every_answer(self, stores):
        """answered share = kept x share right + (1 - blocked) x share wrong, split by split."""
        records = cli._load_records(stores["eval"])
        rows = alpha_sweep(
            records, SelfCheck(informed=True), alphas=(0.15,), n_splits=1, seed=0,
            method="fallback", probe_frac=0.0, cal_frac=0.6,
        )
        row = rows[0]
        from abstain.experiment import make_splits

        test = make_splits(records, seed=0, probe_frac=0.0, cal_frac=0.6).test
        wrong = float(np.mean([r.loss for r in test]))
        rebuilt = row["right_kept"] * (1 - wrong) + (1 - row["wrong_blocked"]) * wrong
        assert rebuilt == pytest.approx(row["certified_coverage"])

    def test_a_target_nothing_can_meet_refuses_everything(self, stores):
        records = cli._load_records(stores["eval"])
        (outcome,) = repeated_splits(
            records, [SelfCheck(informed=True)], alpha=0.0005, n_splits=3,
            method="fallback", probe_frac=0.0, cal_frac=0.6,
        )
        assert outcome.certified_rate == 0.0
        assert outcome.wrong_blocked == 1.0 and outcome.right_kept == 0.0

    def test_reports_carry_both_figures(self, stores, tmp_path):
        cli.main(["analyze", "--store", stores["eval"], "--train", stores["train"], "--alpha", "0.10",
                  "--splits", "3", "--sweep", "0.10,0.20", "--no-plots", *COMMON])
        report = read(tmp_path / "unit_alpha0.1_fallback_report.json")
        fused = next(r for r in report["repeated_splits"] if r["name"] == "fused")
        assert 0.5 < fused["wrong_blocked"] <= 1.0 and 0.5 < fused["right_kept"] <= 1.0
        loose, looser = report["alpha_sweep"]["rows"]
        # a looser promise lets more through: fewer wrong answers blocked, more right ones kept
        assert looser["wrong_blocked"] <= loose["wrong_blocked"]
        assert looser["right_kept"] >= loose["right_kept"]


class TestSeveralTrainingStores:
    def test_stores_are_pooled(self, stores, tmp_path, capsys):
        cli.main(["analyze", "--store", stores["eval"], "--train", stores["train"], stores["more"],
                  "--alpha", "0.10", "--splits", "2", "--sweep", "0.10", "--no-plots", *COMMON])
        report = read(tmp_path / "unit_alpha0.1_fallback_report.json")
        assert report["train_store"] == [stores["train"], stores["more"]]
        assert report["train_size"] == 800
        assert "on 800 training questions" in capsys.readouterr().out

    def test_one_store_still_works(self, stores, tmp_path):
        cli.main(["analyze", "--store", stores["eval"], "--train", stores["train"],
                  "--alpha", "0.10", "--splits", "2", "--sweep", "0.10", "--no-plots", *COMMON])
        report = read(tmp_path / "unit_alpha0.1_fallback_report.json")
        assert report["train_store"] == [stores["train"]] and report["train_size"] == 500

    def test_the_same_question_in_two_training_stores_is_refused(self, stores):
        with pytest.raises(SystemExit, match="repeats question"):
            cli.main(["analyze", "--store", stores["eval"], "--train", stores["train"], stores["train"],
                      "--no-plots", *COMMON])

    @pytest.mark.parametrize("command", ["analyze", "certify", "replay", "groups"])
    def test_training_on_the_questions_being_evaluated_is_refused(self, stores, command):
        with pytest.raises(SystemExit, match="also in --train"):
            cli.main([command, "--store", stores["eval"], "--train", stores["train"], stores["eval"], *COMMON])

    def test_drift_refuses_a_deployment_store_the_scorer_was_fitted_on(self, stores):
        with pytest.raises(SystemExit, match="--deploy-store are also in --train"):
            cli.main(["drift", "--store", stores["eval"], "--deploy-store", stores["more"],
                      "--train", stores["train"], stores["more"], "--scorer", "fused",
                      "--no-plots", *COMMON])

    def test_the_summary_names_every_training_store(self, stores, tmp_path, capsys):
        cli.main(["analyze", "--store", stores["eval"], "--train", stores["train"], stores["more"],
                  "--alpha", "0.10", "--splits", "2", "--sweep", "0.10", "--sweep-scorer", "fused",
                  "--no-plots", *COMMON])
        spec = importlib.util.spec_from_file_location(
            "summarize", Path(__file__).parent.parent / "bench" / "summarize.py"
        )
        summarize = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(summarize)
        capsys.readouterr()
        summarize.summarize(tmp_path / "unit_alpha0.1_fallback_report.json")
        out = capsys.readouterr().out
        assert "scorers fitted on unit_train, unit_more (800 questions)" in out
        assert "wrong blocked" in out and "right kept" in out


class TestMergedGroups:
    ARGS = ["--scorer", "fused", "--alpha", "0.10", "--splits", "3", *COMMON]

    def test_merged_types_share_one_threshold(self, stores, tmp_path, capsys):
        cli.main(["groups", "--store", stores["eval"], "--train", stores["train"],
                  "--merge", "people=who,what", *self.ARGS])
        report = read(tmp_path / "unit_groups_merged_alpha0.1.json")
        by_type = {row["group"]: row for row in report["groups"]}
        assert by_type["who"]["calibrated_as"] == by_type["what"]["calibrated_as"] == "people"
        assert by_type["when"]["calibrated_as"] == "when"
        # one certificate between them, so the same share of splits certified
        assert by_type["who"]["grouped_certified_rate"] == by_type["what"]["grouped_certified_rate"]
        policy = {row["group"]: row for row in report["policy_groups"]}
        assert set(policy) == {"people", "when"}
        assert policy["people"]["members"] == ["what", "who"] and policy["people"]["n"] == 400
        assert "(in people)" in capsys.readouterr().out

    def test_rest_collects_every_type_not_named(self, stores, tmp_path):
        cli.main(["groups", "--store", stores["eval"], "--train", stores["train"],
                  "--merge", "dates=when", "--rest", "facts", *self.ARGS])
        report = read(tmp_path / "unit_groups_merged_alpha0.1.json")
        policy = {row["group"]: row for row in report["policy_groups"]}
        assert set(policy) == {"dates", "facts"}
        assert policy["facts"]["members"] == ["what", "who"]
        assert sum(row["n"] for row in policy.values()) == 600

    def test_larger_groups_certify_more_often_than_small_ones(self, stores, tmp_path):
        common = ["groups", "--store", stores["eval"], "--train", stores["train"],
                  "--scorer", "fused", "--alpha", "0.05", "--splits", "5", "--min-group-size", "20", *COMMON]
        cli.main(common)
        apart = read(tmp_path / "unit_groups_alpha0.05.json")
        cli.main([*common, "--rest", "everything"])
        together = read(tmp_path / "unit_groups_merged_alpha0.05.json")
        assert together["overall"]["grouped_coverage"] >= apart["overall"]["grouped_coverage"]

    def test_without_merging_the_report_is_the_old_one(self, stores, tmp_path):
        cli.main(["groups", "--store", stores["eval"], "--train", stores["train"], *self.ARGS])
        report = read(tmp_path / "unit_groups_alpha0.1.json")
        assert report["policy_groups"] == []
        assert all(row["calibrated_as"] == row["group"] for row in report["groups"])
        assert not (tmp_path / "unit_groups_merged_alpha0.1.json").exists()

    @pytest.mark.parametrize("spec, message", [
        ("people", "NAME=type"),
        ("=who", "NAME=type"),
        ("people=", "NAME=type"),
    ])
    def test_a_malformed_merge_is_refused(self, stores, spec, message):
        with pytest.raises(SystemExit, match=message):
            cli.main(["groups", "--store", stores["eval"], "--train", stores["train"],
                      "--merge", spec, *self.ARGS])

    def test_a_type_cannot_be_in_two_groups(self, stores):
        with pytest.raises(SystemExit, match="two groups"):
            cli.main(["groups", "--store", stores["eval"], "--train", stores["train"],
                      "--merge", "a=who,what", "--merge", "b=what", *self.ARGS])


class TestCheck:
    @pytest.fixture
    def certified(self, stores, tmp_path):
        cli.main(["certify", "--store", stores["eval"], "--train", stores["train"], "--scorer", "fused",
                  "--alpha", "0.10", *COMMON])
        return tmp_path / "unit.calib.json"

    def test_a_certificate_is_applied_unchanged_to_new_questions(self, stores, tmp_path, certified, capsys):
        cli.main(["check", "--calibration", str(certified), "--store", stores["new"], *COMMON])
        result = read(tmp_path / "check_unit_on_unit_new.json")
        certificate = read(certified)
        assert result["threshold"] == certificate["threshold"] and result["alpha"] == 0.10
        assert result["n"] == 400 and 0 < result["answered"] <= 400
        assert result["risk"] == pytest.approx(result["errors"] / result["answered"])
        assert result["risk"] <= result["risk_upper_95"]
        assert result["verdict"] in {"held", "above target, within noise", "REFUTED"}
        out = capsys.readouterr().out
        assert "applied unchanged to unit_new: 400 labelled questions" in out
        assert "wrong answers blocked" in out

    def test_it_counts_what_the_saved_scorer_would_decide(self, stores, tmp_path, certified):
        from abstain.scorers import SecondReader

        cli.main(["check", "--calibration", str(certified), "--store", stores["new"], *COMMON])
        result = read(tmp_path / "check_unit_on_unit_new.json")
        certificate = read(certified)
        scorer, _ = cli._scorer_for_certificate(certificate, tmp_path, SecondReader(lambda: None))
        records = cli._load_records(stores["new"])
        admitted = scorer.score_many(records) <= certificate["threshold"]
        assert result["answered"] == int(admitted.sum())
        assert result["errors"] == int(sum(r.loss for r, a in zip(records, admitted) if a))
        blocked, kept = blocked_and_kept(admitted, [r.loss for r in records])
        assert result["wrong_blocked"] == pytest.approx(blocked)
        assert result["right_kept"] == pytest.approx(kept)

    def test_on_its_own_calibration_questions_it_reproduces_the_certificate(self, stores, tmp_path, certified):
        cli.main(["check", "--calibration", str(certified), "--store", stores["eval"], *COMMON])
        result, certificate = read(tmp_path / "check_unit_on_unit.json"), read(certified)
        assert (result["answered"], result["errors"]) == (certificate["answered"], certificate["errors"])
        assert result["risk_upper_95"] == pytest.approx(certificate["risk_ucb"])

    def test_questions_the_scorer_was_fitted_on_are_refused(self, stores, certified):
        with pytest.raises(SystemExit, match="used to fit the scorer"):
            cli.main(["check", "--calibration", str(certified), "--store", stores["train"], *COMMON])

    def test_a_tampered_or_missing_scorer_file_is_refused(self, stores, tmp_path, certified):
        with (tmp_path / "unit.scorer.npz").open("ab") as handle:
            handle.write(b"\0")
        with pytest.raises(SystemExit, match="not the scorer"):
            cli.main(["check", "--calibration", str(certified), "--store", stores["new"], *COMMON])
        (tmp_path / "unit.scorer.npz").unlink()
        with pytest.raises(SystemExit, match="missing"):
            cli.main(["check", "--calibration", str(certified), "--store", stores["new"], *COMMON])

    def test_a_different_number_of_samples_is_refused(self, stores, certified):
        certificate = read(certified)
        certificate["k"] = 20
        certified.write_text(json.dumps(certificate), encoding="utf-8")
        with pytest.raises(SystemExit, match="k=20"):
            cli.main(["check", "--calibration", str(certified), "--store", stores["new"], *COMMON])

    def test_a_fixed_scorer_needs_no_file(self, stores, tmp_path):
        cli.main(["certify", "--store", stores["eval"], "--scorer", "self_check", "--alpha", "0.15", *COMMON])
        cli.main(["check", "--calibration", str(tmp_path / "unit.calib.json"), "--store", stores["new"],
                  "--out", str(tmp_path / "elsewhere" / "result.json"), *COMMON])
        result = read(tmp_path / "elsewhere" / "result.json")
        assert result["scorer"] == "self_check" and result["answered"] > 0

    def test_the_summary_prints_checks_and_groups(self, stores, tmp_path, certified, capsys, monkeypatch):
        cli.main(["analyze", "--store", stores["eval"], "--train", stores["train"], "--alpha", "0.10",
                  "--splits", "2", "--sweep", "0.10", "--no-plots", *COMMON])
        cli.main(["check", "--calibration", str(certified), "--store", stores["new"], *COMMON])
        cli.main(["groups", "--store", stores["eval"], "--train", stores["train"], "--scorer", "fused",
                  "--alpha", "0.10", "--splits", "2", "--merge", "people=who,what", *COMMON])
        spec = importlib.util.spec_from_file_location(
            "summarize", Path(__file__).parent.parent / "bench" / "summarize.py"
        )
        summarize = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(summarize)
        monkeypatch.setattr("sys.argv", ["summarize.py", str(tmp_path)])
        capsys.readouterr()
        summarize.main()
        out = capsys.readouterr().out
        assert "=== check_unit_on_unit_new.json" in out and "applied unchanged to unit_new" in out
        assert "=== unit_groups_merged_alpha0.1.json" in out and "group people (what, who; n=400)" in out


class TestFreshRunner:
    """bench/analyze_fresh.py end to end on toy stores named like the real ones."""

    NAMES = [
        "squad_open_fresh", "squad_open_train", "squad_open",
        "sciq_fresh", "sciq_train", "sciq",
        "sciq_open_fresh", "sciq_open_train", "sciq_open",
        "squad_closed_fresh", "squad_closed_train", "squad_closed",
    ]

    @pytest.fixture
    def runner(self, tmp_path, monkeypatch):
        spec = importlib.util.spec_from_file_location(
            "analyze_fresh", Path(__file__).parent.parent / "bench" / "analyze_fresh.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.setattr(module, "ARTIFACTS", tmp_path)
        monkeypatch.setattr(module, "FRESH", tmp_path / "fresh")
        monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
        for i, name in enumerate(self.NAMES):
            write_store(tmp_path / f"{name}.jsonl", 400 if name.endswith("fresh") else 250,
                        seed=10 + i, prefix=f"{name}-")
        # the certificate version 2 shipped, in miniature
        cli.main(["certify", "--store", str(tmp_path / "squad_open.jsonl"),
                  "--train", str(tmp_path / "squad_open_train.jsonl"),
                  "--scorer", "fused", "--alpha", "0.10", *COMMON])
        return module

    def test_every_step_runs_once_and_is_not_redone(self, runner, tmp_path, capsys):
        outcome = runner.main(["--no-semantic"])
        plan = runner.steps("fallback", None, True)
        assert list(outcome) == [name for name, _, _ in plan] and len(plan) == 20
        for name, output, _ in plan:
            if name.startswith("certificate"):
                # a toy store may be too small to certify; that is a refusal, not a crash
                assert outcome[name] == "ok" or "nothing to save" in outcome[name]
            else:
                assert outcome[name] == "ok", (name, outcome[name])
                assert output.exists() and output.parent == tmp_path / "fresh"

        # fitted as the protocol says: old training questions plus old evaluation questions
        report = read(tmp_path / "fresh" / "squad_open_fresh_alpha0.05_fallback_report.json")
        assert [Path(s).stem for s in report["train_store"]] == ["squad_open_train", "squad_open"]
        assert report["train_size"] == 500
        v2 = read(tmp_path / "fresh" / "squad_open_fresh_v2scorer_alpha0.05_fallback_report.json")
        assert [Path(s).stem for s in v2["train_store"]] == ["squad_open_train"]
        check = read(tmp_path / "fresh" / "check_squad_open_on_squad_open_fresh.json")
        assert check["store"] == "squad_open_fresh" and check["n"] == 400
        choice = read(tmp_path / "fresh" / "closed_training_choice.json")
        assert choice["chosen"] in choice["candidates"] and choice["train_stores"][-1] == "squad_closed"
        closed = read(tmp_path / "fresh" / "squad_closed_fresh_alpha0.4_fallback_report.json")
        assert [Path(s).stem for s in closed["train_store"]] == choice["train_stores"]
        merged = read(tmp_path / "fresh" / "squad_open_fresh_groups_merged_alpha0.05.json")
        assert [g["group"] for g in merged["policy_groups"]] == ["fact"]
        # version 2's own files are left alone
        assert not list(tmp_path.glob("*_report.json"))

        capsys.readouterr()
        again = runner.main(["--no-semantic"])
        done = {name: again[name] for name, output, _ in plan if output.exists()}
        assert done and set(done.values()) == {"already done"}
        assert "already done (squad_open_fresh_alpha0.05_fallback_report.json)" in capsys.readouterr().out

    def test_a_step_can_be_redone_and_the_log_says_so(self, runner, tmp_path):
        runner.main(["--no-semantic", "--only", "sciq_open_fresh at 0.05"])
        outcome = runner.main(["--no-semantic", "--only", "sciq_open_fresh at 0.05", "--redo", "sciq_open_fresh"])
        assert outcome == {"sciq_open_fresh at 0.05": "ok"}
        assert "sciq_open_fresh at 0.05 (REDONE)" in (tmp_path / "fresh" / "analysis.log").read_text(encoding="utf-8")

    def test_a_missing_store_skips_its_steps_and_the_rest_still_run(self, runner, tmp_path):
        (tmp_path / "sciq_fresh.jsonl").unlink()
        outcome = runner.main(["--no-semantic", "--only", "sciq"])
        assert outcome["sciq_fresh at 0.20"] == "skipped"
        assert outcome["sciq_open_fresh at 0.05"] == "ok"

    def test_listing_runs_nothing(self, runner, tmp_path, capsys):
        assert runner.main(["--list"]) == {}
        assert not (tmp_path / "fresh").exists()
        assert "[ ] squad_open_fresh at 0.05" in capsys.readouterr().out
