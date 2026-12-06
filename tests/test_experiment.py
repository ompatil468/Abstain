import numpy as np
import pytest

from abstain.experiment import make_splits, run_experiment
from abstain.scorers import (
    ActivationProbe,
    LexicalDiversity,
    NegMeanLogprob,
    PredictiveEntropy,
    VerbalizedConfidence,
)
from conftest import make_record


class TestSplits:
    def test_splits_are_disjoint_and_complete(self, separable_records):
        s = make_splits(separable_records, seed=1)
        ids = [{r.qid for r in part} for part in (s.probe_train, s.calibration, s.test)]
        assert sum(len(i) for i in ids) == len(separable_records)
        assert set.intersection(*ids) == set()
        assert set.union(*ids) == {r.qid for r in separable_records}

    def test_fractions_are_respected(self, separable_records):
        s = make_splits(separable_records, probe_frac=0.2, cal_frac=0.5, seed=0)
        n = len(separable_records)
        assert s.sizes() == {
            "probe_train": int(n * 0.2),
            "calibration": int(n * 0.5),
            "test": n - int(n * 0.2) - int(n * 0.5),
        }

    def test_seed_controls_the_partition(self, separable_records):
        a = make_splits(separable_records, seed=1).test
        b = make_splits(separable_records, seed=2).test
        assert {r.qid for r in a} != {r.qid for r in b}
        assert {r.qid for r in a} == {r.qid for r in make_splits(separable_records, seed=1).test}

    def test_ungraded_records_are_refused(self):
        recs = [make_record(qid=f"q{i}") for i in range(10)]
        recs[3].correct = None
        with pytest.raises(ValueError, match="ungraded"):
            make_splits(recs)

    def test_rejects_impossible_fractions(self, separable_records):
        with pytest.raises(ValueError, match="probe_frac"):
            make_splits(separable_records, probe_frac=0.7, cal_frac=0.5)


class TestProbeLeakage:
    def test_probe_refuses_to_score_its_own_training_data(self, separable_records):
        splits = make_splits(separable_records, seed=0)
        probe = ActivationProbe().fit(splits.probe_train)
        with pytest.raises(ValueError, match="training"):
            probe.score_many(splits.probe_train)

    def test_probe_scores_unseen_records(self, separable_records):
        splits = make_splits(separable_records, seed=0)
        probe = ActivationProbe().fit(splits.probe_train)
        scores = probe.score_many(splits.test)
        assert scores.shape == (len(splits.test),)
        assert np.all((scores >= 0) & (scores <= 1))

    def test_probe_requires_fitting_first(self, separable_records):
        with pytest.raises(RuntimeError, match="fit"):
            ActivationProbe().score(separable_records[0])

    def test_probe_needs_hidden_states(self):
        recs = [make_record(qid=f"q{i}", correct=i % 2 == 0) for i in range(60)]
        with pytest.raises(ValueError, match="hidden state"):
            ActivationProbe().fit(recs)

    def test_probe_needs_both_labels(self, separable_records):
        all_right = [r for r in separable_records if r.correct][:50]
        with pytest.raises(ValueError, match="same label"):
            ActivationProbe().fit(all_right)

    def test_probe_rejects_inconsistent_dimensions(self, separable_records):
        recs = [r for r in separable_records[:60]]
        recs[0].greedy.hidden_state = np.zeros(4, dtype=np.float32)
        with pytest.raises(ValueError, match="inconsistent"):
            ActivationProbe().fit(recs)


class TestRunExperiment:
    def test_reports_one_outcome_per_scorer(self, separable_records):
        scorers = [NegMeanLogprob(), PredictiveEntropy(), LexicalDiversity(), ActivationProbe()]
        result = run_experiment(
            separable_records, scorers, alpha=0.10, delta=0.10, verbose=False
        )
        assert len(result.outcomes) == len(scorers)
        assert {o.name for o in result.outcomes} == {s.name for s in scorers}

    def test_scorers_with_real_signal_find_it(self, separable_records):
        result = run_experiment(
            separable_records, [LexicalDiversity(), ActivationProbe()],
            alpha=0.10, delta=0.10, verbose=False,
        )
        for o in result.outcomes:
            assert not o.error, o.error
            assert o.report.auroc > 0.7, f"{o.name} auroc {o.report.auroc}"

    def test_certified_thresholds_hold_on_held_out_data(self, separable_records):
        result = run_experiment(
            separable_records, [LexicalDiversity(), ActivationProbe()],
            alpha=0.15, delta=0.10, verbose=False,
        )
        for o in result.outcomes:
            if o.certified and o.test_answered:
                assert o.guarantee_held, f"{o.name} test risk {o.test_risk}"

    def test_a_scorer_missing_its_inputs_is_recorded_not_raised(self, separable_records):
        # no record carries a verbalized confidence, so that scorer must degrade
        for r in separable_records:
            r.meta.pop("verbalized", None)
        result = run_experiment(
            separable_records, [VerbalizedConfidence(), LexicalDiversity()],
            alpha=0.10, delta=0.10, verbose=False,
        )
        by_name = {o.name: o for o in result.outcomes}
        assert by_name["verbalized_confidence"].error
        assert not by_name["lexical_diversity"].error

    def test_summary_and_json_are_produced(self, separable_records, tmp_path):
        result = run_experiment(
            separable_records, [LexicalDiversity()], alpha=0.10, delta=0.10, verbose=False
        )
        text = result.summary()
        assert "lexical_diversity" in text
        assert "base error" in text
        out = tmp_path / "r.json"
        result.save(out)
        assert "outcomes" in out.read_text(encoding="utf-8")

    def test_grading_spread_is_reported(self, separable_records):
        result = run_experiment(
            separable_records, [LexicalDiversity()], alpha=0.10, delta=0.10, verbose=False
        )
        assert "accuracy_exact_match" in result.grading
        assert 0.0 <= result.grading["accuracy_exact_match"] <= 1.0
