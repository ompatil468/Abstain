import numpy as np
import pytest

from abstain.experiment import (
    alpha_sweep,
    excess_risk_p_value,
    make_splits,
    repeated_splits,
    verdict,
)
from abstain.scorers import (
    ActivationProbe,
    Ensemble,
    LexicalDiversity,
    NegMeanLogprob,
    PredictiveEntropy,
    TieBroken,
)
from conftest import make_record


class TestTieBroken:
    def records(self):
        # three records tie on lexical diversity (all samples agree) but differ in
        # how likely the model found its own answer; a fourth genuinely disagrees
        return [
            make_record(qid="sure", sample_texts=("a",) * 4, logprob=-0.05),
            make_record(qid="unsure", sample_texts=("a",) * 4, logprob=-2.0),
            make_record(qid="middle", sample_texts=("a",) * 4, logprob=-0.6),
            make_record(qid="split", sample_texts=("a", "b", "c", "d"), logprob=-0.01),
        ]

    def test_ties_are_ordered_by_the_secondary_score(self):
        recs = self.records()
        plain = LexicalDiversity().score_many(recs)
        assert plain[0] == plain[1] == plain[2]
        broken = TieBroken(LexicalDiversity(), NegMeanLogprob()).score_many(recs)
        assert broken[0] < broken[2] < broken[1]

    def test_the_primary_score_always_wins(self):
        # "split" has the best log-probability of all, and must still rank last
        broken = TieBroken(LexicalDiversity(), NegMeanLogprob()).score_many(self.records())
        assert broken[3] > max(broken[:3])

    def test_score_is_a_function_of_one_record(self):
        """A threshold only transfers if the score does not depend on the batch."""
        recs = self.records()
        scorer = TieBroken(LexicalDiversity(), NegMeanLogprob())
        together = scorer.score_many(recs)
        alone = [scorer.score(r) for r in recs]
        assert np.allclose(together, alone)

    def test_missing_secondary_sorts_last_within_its_tie(self):
        recs = self.records()
        recs[0].greedy.token_logprobs = None
        broken = TieBroken(LexicalDiversity(), NegMeanLogprob()).score_many(recs)
        assert np.all(np.isfinite(broken))
        assert broken[0] > broken[1]

    def test_learned_scorers_are_rejected(self):
        with pytest.raises(ValueError, match="fixed scores"):
            TieBroken(ActivationProbe(), NegMeanLogprob())

    def test_name_reflects_the_parts(self):
        scorer = TieBroken(LexicalDiversity(), NegMeanLogprob())
        assert scorer.name == "lexical_diversity+neg_mean_logprob"
        assert TieBroken(LexicalDiversity(), NegMeanLogprob(), name="x").name == "x"


class TestEnsemble:
    def members(self):
        return [LexicalDiversity(), NegMeanLogprob(), PredictiveEntropy()]

    def test_finds_signal_and_scores_unseen_records(self, separable_records):
        splits = make_splits(separable_records, seed=0)
        ensemble = Ensemble(self.members()).fit(splits.probe_train)
        scores = ensemble.score_many(splits.test)
        losses = np.array([r.loss for r in splits.test])
        assert scores[losses == 1].mean() > scores[losses == 0].mean()
        assert np.all((scores >= 0) & (scores <= 1))

    def test_refuses_to_score_its_training_data(self, separable_records):
        splits = make_splits(separable_records, seed=0)
        ensemble = Ensemble(self.members()).fit(splits.probe_train)
        with pytest.raises(ValueError, match="training"):
            ensemble.score_many(splits.probe_train)

    def test_requires_fitting_and_both_labels(self, separable_records):
        with pytest.raises(RuntimeError, match="fit"):
            Ensemble(self.members()).score(separable_records[0])
        right = [r for r in separable_records if r.correct][:40]
        with pytest.raises(ValueError, match="both right and wrong"):
            Ensemble(self.members()).fit(right)

    def test_reports_which_members_it_leaned_on(self, separable_records):
        ensemble = Ensemble(self.members()).fit(make_splits(separable_records).probe_train)
        assert set(ensemble.weights) == {m.name for m in self.members()}

    def test_a_member_with_missing_scores_does_not_break_the_fit(self, separable_records):
        for r in separable_records[::7]:
            r.greedy.token_logprobs = None
        splits = make_splits(separable_records, seed=0)
        ensemble = Ensemble(self.members()).fit(splits.probe_train)
        assert np.all(np.isfinite(ensemble.score_many(splits.test)))

    def test_rejects_learned_or_empty_membership(self):
        with pytest.raises(ValueError, match="fixed scorers"):
            Ensemble([ActivationProbe()])
        with pytest.raises(ValueError, match="at least one"):
            Ensemble([])


class TestHeldOutVerdict:
    def test_risk_under_target_is_held(self):
        assert verdict(4, 100, 0.05) == "held"
        assert verdict(0, 50, 0.05) == "held"

    def test_a_small_excess_is_noise_not_refutation(self):
        # the real case from the benchmark: 10 errors in 153 answers at a 5% target
        assert verdict(10, 153, 0.05) == "above target, within noise"
        assert excess_risk_p_value(10, 153, 0.05) > 0.05

    def test_a_large_excess_is_a_refutation(self):
        assert verdict(20, 153, 0.05) == "REFUTED"
        assert excess_risk_p_value(20, 153, 0.05) < 0.01

    def test_nothing_answered_is_its_own_case(self):
        assert verdict(0, 0, 0.05) == "nothing answered"
        assert np.isnan(excess_risk_p_value(0, 0, 0.05))

    def test_p_value_falls_as_errors_rise(self):
        ps = [excess_risk_p_value(e, 200, 0.05) for e in (5, 10, 15, 20, 30)]
        assert ps == sorted(ps, reverse=True)


class TestRepeatedSplits:
    def test_summarises_every_scorer_over_the_partitions(self, separable_records):
        scorers = [LexicalDiversity(), NegMeanLogprob(), Ensemble([LexicalDiversity(), NegMeanLogprob()])]
        rows = repeated_splits(separable_records, scorers, alpha=0.15, delta=0.1, n_splits=6)
        assert {r.name for r in rows} == {s.name for s in scorers}
        for r in rows:
            assert r.n_splits == 6
            assert 0.0 <= r.certified_rate <= 1.0
            # counting uncertified splits as zero can only lower the average
            assert r.expected_coverage <= r.mean_coverage + 1e-9

    def test_rows_are_ranked_by_expected_coverage(self, separable_records):
        rows = repeated_splits(
            separable_records, [LexicalDiversity(), NegMeanLogprob()],
            alpha=0.15, delta=0.1, n_splits=5,
        )
        coverage = [r.expected_coverage for r in rows]
        assert coverage == sorted(coverage, reverse=True)

    def test_a_real_signal_is_rarely_refuted(self, separable_records):
        rows = repeated_splits(
            separable_records, [LexicalDiversity()], alpha=0.15, delta=0.1, n_splits=10
        )
        assert rows[0].certified_rate > 0
        assert rows[0].refuted_rate <= 0.2

    def test_alpha_sweep_coverage_grows_with_the_target(self, separable_records):
        rows = alpha_sweep(
            separable_records, LexicalDiversity(),
            alphas=(0.05, 0.15, 0.30), delta=0.1, n_splits=5,
        )
        coverage = [r["certified_coverage"] for r in rows]
        assert coverage == sorted(coverage)
        for r in rows:
            assert r["oracle_coverage"] >= 0.0
