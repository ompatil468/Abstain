import numpy as np
import pytest

from abstain.experiment import make_splits, repeated_splits
from abstain.scorers import (
    ActivationProbe,
    AnswerSupport,
    Frozen,
    Fused,
    LexicalDiversity,
    NegMeanLogprob,
    NotInPassage,
    SelfCheck,
)
from abstain.scorers.base import Scorer
from conftest import make_record


def auroc(scores, losses):
    scores, losses = np.asarray(scores), np.asarray(losses)
    wrong, right = scores[losses == 1], scores[losses == 0]
    return float((wrong[:, None] > right[None, :]).mean() + 0.5 * (wrong[:, None] == right[None, :]).mean())


@pytest.fixture
def two_signal_records():
    """Errors of two kinds, each visible to only one signal.

    Half the wrong answers come with disagreeing samples and a confident self-check;
    the other half are given the same way every time, and only the self-check
    doubts them. No single score can find both.
    """
    rng = np.random.default_rng(5)
    records = []
    for i in range(900):
        wrong = bool(rng.random() < 0.3)
        kind = int(rng.integers(2))
        scattered = wrong and kind == 0
        texts = tuple(f"city{j % 4}" for j in range(6)) if scattered else ("city0",) * 6
        record = make_record(qid=f"q{i}", correct=not wrong, sample_texts=texts, logprob=-0.3)
        doubted = wrong and kind == 1
        gap = rng.normal(2.0 if doubted else -2.0, 1.0)  # log p(No) - log p(Yes)
        record.meta["check"] = {"informed": [0.0, float(gap)], "plain": [0.0, float(gap)]}
        records.append(record)
    return records[:500], records[500:]


class TestFused:
    def members(self):
        return [LexicalDiversity(), SelfCheck(), NegMeanLogprob()]

    def test_sees_errors_no_single_member_sees(self, two_signal_records):
        train, held = two_signal_records
        losses = [r.loss for r in held]
        fused = Fused(self.members()).fit(train)
        combined = auroc(fused.score_many(held), losses)
        alone = [auroc(m.score_many(held), losses) for m in self.members()[:2]]
        assert combined > max(alone) + 0.1
        assert combined > 0.9

    def test_scores_are_probabilities_and_a_function_of_one_record(self, two_signal_records):
        train, held = two_signal_records
        fused = Fused(self.members()).fit(train)
        together = fused.score_many(held[:40])
        assert np.all((together >= 0) & (together <= 1))
        assert np.allclose(together, [fused.score(r) for r in held[:40]])

    def test_refuses_to_score_its_training_questions(self, two_signal_records):
        train, _ = two_signal_records
        fused = Fused(self.members()).fit(train)
        with pytest.raises(ValueError, match="training"):
            fused.score_many(train[:5])

    def test_reports_which_signals_it_leaned_on(self, two_signal_records):
        train, _ = two_signal_records
        weights = Fused(self.members()).fit(train).weights
        assert set(weights) == {"lexical_diversity", "self_check", "neg_mean_logprob"}
        # the constant log-probability carries nothing; the other two carry the errors
        assert abs(weights["neg_mean_logprob"]) < 1e-6
        assert weights["lexical_diversity"] > 0.05 and weights["self_check"] > 0.05

    def test_a_signal_the_data_cannot_supply_is_left_out(self, two_signal_records):
        train, held = two_signal_records
        # no record here has a passage, so this member is all missing values
        fused = Fused(self.members() + [NotInPassage()]).fit(train)
        assert "not_in_passage" not in fused.weights
        assert np.all(np.isfinite(fused.score_many(held)))

    def test_a_member_that_raises_is_left_out(self, two_signal_records):
        class Broken(Scorer):
            name = "broken"

            def score(self, record):
                raise RuntimeError("no such signal")

        train, held = two_signal_records
        fused = Fused(self.members() + [Broken()]).fit(train)
        assert "broken" not in fused.weights
        assert np.all(np.isfinite(fused.score_many(held)))

    def test_running_out_of_memory_is_not_a_missing_signal(self, two_signal_records):
        class Starved(Scorer):
            name = "starved"

            def score(self, record):
                raise MemoryError

        train, _ = two_signal_records
        with pytest.raises(MemoryError):
            Fused(self.members() + [Starved()]).fit(train)

    def test_a_full_graphics_card_is_not_a_missing_signal(self, two_signal_records):
        class OutOfMemoryError(RuntimeError):  # torch's has this name, and is a RuntimeError
            pass

        class Starved(Scorer):
            name = "starved"

            def score(self, record):
                raise OutOfMemoryError("CUDA out of memory")

        train, _ = two_signal_records
        with pytest.raises(OutOfMemoryError):
            Fused(self.members() + [Starved()]).fit(train)

    def test_scattered_missing_values_are_filled_not_fatal(self, two_signal_records):
        train, held = two_signal_records
        for record in train[::9] + held[::9]:
            del record.meta["check"]
        fused = Fused(self.members()).fit(train)
        scores = fused.score_many(held)
        assert np.all(np.isfinite(scores))
        assert auroc(scores, [r.loss for r in held]) > 0.85

    def test_requires_fitting_members_and_both_labels(self, two_signal_records):
        train, _ = two_signal_records
        with pytest.raises(ValueError, match="at least one"):
            Fused([])
        with pytest.raises(RuntimeError, match="fit"):
            Fused(self.members()).score(train[0])
        with pytest.raises(ValueError, match="both right and wrong"):
            Fused(self.members()).fit([r for r in train if r.correct])
        with pytest.raises(ValueError, match="zero records"):
            Fused(self.members()).fit([])

    def test_all_members_unusable_is_an_error(self, two_signal_records):
        train, _ = two_signal_records
        with pytest.raises(ValueError, match="no member"):
            Fused([NotInPassage()]).fit(train)

    def test_a_fixed_regularisation_strength_is_respected(self, two_signal_records):
        train, _ = two_signal_records
        assert Fused(self.members(), C=0.05).fit(train).chosen_C == pytest.approx(0.05)
        assert Fused(self.members()).fit(train).chosen_C > 0


class TestFusedWithALearnedMember:
    """A probe inside the fusion is cross-fitted, so the combiner cannot be fooled by it."""

    @staticmethod
    def records(n=700, dim=40, seed=2):
        # activations that are pure noise, in more dimensions than a probe needs to
        # memorise its training set, next to one honest signal
        rng = np.random.default_rng(seed)
        out = []
        for i in range(n):
            wrong = bool(rng.random() < 0.3)
            texts = tuple(f"c{j % 3}" for j in range(6)) if wrong and rng.random() < 0.7 else ("c0",) * 6
            record = make_record(qid=f"q{i}", correct=not wrong, sample_texts=texts)
            record.greedy.hidden_state = rng.normal(size=dim).astype(np.float32)
            out.append(record)
        return out

    def test_a_memorising_probe_gets_no_weight(self):
        records = self.records()
        train, held = records[:150], records[150:]
        probe = ActivationProbe(C=100.0)  # barely regularised: fits its training set
        fused = Fused([LexicalDiversity(), probe]).fit(train)
        weights = fused.weights
        # in-sample the probe looks excellent; out of fold it is noise, and the
        # combiner only ever saw it out of fold
        assert abs(weights["activation_probe"]) < 0.5 * abs(weights["lexical_diversity"])
        losses = [r.loss for r in held]
        assert auroc(fused.score_many(held), losses) > auroc(LexicalDiversity().score_many(held), losses) - 0.03

    def test_the_kept_probe_is_refitted_on_every_training_question(self):
        records = self.records(300)
        train = records[:200]
        probe = ActivationProbe(C=0.01)
        Fused([LexicalDiversity(), probe]).fit(train)
        assert probe.fitted_qids == {r.qid for r in train}
        assert probe.train_size == 200

    def test_a_useful_probe_adds_to_the_fixed_signals(self, separable_records):
        # here the activations do carry the answer, and the samples carry it too
        splits = make_splits(separable_records, seed=1)
        train, held = splits.probe_train + splits.calibration, splits.test
        fused = Fused([NegMeanLogprob(), ActivationProbe()]).fit(train)
        assert fused.weights["activation_probe"] > 0
        assert auroc(fused.score_many(held), [r.loss for r in held]) > 0.95


class TestFrozen:
    """A scorer fitted on separate questions is, to the evaluation data, a fixed function."""

    def test_wraps_a_fitted_scorer_without_changing_its_scores(self, two_signal_records):
        train, held = two_signal_records
        fused = Fused([LexicalDiversity(), SelfCheck()]).fit(train)
        frozen = Frozen(fused)
        assert frozen.name == "fused" and frozen.needs_fit is False
        assert np.array_equal(frozen.score_many(held), fused.score_many(held))
        assert frozen.score(held[0]) == pytest.approx(fused.score(held[0]))

    def test_the_leak_guard_survives_freezing(self, two_signal_records):
        train, _ = two_signal_records
        frozen = Frozen(Fused([LexicalDiversity(), SelfCheck()]).fit(train))
        with pytest.raises(ValueError, match="training"):
            frozen.score_many(train[:3])

    def test_frozen_scorers_use_every_evaluation_record(self, two_signal_records):
        """With nothing left to learn, no record is set aside for a probe split."""
        train, held = two_signal_records
        frozen = Frozen(Fused([LexicalDiversity(), SelfCheck()]).fit(train))
        splits = make_splits(held, probe_frac=0, cal_frac=0.6, seed=0)
        assert splits.sizes() == {"probe_train": 0, "calibration": 240, "test": 160}
        rows = repeated_splits(
            held, [frozen, AnswerSupport()], alpha=0.10, delta=0.1, n_splits=6,
            probe_frac=0, cal_frac=0.6, method="fallback",
        )
        by_name = {r.name: r for r in rows}
        assert by_name["fused"].n_splits == 6
        assert by_name["fused"].certified_rate == 1.0
        assert by_name["fused"].expected_coverage > by_name["answer_support"].expected_coverage


class TestSplitFractions:
    def test_a_negative_or_overfull_split_is_rejected(self, separable_records):
        with pytest.raises(ValueError, match="probe_frac"):
            make_splits(separable_records, probe_frac=-0.1)
        with pytest.raises(ValueError, match="probe_frac"):
            make_splits(separable_records, probe_frac=0.5, cal_frac=0.5)
        with pytest.raises(ValueError, match="probe_frac"):
            make_splits(separable_records, probe_frac=0, cal_frac=0)

    def test_two_way_splits_are_disjoint_and_complete(self, separable_records):
        splits = make_splits(separable_records, probe_frac=0, cal_frac=0.6, seed=3)
        cal = {r.qid for r in splits.calibration}
        test = {r.qid for r in splits.test}
        assert not splits.probe_train
        assert not cal & test
        assert len(cal | test) == len(separable_records)
