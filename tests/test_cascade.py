"""The cascade: cheap score outside the band, full score inside, and only there."""

from types import SimpleNamespace

import numpy as np
import pytest

from abstain.scorers.base import Scorer
from abstain.scorers.cascade import CHEAP_SIGNALS, Cascade, EarlyDecisions, early_cuts, hindsight_threshold


class Table(Scorer):
    """A scorer that looks each question up, and remembers which it was asked about."""

    def __init__(self, name, values):
        self.name, self.values, self.asked = name, values, []

    def score(self, record):
        self.asked.append(record.qid)
        return self.values[record.qid]


def questions(*qids):
    return [SimpleNamespace(qid=q) for q in qids]


def test_full_score_only_inside_the_band():
    cheap = Table("cheap", {"sure": 0.01, "close": 0.4, "hopeless": 0.95})
    full = Table("full", {"sure": 0.5, "close": 0.02, "hopeless": 0.5})
    cascade = Cascade(cheap, full, low=0.1, high=0.9)
    scores = cascade.score_many(questions("sure", "close", "hopeless"))
    assert scores.tolist() == [0.01, 0.02, 0.95]
    assert full.asked == ["close"]
    assert (cascade.refined, cascade.scored) == (1, 3)


def test_band_edges_belong_to_the_cheap_score():
    cheap = Table("cheap", {"a": 0.1, "b": 0.9})
    full = Table("full", {"a": 0.5, "b": 0.5})
    assert Cascade(cheap, full, 0.1, 0.9).score_many(questions("a", "b")).tolist() == [0.1, 0.9]
    assert full.asked == []


def test_empty_band_is_refused():
    with pytest.raises(ValueError):
        Cascade(Table("c", {}), Table("f", {}), 0.5, 0.5)


def test_lazy_scoring_completes_only_close_calls():
    cheap = Table("cheap", {"sure": 0.01, "close": 0.4})
    full = Table("full", {"close": 0.03})
    cascade = Cascade(cheap, full, 0.1, 0.9)
    completed = []

    def complete(record):
        completed.append(record.qid)
        return record

    assert cascade.score_lazily(questions("sure")[0], complete) == (0.01, False)
    assert cascade.score_lazily(questions("close")[0], complete) == (0.03, True)
    assert completed == ["close"]


def test_cheap_signals_need_no_samples():
    sample_based = {"predictive_entropy", "lexical_diversity", "semantic_entropy",
                    "semantic_cluster_count", "answer_support", "self_check", "check_probe"}
    assert not CHEAP_SIGNALS & sample_based
    assert {"activation_probe", "self_check_plain", "grounding"} <= CHEAP_SIGNALS


def test_scores_are_one_fixed_function():
    # the same questions scored twice give the same numbers, in any order
    cheap = Table("cheap", {"a": 0.05, "b": 0.5, "c": 0.97})
    full = Table("full", {"a": 0.3, "b": 0.2, "c": 0.3})
    cascade = Cascade(cheap, full, 0.1, 0.9)
    once = cascade.score_many(questions("a", "b", "c"))
    again = cascade.score_many(questions("c", "a", "b"))
    assert np.allclose(once, again[[1, 2, 0]])



def test_early_decisions_rank_without_mixing_scales():
    cheap = Table("cheap", {"sure": 0.30, "close": 0.5, "hopeless": 0.6})
    full = Table("full", {"sure": 0.9, "close": 0.01, "hopeless": 0.0})
    guarded = EarlyDecisions(cheap, full, accept_at=0.35, reject_at=0.55)
    scores = guarded.score_many(questions("sure", "close", "hopeless"))
    # early accept first, the full score in between, early refusal last, whatever the raw numbers
    assert scores[0] < scores[1] < scores[2]
    assert full.asked == ["close"] and guarded.refined == 1


def test_hindsight_threshold():
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    losses = np.array([0, 0, 1, 0, 1])
    assert hindsight_threshold(scores, losses, 0.0) == 0.2
    assert hindsight_threshold(scores, losses, 0.25) == 0.4
    assert hindsight_threshold(scores, np.ones(5), 0.1) == float("-inf")
    # a tie is admitted whole or not at all
    assert hindsight_threshold(np.array([0.1, 0.1, 0.2]), np.array([0, 1, 0]), 0.0) == float("-inf")


def test_early_cuts_follow_the_full_scores_decision():
    rng = np.random.default_rng(0)
    full = rng.random(4000)
    losses = (rng.random(4000) < full * 0.4).astype(float)
    cheap = full + rng.normal(0, 0.05, 4000)
    accept_at, reject_at = early_cuts(cheap, full, losses, 0.05, allowed=0.0025)
    answer = full <= hindsight_threshold(full, losses, 0.05)
    assert np.sum((cheap <= accept_at) & ~answer) <= 10
    assert np.sum((cheap >= reject_at) & answer) <= 10
    assert accept_at < reject_at
    # a looser allowance never makes the band wider
    looser = early_cuts(cheap, full, losses, 0.05, allowed=0.01)
    assert looser[0] >= accept_at and looser[1] <= reject_at


def test_early_cuts_when_nothing_is_safe():
    cheap = np.array([0.5, 0.5, 0.5, 0.5])
    full = np.array([0.1, 0.9, 0.2, 0.8])
    losses = np.array([0, 1, 0, 1])
    assert early_cuts(cheap, full, losses, 0.0, allowed=0.0) == (float("-inf"), float("inf"))
