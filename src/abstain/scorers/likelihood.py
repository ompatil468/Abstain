"""Scorers read straight off the model's own token probabilities."""

from __future__ import annotations

import numpy as np

from abstain.records import QueryRecord
from abstain.scorers.base import Scorer

__all__ = ["NegMeanLogprob", "PredictiveEntropy", "MinTokenLogprob", "SumLogprob", "FirstTokenLogprob"]


class NegMeanLogprob(Scorer):
    """Negated length-normalised logprob of the answer the system would return.

    The cheapest possible signal: no extra samples, no second model, one number
    the forward pass already produced. Worth beating before anything expensive is
    justified.
    """

    name = "neg_mean_logprob"

    def score(self, record: QueryRecord) -> float:
        return -record.greedy.mean_logprob


class PredictiveEntropy(Scorer):
    """Monte Carlo entropy over sampled sequences, length-normalised.

    Estimates H[answer | question] by averaging -log p over k samples. This is the
    standard uncertainty baseline and it has a specific, fixable flaw: it counts
    every distinct token sequence as a distinct outcome, so a model that says
    "Paris", "It's Paris" and "The capital is Paris" looks as uncertain as one
    torn between three different cities. Semantic entropy is the same quantity
    computed over meanings instead, and the gap between the two is the entire
    argument for the extra machinery.
    """

    name = "predictive_entropy"

    def score(self, record: QueryRecord) -> float:
        logprobs = [s.mean_logprob for s in record.samples if s.token_logprobs]
        if not logprobs:
            return float("nan")
        return -float(np.mean(logprobs))


class MinTokenLogprob(Scorer):
    """The least likely token in the answer.

    The mean hides a single doubtful token among confident ones, and in a short
    answer the doubtful token is usually the one that matters: the digit, or the
    surname.
    """

    name = "min_token_logprob"

    def score(self, record: QueryRecord) -> float:
        logprobs = record.greedy.token_logprobs
        return -float(min(logprobs)) if logprobs else float("nan")


class SumLogprob(Scorer):
    """Negative log-probability of the whole answer, not normalised by length.

    Length normalisation is the right call for comparing samples with each other.
    As a predictor of error on its own the unnormalised form did better here,
    because a long answer to a short-answer question is itself a warning.
    """

    name = "neg_sum_logprob"

    def score(self, record: QueryRecord) -> float:
        return -record.greedy.sum_logprob


class FirstTokenLogprob(Scorer):
    """How unlikely the answer's first token was: the moment the model committed."""

    name = "first_token_logprob"

    def score(self, record: QueryRecord) -> float:
        logprobs = record.greedy.token_logprobs
        return -float(logprobs[0]) if logprobs else float("nan")
