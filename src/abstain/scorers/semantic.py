"""Semantic entropy: uncertainty measured over meanings instead of strings."""

from __future__ import annotations

import numpy as np

from abstain.entailment import (
    ClusterCache,
    ClusterResult,
    EntailmentJudge,
    cluster_many_by_meaning,
)
from abstain.records import QueryRecord
from abstain.scorers.base import Scorer

__all__ = ["SemanticEntropy", "SemanticClusterCount", "shannon_entropy"]


def shannon_entropy(probabilities) -> float:
    """Entropy in nats, ignoring zero-probability outcomes."""
    p = np.asarray(probabilities, dtype=float)
    p = p[p > 0]
    if p.size == 0:
        return float("nan")
    # clamp at zero: a single cluster gives -1*log(1) = -0.0, and a negative
    # uncertainty reads as a bug to anyone looking at the output
    return float(max(0.0, -np.sum(p * np.log(p))))


class _ClusteringScorer(Scorer):
    """Shared plumbing: turn records into meaning-clusters, by judge or by cache.

    Passing a `ClusterCache` instead of a bare judge makes the clusters reusable
    across scorers and across runs. The two semantic scorers read different things
    off the same clustering, and without the cache each would pay for it again.
    """

    def __init__(self, judge: EntailmentJudge | ClusterCache, *, strict: bool = True):
        self.judge = judge
        self.strict = strict

    def _clusters(self, records: list[QueryRecord]) -> list[ClusterResult]:
        questions = [r.question for r in records]
        samples = [r.sample_texts for r in records]
        if isinstance(self.judge, ClusterCache):
            return self.judge.clusters_for(questions, samples)
        return cluster_many_by_meaning(questions, samples, self.judge, strict=self.strict)

    def _value(self, record: QueryRecord, clusters: ClusterResult) -> float:
        raise NotImplementedError

    def score(self, record: QueryRecord) -> float:
        return float(self.score_many([record])[0])

    def score_many(self, records: list[QueryRecord]) -> np.ndarray:
        """Cluster every record in one lock-step pass, then read off the score."""
        out = np.full(len(records), np.nan)
        usable = [i for i, r in enumerate(records) if r.samples]
        if not usable:
            return out
        clusters = self._clusters([records[i] for i in usable])
        for i, result in zip(usable, clusters):
            out[i] = self._value(records[i], result)
        return out


class SemanticEntropy(_ClusteringScorer):
    """Entropy of the distribution over distinct *meanings* in k samples.

    Sample k answers, cluster them by bidirectional entailment, then take the
    entropy of the cluster distribution. A model that says the same thing five
    different ways has one cluster and zero entropy; a model torn between three
    cities has three clusters and high entropy. Predictive entropy cannot tell
    those apart, which is the whole point.

    `weighted=True` weights each cluster by the probability mass the model put on
    its members rather than by how many samples landed there, which uses more
    information but inherits the length-normalisation fudge in `mean_logprob`.
    The unweighted form needs no logprobs at all, so it also works against an API
    that will not return them.
    """

    def __init__(
        self,
        judge: EntailmentJudge | ClusterCache,
        *,
        weighted: bool = False,
        strict: bool = True,
        name: str | None = None,
    ):
        super().__init__(judge, strict=strict)
        self.weighted = weighted
        self.name = name or ("semantic_entropy_weighted" if weighted else "semantic_entropy")

    def _weights(self, record: QueryRecord) -> list[float] | None:
        if not self.weighted:
            return None
        logprobs = [s.mean_logprob for s in record.samples]
        if any(not np.isfinite(lp) for lp in logprobs):
            return None
        # softmax over length-normalised sequence logprobs, shifted for stability
        shifted = np.asarray(logprobs) - np.max(logprobs)
        return np.exp(shifted).tolist()

    def _value(self, record: QueryRecord, clusters: ClusterResult) -> float:
        return shannon_entropy(clusters.probabilities(self._weights(record)))


class SemanticClusterCount(_ClusteringScorer):
    """How many distinct meanings appeared in k samples.

    A coarser reading of the same clustering -- an integer in [1, k] instead of a
    continuous entropy. It throws away the shape of the distribution, so it ties
    far more often, but it is the version you can explain to someone without
    saying the word "nats": the model gave four different answers.
    """

    name = "semantic_cluster_count"

    def _value(self, record: QueryRecord, clusters: ClusterResult) -> float:
        return float(clusters.n_clusters)
