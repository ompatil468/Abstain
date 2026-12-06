"""Rebuilding a fixed scorer from its name.

A certificate is only meaningful for the score it was calibrated on, so it stores
that score's name, and whoever answers questions under it has to construct the
same function again. This is the one place that maps names to constructions; the
analysis and the live wrapper both go through it.
"""

from __future__ import annotations

from typing import Callable

from abstain.scorers.base import Scorer
from abstain.scorers.baselines import LexicalDiversity, VerbalizedConfidence
from abstain.scorers.combine import TieBroken
from abstain.scorers.likelihood import (
    FirstTokenLogprob,
    MinTokenLogprob,
    NegMeanLogprob,
    PredictiveEntropy,
    SumLogprob,
)
from abstain.scorers.semantic import SemanticClusterCount, SemanticEntropy
from abstain.scorers.signals import (
    AnswerLength,
    AnswerSupport,
    Grounding,
    GroundingCache,
    LookupAmbiguity,
    LookupWeakness,
    NotInPassage,
    SelfCheck,
)

__all__ = ["SecondReader", "fixed_scorer", "FIXED_SCORERS"]


class SecondReader:
    """The entailment model and its two caches, built only if a scorer asks for them.

    Half the scorers never need a second model. Constructing it lazily means a
    certificate for one of those is served without loading 700 MB of weights, and
    an analysis whose judgements are all cached never loads it either.
    """

    def __init__(self, judge_factory: Callable[[], object], *, clusters=None, grounding=None):
        self._factory = judge_factory
        self._judge = None
        self._clusters = clusters
        self._grounding = grounding

    def judge(self):
        if self._judge is None:
            self._judge = self._factory()
        return self._judge

    def for_clustering(self):
        """A cluster cache if one was supplied, otherwise the judge itself."""
        return self._clusters if self._clusters is not None else self.judge()

    def for_grounding(self) -> GroundingCache:
        if self._grounding is None:
            self._grounding = GroundingCache(None, lambda: self.judge().probabilities)
        return self._grounding


def _unavailable() -> object:
    raise RuntimeError("this scorer needs an entailment model and none was configured")


_SIMPLE: dict[str, Callable[[], Scorer]] = {
    "verbalized_confidence": VerbalizedConfidence,
    "neg_mean_logprob": NegMeanLogprob,
    "predictive_entropy": PredictiveEntropy,
    "lexical_diversity": LexicalDiversity,
    "neg_sum_logprob": SumLogprob,
    "min_token_logprob": MinTokenLogprob,
    "first_token_logprob": FirstTokenLogprob,
    "answer_support": AnswerSupport,
    "answer_length": AnswerLength,
    "not_in_passage": NotInPassage,
    "lookup_ambiguity": LookupAmbiguity,
    "lookup_weakness": LookupWeakness,
    "self_check": lambda: SelfCheck(informed=True),
    "self_check_plain": lambda: SelfCheck(informed=False),
    "lexical+logprob": lambda: TieBroken(
        LexicalDiversity(), NegMeanLogprob(), name="lexical+logprob"
    ),
}
_WITH_READER: dict[str, Callable[[SecondReader], Scorer]] = {
    "semantic_entropy": lambda reader: SemanticEntropy(reader.for_clustering()),
    "semantic_cluster_count": lambda reader: SemanticClusterCount(reader.for_clustering()),
    "semantic+logprob": lambda reader: TieBroken(
        SemanticEntropy(reader.for_clustering()), NegMeanLogprob(), name="semantic+logprob"
    ),
    "semantic+lexical": lambda reader: TieBroken(
        SemanticEntropy(reader.for_clustering()), LexicalDiversity(), name="semantic+lexical"
    ),
    "grounding": lambda reader: Grounding(reader.for_grounding()),
    "grounding_contradicted": lambda reader: Grounding(reader.for_grounding(), contradiction=True),
}
FIXED_SCORERS = tuple(sorted({*_SIMPLE, *_WITH_READER}))


def fixed_scorer(name: str, reader: SecondReader | None = None) -> Scorer:
    """The fixed scorer called `name`. Raises KeyError for a name it does not know."""
    if name in _SIMPLE:
        return _SIMPLE[name]()
    if name in _WITH_READER:
        return _WITH_READER[name](reader if reader is not None else SecondReader(_unavailable))
    raise KeyError(f"no fixed scorer is called {name!r}; known: {', '.join(FIXED_SCORERS)}")
