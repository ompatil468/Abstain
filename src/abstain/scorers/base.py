"""The scorer interface.

Every scorer maps a QueryRecord to a single number where *higher means less
trustworthy*. That sign convention is load-bearing: calibration admits answers
below a threshold, so a scorer that accidentally returns confidence instead of
uncertainty does not error, it silently selects the model's worst answers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from abstain.records import QueryRecord

__all__ = ["Scorer"]


class Scorer(ABC):
    name: str = "scorer"
    needs_fit: bool = False

    def fit(self, records: list[QueryRecord]) -> "Scorer":
        """Learn from labelled records. No-op for everything but the probe.

        Scorers that override this must be fitted on a split disjoint from the one
        used to calibrate, or the threshold is chosen using data the scorer has
        already seen and the guarantee quietly stops holding.
        """
        return self

    @abstractmethod
    def score(self, record: QueryRecord) -> float:
        """Uncertainty for one record. Higher = more likely to be wrong."""

    def score_many(self, records: list[QueryRecord]) -> np.ndarray:
        return np.array([self.score(r) for r in records], dtype=float)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"
