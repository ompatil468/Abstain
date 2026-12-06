"""Scores built from other scores.

Two responses to the same observation: the sampling-based scores are coarse. With
k=10 samples, semantic entropy can take a few dozen values, and on an easy dataset
half the questions tie at exactly zero. A threshold cannot split a tie, so the
smallest set the system can choose to answer is "everything that tied for best" --
and if that set is not clean enough to certify, nothing is.

`TieBroken` keeps one score in charge and uses a second, continuous one only to
order what the first cannot. `Ensemble` gives up on a single signal and learns a
weighting from a held-out split.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from abstain.records import QueryRecord
from abstain.scorers.base import Scorer

__all__ = ["TieBroken", "Ensemble"]

# Smaller than the gap between any two distinct values of the primary scores used
# here (neighbouring entropies of 10 samples differ by ~0.003 at the closest), so
# the secondary term can reorder ties and nothing else.
_TIE_EPSILON = 1e-3


class TieBroken(Scorer):
    """A discrete score, with ties ordered by a continuous one.

    The value is `primary + epsilon * squash(secondary)`, where `squash` maps the
    secondary score into [0, 1). It is a fixed function of one record -- it never
    looks at the other records being scored -- which is what lets a threshold
    chosen on calibration data mean the same thing at deployment.

    The secondary score must be non-negative, with larger meaning less certain;
    negated mean log-probability is the intended one.
    """

    def __init__(self, primary: Scorer, secondary: Scorer, *, name: str | None = None):
        if primary.needs_fit or secondary.needs_fit:
            raise ValueError("TieBroken combines fixed scores; fit learned ones separately")
        self.primary = primary
        self.secondary = secondary
        self.name = name or f"{primary.name}+{secondary.name}"

    def score(self, record: QueryRecord) -> float:
        return float(self.score_many([record])[0])

    def score_many(self, records: list[QueryRecord]) -> np.ndarray:
        first = self.primary.score_many(records)
        second = np.asarray(self.secondary.score_many(records), dtype=float)
        squashed = 1.0 - np.exp(-np.clip(second, 0.0, None))
        # a missing secondary score sorts last within its tie rather than poisoning
        # the primary value
        squashed = np.where(np.isfinite(squashed), squashed, 1.0)
        return first + _TIE_EPSILON * squashed


class Ensemble(Scorer):
    """Logistic regression over a handful of uncertainty scores.

    Each member reads the question differently: how often the samples agree, how
    many meanings they span, how likely the model found its own answer, what it
    says when asked. Six numbers and a few hundred labelled questions are enough
    to fit a weighting, where a probe on 1536 activations is starved by the same
    data.

    Like the probe, this learns from labels, so it must be fitted on a split kept
    apart from calibration and test, and it refuses to score what it trained on.
    """

    needs_fit = True

    def __init__(self, members: list[Scorer], *, name: str = "ensemble", C: float = 1.0):
        if any(m.needs_fit for m in members):
            raise ValueError("ensemble members must be fixed scorers")
        if not members:
            raise ValueError("an ensemble needs at least one member")
        self.members = members
        self.name = name
        self.C = C
        self.pipeline: Pipeline | None = None
        self.fitted_qids: set[str] = set()
        self._features: dict[str, np.ndarray] = {}
        self._fill: np.ndarray | None = None

    def _matrix(self, records: list[QueryRecord]) -> np.ndarray:
        """Member scores as columns, computed once per question and remembered."""
        missing = [r for r in records if r.qid not in self._features]
        if missing:
            columns = np.column_stack([m.score_many(missing) for m in self.members])
            for record, row in zip(missing, columns):
                self._features[record.qid] = row
        return np.stack([self._features[r.qid] for r in records]).astype(float)

    def _impute(self, X: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(X), X, self._fill)

    def fit(self, records: list[QueryRecord]) -> "Ensemble":
        if not records:
            raise ValueError("cannot fit an ensemble on zero records")
        y = np.array([r.loss for r in records])
        if len(np.unique(y)) < 2:
            raise ValueError("ensemble training needs both right and wrong answers")
        X = self._matrix(records)
        finite = np.where(np.isfinite(X), X, np.nan)
        fill = np.nanmedian(finite, axis=0)
        self._fill = np.where(np.isfinite(fill), fill, 0.0)
        self.pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                ("logit", LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced")),
            ]
        ).fit(self._impute(X), y)
        self.fitted_qids = {r.qid for r in records}
        return self

    @property
    def weights(self) -> dict[str, float]:
        """Standardised coefficients: which members the fit leaned on."""
        if self.pipeline is None:
            return {}
        coefficients = self.pipeline.named_steps["logit"].coef_[0]
        return {m.name: float(c) for m, c in zip(self.members, coefficients)}

    def score(self, record: QueryRecord) -> float:
        return float(self.score_many([record])[0])

    def score_many(self, records: list[QueryRecord]) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Ensemble.fit must be called before scoring")
        overlap = self.fitted_qids.intersection(r.qid for r in records)
        if overlap:
            raise ValueError(
                f"{len(overlap)} records being scored were in the ensemble's training "
                f"set (e.g. {sorted(overlap)[:3]}); that inflates the score and voids "
                "the calibration downstream"
            )
        return self.pipeline.predict_proba(self._impute(self._matrix(records)))[:, 1]
