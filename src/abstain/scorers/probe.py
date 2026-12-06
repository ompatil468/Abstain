"""A linear probe on the model's own hidden state.

The hypothesis worth testing: a model's activations carry more information about
whether it is about to be wrong than its output distribution does. If a cheap
linear readout of one layer beats sampling-based uncertainty, then the signal was
always there and k-sample methods are paying 10x inference to recover something a
single forward pass already contained.

This is the one scorer that learns, which makes it the one that can cheat. It must
be fitted on a split disjoint from both calibration and test; `fit` records what it
was trained on so that leakage is detectable after the fact rather than invisible.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from abstain.records import QueryRecord, _decode_vector
from abstain.scorers.base import Scorer
from abstain.scorers.linear import LinearReadout

__all__ = ["ActivationProbe"]


class ActivationProbe(Scorer):
    """Predicts P(answer is wrong) from the hidden state, via logistic regression.

    Deliberately linear. A deep probe would answer a different and less useful
    question -- whether the information can be extracted at all, rather than
    whether it is sitting there linearly available -- and would overfit a few
    thousand examples besides.
    """

    needs_fit = True
    name = "activation_probe"

    def __init__(
        self,
        *,
        C: float | None = None,
        max_iter: int = 2000,
        seed: int = 0,
        source: str = "answer",
    ):
        if source not in ("answer", "check"):
            raise ValueError(f"source must be 'answer' or 'check', got {source!r}")
        # "answer": the state after the answer's last token. "check": the state in
        # which the model is about to say Yes or No about that answer.
        self.source = source
        if source == "check":
            self.name = "check_probe"
        self._decoded: dict[str, np.ndarray] = {}
        self.C = C
        self.max_iter = max_iter
        self.seed = seed
        self.pipeline: Pipeline | None = None
        self.readout: LinearReadout | None = None
        self.fitted_qids: set[str] = set()
        self.train_size = 0
        self.dim = 0
        self.chosen_C: float | None = None

    def _vector(self, record: QueryRecord) -> np.ndarray | None:
        if self.source == "answer":
            return record.greedy.hidden_state
        if record.qid not in self._decoded:
            blob = record.meta.get("check_hidden")
            self._decoded[record.qid] = _decode_vector(blob) if blob else None
        return self._decoded[record.qid]

    def _matrix(self, records: list[QueryRecord]) -> np.ndarray:
        vectors = [self._vector(r) for r in records]
        missing = [r.qid for r, v in zip(records, vectors) if v is None]
        if missing:
            raise ValueError(
                f"{len(missing)} records have no hidden state (e.g. {missing[:3]}); "
                "regenerate with an backend that captures activations"
            )
        dims = {v.shape for v in vectors}
        if len(dims) > 1:
            raise ValueError(f"inconsistent hidden-state shapes: {dims}")
        return np.stack(vectors).astype(np.float32)

    def fit(self, records: list[QueryRecord]) -> "ActivationProbe":
        if not records:
            raise ValueError("cannot fit a probe on zero records")
        ungraded = [r.qid for r in records if r.correct is None]
        if ungraded:
            raise ValueError(f"{len(ungraded)} records are ungraded (e.g. {ungraded[:3]})")

        X = self._matrix(records)
        y = np.array([r.loss for r in records])
        if len(np.unique(y)) < 2:
            raise ValueError(
                f"all {len(y)} training records have the same label "
                f"({'all wrong' if y[0] else 'all correct'}); a probe needs both"
            )

        # The probe has far more dimensions than examples (1536 vs a few hundred),
        # so the regularisation strength decides whether it generalises at all.
        # It is chosen by cross-validation inside the training split -- never by
        # looking at calibration or test -- and only when the rarer class has
        # enough members to stratify; otherwise the fixed prior is used.
        rare = int(min(y.sum(), len(y) - y.sum()))
        folds = min(5, rare)
        if self.C is None and folds >= 3:
            logit = LogisticRegressionCV(
                Cs=np.logspace(-4, 0, 9),
                cv=StratifiedKFold(folds, shuffle=True, random_state=self.seed),
                scoring="roc_auc",
                max_iter=self.max_iter,
                class_weight="balanced",
            )
        else:
            logit = LogisticRegression(
                C=self.C if self.C is not None else 0.01,
                max_iter=self.max_iter,
                random_state=self.seed,
                class_weight="balanced",
            )
        self.pipeline = Pipeline([("scale", StandardScaler()), ("logit", logit)]).fit(X, y)
        self.readout = LinearReadout.from_pipeline(self.pipeline)
        self.chosen_C = float(logit.C_[0]) if hasattr(logit, "C_") else float(logit.C)
        self.fitted_qids = {r.qid for r in records}
        self.train_size = len(records)
        self.dim = X.shape[1]
        return self

    def _check_unseen(self, records: list[QueryRecord]) -> None:
        overlap = self.fitted_qids.intersection(r.qid for r in records)
        if overlap:
            raise ValueError(
                f"{len(overlap)} records being scored were in the probe's training "
                f"set (e.g. {sorted(overlap)[:3]}); that inflates the score and "
                "voids the calibration downstream"
            )

    def score(self, record: QueryRecord) -> float:
        return float(self.score_many([record])[0])

    def score_many(self, records: list[QueryRecord]) -> np.ndarray:
        if self.readout is None:
            raise RuntimeError("ActivationProbe.fit must be called before scoring")
        self._check_unseen(records)
        return self.readout.probability(self._matrix(records))

    def state(self, prefix: str) -> tuple[dict, dict[str, np.ndarray]]:
        """What a fitted probe is: a description, and the arrays of its readout."""
        if self.readout is None:
            raise RuntimeError("an unfitted probe has no state to save")
        described = {
            "kind": "probe", "name": self.name, "source": self.source, "dim": self.dim,
            "train_size": self.train_size, "chosen_C": self.chosen_C,
        }
        return described, self.readout.arrays(prefix)

    @classmethod
    def from_state(cls, described: dict, arrays, prefix: str) -> "ActivationProbe":
        probe = cls(source=described["source"])
        probe.readout = LinearReadout.from_arrays(arrays, prefix)
        probe.dim = int(described["dim"])
        probe.train_size = int(described.get("train_size", 0))
        probe.chosen_C = described.get("chosen_C")
        return probe
