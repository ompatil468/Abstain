"""One confidence score from every signal, learned on questions kept apart.

The first version of this project asked which hand-made uncertainty score was best
and then calibrated that one. Each of them sees a different kind of mistake --
disagreement between samples, an unlikely answer, an answer the passage does not
support, a model that says "No" when asked -- and none sees all of them. `Fused`
is a logistic regression over all of them at once.

It learns from labels, so where it is trained decides whether its numbers mean
anything. It is fitted on a dataset's own *training* split: different questions
and different source documents from anything it is later calibrated or tested on.

A fitted `Fused` can be written to a single file and read back (`save`, `load`).
A certificate issued for it is a threshold on its output, so the certificate
records that file's digest and refuses to be used with any other.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from abstain.records import QueryRecord
from abstain.scorers.base import Scorer
from abstain.scorers.linear import LinearReadout

__all__ = ["Frozen", "Fused", "file_digest"]

_FORMAT = 1


def file_digest(path: str | Path) -> str:
    """SHA-256 of a file, for tying a certificate to the scorer it was issued for."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Frozen(Scorer):
    """A scorer that was fitted elsewhere, presented as a fixed function.

    Once a learned scorer has been fitted on separate training questions it is, as
    far as the evaluation data is concerned, just another function of a record --
    and the experiment code can treat it as one instead of refitting it per split.
    """

    needs_fit = False

    def __init__(self, fitted: Scorer):
        self.inner = fitted
        self.name = fitted.name

    def score(self, record: QueryRecord) -> float:
        return self.inner.score(record)

    def score_many(self, records: list[QueryRecord]) -> np.ndarray:
        return self.inner.score_many(records)


class Fused(Scorer):
    """Logistic regression over uncertainty signals, some of them learned themselves.

    Members may be fixed scorers or ones that need fitting (the activation probes).
    A learned member is cross-fitted: its column in the training matrix comes from
    copies trained on the other folds, so the combiner sees the member as it will
    behave on new questions rather than on the ones it memorised. The member kept
    for scoring is then refitted on everything.

    A member that produces no finite value on the training questions -- passage
    grounding on a dataset with no passages -- is left out rather than imputed.
    """

    needs_fit = True

    def __init__(
        self,
        members: list[Scorer],
        *,
        name: str = "fused",
        folds: int = 5,
        C: float | None = None,
        seed: int = 0,
    ):
        if not members:
            raise ValueError("a fused scorer needs at least one member")
        self.members = members
        self.name = name
        self.folds = folds
        self.C = C
        self.seed = seed
        self.pipeline: Pipeline | None = None
        self.readout: LinearReadout | None = None
        self.used: list[int] = []
        self.fitted_qids: set[str] = set()
        self.chosen_C: float | None = None
        self._fill: np.ndarray | None = None
        self._fixed_cache: dict[tuple[int, str], float] = {}

    def _fixed_column(self, index: int, records: list[QueryRecord]) -> np.ndarray:
        """A fixed member's scores, computed once per question and remembered."""
        missing = [r for r in records if (index, r.qid) not in self._fixed_cache]
        if missing:
            for record, value in zip(missing, self.members[index].score_many(missing)):
                self._fixed_cache[(index, record.qid)] = float(value)
        return np.array([self._fixed_cache[(index, r.qid)] for r in records])

    def _cross_fitted_column(self, member: Scorer, records: list[QueryRecord], y: np.ndarray) -> np.ndarray:
        """Out-of-fold scores for a learned member, then refit it on all records."""
        member.fit(records)  # chooses its own regularisation, once
        column = np.full(len(records), np.nan)
        rare = int(min(y.sum(), len(y) - y.sum()))
        folds = max(2, min(self.folds, rare))
        splitter = StratifiedKFold(folds, shuffle=True, random_state=self.seed)
        for train, held in splitter.split(np.zeros(len(y)), y):
            clone = copy.copy(member)
            clone.pipeline, clone.readout, clone.fitted_qids = None, None, set()
            if getattr(member, "chosen_C", None) is not None:
                clone.C = member.chosen_C  # keep the chosen strength; skip the inner search
            clone.fit([records[i] for i in train])
            column[held] = clone.score_many([records[i] for i in held])
        return column

    def fit(self, records: list[QueryRecord]) -> "Fused":
        if not records:
            raise ValueError("cannot fit a fused scorer on zero records")
        y = np.array([r.loss for r in records])
        if len(np.unique(y)) < 2:
            raise ValueError("fused training needs both right and wrong answers")

        columns = []
        for index, member in enumerate(self.members):
            try:
                if member.needs_fit:
                    column = self._cross_fitted_column(member, records, y)
                else:
                    column = self._fixed_column(index, records)
            except MemoryError:
                raise  # the machine ran short, not the data: leaving the signal out would change the score unseen
            except Exception as exc:  # noqa: BLE001 - a signal this data cannot supply is left out
                if type(exc).__name__ == "OutOfMemoryError":  # torch's, for a full graphics card
                    raise
                column = np.full(len(records), np.nan)
            columns.append(np.where(np.isfinite(column), column, np.nan))
        X = np.column_stack(columns)
        self.used = [i for i in range(X.shape[1]) if np.isfinite(X[:, i]).mean() >= 0.5]
        if not self.used:
            raise ValueError("no member produced usable scores on the training questions")
        X = X[:, self.used]
        self._fill = np.nanmedian(X, axis=0)

        rare = int(min(y.sum(), len(y) - y.sum()))
        if self.C is None and rare >= 10:
            logit = LogisticRegressionCV(
                Cs=np.logspace(-3, 1, 9),
                cv=StratifiedKFold(min(5, rare), shuffle=True, random_state=self.seed),
                scoring="roc_auc",
                max_iter=3000,
                class_weight="balanced",
            )
        else:
            logit = LogisticRegression(
                C=self.C if self.C is not None else 0.3, max_iter=3000, class_weight="balanced"
            )
        self.pipeline = Pipeline([("scale", StandardScaler()), ("logit", logit)]).fit(
            self._impute(X), y
        )
        self.readout = LinearReadout.from_pipeline(self.pipeline)
        self.chosen_C = float(logit.C_[0]) if hasattr(logit, "C_") else float(logit.C)
        self.fitted_qids = {r.qid for r in records}
        return self

    def _impute(self, X: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(X), X, self._fill)

    def _matrix(self, records: list[QueryRecord]) -> np.ndarray:
        columns = []
        for index in self.used:
            member = self.members[index]
            column = member.score_many(records) if member.needs_fit else self._fixed_column(index, records)
            columns.append(np.where(np.isfinite(column), column, np.nan))
        return np.column_stack(columns)

    @property
    def weights(self) -> dict[str, float]:
        """Standardised coefficients: which signals the fit leaned on."""
        if self.readout is None:
            return {}
        return {self.members[i].name: float(c) for i, c in zip(self.used, self.readout.coef)}

    def score(self, record: QueryRecord) -> float:
        return float(self.score_many([record])[0])

    def score_many(self, records: list[QueryRecord]) -> np.ndarray:
        if self.readout is None:
            raise RuntimeError("Fused.fit must be called before scoring")
        overlap = self.fitted_qids.intersection(r.qid for r in records)
        if overlap:
            raise ValueError(
                f"{len(overlap)} records being scored were in the fused scorer's training "
                f"set (e.g. {sorted(overlap)[:3]}); that inflates the score and voids "
                "the calibration downstream"
            )
        return self.readout.probability(self._impute(self._matrix(records)))

    def save(self, path: str | Path) -> str:
        """Write the fitted scorer to one .npz file and return the file's digest.

        Only numbers and names are stored: the combiner's readout, the value each
        signal is given when it is missing, and the readout of every probe. Fixed
        members are stored by name and rebuilt by whoever loads the file. Members
        the fit left out are not written at all.
        """
        if self.readout is None:
            raise RuntimeError("an unfitted scorer cannot be saved")
        members, arrays = [], dict(self.readout.arrays("combiner"))
        arrays["fill"] = np.asarray(self._fill, dtype=np.float64)
        for position, index in enumerate(self.used):
            member = self.members[index]
            if member.needs_fit:
                if not hasattr(member, "state"):
                    raise ValueError(f"member {member.name!r} learns but cannot be saved")
                described, own = member.state(f"member{position}")
                members.append(described)
                arrays.update(own)
            else:
                members.append({"kind": "fixed", "name": member.name})
        header = {
            "format": _FORMAT, "kind": "fused", "name": self.name, "members": members,
            "chosen_C": self.chosen_C, "train_size": len(self.fitted_qids),
            "fitted_qids": sorted(self.fitted_qids),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:  # an open handle, so numpy cannot rename the file
            np.savez_compressed(handle, header=np.array(json.dumps(header)), **arrays)
        return file_digest(path)

    @classmethod
    def load(cls, path: str | Path, fixed_member: Callable[[str], Scorer]) -> "Fused":
        """Rebuild a saved scorer. `fixed_member(name)` supplies each fixed signal."""
        from abstain.scorers.probe import ActivationProbe

        with np.load(Path(path), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        header = json.loads(str(arrays.pop("header")))
        if header.get("format") != _FORMAT or header.get("kind") != "fused":
            raise ValueError(f"{path} is not a fused scorer this version can read")
        members: list[Scorer] = []
        for position, described in enumerate(header["members"]):
            if described["kind"] == "probe":
                members.append(ActivationProbe.from_state(described, arrays, f"member{position}"))
            else:
                members.append(fixed_member(described["name"]))
        fused = cls(members, name=header["name"])
        fused.used = list(range(len(members)))
        fused.readout = LinearReadout.from_arrays(arrays, "combiner")
        fused._fill = np.asarray(arrays["fill"], dtype=np.float64)
        fused.chosen_C = header.get("chosen_C")
        fused.fitted_qids = set(header.get("fitted_qids", []))
        for member in members:
            if member.needs_fit:
                member.fitted_qids = set(fused.fitted_qids)
        if fused.readout.coef.size != len(members) or fused._fill.size != len(members):
            raise ValueError(f"{path} is inconsistent: {len(members)} members, "
                             f"{fused.readout.coef.size} coefficients")
        return fused
