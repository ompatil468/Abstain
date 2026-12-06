"""Decide early when the cheap signals are already sure.

Every question used to pay for everything: ten samples, a self-check that lists
them, and a second model comparing them by meaning. Most questions are not close
calls. `Cascade` reads a cheap score first -- one built only from what the greedy
answer, its hidden state, a plain self-check and the passage check already give --
and asks for the full score only when the cheap one falls between two cut points
fixed beforehand.

The result is one fixed function of a question, so a certificate calibrated on it
is exactly as valid as one calibrated on either score alone: the guarantee never
depended on which score was used, only on the threshold being set on questions the
score did not learn from. What the cut points decide is cost and coverage, never
validity.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import numpy as np

from abstain.records import QueryRecord
from abstain.scorers.base import Scorer
from abstain.scorers.fused import Frozen, Fused, file_digest

__all__ = ["CHEAP_SIGNALS", "Cascade", "EarlyDecisions", "early_cuts", "hindsight_threshold", "is_early_decisions"]

_FORMAT = 1

# Signals that need neither the ten samples nor the self-check that lists them, nor
# the meaning comparison of the samples. Everything else in the fused score does.
CHEAP_SIGNALS = frozenset({
    "neg_mean_logprob", "neg_sum_logprob", "min_token_logprob", "first_token_logprob",
    "answer_length", "not_in_passage", "lookup_ambiguity", "lookup_weakness",
    "self_check_plain", "grounding", "grounding_contradicted", "activation_probe",
})


class Cascade(Scorer):
    """The cheap score outside (low, high), the full score inside it.

    `refined` counts how many questions the last `score_many` call sent on to the
    full score, which is what the cascade costs beyond the cheap path.
    """

    needs_fit = False

    def __init__(self, cheap: Scorer, full: Scorer, low: float, high: float, *, name: str = "cascade"):
        if not low < high:
            raise ValueError(f"the band must be non-empty: low {low} is not below high {high}")
        self.cheap = cheap
        self.full = full
        self.low = float(low)
        self.high = float(high)
        self.name = name
        self.refined = 0
        self.scored = 0

    def needs_full(self, cheap_scores: np.ndarray) -> np.ndarray:
        """Which questions the cheap score leaves undecided."""
        return (cheap_scores > self.low) & (cheap_scores < self.high)

    def score(self, record: QueryRecord) -> float:
        return float(self.score_many([record])[0])

    def score_many(self, records: list[QueryRecord]) -> np.ndarray:
        first = np.asarray(self.cheap.score_many(records), dtype=float)
        out = first.copy()
        undecided = self.needs_full(first)
        if undecided.any():
            chosen = [r for r, u in zip(records, undecided) if u]
            out[undecided] = np.asarray(self.full.score_many(chosen), dtype=float)
        self.refined = int(undecided.sum())
        self.scored = len(records)
        return out

    def score_lazily(self, record: QueryRecord, complete: Callable[[QueryRecord], QueryRecord]) -> tuple[float, bool]:
        """Score one live question, asking `complete` for the expensive parts only if needed.

        `complete(record)` returns the record with its samples and their checks filled
        in. Returns the score and whether the full score was used.
        """
        first = float(self.cheap.score_many([record])[0])
        if not self.needs_full(np.array([first]))[0]:
            return first, False
        return float(self.full.score_many([complete(record)])[0]), True


class EarlyDecisions(Scorer):
    """Answer or refuse on the cheap score alone where it is safe; otherwise the full score.

    Unlike `Cascade`, the two scores are never compared on one scale: a question accepted
    early is ranked before every other (its cheap score minus 2), one refused early after
    every other (plus 2), and the rest are ordered by the full score in between. Both cut
    points belong to one promise; `early_cuts` chooses them on training questions.
    """

    needs_fit = False

    def __init__(self, cheap: Scorer, full: Scorer, accept_at: float, reject_at: float, *, name: str = "guarded"):
        if not accept_at < reject_at:
            raise ValueError(f"accept_at {accept_at} must be below reject_at {reject_at}")
        self.cheap = cheap
        self.full = full
        self.accept_at = float(accept_at)
        self.reject_at = float(reject_at)
        self.name = name
        self.refined = 0
        self.scored = 0

    def needs_full(self, cheap_scores: np.ndarray) -> np.ndarray:
        return (cheap_scores > self.accept_at) & (cheap_scores < self.reject_at)

    def score(self, record: QueryRecord) -> float:
        return float(self.score_many([record])[0])

    def score_many(self, records: list[QueryRecord]) -> np.ndarray:
        first = np.asarray(self.cheap.score_many(records), dtype=float)
        out = np.where(first <= self.accept_at, first - 2.0, first + 2.0)
        undecided = self.needs_full(first)
        if undecided.any():
            chosen = [r for r, u in zip(records, undecided) if u]
            out[undecided] = np.asarray(self.full.score_many(chosen), dtype=float)
        self.refined = int(undecided.sum())
        self.scored = len(records)
        return out

    def score_lazily(self, record: QueryRecord, complete: Callable[[QueryRecord], QueryRecord]) -> tuple[float, bool]:
        """`score_many` for one live question, asking `complete` for the expensive parts only if needed.

        `record` need only carry what the cheap score reads; `complete(record)` returns
        it with its samples and their checks. Returns the score, which is the one
        `score_many` gives the completed record, and whether the full score was used.
        """
        first = float(self.cheap.score_many([record])[0])
        if first <= self.accept_at:
            return first - 2.0, False
        if first >= self.reject_at:
            return first + 2.0, False
        return float(self.full.score_many([complete(record)])[0]), True

    def save(self, path: str | Path, *, cheap_file: str, full_file: str, alpha: float) -> str:
        """Write the rule as a small JSON file beside the two saved scores; return its digest.

        The file names both scores' files with their digests, so the digest of this one
        file pins all three: a certificate issued for it cannot be used with either
        score refitted, or with cuts chosen for another promise.
        """
        path = Path(path)
        bound = lambda x: None if math.isinf(x) else x  # noqa: E731  (JSON has no infinity)
        header = {
            "format": _FORMAT, "kind": "early_decisions", "name": self.name, "alpha": alpha,
            "accept_at": bound(self.accept_at), "reject_at": bound(self.reject_at),
            "cheap": {"file": cheap_file, "sha256": file_digest(path.parent / cheap_file)},
            "full": {"file": full_file, "sha256": file_digest(path.parent / full_file)},
        }
        path.write_text(json.dumps(header, indent=2), encoding="utf-8")
        return file_digest(path)

    @classmethod
    def load(cls, path: str | Path, fixed_member: Callable[[str], Scorer]) -> "EarlyDecisions":
        """Rebuild a saved rule and both its scores, refusing either if its file has changed."""
        path = Path(path)
        header = json.loads(path.read_text(encoding="utf-8"))
        if header.get("format") != _FORMAT or header.get("kind") != "early_decisions":
            raise ValueError(f"{path} is not an early-decision rule this version can read")
        parts = {}
        for role in ("cheap", "full"):
            file = path.parent / header[role]["file"]
            if file_digest(file) != header[role]["sha256"]:
                raise ValueError(f"{file} is not the {role} score this rule was saved with")
            parts[role] = Frozen(Fused.load(file, fixed_member))
        accept_at = -math.inf if header["accept_at"] is None else header["accept_at"]
        reject_at = math.inf if header["reject_at"] is None else header["reject_at"]
        return cls(parts["cheap"], parts["full"], accept_at, reject_at, name=header["name"])


def is_early_decisions(path: str | Path) -> bool:
    """Whether a saved scorer file is an early-decision rule (JSON) rather than one score."""
    return Path(path).suffix == ".json"


def hindsight_threshold(scores: np.ndarray, losses: np.ndarray, alpha: float) -> float:
    """The largest threshold whose admitted questions are wrong at most `alpha` of the time.

    Cuts only between distinct scores, so ties are admitted or refused together.
    -inf when no threshold reaches `alpha`.
    """
    scores, losses = np.asarray(scores, dtype=float), np.asarray(losses, dtype=float)
    order = np.argsort(scores, kind="stable")
    ranked, wrong = scores[order], losses[order]
    rate = np.cumsum(wrong) / np.arange(1, len(ranked) + 1)
    cut_here = np.r_[ranked[1:] != ranked[:-1], True]
    ok = (rate <= alpha) & cut_here
    return float(ranked[np.flatnonzero(ok).max()]) if ok.any() else float("-inf")


def early_cuts(cheap: np.ndarray, full: np.ndarray, losses: np.ndarray, alpha: float,
               allowed: float = 0.0025) -> tuple[float, float]:
    """Where the cheap score may decide alone, for one promise, from training questions.

    `D` is what the full score would do at its hindsight threshold for `alpha`. Accept
    early up to the largest cheap cut below which at most `allowed` of all questions are
    ones `D` would refuse; refuse early from the smallest cut above which at most
    `allowed` are ones `D` would answer. Returns (accept_at, reject_at); -inf or +inf
    where no early decision is safe, and (-inf, +inf) if the two would overlap.
    """
    cheap, full = np.asarray(cheap, dtype=float), np.asarray(full, dtype=float)
    answer = full <= hindsight_threshold(full, losses, alpha)
    budget = allowed * len(cheap)

    order = np.argsort(cheap, kind="stable")
    ranked = cheap[order]
    boundary_after = np.r_[ranked[1:] != ranked[:-1], True]   # last of a run of ties
    boundary_before = np.r_[True, ranked[1:] != ranked[:-1]]  # first of a run of ties

    refused_so_far = np.cumsum(~answer[order])
    ok = (refused_so_far <= budget) & boundary_after
    accept_at = float(ranked[np.flatnonzero(ok).max()]) if ok.any() else float("-inf")

    answered_from_here = np.cumsum(answer[order][::-1])[::-1]
    ok = (answered_from_here <= budget) & boundary_before
    reject_at = float(ranked[np.flatnonzero(ok).min()]) if ok.any() else float("inf")

    if not accept_at < reject_at:
        return float("-inf"), float("inf")
    return accept_at, reject_at
