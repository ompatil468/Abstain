"""What happens when the calibration set stops resembling production.

The guarantee in `selective.py` is conditional on exchangeability. Real traffic
is not exchangeable with a benchmark you froze last week, and when it drifts the
threshold silently keeps admitting answers at the old rate while the real risk
climbs. Three responses live here:

  score_drift        detect it, so the system can say "my certificate is stale"
  Tripwire           act on that: watch the scores in blocks as questions arrive,
                     and stop answering when a block stops looking like calibration
  AdaptiveThreshold  track it, trading the finite-sample guarantee for a weaker
                     long-run one that survives arbitrary shift
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.stats import ks_2samp

__all__ = ["DriftReport", "score_drift", "Tripwire", "AdaptiveThreshold"]


@dataclass
class DriftReport:
    statistic: float
    p_value: float
    drifted: bool
    n_reference: int
    n_recent: int

    def summary(self) -> str:
        verdict = "DRIFTED" if self.drifted else "stable"
        return (
            f"{verdict}: KS={self.statistic:.3f} p={self.p_value:.2e} "
            f"({self.n_reference} ref vs {self.n_recent} recent)"
        )


def score_drift(reference_scores, recent_scores, *, p_threshold: float = 0.01) -> DriftReport:
    """Two-sample KS test on the uncertainty score distribution.

    Deliberately tests the *scores*, not the inputs: it needs no labels, so it
    works in production where correctness is unknown. It detects the shift that
    actually invalidates a threshold, and misses shifts that leave the score
    distribution intact while changing its relationship to correctness — which is
    the dangerous case and the reason this is a warning, not a safety net.
    """
    ref = np.asarray(reference_scores, dtype=float)
    rec = np.asarray(recent_scores, dtype=float)
    if ref.size < 2 or rec.size < 2:
        raise ValueError("need at least 2 points in each sample")
    result = ks_2samp(ref, rec)
    return DriftReport(
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        drifted=bool(result.pvalue < p_threshold),
        n_reference=int(ref.size),
        n_recent=int(rec.size),
    )


class Tripwire:
    """Stop answering when incoming questions stop looking like the calibration ones.

    A certificate promises nothing about traffic unlike its calibration set, and
    nothing in it notices when the traffic changes. This does the noticing for one
    kind of change, without labels: it collects the uncertainty score of every
    incoming question, answered or not, and each time `block` of them have arrived
    it compares that block with the calibration scores (two-sample KS). A p-value
    under `p_alarm` trips it, and it stays tripped: the caller should refuse
    everything until the system has been recalibrated.

    What it costs and what it misses, since both are easy to forget:

    - It decides after a block is complete, so up to two blocks of questions from
      the new traffic are handled the old way before it trips.
    - Every block is a chance of a false alarm, about `p_alarm` each on traffic
      that really is unchanged, and a false alarm stops a working system.
    - A change that leaves the scores looking the same, while changing what they
      mean, goes straight past it. It narrows the gap; it does not close it.
    """

    def __init__(self, reference_scores, *, block: int = 100, p_alarm: float = 1e-4):
        reference = np.asarray(reference_scores, dtype=float)
        if reference.size < 2:
            raise ValueError("need at least 2 reference scores")
        if block < 2:
            raise ValueError("block must be at least 2")
        if not 0.0 < p_alarm < 1.0:
            raise ValueError("p_alarm must be between 0 and 1")
        self.reference = np.sort(reference)
        self.block = int(block)
        self.p_alarm = float(p_alarm)
        self.reset()

    def reset(self) -> None:
        """Start again, as after a recalibration."""
        self._pending: list[float] = []
        self.seen = 0
        self.tripped_at: int | None = None
        self.last: DriftReport | None = None

    @property
    def tripped(self) -> bool:
        return self.tripped_at is not None

    def observe(self, score: float) -> bool:
        """Record one question's score; True once the tripwire has tripped.

        The question whose score completes the tripping block was itself decided
        before the trip, so act on the value this returned for the previous question.
        """
        if self.tripped:
            return True
        self.seen += 1
        self._pending.append(float(score))
        if len(self._pending) >= self.block:
            self.last = score_drift(self.reference, self._pending, p_threshold=self.p_alarm)
            self._pending = []
            if self.last.drifted:
                self.tripped_at = self.seen
        return self.tripped

    def watch(self, scores) -> int | None:
        """Feed a whole stream; the number of questions seen when it tripped, or None."""
        for score in scores:
            if self.observe(score):
                break
        return self.tripped_at


class AdaptiveThreshold:
    """Online threshold holding long-run selective risk near alpha under drift.

    Follows adaptive conformal inference: nudge the target coverage level down
    after every wrong answer and up after every right one, so the realised error
    rate among answered questions converges to alpha regardless of how the input
    distribution moves.

    The trade is explicit. This drops the finite-sample certificate -- at any
    given moment the threshold carries no guarantee -- in exchange for a bound on
    the time-averaged risk that needs no exchangeability. It also requires
    feedback: `observe` must be told whether each answer was correct, which many
    deployments cannot supply.
    """

    def __init__(
        self,
        alpha: float,
        *,
        level: float = 0.5,
        lr: float = 0.05,
        window: int = 1000,
        initial_scores=None,
    ):
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not 0.0 < level <= 1.0:
            raise ValueError(f"level must be in (0, 1], got {level}")
        self.alpha = alpha
        self.lr = lr
        self.level = level
        self._scores: deque[float] = deque(maxlen=window)
        self._answered = 0
        self._errors = 0
        if initial_scores is not None:
            self._scores.extend(np.asarray(initial_scores, dtype=float).tolist())

    @property
    def threshold(self) -> float:
        if not self._scores:
            return -np.inf
        return float(np.quantile(np.fromiter(self._scores, float), self.level))

    @property
    def realised_risk(self) -> float:
        return self._errors / self._answered if self._answered else float("nan")

    @property
    def realised_coverage_level(self) -> float:
        return self.level

    def admits(self, score: float) -> bool:
        return bool(score <= self.threshold)

    def observe(self, score: float, loss: float | None = None) -> None:
        """Record a query. Pass `loss` only for questions that were answered.

        Scores are recorded even for refusals -- the score is observable without
        a label, and the window needs to follow the input distribution, not just
        the part of it we were willing to answer.
        """
        self._scores.append(float(score))
        if loss is None:
            return
        if loss not in (0.0, 1.0):
            raise ValueError(f"loss must be 0.0 or 1.0, got {loss}")
        self._answered += 1
        self._errors += int(loss)
        self.level = float(np.clip(self.level + self.lr * (self.alpha - loss), 1e-3, 1.0))
