"""Risk-coverage analysis: how good is a score at knowing what it doesn't know.

Calibration (abstain.conformal) answers "where do I put the threshold". These
metrics answer the prior question: "is this score ranking wrong answers above
right ones at all". A score can be perfectly calibrated and still useless if it
cannot discriminate, so both halves get reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

__all__ = [
    "risk_coverage_curve",
    "aurc",
    "selective_risk_at_coverage",
    "coverage_at_risk",
    "error_auroc",
    "ScoreReport",
    "evaluate_score",
]


def _clean(scores, losses) -> tuple[np.ndarray, np.ndarray]:
    scores = np.asarray(scores, dtype=float)
    losses = np.asarray(losses, dtype=float)
    if scores.shape != losses.shape or scores.ndim != 1:
        raise ValueError("scores and losses must be aligned 1-D arrays")
    if scores.size == 0:
        raise ValueError("empty input")
    return scores, losses


def risk_coverage_curve(scores, losses) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and selective risk as the threshold sweeps from strict to open.

    Ties are broken pessimistically (wrong answers first within a tie group) so a
    score that collapses to a few discrete values cannot inflate its own curve.
    """
    scores, losses = _clean(scores, losses)
    order = np.lexsort((-losses, scores))
    sorted_losses = losses[order]
    k = np.arange(1, sorted_losses.size + 1)
    return k / sorted_losses.size, np.cumsum(sorted_losses) / k


def aurc(scores, losses) -> float:
    """Area under the risk-coverage curve. Lower is better."""
    coverage, risk = risk_coverage_curve(scores, losses)
    return float(np.trapezoid(risk, coverage))


def selective_risk_at_coverage(scores, losses, coverage: float) -> float:
    """Empirical error rate if we answer the `coverage` fraction we trust most."""
    if not 0.0 < coverage <= 1.0:
        raise ValueError(f"coverage must be in (0, 1], got {coverage}")
    cov, risk = risk_coverage_curve(scores, losses)
    return float(risk[np.searchsorted(cov, coverage, side="left")])


def coverage_at_risk(scores, losses, risk_target: float) -> float:
    """Largest fraction we can answer while staying under `risk_target` empirically.

    No confidence bound here — this is the in-sample optimum, which is exactly the
    number `calibrate` refuses to promise. Useful as the ceiling to measure the
    price of the guarantee against.
    """
    cov, risk = risk_coverage_curve(scores, losses)
    ok = risk <= risk_target
    return float(cov[ok].max()) if ok.any() else 0.0


def error_auroc(scores, losses) -> float:
    """AUROC of the score as a detector of its own errors. 0.5 = no signal.

    Mann-Whitney U with midranks, so a score that emits only a handful of distinct
    values (discrete semantic entropy at k=10 emits ten) is not credited for ties.
    """
    scores, losses = _clean(scores, losses)
    n_wrong = int((losses == 1.0).sum())
    n_right = int((losses == 0.0).sum())
    if n_wrong == 0 or n_right == 0:
        return float("nan")
    ranks = rankdata(scores, method="average")
    rank_sum = ranks[losses == 1.0].sum()
    return float((rank_sum - n_wrong * (n_wrong + 1) / 2) / (n_wrong * n_right))


@dataclass
class ScoreReport:
    name: str
    n: int
    base_error: float
    auroc: float
    aurc: float
    aurc_random: float
    aurc_oracle: float
    risk_at_50: float
    risk_at_25: float

    @property
    def aurc_normalized(self) -> float:
        """0 = oracle ordering, 1 = no better than random. Comparable across datasets."""
        span = self.aurc_random - self.aurc_oracle
        return float((self.aurc - self.aurc_oracle) / span) if span > 0 else float("nan")

    def row(self) -> str:
        return (
            f"{self.name:<22} auroc {self.auroc:.3f}  aurc {self.aurc:.4f} "
            f"(norm {self.aurc_normalized:.3f})  risk@50% {self.risk_at_50:.1%}  "
            f"risk@25% {self.risk_at_25:.1%}"
        )


def evaluate_score(scores, losses, name: str = "score") -> ScoreReport:
    scores, losses = _clean(scores, losses)
    base = float(losses.mean())
    return ScoreReport(
        name=name,
        n=int(scores.size),
        base_error=base,
        auroc=error_auroc(scores, losses),
        aurc=aurc(scores, losses),
        aurc_random=base,
        aurc_oracle=aurc(losses, losses),
        risk_at_50=selective_risk_at_coverage(scores, losses, 0.5),
        risk_at_25=selective_risk_at_coverage(scores, losses, 0.25),
    )
