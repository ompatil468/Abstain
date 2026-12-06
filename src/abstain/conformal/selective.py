"""Distribution-free control of selective risk.

Given an uncertainty score s(x) (higher = less trustworthy) and a binary loss
l(x) (1 = the answer we would have given is wrong), pick a threshold L so that
answering only when s(x) <= L keeps the error rate *among answered questions*
below alpha.

The guarantee is over the draw of the calibration set:

    P_cal[ R(L) <= alpha ] >= 1 - delta,     R(L) = E[ l(x) | s(x) <= L ]

It is not a statement about any individual answer, and it requires the
deployment distribution to look like the calibration distribution. Both caveats
are load-bearing; see abstain.conformal.drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import beta

__all__ = [
    "binomial_risk_ucb",
    "certificate_floor",
    "candidate_grid",
    "Calibration",
    "calibrate",
]


def binomial_risk_ucb(errors: int, answered: int, delta: float) -> float:
    """Clopper-Pearson upper (1-delta) confidence bound on P(error | answered).

    Conditional on which points are answered (a function of scores alone), the
    losses of answered points are iid Bernoulli(R(L)), so `errors` is exactly
    Binomial(answered, R(L)) and the Clopper-Pearson bound is exact rather than
    asymptotic.
    """
    if answered <= 0:
        return 1.0
    if errors >= answered:
        return 1.0
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    return float(beta.ppf(1.0 - delta, errors + 1, answered - errors))


def certificate_floor(alpha: float, delta: float) -> int:
    """Fewest answered calibration points that could *ever* certify risk <= alpha.

    A flawless run still pays for its own uncertainty: with zero errors the bound
    is 1 - delta**(1/n), so n must satisfy 1 - delta**(1/n) <= alpha regardless of
    how good the model is. This is the hard floor on what a guarantee costs, and
    it is steep -- certifying 1% risk at 95% confidence takes 299 answered points
    even if every one of them is correct.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    return int(np.ceil(np.log(delta) / np.log1p(-alpha)))


def candidate_grid(scores, n_grid: int = 64) -> np.ndarray:
    """Ascending threshold candidates drawn from the *unlabeled* score quantiles.

    Building the grid from scores only (never from losses) is what lets the
    fixed-sequence test below order its hypotheses without spending error budget.
    """
    s = np.unique(np.asarray(scores, dtype=float))
    if s.size <= n_grid:
        return s
    return np.unique(np.quantile(s, np.linspace(0.0, 1.0, n_grid)))


@dataclass
class Calibration:
    """The outcome of a calibration run, including why it chose what it chose."""

    threshold: float
    alpha: float
    delta: float
    risk_ucb: float
    empirical_risk: float
    coverage: float
    answered: int
    errors: int
    n_calibration: int
    method: str
    feasible: bool
    scorer: str = ""
    trace: list[dict] = field(default_factory=list)

    def admits(self, score: float) -> bool:
        return bool(score <= self.threshold)

    def summary(self) -> str:
        if not self.feasible:
            return (
                f"infeasible: no threshold certifies risk <= {self.alpha:.1%} at "
                f"{1 - self.delta:.0%} confidence on {self.n_calibration} points "
                f"(refusing everything)"
            )
        return (
            f"answer when {self.scorer or 'score'} <= {self.threshold:.4f} | "
            f"coverage {self.coverage:.1%} | selective risk {self.empirical_risk:.1%} "
            f"(<= {self.risk_ucb:.1%} w.p. {1 - self.delta:.0%}) | target {self.alpha:.1%}"
        )


def _infeasible(scores, alpha: float, delta: float, method: str, scorer: str, trace) -> Calibration:
    return Calibration(
        threshold=-np.inf,
        alpha=alpha,
        delta=delta,
        risk_ucb=1.0,
        empirical_risk=float("nan"),
        coverage=0.0,
        answered=0,
        errors=0,
        n_calibration=len(scores),
        method=method,
        feasible=False,
        scorer=scorer,
        trace=list(trace),
    )


def calibrate(
    scores,
    losses,
    *,
    alpha: float,
    delta: float = 0.05,
    method: str = "fixed_sequence",
    n_grid: int = 32,
    min_answered: int | None = None,
    n_starts: int = 3,
    scorer: str = "",
) -> Calibration:
    """Pick the most permissive threshold whose selective risk is certifiably <= alpha.

    method:
      fixed_sequence  Walk candidates from strict to permissive, stopping at the
                      first that fails to certify. Valid because selective risk
                      increases with the threshold, so the hypotheses this can
                      reject form a prefix -- which is exactly the structure that
                      lets a fixed sequence spend no multiplicity budget. Where the
                      risk curve is locally non-monotone it stops early and
                      under-covers; it never over-covers, so validity is not at
                      stake, only yield.
      multi_start     Several fixed sequences, begun at geometrically spaced
                      answered counts, each run at delta / n_starts; the most
                      permissive threshold any of them certifies wins. A single
                      fixed sequence has to begin somewhere, and beginning at the
                      smallest certifiable set means that set must contain no
                      errors at all -- one mislabelled answer among the model's
                      forty most confident and the search ends having certified
                      nothing. Fine-grained scores hit this constantly; coarse
                      ones dodge it only because their first candidate is a large
                      tied block. Later starts test larger sets where the bound
                      has room for a few errors. The price is a slightly wider
                      bound, since the error budget is shared between the starts.
      fallback        The fallback procedure of Wiens and Dmitrienko. The error
                      budget is dealt in equal shares to a few entry points,
                      spaced geometrically by answered count, and thresholds are
                      tested from most to least conservative. A test that passes
                      hands its whole level on to the next threshold; an entry
                      point adds its own share to whatever it is handed. So a
                      run of passes accumulates budget exactly as a fixed
                      sequence does, but a failure no longer ends the search: it
                      resumes at the next entry point with that point's share.
                      It keeps what multi_start was for -- not betting everything
                      on the smallest, noisiest set -- without paying for separate
                      sequences that cannot pool their budget.
      bonferroni      Test every candidate at delta/m and take the most permissive
                      that passes. Order-free, so a ragged risk curve cannot cut
                      the search short. Measured cost on synthetic data: ~30% less
                      coverage than fixed_sequence at the same alpha, because every
                      bound widens to pay for the grid.

    min_answered defaults to `certificate_floor(alpha, delta)`: below that count no
    threshold can be certified at all, so testing one only burns the error budget
    on a hypothesis that was unreachable from the start.
    """
    scores = np.asarray(scores, dtype=float)
    losses = np.asarray(losses, dtype=float)
    if scores.shape != losses.shape:
        raise ValueError(f"scores {scores.shape} and losses {losses.shape} must align")
    if scores.ndim != 1:
        raise ValueError("scores and losses must be 1-D")
    if scores.size == 0:
        raise ValueError("cannot calibrate on an empty set")
    if not np.all(np.isin(losses, (0.0, 1.0))):
        raise ValueError("losses must be binary (0 = answer correct, 1 = wrong)")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    grid = candidate_grid(scores, n_grid=n_grid)
    counts = np.searchsorted(np.sort(scores), grid, side="right")

    if method == "fallback":
        return _fallback(
            scores, losses, grid, counts,
            alpha=alpha, delta=delta, n_starts=n_starts, min_answered=min_answered,
            scorer=scorer,
        )

    if method == "multi_start":
        return _multi_start(
            scores, losses, grid, counts,
            alpha=alpha, delta=delta, n_starts=n_starts, min_answered=min_answered,
            scorer=scorer,
        )

    floor = certificate_floor(alpha, delta) if min_answered is None else min_answered
    eligible = grid[counts >= floor]
    if eligible.size == 0:
        return _infeasible(scores, alpha, delta, method, scorer, [])

    if method == "bonferroni":
        per_test_delta = delta / eligible.size
        order = eligible[::-1]  # most permissive first; take the first that passes
    elif method == "fixed_sequence":
        per_test_delta = delta
        order = eligible
    else:
        raise ValueError(f"unknown method {method!r}")

    trace: list[dict] = []
    best: dict | None = None
    for lam in order:
        mask = scores <= lam
        answered = int(mask.sum())
        errors = int(losses[mask].sum())
        ucb = binomial_risk_ucb(errors, answered, per_test_delta)
        passed = ucb <= alpha
        row = {
            "threshold": float(lam),
            "answered": answered,
            "errors": errors,
            "empirical_risk": errors / answered if answered else float("nan"),
            "risk_ucb": ucb,
            "coverage": answered / scores.size,
            "passed": passed,
        }
        trace.append(row)
        if passed:
            best = row
            if method == "bonferroni":
                break
        elif method == "fixed_sequence":
            break

    if best is None:
        return _infeasible(scores, alpha, delta, method, scorer, trace)

    return Calibration(
        threshold=best["threshold"],
        alpha=alpha,
        delta=delta,
        risk_ucb=best["risk_ucb"],
        empirical_risk=best["empirical_risk"],
        coverage=best["coverage"],
        answered=best["answered"],
        errors=best["errors"],
        n_calibration=int(scores.size),
        method=method,
        feasible=True,
        scorer=scorer,
        trace=trace,
    )


def _multi_start(
    scores: np.ndarray,
    losses: np.ndarray,
    grid: np.ndarray,
    counts: np.ndarray,
    *,
    alpha: float,
    delta: float,
    n_starts: int,
    min_answered: int | None,
    scorer: str,
) -> Calibration:
    """Fixed-sequence testing from several starting points (Learn-then-Test, sec. 4).

    Where each sequence starts is decided by answered counts alone, which depend on
    the scores and never on the labels. Each sequence is a valid fixed-sequence
    test at level delta / n_starts, so by a union bound the chance that any
    certified threshold is wrong stays under delta.
    """
    if n_starts < 1:
        raise ValueError(f"n_starts must be at least 1, got {n_starts}")
    per_start_delta = delta / n_starts
    floor = certificate_floor(alpha, per_start_delta) if min_answered is None else min_answered
    eligible = np.flatnonzero(counts >= floor)
    if eligible.size == 0:
        return _infeasible(scores, alpha, delta, "multi_start", scorer, [])

    # starting sizes floor, 3*floor, 9*floor, ...: each the first grid point that
    # answers at least that many
    starts: list[int] = []
    for j in range(n_starts):
        target = floor * 3**j
        reached = np.flatnonzero(counts >= target)
        if reached.size == 0:
            break
        if int(reached[0]) not in starts:
            starts.append(int(reached[0]))

    trace: list[dict] = []
    best: dict | None = None
    for start in starts:
        for index in range(start, grid.size):
            mask = scores <= grid[index]
            answered = int(mask.sum())
            errors = int(losses[mask].sum())
            ucb = binomial_risk_ucb(errors, answered, per_start_delta)
            passed = ucb <= alpha
            row = {
                "threshold": float(grid[index]),
                "answered": answered,
                "errors": errors,
                "empirical_risk": errors / answered if answered else float("nan"),
                "risk_ucb": ucb,
                "coverage": answered / scores.size,
                "passed": passed,
                "start": start,
            }
            trace.append(row)
            if not passed:
                break
            if best is None or row["threshold"] > best["threshold"]:
                best = row

    if best is None:
        return _infeasible(scores, alpha, delta, "multi_start", scorer, trace)
    return Calibration(
        threshold=best["threshold"],
        alpha=alpha,
        delta=delta,
        risk_ucb=best["risk_ucb"],
        empirical_risk=best["empirical_risk"],
        coverage=best["coverage"],
        answered=best["answered"],
        errors=best["errors"],
        n_calibration=int(scores.size),
        method="multi_start",
        feasible=True,
        scorer=scorer,
        trace=trace,
    )


def _fallback(
    scores: np.ndarray,
    losses: np.ndarray,
    grid: np.ndarray,
    counts: np.ndarray,
    *,
    alpha: float,
    delta: float,
    n_starts: int,
    min_answered: int | None,
    scorer: str,
    spacing: int = 4,
) -> Calibration:
    """Fallback testing over the threshold grid (Wiens 2003; Wiens & Dmitrienko 2005).

    Hypotheses are ordered from the most conservative threshold to the least.
    Hypothesis i is tested at level w_i * delta, plus the level hypothesis i - 1
    was tested at if that one was rejected. For any weights summing to at most
    one, and under any dependence between the tests, the chance of a single false
    rejection is at most delta -- so every threshold that passes is certified at
    once, and the most permissive of them can be used.

    The weights sit on `n_starts` entry points: the first thresholds to answer
    floor, spacing * floor, spacing^2 * floor ... calibration points. Those are
    functions of the scores alone, never of the labels. An entry point the data
    is too small to reach gives its share to the last one that exists.
    """
    if n_starts < 1:
        raise ValueError(f"n_starts must be at least 1, got {n_starts}")
    share = delta / n_starts
    floor = certificate_floor(alpha, share) if min_answered is None else min_answered
    eligible = np.flatnonzero(counts >= floor)
    if eligible.size == 0:
        return _infeasible(scores, alpha, delta, "fallback", scorer, [])

    weight = np.zeros(grid.size)
    last_entry = int(eligible[0])
    for j in range(n_starts):
        reached = np.flatnonzero(counts >= floor * spacing**j)
        if reached.size:
            last_entry = int(reached[0])
        weight[last_entry] += share

    trace: list[dict] = []
    best: dict | None = None
    carried = 0.0
    for index in range(int(eligible[0]), grid.size):
        level = weight[index] + carried
        if level <= 0.0:
            carried = 0.0
            continue  # nothing to test with until the next entry point
        mask = scores <= grid[index]
        answered = int(mask.sum())
        errors = int(losses[mask].sum())
        ucb = binomial_risk_ucb(errors, answered, level)
        passed = ucb <= alpha
        row = {
            "threshold": float(grid[index]),
            "answered": answered,
            "errors": errors,
            "empirical_risk": errors / answered if answered else float("nan"),
            "risk_ucb": ucb,
            "coverage": answered / scores.size,
            "passed": passed,
            "level": float(level),
        }
        trace.append(row)
        carried = level if passed else 0.0
        if passed and (best is None or row["threshold"] > best["threshold"]):
            best = row

    if best is None:
        return _infeasible(scores, alpha, delta, "fallback", scorer, trace)
    return Calibration(
        threshold=best["threshold"],
        alpha=alpha,
        delta=delta,
        risk_ucb=best["risk_ucb"],
        empirical_risk=best["empirical_risk"],
        coverage=best["coverage"],
        answered=best["answered"],
        errors=best["errors"],
        n_calibration=int(scores.size),
        method="fallback",
        feasible=True,
        scorer=scorer,
        trace=trace,
    )
