"""Group-conditional calibration.

A single global threshold can satisfy marginal risk <= alpha while badly
violating it inside a subgroup: answer easy topics at 2% error and one hard topic
at 30%, and the average still looks fine. Marginal control is the weakest useful
guarantee, and it is the one that embarrasses you in production.

Calibrating per group fixes the subgroups you can name, at the cost of splitting
the error budget across them and needing enough data in each.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from abstain.conformal.selective import Calibration, calibrate

__all__ = ["GroupedCalibration", "calibrate_by_group"]


@dataclass
class GroupedCalibration:
    """One threshold per group, all certified simultaneously."""

    per_group: dict[str, Calibration]
    alpha: float
    delta: float
    unseen_groups: list[str] = field(default_factory=list)

    def threshold_for(self, group: str) -> float:
        """Unseen or uncertifiable groups get -inf: refuse rather than guess."""
        cal = self.per_group.get(group)
        return cal.threshold if cal is not None and cal.feasible else -np.inf

    def admits(self, score: float, group: str) -> bool:
        return bool(score <= self.threshold_for(group))

    @property
    def certified_groups(self) -> list[str]:
        return [g for g, c in self.per_group.items() if c.feasible]

    def summary(self) -> str:
        lines = [
            f"group-conditional risk <= {self.alpha:.1%} at {1 - self.delta:.0%} confidence "
            f"across {len(self.per_group)} groups (budget {self.delta / max(len(self.per_group), 1):.4f} each)"
        ]
        for group, cal in sorted(self.per_group.items()):
            if cal.feasible:
                lines.append(
                    f"  {group:<24} thr {cal.threshold:>8.4f}  cov {cal.coverage:>6.1%}  "
                    f"risk {cal.empirical_risk:>6.1%} (<= {cal.risk_ucb:.1%})  n={cal.n_calibration}"
                )
            else:
                lines.append(f"  {group:<24} REFUSE ALL (n={cal.n_calibration})")
        return "\n".join(lines)


def calibrate_by_group(
    scores,
    losses,
    groups,
    *,
    alpha: float,
    delta: float = 0.05,
    min_group_size: int = 50,
    **kwargs,
) -> GroupedCalibration:
    """Calibrate a separate threshold per group, Bonferroni-splitting delta.

    Splitting the budget is what makes the guarantee simultaneous: with each group
    tested at delta/G, the probability that *any* group's certificate is wrong
    stays under delta. Groups below `min_group_size` are not calibrated and refuse
    everything, because a threshold fitted to 12 points is a guess wearing a
    confidence interval.
    """
    scores = np.asarray(scores, dtype=float)
    losses = np.asarray(losses, dtype=float)
    groups = np.asarray(groups, dtype=object)
    if not scores.shape == losses.shape == groups.shape:
        raise ValueError("scores, losses and groups must align")

    index: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        index[str(g)].append(i)

    big = {g: idx for g, idx in index.items() if len(idx) >= min_group_size}
    small = sorted(g for g in index if g not in big)
    if not big:
        raise ValueError(
            f"no group reaches min_group_size={min_group_size}; "
            f"largest is {max(len(v) for v in index.values())}"
        )

    per_group_delta = delta / len(big)
    per_group = {
        g: calibrate(
            scores[idx], losses[idx], alpha=alpha, delta=per_group_delta, scorer=g, **kwargs
        )
        for g, idx in ((g, np.array(i)) for g, i in big.items())
    }
    return GroupedCalibration(
        per_group=per_group, alpha=alpha, delta=delta, unseen_groups=small
    )
