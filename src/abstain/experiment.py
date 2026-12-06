"""The benchmark: fit, certify, and then check the certificate on held-out data.

Three disjoint splits, used for three different jobs:

  probe_train   fitting any scorer that learns. Only the activation probe uses it,
                but every scorer is denied it, so that the comparison is between
                scoring methods rather than between training-set sizes.
  calibration   choosing the threshold. Never scored for results.
  test          the only numbers reported.

The point of the test split is that a certificate derived from calibration data
makes a falsifiable prediction about it: test risk should sit below alpha. Checking
that is the difference between claiming a guarantee and demonstrating one.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import binom

from abstain.conformal.selective import Calibration, calibrate
from abstain.eval.correctness import grading_disagreement
from abstain.eval.risk_coverage import (
    ScoreReport,
    coverage_at_risk,
    evaluate_score,
)
from abstain.records import QueryRecord
from abstain.scorers.base import Scorer

__all__ = [
    "Splits",
    "make_splits",
    "ScorerOutcome",
    "ExperimentResult",
    "run_experiment",
    "RepeatedOutcome",
    "repeated_splits",
    "blocked_and_kept",
    "alpha_sweep",
    "excess_risk_p_value",
    "verdict",
]


def excess_risk_p_value(errors: int, answered: int, alpha: float) -> float:
    """How surprising this many held-out errors would be if true risk were alpha.

    Held-out risk landing above the target is not, by itself, evidence that a
    certificate was wrong: a test set of a hundred-odd answered questions scatters
    by a couple of points around the truth. This is the one-sided binomial test of
    "true risk <= alpha" -- the probability of seeing at least this many errors if
    the certificate were exactly tight. A small value is a refutation; a large one
    is noise.
    """
    if answered <= 0:
        return float("nan")
    return float(binom.sf(errors - 1, answered, alpha))


def verdict(errors: int, answered: int, alpha: float, level: float = 0.05) -> str:
    """Three-way reading of a held-out check: held, within noise, or refuted."""
    if answered <= 0:
        return "nothing answered"
    if errors / answered <= alpha:
        return "held"
    if excess_risk_p_value(errors, answered, alpha) >= level:
        return "above target, within noise"
    return "REFUTED"


@dataclass
class Splits:
    probe_train: list[QueryRecord]
    calibration: list[QueryRecord]
    test: list[QueryRecord]

    def sizes(self) -> dict[str, int]:
        return {
            "probe_train": len(self.probe_train),
            "calibration": len(self.calibration),
            "test": len(self.test),
        }


def make_splits(
    records: list[QueryRecord],
    *,
    probe_frac: float = 0.20,
    cal_frac: float = 0.50,
    seed: int = 0,
) -> Splits:
    """Partition records at random into probe / calibration / test.

    Random rather than by position: records were written in dataset order, and
    SQuAD groups its questions by source article, so a positional split would put
    whole topics on one side and quietly break exchangeability.

    `probe_frac=0` is for scorers that were fitted on separate training questions:
    nothing here needs to learn, so every record goes to calibration or test.

    Half the data goes to calibration by default because that is where it buys
    the most: the confidence bound tightens with the number of answered
    calibration points, and that bound -- not the scorer -- is usually what limits
    coverage at a strict risk target.
    """
    if probe_frac < 0 or cal_frac <= 0 or not probe_frac + cal_frac < 1:
        raise ValueError(f"probe_frac + cal_frac must be in (0, 1), got {probe_frac + cal_frac}")
    graded = [r for r in records if r.correct is not None]
    if len(graded) != len(records):
        raise ValueError(f"{len(records) - len(graded)} records are ungraded")

    order = np.random.default_rng(seed).permutation(len(graded))
    n_probe = int(len(graded) * probe_frac)
    n_cal = int(len(graded) * cal_frac)
    pick = lambda idx: [graded[i] for i in idx]  # noqa: E731
    return Splits(
        probe_train=pick(order[:n_probe]),
        calibration=pick(order[n_probe : n_probe + n_cal]),
        test=pick(order[n_probe + n_cal :]),
    )


@dataclass
class ScorerOutcome:
    """One scorer's discrimination, its certificate, and whether it held up."""

    name: str
    report: ScoreReport
    calibration: Calibration
    test_coverage: float
    test_risk: float
    test_answered: int
    test_errors: int
    oracle_coverage: float
    guarantee_held: bool | None
    error: str = ""

    @property
    def certified(self) -> bool:
        return self.calibration.feasible

    def row(self) -> str:
        if self.error:
            return f"{self.name:<30} unavailable: {self.error[:90]}"
        if not self.certified:
            return (
                f"{self.name:<30} auroc {self.report.auroc:.3f}  "
                f"not certifiable on this split"
            )
        reading = verdict(self.test_errors, self.test_answered, self.calibration.alpha)
        return (
            f"{self.name:<30} auroc {self.report.auroc:.3f}  "
            f"cov {self.test_coverage:6.1%}  risk {self.test_risk:5.1%} "
            f"({self.test_errors}/{self.test_answered})  [{reading}]"
        )


@dataclass
class ExperimentResult:
    dataset: str
    alpha: float
    delta: float
    n_records: int
    split_sizes: dict[str, int]
    base_error: float
    grading: dict[str, float]
    outcomes: list[ScorerOutcome] = field(default_factory=list)

    def best(self) -> ScorerOutcome | None:
        usable = [o for o in self.outcomes if o.certified and not o.error]
        return max(usable, key=lambda o: o.test_coverage) if usable else None

    def summary(self) -> str:
        lines = [
            f"{self.dataset}: {self.n_records} records, base error "
            f"{self.base_error:.1%} (so {1 - self.base_error:.1%} accuracy unguarded)",
            f"  splits {self.split_sizes}  target risk <= {self.alpha:.0%} at "
            f"{1 - self.delta:.0%} confidence",
            f"  grading spread: exact match {self.grading['accuracy_exact_match']:.1%}, "
            f"+containment {self.grading['accuracy_with_containment']:.1%}, "
            f"default grader {self.grading['accuracy_default_grader']:.1%}",
            "",
        ]
        lines += ["  " + o.row() for o in self.outcomes]
        best = self.best()
        if best:
            lines += [
                "",
                f"  best: {best.name} answers {best.test_coverage:.1%} of held-out "
                f"questions at {best.test_risk:.1%} error "
                f"(vs {self.base_error:.1%} if it answered everything)",
            ]
        else:
            lines += ["", f"  no scorer could certify {self.alpha:.0%} risk on this split"]
        return "\n".join(lines)

    def to_json(self) -> dict:
        return {
            "dataset": self.dataset,
            "alpha": self.alpha,
            "delta": self.delta,
            "n_records": self.n_records,
            "split_sizes": self.split_sizes,
            "base_error": self.base_error,
            "grading": self.grading,
            "outcomes": [
                {
                    "name": o.name,
                    "error": o.error,
                    "auroc": o.report.auroc,
                    "aurc": o.report.aurc,
                    "aurc_normalized": o.report.aurc_normalized,
                    "risk_at_50": o.report.risk_at_50,
                    "risk_at_25": o.report.risk_at_25,
                    "certified": o.certified,
                    "threshold": o.calibration.threshold,
                    "cal_coverage": o.calibration.coverage,
                    "cal_risk": o.calibration.empirical_risk,
                    "risk_ucb": o.calibration.risk_ucb,
                    "test_coverage": o.test_coverage,
                    "test_risk": o.test_risk,
                    "test_answered": o.test_answered,
                    "test_errors": o.test_errors,
                    "oracle_coverage": o.oracle_coverage,
                    "guarantee_held": o.guarantee_held,
                }
                for o in self.outcomes
            ],
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")


def run_experiment(
    records: list[QueryRecord],
    scorers: list[Scorer],
    *,
    alpha: float,
    delta: float = 0.05,
    seed: int = 0,
    dataset: str = "",
    splits: Splits | None = None,
    verbose: bool = True,
    method: str = "fixed_sequence",
) -> ExperimentResult:
    splits = splits or make_splits(records, seed=seed)
    losses_test = np.array([r.loss for r in splits.test])
    result = ExperimentResult(
        dataset=dataset or (records[0].dataset if records else "unknown"),
        alpha=alpha,
        delta=delta,
        n_records=len(records),
        split_sizes=splits.sizes(),
        base_error=float(losses_test.mean()),
        grading=grading_disagreement(records),
    )

    for scorer in scorers:
        try:
            if scorer.needs_fit:
                scorer.fit(splits.probe_train)
            cal_scores = scorer.score_many(splits.calibration)
            test_scores = scorer.score_many(splits.test)
            if not np.all(np.isfinite(cal_scores)) or not np.all(np.isfinite(test_scores)):
                raise ValueError(
                    "scorer produced non-finite values "
                    f"({int((~np.isfinite(cal_scores)).sum())} cal, "
                    f"{int((~np.isfinite(test_scores)).sum())} test); "
                    "the backend probably withheld logprobs"
                )

            cal = calibrate(
                cal_scores,
                [r.loss for r in splits.calibration],
                alpha=alpha,
                delta=delta,
                scorer=scorer.name,
                method=method,
            )
            admitted = test_scores <= cal.threshold
            n_answered = int(admitted.sum())
            n_errors = int(losses_test[admitted].sum()) if n_answered else 0
            test_risk = n_errors / n_answered if n_answered else float("nan")

            result.outcomes.append(
                ScorerOutcome(
                    name=scorer.name,
                    report=evaluate_score(test_scores, losses_test, scorer.name),
                    calibration=cal,
                    test_coverage=n_answered / len(splits.test),
                    test_risk=test_risk,
                    test_answered=n_answered,
                    test_errors=n_errors,
                    oracle_coverage=coverage_at_risk(test_scores, losses_test, alpha),
                    guarantee_held=(test_risk <= alpha) if n_answered else None,
                )
            )
        except Exception as exc:  # noqa: BLE001 - a missing capability is a result, not a crash
            empty = evaluate_score([0.0, 1.0], [0.0, 1.0], scorer.name)
            result.outcomes.append(
                ScorerOutcome(
                    name=scorer.name,
                    report=empty,
                    calibration=calibrate([0.0, 1.0], [0.0, 1.0], alpha=alpha, delta=delta),
                    test_coverage=0.0,
                    test_risk=float("nan"),
                    test_answered=0,
                    test_errors=0,
                    oracle_coverage=0.0,
                    guarantee_held=None,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
        if verbose:
            print("  " + result.outcomes[-1].row(), flush=True)

    result.outcomes.sort(key=lambda o: (-o.test_coverage, o.name))
    return result


def blocked_and_kept(admitted, losses) -> tuple[float, float]:
    """(share of wrong answers refused, share of right answers still given).

    The two sides of one decision, and neither means much alone: refusing
    everything blocks every wrong answer. NaN where there is nothing to count.
    """
    admitted = np.asarray(admitted, dtype=bool)
    wrong = np.asarray(losses, dtype=float) == 1.0
    blocked = float((wrong & ~admitted).sum() / wrong.sum()) if wrong.any() else float("nan")
    kept = float((~wrong & admitted).sum() / (~wrong).sum()) if (~wrong).any() else float("nan")
    return blocked, kept


@dataclass
class RepeatedOutcome:
    """One scorer's behaviour averaged over many random partitions of the data."""

    name: str
    n_splits: int
    certified_rate: float
    mean_coverage: float
    mean_test_risk: float
    held_rate: float
    worst_test_risk: float
    mean_auroc: float
    expected_coverage: float = 0.0
    refuted_rate: float = float("nan")
    # Of the held-out questions the model gets wrong, the share refused; of those it
    # gets right, the share still answered. Over every split: one with no
    # certificate refuses everything, so it blocks all and keeps none.
    wrong_blocked: float = float("nan")
    right_kept: float = float("nan")

    def row(self) -> str:
        if self.certified_rate == 0:
            return (
                f"{self.name:<30} auroc {self.mean_auroc:.3f}  never certifiable "
                f"in {self.n_splits} splits"
            )
        return (
            f"{self.name:<30} auroc {self.mean_auroc:.3f}  certified {self.certified_rate:4.0%}  "
            f"answers {self.expected_coverage:5.1%} (or {self.mean_coverage:5.1%} when certified)  "
            f"risk {self.mean_test_risk:4.1%}, worst {self.worst_test_risk:4.1%}  "
            f"refuted in {self.refuted_rate:3.0%} of splits  "
            f"blocks {self.wrong_blocked:4.0%} of wrong answers, keeps {self.right_kept:4.0%} of right ones"
        )


def repeated_splits(
    records: list[QueryRecord],
    scorers: list[Scorer],
    *,
    alpha: float,
    delta: float = 0.05,
    n_splits: int = 50,
    seed: int = 0,
    method: str = "fixed_sequence",
    probe_frac: float = 0.20,
    cal_frac: float = 0.50,
) -> list[RepeatedOutcome]:
    """Re-run the certify-then-check experiment over many random partitions.

    A single split answers "did the certificate hold this time", and with a few
    hundred test questions that is one noisy draw. The guarantee is a statement
    about the calibration draw, so the direct way to examine it is to redraw:
    recalibrate on each partition and count how often held-out risk stays under
    the target.

    Two readings of the result need care. Empirical test risk scatters around the
    true risk, so it lands above alpha in a fair share of splits without the
    guarantee having failed; `refuted_rate` counts only the splits where held-out
    data is statistically incompatible with true risk <= alpha, which is the event
    the guarantee actually bounds. And the splits reuse the same questions, so they
    are not independent trials; this measures sensitivity to the partition, not a
    fresh sample of the world.

    Scores are computed once per scorer and reused across splits, except for
    scorers that learn, which are refitted on each split's own training portion.
    """
    by_qid = {r.qid: i for i, r in enumerate(records)}
    losses = np.array([r.loss for r in records])
    fixed = {
        s.name: s.score_many(records) for s in scorers if not s.needs_fit
    }

    stats: dict[str, dict[str, list]] = {
        s.name: {
            "cov": [], "allcov": [], "risk": [], "held": [], "refuted": [],
            "auroc": [], "certified": [], "blocked": [], "kept": [],
        }
        for s in scorers
    }
    for k in range(n_splits):
        splits = make_splits(records, seed=seed + k, probe_frac=probe_frac, cal_frac=cal_frac)
        cal_idx = np.array([by_qid[r.qid] for r in splits.calibration])
        test_idx = np.array([by_qid[r.qid] for r in splits.test])
        for scorer in scorers:
            bucket = stats[scorer.name]
            try:
                if scorer.needs_fit:
                    scorer.fit(splits.probe_train)
                    cal_scores = scorer.score_many(splits.calibration)
                    test_scores = scorer.score_many(splits.test)
                else:
                    cal_scores = fixed[scorer.name][cal_idx]
                    test_scores = fixed[scorer.name][test_idx]
                if not (np.all(np.isfinite(cal_scores)) and np.all(np.isfinite(test_scores))):
                    continue
            except Exception:  # noqa: BLE001 - an unavailable scorer is skipped, not fatal
                continue

            bucket["auroc"].append(evaluate_score(test_scores, losses[test_idx]).auroc)
            cal = calibrate(cal_scores, losses[cal_idx], alpha=alpha, delta=delta, method=method)
            bucket["certified"].append(cal.feasible)
            admitted = test_scores <= cal.threshold if cal.feasible else np.zeros(len(test_idx), bool)
            blocked, kept = blocked_and_kept(admitted, losses[test_idx])
            bucket["blocked"].append(blocked)
            bucket["kept"].append(kept)
            if not cal.feasible:
                bucket["allcov"].append(0.0)
                continue
            bucket["cov"].append(float(admitted.mean()))
            bucket["allcov"].append(float(admitted.mean()))
            if admitted.any():
                answered = int(admitted.sum())
                errors = int(losses[test_idx][admitted].sum())
                bucket["risk"].append(errors / answered)
                bucket["held"].append(errors / answered <= alpha)
                bucket["refuted"].append(verdict(errors, answered, alpha) == "REFUTED")

    out = []
    for scorer in scorers:
        b = stats[scorer.name]
        if not b["certified"]:
            continue
        out.append(
            RepeatedOutcome(
                name=scorer.name,
                n_splits=len(b["certified"]),
                certified_rate=float(np.mean(b["certified"])),
                mean_coverage=float(np.mean(b["cov"])) if b["cov"] else 0.0,
                mean_test_risk=float(np.mean(b["risk"])) if b["risk"] else float("nan"),
                held_rate=float(np.mean(b["held"])) if b["held"] else float("nan"),
                worst_test_risk=float(np.max(b["risk"])) if b["risk"] else float("nan"),
                mean_auroc=float(np.nanmean(b["auroc"])) if b["auroc"] else float("nan"),
                expected_coverage=float(np.mean(b["allcov"])) if b["allcov"] else 0.0,
                # over every split, not just the certified ones: the guarantee bounds
                # how often a calibration draw yields a wrong certificate
                refuted_rate=float(np.sum(b["refuted"]) / len(b["certified"])),
                wrong_blocked=float(np.nanmean(b["blocked"])),
                right_kept=float(np.nanmean(b["kept"])),
            )
        )
    # rank by expected yield: how much gets answered, counting uncertified splits as zero
    out.sort(key=lambda o: -o.expected_coverage)
    return out


def alpha_sweep(
    records: list[QueryRecord],
    scorer: Scorer,
    *,
    alphas=(0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20),
    delta: float = 0.05,
    n_splits: int = 50,
    seed: int = 0,
    method: str = "fixed_sequence",
    probe_frac: float = 0.20,
    cal_frac: float = 0.50,
) -> list[dict]:
    """Certified coverage against the risk target, beside the in-sample ceiling.

    For each target, the threshold is certified on the calibration split and
    applied to the test split, averaged over random partitions. A partition where
    nothing could be certified counts as zero coverage, because that is what the
    system would actually deliver. The ceiling is the most that could have been
    answered on the same test questions under that risk with hindsight -- the gap
    between the two is the price of promising rather than reporting.
    """
    by_qid = {r.qid: i for i, r in enumerate(records)}
    losses = np.array([r.loss for r in records])
    fixed = None if scorer.needs_fit else scorer.score_many(records)

    rows = {
        a: {"cov": [], "risk": [], "ceiling": [], "certified": [], "blocked": [], "kept": []}
        for a in alphas
    }
    for k in range(n_splits):
        splits = make_splits(records, seed=seed + k, probe_frac=probe_frac, cal_frac=cal_frac)
        cal_idx = np.array([by_qid[r.qid] for r in splits.calibration])
        test_idx = np.array([by_qid[r.qid] for r in splits.test])
        if fixed is None:
            scorer.fit(splits.probe_train)
            cal_scores = scorer.score_many(splits.calibration)
            test_scores = scorer.score_many(splits.test)
        else:
            cal_scores, test_scores = fixed[cal_idx], fixed[test_idx]
        test_losses = losses[test_idx]
        for alpha in alphas:
            cal = calibrate(cal_scores, losses[cal_idx], alpha=alpha, delta=delta, method=method)
            admitted = test_scores <= cal.threshold
            row = rows[alpha]
            row["certified"].append(cal.feasible)
            row["cov"].append(float(admitted.mean()))
            row["ceiling"].append(coverage_at_risk(test_scores, test_losses, alpha))
            blocked, kept = blocked_and_kept(admitted, test_losses)
            row["blocked"].append(blocked)
            row["kept"].append(kept)
            if admitted.any():
                row["risk"].append(float(test_losses[admitted].mean()))

    return [
        {
            "alpha": float(alpha),
            "certified_rate": float(np.mean(row["certified"])),
            "certified_coverage": float(np.mean(row["cov"])),
            "test_risk": float(np.mean(row["risk"])) if row["risk"] else float("nan"),
            "oracle_coverage": float(np.mean(row["ceiling"])),
            "wrong_blocked": float(np.nanmean(row["blocked"])),
            "right_kept": float(np.nanmean(row["kept"])),
        }
        for alpha, row in rows.items()
    ]
