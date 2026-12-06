"""Round 7, part C: early decisions that know the promise. PROTOCOL.md part C, once.

For each of part B's five evaluation sets: the same five-fold out-of-fold cheap and full
scores on the training questions (kept in artifacts/round7/oof_<set>.npz), then for each
promise its own early-decision cuts (`early_cuts`, 0.25% allowed on each side), then full,
cheap and guarded certified over the same 50 partitions as part B.

CPU only; cached judgements only, exactly as in part B.

    python bench/round7_guarded.py [set ...]   # -> artifacts/round7/guarded_<set>.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round7_cascade as b  # noqa: E402  (part B's loading, fitting and checks, unchanged)
from abstain import cli, entailment  # noqa: E402
from abstain.experiment import repeated_splits  # noqa: E402
from abstain.scorers.cascade import EarlyDecisions, early_cuts  # noqa: E402
from abstain.scorers.fused import Frozen  # noqa: E402

ALLOWED = 0.0025


def run_one(name: str, training_names: list[str]) -> None:
    out = b.ROUND7 / f"guarded_{name}.json"
    if out.exists():
        print(f"{name}: already done, skipped", flush=True)
        return
    started = time.time()
    evaluation, training = b.load([name]), b.load(training_names)
    print(f"\n{name}: {len(evaluation):,} questions, trained on {len(training):,}", flush=True)

    folds = b.ROUND7 / f"oof_{name}.npz"
    if folds.exists():
        saved = np.load(folds)
        cheap_oof, full_oof, y = saved["cheap"], saved["full"], saved["y"]
    else:
        cheap_oof, full_oof, y = b.out_of_fold(training, evaluation)
        np.savez(folds, cheap=cheap_oof, full=full_oof, y=y)

    full, cheap = b.fresh_pair(evaluation, training)
    b.fitted(full, training)
    b.fitted(cheap, training)
    b.check_members(full, cheap)
    full_f, cheap_f = Frozen(full), Frozen(cheap)

    rows, cuts = {}, {}
    for alpha in b.PROMISES:
        accept_at, reject_at = early_cuts(cheap_oof, full_oof, y, alpha, allowed=ALLOWED)
        guarded = EarlyDecisions(cheap_f, full_f, accept_at, reject_at)
        guarded.score_many(evaluation)
        refined = guarded.refined / guarded.scored
        cuts[f"{alpha:.2f}"] = {"accept_at": accept_at, "reject_at": reject_at,
                               "refined_on_evaluation": refined,
                               "refined_on_training": float(np.mean((cheap_oof > accept_at) & (cheap_oof < reject_at)))}
        outcomes = repeated_splits(evaluation, [full_f, cheap_f, guarded], alpha=alpha, delta=0.05, n_splits=50,
                                   seed=0, method="fallback", probe_frac=0.0, cal_frac=0.60)
        rows[f"{alpha:.2f}"] = {o.name: vars(o) for o in outcomes}
        print(f"  promise {alpha:.0%}: full score needed for {refined:.1%}; " + "; ".join(
            f"{o.name} answers {o.expected_coverage:.1%} at {o.mean_test_risk:.1%} wrong, "
            f"certified {o.certified_rate:.0%}, refuted {o.refuted_rate:.0%}" for o in outcomes), flush=True)

    report = {"evaluation": name, "training": training_names, "questions": len(evaluation),
              "allowed": ALLOWED, "cuts": cuts, "promises": rows, "minutes": (time.time() - started) / 60}
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  written {out} ({report['minutes']:.0f} min)", flush=True)


def main() -> None:
    entailment.NLIEntailment = b.NoNewJudgements
    if not (b.ROUND7 / f"clusters.{b.SLUG}.json").exists():
        b.merge_caches()
    cli.ARTIFACTS = b.ROUND7
    for name in sys.argv[1:] or list(b.PAIRS):
        run_one(name, b.PAIRS[name])


if __name__ == "__main__":
    main()
