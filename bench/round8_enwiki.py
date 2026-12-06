"""Round 8, part E: what a library nobody prepared costs the certificate. PROTOCOL.md part E, once.

For each kind of looked-up question, two training stores of the same questions: the passage looked
up in the library built for them (`*_lookup_train`, rounds 5 and 6) and in all of English Wikipedia
(`*_enwiki_train`, generated for this part). On each, the registered fused score five-fold out of fold
(round 7's folds: stratified, shuffled, seed 0), and from those scores: the error rate if everything
were answered, the area under the ROC curve, and over 50 partitions (60% calibrating, 40% shown) the
share answered and how often the promise was refuted, at promises of 2, 3, 5, 10 and 20%.

Out-of-fold scores make the partitions an estimate of the cost, not a certificate: each score comes
from a fit that never saw its question, but saw other questions of the same shown part. Both
libraries are treated exactly alike, so the difference between them is what is measured. On the
prepared libraries the fused score must reproduce round 7's out-of-fold scores, as a check.

The meaning comparison and the passage check judge the new stores' pairs on the processor and keep
them in round 8's judgement caches, which start as a copy of round 7's (every earlier judgement).

    python bench/round8_enwiki.py   # -> artifacts/round8/enwiki.json
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "src")
import round7_cascade as b  # noqa: E402  (round 7's loading and score, unchanged)
from abstain import cli  # noqa: E402
from abstain.experiment import repeated_splits  # noqa: E402
from abstain.scorers.base import Scorer  # noqa: E402

OUT = Path("artifacts/round8")
PROMISES = (0.02, 0.03, 0.05, 0.10, 0.20)
KINDS = {  # kind -> (prepared store, Wikipedia store, the evaluation set whose round-7 folds it was)
    "squad": ("squad_lookup_train", "squad_enwiki_train", "squad_lookup_fresh"),
    "sciq": ("sciq_lookup_train", "sciq_enwiki_train", "sciq_lookup_fresh"),
    "trivia": ("trivia_lookup_train", "trivia_enwiki_train", "trivia_lookup_fresh"),
}


class ByQuestion(Scorer):
    """Scores already computed, looked up by question."""

    def __init__(self, scores: dict[str, float], name: str):
        self.scores, self.name = scores, name

    def score(self, record) -> float:
        return self.scores[record.qid]


def out_of_fold(records):
    y = np.array([r.loss for r in records])
    scores = np.full(len(y), np.nan)
    weights = []
    for fold, (fit_idx, held_idx) in enumerate(
            StratifiedKFold(b.FOLDS, shuffle=True, random_state=0).split(np.zeros(len(y)), y)):
        full, _ = b.fresh_pair(records, records)
        full.fit([records[i] for i in fit_idx])
        scores[held_idx] = full.score_many([records[i] for i in held_idx])
        weights.append(sorted(full.weights))
        print(f"  fold {fold + 1}/{b.FOLDS} done", flush=True)
    return scores, y, weights


def measure(store: str, evaluation: str | None):
    began = time.time()
    records = b.load([store])
    scores, y, weights = out_of_fold(records)
    if evaluation is not None:
        saved = np.load(b.ROUND7 / f"oof_{evaluation}.npz")
        if not np.allclose(scores, saved["full"], atol=1e-9) or not np.array_equal(y, saved["y"]):
            raise SystemExit(f"{store}: the fused score does not reproduce round 7's out-of-fold scores")
    lookups = [r.meta["lookup"] for r in records]
    scorer = ByQuestion({r.qid: float(s) for r, s in zip(records, scores)}, "fused_oof")
    promises = {}
    for alpha in PROMISES:
        (outcome,) = repeated_splits(records, [scorer], alpha=alpha, delta=0.05, n_splits=50, seed=0,
                                     method="fallback", probe_frac=0.0, cal_frac=0.60)
        promises[f"{alpha:.2f}"] = {"answered": outcome.expected_coverage, "wrong_when_answered": outcome.mean_test_risk,
                                    "certified": outcome.certified_rate, "refuted": outcome.refuted_rate}
    row = {"questions": len(y), "wrong_if_all": float(y.mean()), "auroc": float(roc_auc_score(y, scores)),
           "has_answer": float(np.mean([bool(f["has_answer"]) for f in lookups])),
           "own_first": (float(np.mean([bool(f["hit"]) for f in lookups])) if lookups[0].get("hit") is not None else None),
           "signals_used_by_fold": weights, "promises": promises, "minutes": (time.time() - began) / 60}
    print(store, json.dumps({k: v for k, v in row.items() if k != "signals_used_by_fold"}, indent=1), flush=True)
    return row


def caches() -> None:
    """Round 7's merged judgement caches, copied once into round 8's folder, where this part adds its own."""
    for kind in ("clusters", "grounding"):
        target = OUT / f"{kind}.{b.SLUG}.json"
        if not target.exists():
            shutil.copyfile(b.ROUND7 / f"{kind}.{b.SLUG}.json", target)
    cli.ARTIFACTS = OUT


def main() -> None:
    caches()
    report = {}
    for kind, (prepared, wiki, evaluation) in KINDS.items():
        report[kind] = {"prepared": measure(prepared, evaluation), "wikipedia": measure(wiki, None)}
        p, w = report[kind]["prepared"], report[kind]["wikipedia"]
        report[kind]["change"] = {
            "wrong_if_all": w["wrong_if_all"] - p["wrong_if_all"], "auroc": w["auroc"] - p["auroc"],
            "answered": {a: w["promises"][a]["answered"] - p["promises"][a]["answered"] for a in p["promises"]},
        }
        print(kind, "change:", json.dumps(report[kind]["change"]), flush=True)
    (OUT / "enwiki.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
