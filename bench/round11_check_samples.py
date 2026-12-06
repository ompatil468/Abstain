"""Round 11, before the connectors: how many times is a model without probabilities worth asking "is this right?".

A hosted model that returns only text cannot give the self-check's two log-probabilities. It can
be asked several times, and the share of "No" stands in for them. Each draw is a paid call on
every question, so the number is chosen here, on training questions only: the text-only score
(no activations, no log-probabilities) with each stored check replaced by m draws from its own
stored probabilities and the usual add-a-half estimate. Drawn, not asked: the distribution is the
one the model reported, which is what a sampled reply would follow. No fresh set is read.

    python -u bench/round11_check_samples.py   # -> artifacts/round11/check_samples.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "src")
import round7_cascade as b  # noqa: E402
import round10_proof as proof  # noqa: E402
from abstain import cli, entailment  # noqa: E402
from abstain.experiment import repeated_splits  # noqa: E402
from abstain.scorers.fused import Frozen, Fused  # noqa: E402

OUT = Path("artifacts/round11")
# (questions scored, questions the score is fitted on): both training stores, never a fresh one
PAIRS = {"squad_open": ["squad_open_train"], "trivia_enwiki_train": ["nq_enwiki_train"]}
NO_TEXT = {"activation_probe", "check_probe", "neg_mean_logprob", "predictive_entropy", "neg_sum_logprob",
           "min_token_logprob", "first_token_logprob"}
CHECKS = {"self_check", "self_check_plain"}
DRAWS = (0, 1, 3, 5)
PROMISES = (0.05, 0.10, 0.20)
SPLITS = 20


def drawn(pair, m, rng):
    """The [log yes, log no] an m-reply estimate gives, from a stored pair."""
    p_yes = math.exp(pair[0]) / (math.exp(pair[0]) + math.exp(pair[1]))
    yes = int(rng.binomial(m, p_yes))
    return [math.log(yes + 0.5), math.log(m - yes + 0.5)]


def with_draws(records, originals, m, seed):
    rng = np.random.default_rng(seed)
    for record, stored in zip(records, originals):
        record.meta["check"] = {kind: drawn(pair, m, rng) for kind, pair in stored.items()} if m else dict(stored)


def main() -> None:
    entailment.NLIEntailment = b.NoNewJudgements
    cli.ARTIFACTS = proof.OUT
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, training_names in PAIRS.items():
        evaluation, training = proof.load(proof.ARTIFACTS, [name]), proof.load(proof.ARTIFACTS, training_names)
        full, _ = b.fresh_pair(evaluation, training)
        y = np.array([r.loss for r in evaluation])
        stored_e, stored_t = [dict(r.meta["check"]) for r in evaluation], [dict(r.meta["check"]) for r in training]
        report[name] = {"questions": len(evaluation), "training": len(training), "wrong_if_all": float(y.mean()), "by_draws": {}}
        for m in DRAWS:
            with_draws(training, stored_t, m, 1)
            with_draws(evaluation, stored_e, m, 2)
            drop = NO_TEXT | (CHECKS if m == 0 else set())
            score = Fused([member for member in full.members if member.name not in drop], name="text_only")
            score.fit(training)
            frozen = Frozen(score)
            row = {"auroc": float(roc_auc_score(y, frozen.score_many(evaluation))), "calls_per_question": 11 + 2 * m,
                   "weights": score.weights}
            for alpha in PROMISES:
                o = repeated_splits(evaluation, [frozen], alpha=alpha, delta=0.05, n_splits=SPLITS, seed=0,
                                    method="fallback", probe_frac=0.0, cal_frac=0.60)[0]
                row[f"{alpha:.2f}"] = {"answered": o.expected_coverage, "wrong": o.mean_test_risk, "refuted": o.refuted_rate}
            report[name]["by_draws"][str(m)] = row
            print(name, f"m={m}", f"calls {row['calls_per_question']}", f"auroc {row['auroc']:.3f}",
                  {a: round(row[a]["answered"], 3) for a in ("0.05", "0.10", "0.20")}, flush=True)
    (OUT / "check_samples.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
