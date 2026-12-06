"""Which threshold search to ship, decided on training-split questions only.

    python bench/choose_method.py --store artifacts/squad_open_train.jsonl

The four searches in `abstain.conformal.selective` are all valid; they differ in
how much they manage to certify. Picking the one that looks best on the evaluation
questions and then reporting its numbers on those same questions would be choosing
with hindsight, so the choice is made here, on questions the reported results never
touch, and the rule is fixed before looking:

    the search with the highest coverage averaged over the risk targets, among
    those whose certificates were refuted on held-out data in no more than a
    delta share of splits.

Every training question gets a fused score from a model that did not see it (five
folds), then the questions are split at random into calibration and test many
times, exactly as the evaluation does.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from analyze_all import Tee

from abstain.cli import _build_scorers, _load_records
from abstain.conformal.selective import calibrate
from abstain.eval.risk_coverage import evaluate_score
from abstain.experiment import verdict

METHODS = ("fixed_sequence", "multi_start", "fallback", "bonferroni")


def out_of_fold_scores(records, fused, *, folds: int, seed: int) -> np.ndarray:
    losses = np.array([r.loss for r in records])
    scores = np.full(len(records), np.nan)
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for number, (train, held) in enumerate(splitter.split(losses, losses), start=1):
        # refitted in place rather than copied: a copy would take its own empty
        # entailment caches along and judge every answer again in every fold
        fused.fit([records[i] for i in train])
        scores[held] = fused.score_many([records[i] for i in held])
        print(f"  fold {number}/{folds} scored", flush=True)
    return scores


def compare(scores, losses, *, alphas, delta, n_splits, cal_frac, seed) -> list[dict]:
    rows = []
    n = len(scores)
    n_cal = int(n * cal_frac)
    for alpha in alphas:
        for method in METHODS:
            coverage, risks, certified, refuted = [], [], 0, 0
            for k in range(n_splits):
                order = np.random.default_rng(seed + k).permutation(n)
                cal, test = order[:n_cal], order[n_cal:]
                result = calibrate(scores[cal], losses[cal], alpha=alpha, delta=delta, method=method)
                admitted = scores[test] <= result.threshold
                coverage.append(float(admitted.mean()))
                certified += result.feasible
                if admitted.any():
                    errors, answered = int(losses[test][admitted].sum()), int(admitted.sum())
                    risks.append(errors / answered)
                    refuted += verdict(errors, answered, alpha) == "REFUTED"
            rows.append({
                "alpha": alpha, "method": method,
                "certified_rate": certified / n_splits,
                "coverage": float(np.mean(coverage)),
                "test_risk": float(np.mean(risks)) if risks else float("nan"),
                "refuted_rate": refuted / n_splits,
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--store", default="artifacts/squad_open_train.jsonl")
    parser.add_argument("--alphas", default="0.03,0.05,0.075,0.10")
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--splits", type=int, default=50)
    parser.add_argument("--cal-frac", type=float, default=0.60)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nli-model", default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    parser.add_argument("--no-semantic", action="store_true", help="leave out the entailment signals")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="artifacts/method_choice.json")
    args = parser.parse_args()

    # everything printed is kept beside the result, as analyze_all.py does
    with Path(args.out).with_suffix(".log").open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)):
            choose(args)


def choose(args: argparse.Namespace) -> None:
    records = _load_records(args.store)
    scorers = _build_scorers(
        records, nli_model=args.nli_model, skip_semantic=args.no_semantic, device=args.device
    )
    fused = next(s for s in scorers if s.name == "fused")
    losses = np.array([r.loss for r in records])
    print(f"{Path(args.store).stem}: {len(records)} training questions, {losses.mean():.1%} answered wrong")
    scores = out_of_fold_scores(records, fused, folds=args.folds, seed=args.seed)
    quality = evaluate_score(scores, losses, "fused")
    print(f"out-of-fold fused score: AUROC {quality.auroc:.3f}, {quality.risk_at_50:.1%} wrong among the more confident half")

    alphas = tuple(float(a) for a in args.alphas.split(","))
    rows = compare(
        scores, losses, alphas=alphas, delta=args.delta, n_splits=args.splits,
        cal_frac=args.cal_frac, seed=args.seed,
    )
    print(f"\n{args.splits} random splits, {int(len(records) * args.cal_frac)} calibration questions each")
    print(f"  {'target':>7}  {'search':<15} {'certified':>9} {'coverage':>9} {'test risk':>10} {'refuted':>8}")
    for row in rows:
        risk = f"{row['test_risk']:.1%}" if row["test_risk"] == row["test_risk"] else "-"
        print(
            f"  {row['alpha']:>7.1%}  {row['method']:<15} {row['certified_rate']:>9.0%} "
            f"{row['coverage']:>9.1%} {risk:>10} {row['refuted_rate']:>8.0%}"
        )

    summary = {}
    for method in METHODS:
        mine = [r for r in rows if r["method"] == method]
        summary[method] = {
            "mean_coverage": float(np.mean([r["coverage"] for r in mine])),
            "worst_refuted_rate": float(max(r["refuted_rate"] for r in mine)),
        }
    eligible = {m: s for m, s in summary.items() if s["worst_refuted_rate"] <= args.delta}
    chosen = max(eligible or summary, key=lambda m: summary[m]["mean_coverage"])
    print("\nmean coverage over the targets:")
    for method, s in sorted(summary.items(), key=lambda kv: -kv[1]["mean_coverage"]):
        note = "" if method in eligible else "  (refuted too often)"
        print(f"  {method:<15} {s['mean_coverage']:.1%}  worst refuted rate {s['worst_refuted_rate']:.0%}{note}")
    print(f"\nchosen: {chosen}")

    Path(args.out).write_text(
        json.dumps(
            {
                "store": args.store, "n": len(records), "base_error": float(losses.mean()),
                "delta": args.delta, "splits": args.splits, "cal_frac": args.cal_frac,
                "semantic_signals": not args.no_semantic,
                "fused_auroc": quality.auroc, "fused_risk_at_50": quality.risk_at_50,
                "rule": "highest mean coverage among searches refuted in at most delta of splits",
                "rows": rows, "summary": summary, "chosen": chosen,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
