"""Round 7, part B: decide early. Every step artifacts/round7/PROTOCOL.md part B lists, once.

For each of the five evaluation sets of the earlier rounds, with the training stores its
registered score was fitted on:

1. the cut points of the cascade are chosen on the *training* questions only, from
   out-of-fold scores (five folds), by the rule the protocol fixes;
2. the cheap score and the full score are fitted on all the training questions;
3. full, cheap and cascade are certified and checked over the same 50 partitions
   (60% calibrating, fallback search, delta 0.05) at promises of 2, 3, 5, 10 and 20%.

CPU only. Every meaning comparison and passage check is read from the caches the
earlier rounds wrote (merged into artifacts/round7/); none is computed, and a missing
one stops the run instead of being quietly recomputed or left out.

    python bench/round7_cascade.py [set ...]  # writes artifacts/round7/cascade_<set>.json
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "src")
from abstain import cli, entailment  # noqa: E402
from abstain.eval.risk_coverage import coverage_at_risk  # noqa: E402
from abstain.experiment import repeated_splits  # noqa: E402
from abstain.scorers.cascade import CHEAP_SIGNALS, Cascade  # noqa: E402
from abstain.scorers.fused import Frozen, Fused  # noqa: E402

ARTIFACTS = Path("artifacts")
ROUND7 = ARTIFACTS / "round7"
SLUG = cli.DEFAULT_NLI.split("/")[-1].lower()
CACHE_DIRS = [ARTIFACTS, ARTIFACTS / "fresh", ARTIFACTS / "round4", ARTIFACTS / "round5", ARTIFACTS / "round6"]

# evaluation store -> the training stores its registered score was fitted on
PAIRS = {
    "squad_open_fresh": ["squad_open_train", "squad_open"],
    "sciq_open_fresh": ["sciq_open_train", "sciq_open"],
    "squad_lookup_fresh": ["squad_lookup_train"],
    "sciq_lookup_fresh": ["sciq_lookup_train"],
    "trivia_lookup_fresh": ["trivia_lookup_train"],
}
PROMISES = (0.02, 0.03, 0.05, 0.10, 0.20)
BAND_PROMISES = (0.02, 0.03, 0.05, 0.10)
FOLDS = 5
MAX_LOSS = 0.01  # the most coverage the band may cost on the training questions, at any promise
LOW_QUANTILES = np.round(np.arange(0.0, 0.61, 0.05), 2)
HIGH_QUANTILES = np.round(np.arange(0.40, 1.001, 0.05), 2)
EXPECTED_FULL = {"semantic_entropy", "self_check", "check_probe", "grounding", "activation_probe"}


class NoNewJudgements:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("round 7 reads cached judgements only: one is missing from artifacts/round7/")


def merge_caches() -> None:
    """One cluster cache and one grounding cache holding every earlier round's judgements."""
    clusters, grounding, judge = {}, {}, None
    for folder in CACHE_DIRS:
        path = folder / f"clusters.{SLUG}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("judge") == cli.DEFAULT_NLI and payload.get("strict", True):
                judge = payload["judge"]
                clusters.update(payload.get("labels", {}))
        path = folder / f"grounding.{SLUG}.json"
        if path.exists():
            grounding.update(json.loads(path.read_text(encoding="utf-8")))
    ROUND7.mkdir(parents=True, exist_ok=True)
    (ROUND7 / f"clusters.{SLUG}.json").write_text(
        json.dumps({"judge": judge, "strict": True, "labels": clusters}), encoding="utf-8")
    (ROUND7 / f"grounding.{SLUG}.json").write_text(json.dumps(grounding), encoding="utf-8")
    print(f"merged caches: {len(clusters):,} cluster labels, {len(grounding):,} passage checks", flush=True)


def load(names: list[str]):
    records, seen = [], set()
    for name in names:
        for record in cli._load_records(str(ARTIFACTS / f"{name}.jsonl")):
            if record.qid in seen:
                raise SystemExit(f"{name} repeats question {record.qid}")
            seen.add(record.qid)
            records.append(record)
    return records


def fresh_pair(evaluation, training):
    """An unfitted full fused score and its cheap twin (no member object shared)."""
    scorers = cli._build_scorers(evaluation, nli_model=cli.DEFAULT_NLI, skip_semantic=False,
                                 device="cpu", train_records=None)
    full = next(s for s in scorers if s.name == "fused")
    members = [copy.copy(m) if m.needs_fit else m for m in full.members if m.name in CHEAP_SIGNALS]
    cheap = Fused(members, name="fused_cheap")
    return full, cheap


def fitted(scorer, records):
    scorer.fit(records)
    return scorer


def check_members(full, cheap) -> None:
    used_full = set(full.weights)
    used_cheap = set(cheap.weights)
    if not EXPECTED_FULL <= used_full:
        raise SystemExit(f"the full score lost a signal: {sorted(EXPECTED_FULL - used_full)}")
    if not used_cheap <= CHEAP_SIGNALS or "activation_probe" not in used_cheap:
        raise SystemExit(f"the cheap score is not what it should be: {sorted(used_cheap)}")


def out_of_fold(training, evaluation):
    """Cheap and full scores for every training question, each from a fit that never saw it."""
    y = np.array([r.loss for r in training])
    cheap_oof, full_oof = np.full(len(training), np.nan), np.full(len(training), np.nan)
    for fold, (fit_idx, held_idx) in enumerate(
            StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(np.zeros(len(y)), y)):
        full, cheap = fresh_pair(evaluation, training)
        part = [training[i] for i in fit_idx]
        held = [training[i] for i in held_idx]
        fitted(full, part)
        fitted(cheap, part)
        check_members(full, cheap)
        full_oof[held_idx] = full.score_many(held)
        cheap_oof[held_idx] = cheap.score_many(held)
        print(f"  fold {fold + 1}/{FOLDS} done", flush=True)
    return cheap_oof, full_oof, y


def choose_band(cheap_oof, full_oof, y):
    """The cheapest band whose coverage loss on training questions is at most MAX_LOSS everywhere."""
    best = None
    reference = {a: coverage_at_risk(full_oof, y, a) for a in BAND_PROMISES}
    for lq in LOW_QUANTILES:
        for hq in HIGH_QUANTILES:
            low = -np.inf if lq == 0 else float(np.quantile(cheap_oof, lq))
            high = np.inf if hq >= 1 else float(np.quantile(cheap_oof, hq))
            if not low < high:
                continue
            inside = (cheap_oof > low) & (cheap_oof < high)
            composite = np.where(inside, full_oof, cheap_oof)
            loss = max(reference[a] - coverage_at_risk(composite, y, a) for a in BAND_PROMISES)
            if loss <= MAX_LOSS and (best is None or inside.mean() < best["refined"]):
                best = {"low_quantile": float(lq), "high_quantile": float(hq), "low": low, "high": high,
                        "refined": float(inside.mean()), "worst_loss": float(loss)}
    return best, reference


def run_one(name: str, training_names: list[str]) -> None:
    out = ROUND7 / f"cascade_{name}.json"
    if out.exists():
        print(f"{name}: already done, skipped", flush=True)
        return
    started = time.time()
    evaluation, training = load([name]), load(training_names)
    shared = {r.qid for r in evaluation} & {r.qid for r in training}
    if shared:
        raise SystemExit(f"{name}: {len(shared)} questions are also training questions")
    print(f"\n{name}: {len(evaluation):,} questions, trained on {len(training):,} ({' + '.join(training_names)})", flush=True)

    cheap_oof, full_oof, y = out_of_fold(training, evaluation)
    band, reference = choose_band(cheap_oof, full_oof, y)
    print(f"  band chosen on training questions: {band}", flush=True)

    full, cheap = fresh_pair(evaluation, training)
    fitted(full, training)
    fitted(cheap, training)
    check_members(full, cheap)
    full_f, cheap_f = Frozen(full), Frozen(cheap)
    cheap_f.name = "fused_cheap"
    scorers = [full_f, cheap_f]
    cascade = None
    if band is not None:
        cascade = Cascade(cheap_f, full_f, band["low"], band["high"])
        scorers.append(cascade)
        cascade.score_many(evaluation)
        print(f"  the cascade sends {cascade.refined / cascade.scored:.1%} of the evaluation questions on to the full score", flush=True)

    rows = {}
    for alpha in PROMISES:
        outcomes = repeated_splits(evaluation, scorers, alpha=alpha, delta=0.05, n_splits=50, seed=0,
                                   method="fallback", probe_frac=0.0, cal_frac=0.60)
        rows[f"{alpha:.2f}"] = {o.name: vars(o) for o in outcomes}
        print(f"  promise {alpha:.0%}: " + "; ".join(
            f"{o.name} answers {o.expected_coverage:.1%} at {o.mean_test_risk:.1%} wrong, "
            f"certified {o.certified_rate:.0%}, refuted {o.refuted_rate:.0%}" for o in outcomes), flush=True)

    report = {
        "evaluation": name, "training": training_names, "questions": len(evaluation),
        "training_questions": len(training), "error_rate": float(np.mean([r.loss for r in evaluation])),
        "band": band, "training_reference_coverage": reference,
        "refined_on_evaluation": (cascade.refined / cascade.scored) if cascade else None,
        "full_weights": full.weights, "cheap_weights": cheap.weights,
        "promises": rows, "minutes": (time.time() - started) / 60,
    }
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  written {out} ({report['minutes']:.0f} min)", flush=True)


def main() -> None:
    entailment.NLIEntailment = NoNewJudgements
    if not (ROUND7 / f"clusters.{SLUG}.json").exists():
        merge_caches()
    cli.ARTIFACTS = ROUND7
    chosen = sys.argv[1:] or list(PAIRS)  # names of evaluation sets, to run some first
    for name in chosen:
        run_one(name, PAIRS[name])


if __name__ == "__main__":
    main()
