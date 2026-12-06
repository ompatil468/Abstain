"""Round 10 (week 4): the proof. Every step artifacts/round10/PROTOCOL.md lists, once.

For each fresh set, the registered fused score and round 7's cheap twin are fitted on the
training questions the protocol names and frozen; on the fresh questions: the error rate if
everything were answered, the area under the ROC curve, and over 50 partitions (60% calibrating,
fallback search, delta 0.05) at promises of 2, 3, 5, 10 and 20%, the share answered, the share
wrong among the shown answers, how often a certificate exists and how often the promise is
refuted. Then the certificate the README opens with, and its 3% twin, applied unchanged to the
fresh SQuAD questions; and round 7's hypothesis H1.

Which model's stores are read is decided by round 9's verdict (artifacts/round9/pilot.json).
The meaning comparison and the passage check judge new pairs on the processor and keep them in
round 10's caches, which start as a copy of round 8's.

    python bench/round10_proof.py            # -> artifacts/round10/proof_<set>.json, check_*.json, proof.json
    python bench/round10_proof.py --dry-run  # the same code on retired stores, 5 partitions, into the scratch folder given
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "src")
import round7_cascade as b  # noqa: E402  (round 7's score and its cheap twin, unchanged)
from abstain import cli  # noqa: E402
from abstain.experiment import repeated_splits  # noqa: E402
from abstain.scorers.fused import Frozen  # noqa: E402

ARTIFACTS = Path("artifacts")
OUT = ARTIFACTS / "round10"
PROMISES = (0.02, 0.03, 0.05, 0.10, 0.20)
H1_PROMISES, H1_MAX_LOSS = (0.10, 0.20), 0.01
SPLITS, MAX_REFUTED = 50, 5  # broken if refuted in more than 5 partitions of 50 at any promise
LOOKED_UP = ["nq_enwiki_train", "trivia_enwiki_train"]
# fresh set -> (the questions its score is fitted on, how many it must hold)
SETS = {
    "squad_open_fresh3": (["squad_open_train", "squad_open"], 3000),
    "nq_enwiki_fresh": (LOOKED_UP, 3610),
    "trivia_enwiki_fresh": (LOOKED_UP, 2500),
}
# the secondary score: never used for a headline
SECONDARY = {"nq_enwiki_fresh": ["trivia_enwiki_train"]}
CERTIFICATES = [ARTIFACTS / "fresh" / "squad_open_fresh.calib.json", ARTIFACTS / "fresh" / "squad_open_fresh_3pct.calib.json"]
CHECKED = "squad_open_fresh3"
# the dry run: the same steps on stores every earlier round retired, to test the code
DRY = {
    "squad_explain_fresh": (["squad_open_train", "squad_open"], None),
    "trivia_lookup_fresh": (["trivia_enwiki_train"], None),
}
DRY_SECONDARY = {"trivia_lookup_fresh": ["trivia_lookup_train"]}
DRY_CHECKED = "squad_explain_fresh"


def normalized(question: str) -> str:
    return " ".join(question.lower().split())


def load(folder: Path, names: list[str]):
    records, seen = [], set()
    for name in names:
        for record in cli._load_records(str(folder / f"{name}.jsonl")):
            if record.qid in seen:
                raise SystemExit(f"{name} repeats question {record.qid}")
            seen.add(record.qid)
            records.append(record)
    return records


def stores_folder() -> tuple[Path, str]:
    verdict_path = ARTIFACTS / "round9" / "pilot.json"
    if not verdict_path.exists():
        raise SystemExit("round 9 has not decided which model answers this round (no artifacts/round9/pilot.json)")
    if json.loads(verdict_path.read_text(encoding="utf-8"))["verdict"]["qualifies"]:
        return OUT / "3b", "models/Qwen2.5-3B-Instruct"
    return ARTIFACTS, "models/Qwen2.5-1.5B-Instruct"


def frozen_pair(evaluation, training):
    full, cheap = b.fresh_pair(evaluation, training)
    full.fit(training)
    cheap.fit(training)
    b.check_members(full, cheap)
    full_f, cheap_f = Frozen(full), Frozen(cheap)
    cheap_f.name = "fused_cheap"
    return full, cheap, full_f, cheap_f


def promises(evaluation, scorers, splits: int) -> dict:
    rows = {}
    for alpha in PROMISES:
        outcomes = repeated_splits(evaluation, scorers, alpha=alpha, delta=0.05, n_splits=splits, seed=0,
                                   method="fallback", probe_frac=0.0, cal_frac=0.60)
        rows[f"{alpha:.2f}"] = {o.name: {"answered": o.expected_coverage, "wrong_when_answered": o.mean_test_risk,
                                         "certified": o.certified_rate, "refuted": o.refuted_rate} for o in outcomes}
        print(f"  promise {alpha:.0%}: " + "; ".join(
            f"{o.name} answers {o.expected_coverage:.1%} at {o.mean_test_risk:.1%} wrong, "
            f"certified {o.certified_rate:.0%}, refuted {o.refuted_rate:.0%}" for o in outcomes), flush=True)
    return rows


def auroc(scorer, records, y) -> float:
    return float(roc_auc_score(y, np.asarray(scorer.score_many(records), dtype=float)))


def run_one(folder: Path, out: Path, name: str, training_names: list[str], size: int | None,
            secondary: list[str] | None, splits: int) -> dict:
    target = out / f"proof_{name}.json"
    if target.exists():
        print(f"{name}: already done, skipped", flush=True)
        return json.loads(target.read_text(encoding="utf-8"))
    began = time.time()
    evaluation, training = load(folder, [name]), load(folder, training_names)
    if size is not None and len(evaluation) != size:
        raise SystemExit(f"{name}: {len(evaluation):,} questions where the protocol registered {size:,}")
    shared = {r.qid for r in evaluation} & {r.qid for r in training}
    same_text = {normalized(r.question) for r in evaluation} & {normalized(r.question) for r in training}
    if shared or same_text:
        raise SystemExit(f"{name}: {len(shared)} question ids and {len(same_text)} question texts are also training questions")
    y = np.array([r.loss for r in evaluation])
    print(f"\n{name}: {len(evaluation):,} questions, {y.mean():.1%} wrong if all answered; "
          f"fitted on {len(training):,} ({' + '.join(training_names)})", flush=True)

    full, cheap, full_f, cheap_f = frozen_pair(evaluation, training)
    report = {
        "evaluation": name, "training": training_names, "questions": len(evaluation),
        "training_questions": len(training), "wrong_if_all": float(y.mean()),
        "auroc": auroc(full_f, evaluation, y), "auroc_cheap": auroc(cheap_f, evaluation, y),
        "full_weights": full.weights, "cheap_weights": cheap.weights,
    }
    lookups = [r.meta.get("lookup") for r in evaluation]
    if all(lookups):
        report["text_holds_an_answer"] = float(np.mean([bool(f["has_answer"]) for f in lookups]))
    print(f"  ROC area {report['auroc']:.3f} (cheap {report['auroc_cheap']:.3f})", flush=True)
    report["promises"] = promises(evaluation, [full_f, cheap_f], splits)

    if secondary:
        second_training = load(folder, secondary)
        overlap = {normalized(r.question) for r in evaluation} & {normalized(r.question) for r in second_training}
        if overlap:
            raise SystemExit(f"{name}: {len(overlap)} questions are also in {secondary}")
        other, _, other_f, _ = frozen_pair(evaluation, second_training)
        other_f.name = "fused_" + "+".join(secondary)
        print(f"  secondary score, fitted on {' + '.join(secondary)} only:", flush=True)
        report["secondary"] = {"training": secondary, "weights": other.weights,
                               "auroc": auroc(other_f, evaluation, y),
                               "promises": promises(evaluation, [other_f], splits)}
    report["minutes"] = (time.time() - began) / 60
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  written {target} ({report['minutes']:.0f} min)", flush=True)
    return report


def check(folder: Path, out: Path, store: str) -> dict:
    results = {}
    for certificate in CERTIFICATES:
        target = out / f"check_{certificate.name.replace('.calib.json', '')}_on_{store}.json"
        if not target.exists():
            cli.main(["check", "--calibration", str(certificate), "--store", str(folder / f"{store}.jsonl"),
                      "--out", str(target), "--device", "cpu"])
        results[certificate.name] = json.loads(target.read_text(encoding="utf-8"))
    return results


def judge(reports: dict, checks: dict | None, splits: int) -> dict:
    """What the protocol said would be read off: broken promises, H1, the certificate's verdicts."""
    limit = MAX_REFUTED * splits / SPLITS
    broken = {name: [a for a, row in r["promises"].items() if row["fused"]["refuted"] * splits > limit]
              for name, r in reports.items()}
    h1 = {name: {a: r["promises"][f"{a:.2f}"]["fused"]["answered"] - r["promises"][f"{a:.2f}"]["fused_cheap"]["answered"]
                 for a in H1_PROMISES} for name, r in reports.items()}
    return {
        "broken_promises": broken,
        "any_promise_broken": any(broken.values()),
        "h1_coverage_lost_by_cheap": h1,
        "h1_holds": all(loss <= H1_MAX_LOSS + 1e-12 for row in h1.values() for loss in row.values()),
        "certificate_checks": {k: v.get("verdict") for k, v in (checks or {}).items()},
    }


def caches(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for kind in ("clusters", "grounding"):
        target = out / f"{kind}.{b.SLUG}.json"
        if not target.exists():
            shutil.copyfile(ARTIFACTS / "round8" / f"{kind}.{b.SLUG}.json", target)
    cli.ARTIFACTS = out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", metavar="FOLDER", help="test the code on retired stores, writing only into FOLDER")
    args = parser.parse_args()
    if args.dry_run:
        out, folder, model = Path(args.dry_run), ARTIFACTS, "models/Qwen2.5-1.5B-Instruct (dry run)"
        sets, secondary, checked, splits = DRY, DRY_SECONDARY, DRY_CHECKED, 5
    else:
        out, (folder, model) = OUT, stores_folder()
        sets, secondary, checked, splits = SETS, SECONDARY, CHECKED, SPLITS
    caches(out)
    print(f"stores from {folder} ({model})", flush=True)
    reports = {name: run_one(folder, out, name, training, size, secondary.get(name), splits)
               for name, (training, size) in sets.items()}
    # the shipped certificates are for the 1.5B model's answers; a 3B store is not traffic they describe
    checks = check(folder, out, checked) if "1.5B" in model else None
    result = {"model": model, "stores": str(folder), "splits": splits, "sets": reports, "checks": checks,
              "judged": judge(reports, checks, splits)}
    (out / "proof.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["judged"], indent=2), flush=True)


if __name__ == "__main__":
    main()
