"""Round 10, after the proof: was the shipped certificate refuted by its score, or by the answer key?

Exploratory, written after `bench/round10_proof.py` had run and the certificate had been refuted
on `squad_open_fresh3`; nothing here changes a registered result. The certificate was calibrated
on SQuAD's validation split, where most questions list several accepted answers, and checked on
its training split, where every question lists one. A right answer worded unlike the one listed
is then graded wrong, and no score that reads only the model can foresee that.

So the certificate's own calibration questions are graded again with only their first listed
answer, as a training question lists one, and the certificate is checked on them, unchanged, by
`abstain check`, beside the same check with every listed answer, which should give back the
numbers it was issued with. The area under the ROC curve of the certificate's own score is
measured the same two ways, and on `squad_open_fresh3`. If grading with one answer alone raises
the wrong share at the same threshold to about what `squad_open_fresh3` showed, the answer key
explains the refutation.

    python bench/round10_references.py   # -> artifacts/round10/references/*.json
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from abstain import cli  # noqa: E402
from abstain.scorers import Fused  # noqa: E402

ARTIFACTS = Path("artifacts")
OUT = ARTIFACTS / "round10" / "references"
CERTIFICATES = [ARTIFACTS / "fresh" / "squad_open_fresh.calib.json", ARTIFACTS / "fresh" / "squad_open_fresh_3pct.calib.json"]
STORE = ARTIFACTS / "squad_open_fresh.jsonl"
SLUG = "deberta-v3-base-mnli-fever-anli"


def one_answer_copy(source: Path, target: Path) -> dict:
    """The same records with only the first listed answer kept; how many lost one."""
    rows, shortened = [], 0
    for line in source.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if len(row["gold"]) > 1:
            shortened += 1
        row["gold"] = row["gold"][:1]
        rows.append(json.dumps(row))
    target.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return {"questions": len(rows), "with_more_than_one_answer": shortened}


def roc_area(certificate: Path, store: Path) -> float:
    """The certificate's own fitted score on a store, as `abstain check` rebuilds it."""
    records = cli._load_records(str(store))
    by_name = {s.name: s for s in cli._build_scorers(records, nli_model=cli.DEFAULT_NLI, skip_semantic=False, device="cpu")}
    meta = json.loads(certificate.read_text(encoding="utf-8"))
    scorer = Fused.load(certificate.parent / meta["scorer_file"], lambda name: by_name[name])
    scores = np.asarray(scorer.score_many(records), dtype=float)
    return float(roc_auc_score([r.loss for r in records], scores))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # the judgements are read from a copy of round 10's caches, so the proof's own stay as they were
    for kind in ("clusters", "grounding"):
        shutil.copyfile(ARTIFACTS / "round10" / f"{kind}.{SLUG}.json", OUT / f"{kind}.{SLUG}.json")
    cli.ARTIFACTS = OUT
    single = OUT / "squad_open_fresh_one_answer.jsonl"
    counts = one_answer_copy(STORE, single)
    print(f"{counts['with_more_than_one_answer']:,} of {counts['questions']:,} questions list more than one answer", flush=True)
    summary = {"store": STORE.name, **counts, "checks": {}}
    for certificate in CERTIFICATES:
        tag = certificate.name.replace(".calib.json", "")
        for grading, store in (("every_listed_answer", STORE), ("first_answer_only", single)):
            target = OUT / f"check_{tag}_{grading}.json"
            cli.main(["check", "--calibration", str(certificate), "--store", str(store), "--out", str(target), "--device", "cpu"])
            reading = json.loads(target.read_text(encoding="utf-8"))
            summary["checks"].setdefault(tag, {})[grading] = {
                k: reading[k] for k in ("base_error", "coverage", "risk", "risk_upper_95", "verdict")}
    shipped = CERTIFICATES[0]
    summary["roc_area"] = {"every_listed_answer": roc_area(shipped, STORE), "first_answer_only": roc_area(shipped, single),
                           "squad_open_fresh3": roc_area(shipped, ARTIFACTS / "squad_open_fresh3.jsonl")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
