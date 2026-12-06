"""Copy the certificates the package ships into `src/abstain/certificates/`.

    python bench/package_certificates.py

Threshold, counts and scorer are copied unchanged from `artifacts/fresh/`. Two things are added:
the answer key of their calibration questions, computed from the store they were calibrated on
(they were issued before certificates recorded one), and a note saying what round 10 measured,
read from `artifacts/round10/proof.json`, so nobody takes them for promises that were kept.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from abstain.eval.correctness import answer_key  # noqa: E402
from abstain.records import RecordStore  # noqa: E402

SOURCE = ROOT / "artifacts" / "fresh"
TARGET = ROOT / "src" / "abstain" / "certificates"
STORE = ROOT / "artifacts" / "squad_open_fresh.jsonl"
PROOF = ROOT / "artifacts" / "round10" / "proof.json"
SHIPPED = {"squad-passage-5": "squad_open_fresh.calib.json", "squad-passage-3": "squad_open_fresh_3pct.calib.json"}


def note_for(check: dict, key: dict) -> str:
    return (
        f"Refuted in round 10: on {check['n']:,} new SQuAD questions listing one accepted answer each, "
        f"{check['answered']:,} were answered and {check['risk']:.2%} of those were wrong (95% upper bound "
        f"{check['risk_upper_95']:.2%}), against a promise of {check['alpha']:.0%}. Its calibration questions "
        f"list {key['accepted_per_question']:.2f} accepted answers each; the promise is about wrongness graded "
        "under a key like that, on passage questions like those, and about nothing else."
    )


def main() -> None:
    proof = json.loads(PROOF.read_text(encoding="utf-8"))
    key = answer_key(RecordStore(STORE).load())
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, source in SHIPPED.items():
        certificate = json.loads((SOURCE / source).read_text(encoding="utf-8"))
        if key["questions"] != certificate["n_calibration"]:
            raise SystemExit(f"{STORE} has {key['questions']} questions, {source} was calibrated on "
                             f"{certificate['n_calibration']}")
        scorer = SOURCE / certificate["scorer_file"]
        if hashlib.sha256(scorer.read_bytes()).hexdigest() != certificate["scorer_sha256"]:
            raise SystemExit(f"{scorer} is not the scorer {source} was issued for")
        shutil.copyfile(scorer, TARGET / scorer.name)
        check = proof["checks"][source]
        shipped = {**certificate, "answer_key": key, "note": note_for(check, key)}
        (TARGET / f"{name}.calib.json").write_text(json.dumps(shipped, indent=2), encoding="utf-8")
        print(name, key, shipped["note"], sep="\n  ")


if __name__ == "__main__":
    main()
