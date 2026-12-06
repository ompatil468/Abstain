"""Round 5, development only: would a score fitted on explanation questions rank them better?

Round 4's 3,000 explanation questions (`squad_explain_fresh`) have been analysed and
reported, so they are practice data now. This splits them in two by position, fits
the fused score three ways, and analyses the second half with each:

    general      the fresh test's score: squad_open_train + squad_open (what round 4 used)
    specialist   the first half of the explanation questions only
    both         all of the above

Everything is written under artifacts/round5/dev/. Nothing here touches a question
that round 5 will be measured on, and nothing here needs the graphics card: the
entailment judgements for these questions are already cached from round 4.

    python bench/explore_round5.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from abstain import cli

ARTIFACTS = Path("artifacts")
DEV = ARTIFACTS / "round5" / "dev"
SOURCE = ARTIFACTS / "squad_explain_fresh.jsonl"
HALF = 1500
VARIANTS = {
    "general": ["squad_open_train", "squad_open"],
    "specialist": ["explain_first_half"],
    "both": ["squad_open_train", "squad_open", "explain_first_half"],
}


def store(name: str) -> str:
    local = DEV / f"{name}.jsonl"
    return str(local if local.exists() else ARTIFACTS / f"{name}.jsonl")


def split_in_two() -> None:
    lines = [line for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != 2 * HALF:
        raise SystemExit(f"{SOURCE} has {len(lines)} questions, expected {2 * HALF}")
    (DEV / "explain_first_half.jsonl").write_text("\n".join(lines[:HALF]) + "\n", encoding="utf-8")
    (DEV / "explain_second_half.jsonl").write_text("\n".join(lines[HALF:]) + "\n", encoding="utf-8")


def main(argv=None) -> dict:
    DEV.mkdir(parents=True, exist_ok=True)
    for cache in (ARTIFACTS / "round4").glob("*.deberta-v3-base-mnli-fever-anli.json"):
        if not (DEV / cache.name).exists():
            shutil.copy(cache, DEV / cache.name)
    if not (DEV / "explain_second_half.jsonl").exists():
        split_in_two()
    cli.ARTIFACTS = DEV
    table = {}
    for variant, training in VARIANTS.items():
        report = DEV / f"explain_second_half_{variant}_alpha0.05_fallback_report.json"
        if not report.exists():
            print(f"\n######## explanation questions, second half, score: {variant}", flush=True)
            cli.main(["analyze", "--store", store("explain_second_half"), "--train", *[store(t) for t in training],
                      "--alpha", "0.05", "--sweep-scorer", "fused", "--tag", variant, "--no-plots",
                      "--method", "fallback", "--device", "cpu"])
        data = json.loads(report.read_text(encoding="utf-8"))
        fused = next(r for r in data["repeated_splits"] if r["name"] == "fused")
        table[variant] = {"auroc": fused["mean_auroc"], "rows": {
            f"{row['alpha']:g}": {k: row.get(k) for k in ("certified_rate", "certified_coverage", "test_risk", "oracle_coverage")}
            for row in data["alpha_sweep"]["rows"] if row["alpha"] in (0.05, 0.075, 0.1, 0.15)}}
    (DEV / "explanation_scores.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    print()
    for variant, result in table.items():
        cells = "  ".join(
            f"{float(a):.1%}: cert {r['certified_rate']:.0%}, answers {r['certified_coverage']:.1%}, ceiling {r['oracle_coverage']:.1%}"
            for a, r in result["rows"].items())
        print(f"{variant:11s} AUROC {result['auroc']:.3f}  {cells}")
    return table


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
