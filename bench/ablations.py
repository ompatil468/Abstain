"""The headline analysis again, with one thing changed at a time.

    python bench/ablations.py

`analyze_all.py` measures what ships. This answers the question a reader asks
next -- which change bought what -- by re-running the passage-question analysis
at the 5% target with (a) each of the other threshold searches and (b) the
entailment signals left out. Reports go to artifacts/ablation/, so nothing the
README's main tables read is overwritten.

The searches are compared here on the evaluation questions, after the fact. The
search that ships was chosen beforehand, on training questions only, by
`choose_method.py`; this table is a report, not the basis of that choice.
"""

from __future__ import annotations

import argparse
import contextlib
import shutil
import sys
import time
from pathlib import Path

from analyze_all import Tee

from abstain import cli

SOURCE = Path("artifacts")
OUT = SOURCE / "ablation"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--alpha", default="0.05")
    parser.add_argument("--device", default="cpu", help="everything is cached; no GPU is needed")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    # the entailment judgements were paid for by the main analysis; reuse them
    for cache in SOURCE.glob("*.deberta-*.json"):
        shutil.copy2(cache, OUT / cache.name)
    cli.ARTIFACTS = OUT

    base = [
        "analyze", "--store", str(SOURCE / "squad_open.jsonl"),
        "--train", str(SOURCE / "squad_open_train.jsonl"),
        "--alpha", args.alpha, "--sweep", args.alpha, "--sweep-scorer", "fused",
        "--no-plots", "--device", args.device,
    ]
    runs = [(method, [*base, "--method", method], None)
            for method in ("fixed_sequence", "multi_start", "bonferroni")]
    runs.append(("fallback without entailment signals",
                 [*base, "--method", "fallback", "--no-semantic"], "fallback_nosemantic"))

    with (OUT / "ablations.log").open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)):
            for name, argv, rename in runs:
                print(f"\n######## {name}: abstain {' '.join(argv)}", flush=True)
                started = time.time()
                cli.main(argv)
                if rename:
                    written = OUT / f"squad_open_alpha{float(args.alpha):g}_fallback_report.json"
                    written.replace(written.with_name(written.name.replace("fallback", rename)))
                print(f"  ({time.time() - started:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
