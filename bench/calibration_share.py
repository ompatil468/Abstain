"""Round 6, part T: the registered analyses again, with more of the questions used to calibrate.

Every held-out number in the round calibrates on 60% of a question set and tests
on the other 40%, fifty times over. The certificate that is issued and used
calibrates on all of it, so the 60% understates what a strict promise can be
made with. This runs three of the round's analyses, with nothing else changed,
at 80% and 90%: the looked-up quiz questions, the explanation questions with the
labels two readings agree on, and the mix under two thresholds at 2%.

    python bench/calibration_share.py --device cpu

No answer is generated. Each step writes one file under artifacts/round6/ and a
step whose file exists is not run again. The 60% files are the registered
results and are not touched (see artifacts/round6/PROTOCOL.md).
"""
from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

from abstain import cli

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_all import Tee  # noqa: E402
from analyze_round6 import (  # noqa: E402
    EXPLAIN_PROMISE, EXPLAIN_SWEEP, EXPLAIN_TWICE, GIVEN_OR_LOOKED_UP, MIXED_TWICE, NEW_GRADER, QUIZ, QUIZ_SWEEP,
    SCORER, TRAINING, store, stores,
)

ROUND6 = Path("artifacts") / "round6"
SHARES = (0.8, 0.9)
MIX_PROMISE = "0.02"


def steps(method: str, device: str | None, skip_semantic: bool = False) -> list[tuple[str, Path, list[str]]]:
    """(name, the file the step writes, `abstain` arguments), the quiz questions first."""
    common = ["--method", method] + (["--device", device] if device else [])
    common += ["--no-semantic"] if skip_semantic else []
    plan = []
    for share in SHARES:
        tag = f"cal{round(100 * share)}"
        frac = ["--cal-frac", f"{share:g}"]
        plan.append((
            f"quiz questions looked up, {share:.0%} calibrating",
            ROUND6 / f"{QUIZ}_{tag}_alpha0.05_{method}_report.json",
            ["analyze", "--store", store(QUIZ), "--train", *stores(TRAINING[QUIZ]), "--alpha", "0.05",
             "--sweep-scorer", SCORER, "--tag", tag, "--sweep", QUIZ_SWEEP, "--no-plots", *frac, *common],
        ))
        plan.append((
            f"explanation questions, labels two readings agree on, {share:.0%} calibrating",
            ROUND6 / f"{EXPLAIN_TWICE}_{NEW_GRADER}_{tag}_alpha{float(EXPLAIN_PROMISE):g}_{method}_report.json",
            ["analyze", "--store", store(EXPLAIN_TWICE), "--train", *stores(TRAINING[EXPLAIN_TWICE]),
             "--alpha", EXPLAIN_PROMISE, "--sweep-scorer", SCORER, "--tag", f"{NEW_GRADER}_{tag}",
             "--grader", NEW_GRADER, "--sweep", EXPLAIN_SWEEP, "--no-plots", *frac, *common],
        ))
        plan.append((
            f"mix at {MIX_PROMISE}, given and looked up apart, {share:.0%} calibrating",
            ROUND6 / f"{MIXED_TWICE}_groups_merged_{tag}_alpha{float(MIX_PROMISE):g}.json",
            ["groups", "--store", store(MIXED_TWICE), "--train", *stores(TRAINING[MIXED_TWICE]), "--scorer", SCORER,
             "--alpha", MIX_PROMISE, *GIVEN_OR_LOOKED_UP, *frac, *common],
        ))
    return plan


def run(plan, deadline: str | None, now=lambda: time.strftime("%H:%M")) -> dict:
    """Each step once; nothing is started at or after `deadline` (HH:MM, today)."""
    outcome = {}
    for name, output, work in plan:
        if output.exists():
            print(f"\n######## {name}: already done ({output.name})", flush=True)
            outcome[name] = "already done"
            continue
        if deadline is not None and now() >= deadline:
            print(f"\n######## {name}: not started, it is past {deadline}", flush=True)
            outcome[name] = "not started: past the deadline"
            continue
        started = time.time()
        print(f"\n######## {name}: abstain {' '.join(work)}", flush=True)
        cli.main(work)
        outcome[name] = "ok" if output.exists() else "ran, but wrote nothing"
        print(f"######## {name}: {outcome[name]} in {time.time() - started:.0f} s", flush=True)
    return outcome


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", default="fallback")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-semantic", action="store_true")
    parser.add_argument("--deadline", default=None, help="HH:MM today; no step is started at or after it")
    parser.add_argument("--log", default="calibration_share.out")
    args = parser.parse_args(argv)

    # the entailment judgements for these answers are stored beside the round's results
    cli.ARTIFACTS = ROUND6
    with (ROUND6 / args.log).open("a", encoding="utf-8") as log, \
            contextlib.redirect_stdout(Tee(sys.stdout, log)):
        print(f"\n================ round 6, part T, {time.strftime('%Y-%m-%d %H:%M')} ================", flush=True)
        outcome = run(steps(args.method, args.device, args.no_semantic), args.deadline)
        print("\n" + "\n".join(f"{name}: {result}" for name, result in outcome.items()), flush=True)


if __name__ == "__main__":
    main()
