"""Round 6, part U: strict certificates issued on every question, tried on questions they never saw.

Part T said the strict promises were short of calibration questions, from
splits narrowed after the results were seen. This is the test of that which
part T could not make: a certificate calibrated on all of a set, as the issued
one is, applied to questions that had no part in it.

For the looked-up quiz questions the only such questions are the 1,000 the
score is fitted on. So they are halved by position: the score is fitted on one
half, a certificate is issued with that score on all 2,500 evaluation
questions, and it is applied to the other half; then the halves change places.
For the explanation questions the outside set is the fresh test's 407, as at 5%.

    python bench/confirm_strict.py --device cpu

No answer is generated. Each step writes one file under artifacts/round6/ and a
step whose file exists is not run again (see artifacts/round6/PROTOCOL.md).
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
    EARLIER_EXPLANATION, EXPLAIN_TWICE, NEW_GRADER, QUIZ, QUIZ_TRAIN, SCORER, TRAINING, store, stores,
)

ROUND6 = Path("artifacts") / "round6"
HALF = 500
QUIZ_PROMISES = ("0.03", "0.05")
EXPLAIN_STRICT = "0.03"


def halves(source: Path, folder: Path, size: int = HALF) -> dict[str, Path]:
    """The store's records by position, the first `size` and the rest; a file that exists is left alone."""
    lines = [line for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    parts = {"first_half": lines[:size], "second_half": lines[size:]}
    paths = {}
    folder.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        paths[name] = folder / f"{source.stem}_{name}.jsonl"
        if not paths[name].exists():
            paths[name].write_text("\n".join(part) + "\n", encoding="utf-8")
    return paths


def half_paths(folder: Path) -> dict[str, Path]:
    return {name: folder / f"{QUIZ_TRAIN}_{name}.jsonl" for name in ("first_half", "second_half")}


def steps(method: str, device: str | None, skip_semantic: bool = False) -> list[tuple[str, Path, list[str]]]:
    """(name, the file the step writes, `abstain` arguments): each certificate, then the questions it never saw."""
    common = ["--method", method] + (["--device", device] if device else [])
    common += ["--no-semantic"] if skip_semantic else []
    part = half_paths(ROUND6 / "halves")
    plan = []
    for alpha in QUIZ_PROMISES:
        for fitted, tried in (("first_half", "second_half"), ("second_half", "first_half")):
            issued = ROUND6 / f"confirm_{QUIZ}_score_from_{fitted}_alpha{float(alpha):g}.calib.json"
            plan.append((
                f"quiz certificate at {alpha}, all 2,500, score fitted on the {fitted.replace('_', ' ')}", issued,
                ["certify", "--store", store(QUIZ), "--train", str(part[fitted]), "--scorer", SCORER,
                 "--alpha", alpha, "--out", str(issued), *common],
            ))
            plan.append((
                f"that certificate on the {tried.replace('_', ' ')}",
                ROUND6 / f"check_confirm_{QUIZ}_score_from_{fitted}_alpha{float(alpha):g}_on_{tried}.json",
                ["check", "--calibration", str(issued), "--store", str(part[tried]), "--out",
                 str(ROUND6 / f"check_confirm_{QUIZ}_score_from_{fitted}_alpha{float(alpha):g}_on_{tried}.json"), *common],
            ))
    issued = ROUND6 / f"confirm_{EXPLAIN_TWICE}_{NEW_GRADER}_alpha{float(EXPLAIN_STRICT):g}.calib.json"
    outside = ROUND6 / f"check_confirm_{EXPLAIN_TWICE}_{NEW_GRADER}_alpha{float(EXPLAIN_STRICT):g}_on_{EARLIER_EXPLANATION.stem}.json"
    plan.append((
        f"explanation certificate at {EXPLAIN_STRICT}, all 5,240, labels two readings agree on", issued,
        ["certify", "--store", store(EXPLAIN_TWICE), "--train", *stores(TRAINING[EXPLAIN_TWICE]), "--scorer", SCORER,
         "--alpha", EXPLAIN_STRICT, "--out", str(issued), "--grader", NEW_GRADER, *common],
    ))
    plan.append((
        "that certificate on the fresh test's explanation questions", outside,
        ["check", "--calibration", str(issued), "--store", str(EARLIER_EXPLANATION), "--out", str(outside),
         "--grader", NEW_GRADER, *common],
    ))
    return plan


def run(plan, deadline: str | None, now=lambda: time.strftime("%H:%M")) -> dict:
    """Each step once. A promise that cannot be certified leaves no certificate, and its check is skipped."""
    outcome = {}
    for name, output, work in plan:
        if output.exists():
            outcome[name] = "already done"
        elif deadline is not None and now() >= deadline:
            outcome[name] = "not started: past the deadline"
        elif work[0] == "check" and not Path(work[work.index("--calibration") + 1]).exists():
            outcome[name] = "skipped: no certificate to apply"
        else:
            started = time.time()
            print(f"\n######## {name}: abstain {' '.join(work)}", flush=True)
            try:
                cli.main(work)
            except SystemExit as stop:
                outcome[name] = f"stopped: {stop}"
            else:
                outcome[name] = "ok" if output.exists() else "ran, but wrote nothing"
            print(f"######## {name}: {outcome[name]} in {time.time() - started:.0f} s", flush=True)
            continue
        print(f"\n######## {name}: {outcome[name]}", flush=True)
    return outcome


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", default="fallback")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-semantic", action="store_true")
    parser.add_argument("--deadline", default=None, help="HH:MM today; no step is started at or after it")
    parser.add_argument("--log", default="confirm_strict.out")
    args = parser.parse_args(argv)

    # the entailment judgements for these answers are stored beside the round's results
    cli.ARTIFACTS = ROUND6
    halves(Path(store(QUIZ_TRAIN)), ROUND6 / "halves")
    with (ROUND6 / args.log).open("a", encoding="utf-8") as log, \
            contextlib.redirect_stdout(Tee(sys.stdout, log)):
        print(f"\n================ round 6, part U, {time.strftime('%Y-%m-%d %H:%M')} ================", flush=True)
        outcome = run(steps(args.method, args.device, args.no_semantic), args.deadline)
        print("\n" + "\n".join(f"{name}: {result}" for name, result in outcome.items()), flush=True)


if __name__ == "__main__":
    main()
