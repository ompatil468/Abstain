"""Round 4, parts A, B, D and E: every step artifacts/round4/PROTOCOL.md lists, once.

    python bench/analyze_round4.py            # run what has not been run yet
    python bench/analyze_round4.py --list     # show the steps and which are done

Part A is science questions with a passage, with enough of them this time to say
whether a 3% promise was out of reach or only short of data. Part B gives
explanation questions (why, how, other) a certificate of their own and then tries
it, unchanged, on the explanation questions of the fresh test. Part C, the
tripwire, is bench/tripwire.py. Parts D and E were added when the owner asked why
everything seemed to be about science: D fits one score on every kind of question
and certifies one threshold for the kinds mixed together, and E is general
knowledge answered from memory, which until then had only been tried on a science
quiz.

Each step writes one file under artifacts/round4/ and is skipped once that file
exists. A step is also skipped while its question set is still being generated:
a result on the first half of a set is not the result the protocol describes.
Everything printed is also appended to artifacts/round4/analysis.log.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sys
import time
from pathlib import Path

from abstain import cli
from abstain.data import EXPLANATION
from abstain.thermal import TooHot

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_all import Tee  # noqa: E402

ARTIFACTS = Path("artifacts")
FRESH = ARTIFACTS / "fresh"
ROUND4 = ARTIFACTS / "round4"
SCORER = "fused"
SCIENCE, EXPLAIN, TRIVIA = "sciq_open_fresh2", "squad_explain_fresh", "trivia_fresh"

# evaluation store -> the stores its score is fitted on (PROTOCOL.md, "Score")
TRAINING = {
    SCIENCE: ["sciq_open_train", "sciq_open", "sciq_open_fresh"],
    EXPLAIN: ["squad_open_train", "squad_open"],
    TRIVIA: ["trivia_train"],
    # part D: every retired question of every kind, and nothing fresh
    "mixed_fresh": ["squad_open_train", "squad_open", "sciq_train", "sciq", "sciq_open_train", "sciq_open",
                    "squad_closed_train", "squad_closed"],
    # the fresh test's science-from-memory score, to turn its 20% result into a certificate
    "sciq_fresh": ["sciq_train", "sciq"],
}
PROMISES = {
    SCIENCE: ["0.05", "0.03", "0.02"], EXPLAIN: ["0.05", "0.075", "0.10"],
    TRIVIA: ["0.10", "0.20", "0.30", "0.40"], "mixed_fresh": ["0.05", "0.10"],
}
EXPECTED = {SCIENCE: 4000, EXPLAIN: 3000, TRIVIA: 2500, "trivia_train": 1000}
# part D's pool: (store, what the kind is called, keep only ids starting with this).
# The science-from-memory questions kept are the ones from SciQ's training split;
# the others are the science-with-passage questions over again, without the passage.
KINDS = (
    ("squad_open_fresh", "general_passage", ""),
    ("sciq_open_fresh", "science_passage", ""),
    ("sciq_fresh", "science_memory", "sciq:train:"),
)
CONTROL_CALIBRATION = 529  # what the 883 science questions of the fresh test gave
# the fresh test's science score: what it was fitted on then (the control added at 06:32)
EARLIER_SCIENCE_TRAINING = ["sciq_open_train", "sciq_open"]
CERTIFICATE = ROUND4 / f"{EXPLAIN}.calib.json"
EARLIER_EXPLANATION = ROUND4 / "squad_open_fresh_explanation.jsonl"
MIXED = ROUND4 / "mixed_fresh.jsonl"
MIXED_CERTIFICATE = ROUND4 / "mixed_fresh.calib.json"
SCIENCE_MEMORY_CERTIFICATE = ROUND4 / "sciq_fresh.calib.json"


def store(name: str) -> str:
    return str(MIXED) if name == "mixed_fresh" else str(ARTIFACTS / f"{name}.jsonl")


def stores(names) -> list[str]:
    return [store(n) for n in names]


def generated(name: str) -> int:
    path = Path(store(name))
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as lines:
        return sum(1 for line in lines if line.strip())


def waiting_for(work: list[str]) -> str | None:
    """Why a step cannot run yet, or None. Half a question set is not the set."""
    for name, expected in EXPECTED.items():
        if store(name) in work and generated(name) < expected:
            return f"{name} has {generated(name)} of {expected} questions"
    missing = [a for a in work if a.endswith(".jsonl") and not Path(a).exists()]
    return f"missing {missing}" if missing else None


def certify_explanation(common: list[str]) -> None:
    """A certificate for explanation questions at 5%, or at the strictest promise that can be kept."""
    for alpha in PROMISES[EXPLAIN]:
        try:
            cli.main(["certify", "--store", store(EXPLAIN), "--train", *stores(TRAINING[EXPLAIN]),
                      "--scorer", SCORER, "--alpha", alpha, "--out", str(CERTIFICATE), *common])
        except SystemExit as exc:
            print(f"  no certificate at {float(alpha):.1%}: {exc}", flush=True)
            continue
        if CERTIFICATE.exists():
            return
    print("  explanation questions cannot be certified at 5%, 7.5% or 10%", flush=True)


def earlier_explanation_questions() -> None:
    """The fresh test's explanation questions as a store of their own, records untouched."""
    wanted = {r.qid for r in cli._load_records(store("squad_open_fresh")) if r.group in EXPLANATION}
    kept = 0
    with open(store("squad_open_fresh"), encoding="utf-8") as source, \
            EARLIER_EXPLANATION.open("w", encoding="utf-8") as out:
        for line in source:
            if line.strip() and json.loads(line)["qid"] in wanted:
                out.write(line if line.endswith("\n") else line + "\n")
                kept += 1
    print(f"  {kept} explanation questions of squad_open_fresh -> {EARLIER_EXPLANATION}", flush=True)


def pool_the_kinds() -> None:
    """Part D's questions as one store, each record marked with its kind instead of its question type."""
    counts: dict[str, int] = {}
    with MIXED.open("w", encoding="utf-8") as out:
        for name, kind, prefix in KINDS:
            with open(store(name), encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not row["qid"].startswith(prefix):
                        continue
                    row["meta"] = {**(row.get("meta") or {}), "question_type": row.get("group")}
                    row["group"] = kind
                    out.write(json.dumps(row) + "\n")
                    counts[kind] = counts.get(kind, 0) + 1
    total = sum(counts.values())
    print("  " + ", ".join(f"{kind}: {n:,} ({n / total:.0%})" for kind, n in counts.items()) + f" -> {MIXED}",
          flush=True)


def steps(method: str, device: str | None, skip_semantic: bool = False) -> list[tuple[str, Path, object]]:
    """(name, the file the step writes, a function giving `abstain` arguments or a callable)."""
    common = ["--method", method] + (["--device", device] if device else [])
    common += ["--no-semantic"] if skip_semantic else []
    plan: list[tuple[str, Path, object]] = []

    def analyze(name, alpha, *, tag=None, extra=(), train=None):
        label = f"{name} at {alpha}" + (f" ({tag})" if tag else "")
        report = ROUND4 / f"{name}{'_' + tag if tag else ''}_alpha{float(alpha):g}_{method}_report.json"
        plan.append((
            label, report,
            lambda: ["analyze", "--store", store(name), "--train", *stores(train or TRAINING[name]), "--alpha", alpha,
                     "--sweep-scorer", SCORER, *(["--tag", tag] if tag else []), *extra, *common],
        ))

    # Part A: the promises, then the control with as few calibration questions as last time
    for alpha in PROMISES[SCIENCE]:
        analyze(SCIENCE, alpha)
    # half a question past the count, so that rounding down lands on it exactly
    share = f"{(CONTROL_CALIBRATION + 0.5) / EXPECTED[SCIENCE]:.6f}"
    for alpha in PROMISES[SCIENCE]:
        analyze(SCIENCE, alpha, tag=f"cal{CONTROL_CALIBRATION}", extra=["--cal-frac", share, "--no-plots"])
    # the control added when that one surprised: the fresh test's own score on the new questions
    analyze(SCIENCE, "0.03", tag=f"earlier_score_cal{CONTROL_CALIBRATION}", train=EARLIER_SCIENCE_TRAINING,
            extra=["--cal-frac", share, "--no-plots"])
    analyze(SCIENCE, "0.03", tag="earlier_score", train=EARLIER_SCIENCE_TRAINING, extra=["--no-plots"])

    # Part B: the promises, the certificate, and the certificate on questions from the other split
    for alpha in PROMISES[EXPLAIN]:
        analyze(EXPLAIN, alpha)
    plan.append((
        "explanation certificate", CERTIFICATE,
        lambda: None if waiting_for([store(EXPLAIN)]) else (lambda: certify_explanation(common)),
    ))
    plan.append((
        "explanation questions of the fresh test, as a store", EARLIER_EXPLANATION,
        lambda: earlier_explanation_questions,
    ))
    plan.append((
        "explanation certificate on the fresh test's explanation questions",
        ROUND4 / f"check_{EXPLAIN}_on_{EARLIER_EXPLANATION.stem}.json",
        lambda: ["check", "--calibration", str(CERTIFICATE), "--store", str(EARLIER_EXPLANATION), *common]
        if CERTIFICATE.exists() else None,
    ))

    # Part E: general knowledge from memory, then a science certificate carried over to it
    for alpha in PROMISES[TRIVIA]:
        analyze(TRIVIA, alpha)
    plan.append((
        "science-from-memory certificate at 0.20", SCIENCE_MEMORY_CERTIFICATE,
        lambda: ["certify", "--store", store("sciq_fresh"), "--train", *stores(TRAINING["sciq_fresh"]),
                 "--scorer", SCORER, "--alpha", "0.20", "--out", str(SCIENCE_MEMORY_CERTIFICATE), *common],
    ))
    plan.append((
        "science-from-memory certificate on general knowledge",
        ROUND4 / f"check_sciq_fresh_on_{TRIVIA}.json",
        lambda: ["check", "--calibration", str(SCIENCE_MEMORY_CERTIFICATE), "--store", store(TRIVIA), *common]
        if SCIENCE_MEMORY_CERTIFICATE.exists() else None,
    ))

    # Part D: one score and one certificate for the kinds mixed together
    mixed = "mixed_fresh"
    plan.append(("mixed questions, as a store", MIXED, lambda: pool_the_kinds))
    for alpha in PROMISES[mixed]:
        analyze(mixed, alpha)
    for alpha in PROMISES[mixed]:
        grouped = ["groups", "--store", store(mixed), "--train", *stores(TRAINING[mixed]),
                   "--scorer", SCORER, "--alpha", alpha, *common]
        plan.append((
            f"mixed questions at {alpha}, kind by kind", ROUND4 / f"{mixed}_groups_alpha{float(alpha):g}.json",
            lambda grouped=grouped: grouped,
        ))
        plan.append((
            f"mixed questions at {alpha}, a threshold with a passage and one without",
            ROUND4 / f"{mixed}_groups_merged_alpha{float(alpha):g}.json",
            lambda grouped=grouped: [*grouped, "--merge", "has_passage=general_passage,science_passage",
                                     "--rest", "from_memory"],
        ))
    plan.append((
        "mixed-questions certificate at 0.05", MIXED_CERTIFICATE,
        lambda: ["certify", "--store", store(mixed), "--train", *stores(TRAINING[mixed]),
                 "--scorer", SCORER, "--alpha", "0.05", "--out", str(MIXED_CERTIFICATE), *common],
    ))
    plan.append((
        "mixed-questions certificate on passage-removed questions",
        ROUND4 / "check_mixed_fresh_on_squad_closed_fresh.json",
        lambda: ["check", "--calibration", str(MIXED_CERTIFICATE), "--store", store("squad_closed_fresh"), *common]
        if MIXED_CERTIFICATE.exists() else None,
    ))
    return plan


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--method", default=cli.DEFAULT_METHOD)
    parser.add_argument("--device", default=None, help="where the entailment model runs")
    parser.add_argument("--only", nargs="*", help="run only steps whose name contains one of these")
    parser.add_argument("--redo", nargs="*", default=[], help="rerun these steps although their file exists")
    parser.add_argument("--list", action="store_true", help="show the steps and stop")
    parser.add_argument("--no-semantic", action="store_true",
                        help="leave the entailment model out: for a smoke run, not for results")
    parser.add_argument("--pause-at", type=float, default=76.0, help="GPU C at which the entailment model pauses")
    parser.add_argument("--resume-at", type=float, default=69.0, help="GPU C at which it resumes")
    args = parser.parse_args(argv)
    cli.ANALYSIS_PAUSE_AT, cli.ANALYSIS_RESUME_AT = args.pause_at, args.resume_at

    plan = steps(args.method, args.device, args.no_semantic)
    if args.list:
        for name, output, _ in plan:
            print(f"[{'x' if output.exists() else ' '}] {name:<66} {output.name}")
        return {}

    ROUND4.mkdir(parents=True, exist_ok=True)
    # Entailment judgements for every earlier question are already on disk; this
    # round starts from a copy and adds its own, leaving the fresh test's files alone.
    for cache in FRESH.glob("*.deberta-*.json"):
        if not (ROUND4 / cache.name).exists():
            shutil.copy2(cache, ROUND4 / cache.name)
    cli.ARTIFACTS = ROUND4

    outcome = {}
    with (ROUND4 / "analysis.log").open("a", encoding="utf-8") as log, \
            contextlib.redirect_stdout(Tee(sys.stdout, log)):
        print(f"\n================ round 4, {time.strftime('%Y-%m-%d %H:%M')} ================", flush=True)
        for name, output, build in plan:
            if args.only and not any(piece in name for piece in args.only):
                continue
            redo = any(piece in name for piece in args.redo)
            if output.exists() and not redo:
                print(f"\n######## {name}: already done ({output.name})", flush=True)
                outcome[name] = "already done"
                continue
            started = time.time()
            heading = f"\n######## {name}{' (REDONE)' if redo else ''}"
            try:
                work = build()
                if work is None:
                    print(f"{heading}: skipped, an earlier step has not produced what it needs", flush=True)
                    outcome[name] = "skipped"
                    continue
                if callable(work):
                    print(heading, flush=True)
                    work()
                else:
                    waiting = waiting_for(work)
                    if waiting:
                        print(f"{heading}: skipped, {waiting}", flush=True)
                        outcome[name] = "skipped"
                        continue
                    print(f"{heading}: abstain {' '.join(work)}", flush=True)
                    cli.main(work)
                outcome[name] = "ok" if output.exists() else "ran, but wrote nothing"
            except TooHot as exc:
                # not a step that failed: a laptop that will not cool. Nothing further is started.
                print(f"{heading}: STOPPED FOR HEAT: {exc}", flush=True)
                outcome[name] = f"stopped for heat: {exc}"
                break
            except (Exception, SystemExit) as exc:  # noqa: BLE001 - reported; the rest still run
                print(f"{heading}: FAILED: {type(exc).__name__}: {exc}", flush=True)
                outcome[name] = f"failed: {exc}"
            print(f"  ({time.time() - started:.0f}s)", flush=True)
        print("\n" + json.dumps(outcome, indent=2), flush=True)
    return outcome


if __name__ == "__main__":
    main()
