"""Round 6, parts J, K and L: every step artifacts/round6/PROTOCOL.md lists, once.

    python bench/analyze_round6.py                  # run what has not been run yet
    python bench/analyze_round6.py --list           # show the steps and which are done
    python bench/analyze_round6.py --only explain   # the steps whose name contains a word

Part J is general-knowledge quiz questions: from memory, and then the same
questions with passages looked up among the Wikipedia pages TriviaQA supplies,
and every kind of question pooled once more with that kind added. Part K puts
the two draws of "why" and "how" questions together, so that there are 3,144 to
calibrate on where there were 1,344. Part L gives round 5's mixed set its two
thresholds at the strict promises round 5 only ran with one. Part N, added after
part K was seen, is part K again with the labels of the most confident answers
checked by reading (bench/read_labels.py), and a test of that on outside questions
whose labels nobody read.

Each step writes one file under artifacts/round6/ and is skipped once that file
exists. A step is also skipped while its question set is still being generated.
Everything printed is also appended to artifacts/round6/analysis.log.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from abstain import cli
from abstain.thermal import TooHot

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_all import Tee  # noqa: E402
from analyze_round5 import _auroc, _key  # noqa: E402

ARTIFACTS = Path("artifacts")
ROUND4, ROUND5, ROUND6 = ARTIFACTS / "round4", ARTIFACTS / "round5", ARTIFACTS / "round6"
SCORER = "fused"
NEW_GRADER = "clause"
QUIZ_MEMORY, QUIZ, QUIZ_TRAIN = "trivia_wiki_fresh", "trivia_lookup_fresh", "trivia_lookup_train"
# stores this round puts together itself, under artifacts/round6/
EXPLAIN_BOTH, ANYTHING = "explain_both_draws", "anything"
# the same 5,240 with the verdicts of a reading stored on the answers it overturned (bench/read_labels.py)
EXPLAIN_READ = "explain_both_draws_read"
# the same again with only the labels two readings agree on, and round 5's mixed set read that way
EXPLAIN_TWICE, MIXED_TWICE = "explain_both_draws_read_twice", "mixed_lookup_read_twice"
# the looked-up quiz questions, read that way too (planned before any of them was graded)
QUIZ_TWICE = "trivia_lookup_fresh_read_twice"
READ = (EXPLAIN_READ, EXPLAIN_TWICE, MIXED_TWICE, QUIZ_TWICE)
# round 5's mixed set, read where round 5 left it
MIXED = "mixed_lookup"

# every retired question that has a passage, handed over or looked up (round 5's list)
WITH_A_PASSAGE = ["squad_open_train", "squad_open", "sciq_open_train", "sciq_open",
                  "squad_lookup_train", "sciq_lookup_train"]
# evaluation store -> the stores its score is fitted on (PROTOCOL.md)
TRAINING = {
    QUIZ_MEMORY: ["trivia_train"], QUIZ: [QUIZ_TRAIN], QUIZ_TWICE: [QUIZ_TRAIN],
    # the score rounds 4 and 5 used for explanation questions: fitted on neither draw
    EXPLAIN_BOTH: ["squad_open_train", "squad_open"],
    EXPLAIN_READ: ["squad_open_train", "squad_open"],
    EXPLAIN_TWICE: ["squad_open_train", "squad_open"],
    ANYTHING: [*WITH_A_PASSAGE, QUIZ_TRAIN],
    MIXED: WITH_A_PASSAGE, MIXED_TWICE: WITH_A_PASSAGE,
}
PROMISES = {
    QUIZ_MEMORY: ["0.10", "0.20", "0.30"], QUIZ: ["0.05", "0.10", "0.20"],
    ANYTHING: ["0.05", "0.10"], MIXED: ["0.02", "0.03"],
}
# The promise of the certificate whose score ranks the mixed set's answers for reading (part O).
MIXED_CERTIFICATE = "0.02"
# One analysis of the explanation questions per grader: its table of promises has every row the protocol asks for.
EXPLAIN_PROMISE = "0.05"
EXPLAIN_SWEEP = "0.02,0.03,0.05,0.075,0.10,0.15,0.20"
# The quiz tables, from memory and looked up, over the same promises.
QUIZ_SWEEP = "0.03,0.05,0.075,0.10,0.15,0.20,0.30,0.40"
# The promise the quiz certificate is saved at, fixed in the protocol.
QUIZ_CERTIFICATE = "0.10"
EXPECTED = {QUIZ_MEMORY: 2500, QUIZ: 2500, QUIZ_TRAIN: 1000}
# What each pooled store is made of: (store, what the kind is called). A general
# question is taken once: looked up if it is one of round 5's 2,000, handed over otherwise.
KINDS = {
    EXPLAIN_BOTH: (("squad_explain_fresh", "first_draw"), ("squad_explain_fresh2", "second_draw")),
    ANYTHING: (("squad_open_fresh", "general_passage"), ("squad_lookup_fresh", "general_lookup"),
               ("sciq_open_fresh", "science_passage"), ("sciq_lookup_fresh", "science_lookup"),
               (QUIZ, "quiz_lookup")),
}
GIVEN_OR_LOOKED_UP = ["--merge", "given=general_passage,science_passage", "--rest", "looked_up"]
# the 407 explanation questions of the fresh test, written out by round 4: several reference answers each
EARLIER_EXPLANATION = ROUND4 / "squad_open_fresh_explanation.jsonl"
SPLITS = 50


def store(name: str) -> str:
    folder = ROUND6 if name in KINDS or name in READ else ROUND5 if name == MIXED else ARTIFACTS
    return str(folder / f"{name}.jsonl")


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


def pool(name: str) -> None:
    """Several stores as one, each record marked with its kind instead of its question type."""
    looked_up = set()
    if name == ANYTHING:
        with open(store("squad_lookup_fresh"), encoding="utf-8") as source:
            looked_up = {_key(json.loads(line)["qid"]) for line in source if line.strip()}
    counts: dict[str, int] = {}
    with open(store(name), "w", encoding="utf-8") as out:
        for source_name, kind in KINDS[name]:
            with open(store(source_name), encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if kind == "general_passage" and _key(row["qid"]) in looked_up:
                        continue  # asked once: this one is in the pool with its passage looked up
                    row["meta"] = {**(row.get("meta") or {}), "question_type": row.get("group")}
                    row["group"] = kind
                    out.write(json.dumps(row) + "\n")
                    counts[kind] = counts.get(kind, 0) + 1
    total = sum(counts.values())
    print("  " + ", ".join(f"{kind}: {n:,} ({n / total:.0%})" for kind, n in counts.items())
          + f" -> {store(name)}", flush=True)


def corpus() -> tuple[int, int]:
    """How many passages the quiz lookup searched, and how many of the best it hands over."""
    from abstain.retrieval import TRIVIA_JOIN, trivia_paragraphs

    return len(trivia_paragraphs()), TRIVIA_JOIN


def by_lookup(method: str, device: str | None, skip_semantic: bool) -> None:
    """What the lookup handed the quiz questions, and who gets answered, split by whether the answer was in it.

    These questions have no paragraph of their own, so "the lookup was right" means
    here that the text handed to the model contains an accepted answer word for
    word. That is read after the decision, and by nothing that makes one. The
    promises are examined on the same 50 partitions the analysis uses, with the
    same fused score.
    """
    from abstain.conformal.selective import calibrate
    from abstain.experiment import make_splits
    from abstain.scorers.signals import passage_of

    searched, handed_over = corpus()
    records = cli._load_records(store(QUIZ))
    train = cli._load_records(store(QUIZ_TRAIN))
    built = {s.name: s for s in cli._build_scorers(
        records, nli_model=cli.DEFAULT_NLI, skip_semantic=skip_semantic, device=device, train_records=train)}
    fused = built[SCORER]
    scores = np.asarray(fused.score_many(records), dtype=float)
    wrong = np.array([r.loss for r in records]) == 1.0
    has = np.array([bool(r.meta["lookup"]["has_answer"]) for r in records])
    own = np.array([bool(r.meta["lookup"]["hit"]) for r in records])
    by_qid = {r.qid: i for i, r in enumerate(records)}
    everyone = np.ones(len(records), bool)

    def share(mask, of=everyone) -> float:
        return float((mask & of).sum() / of.sum()) if of.any() else float("nan")

    graded = {_key(r.qid): not r.correct for r in cli._load_records(store(QUIZ_MEMORY))}
    missing = [r.qid for r in records if _key(r.qid) not in graded]
    if missing:
        raise SystemExit(f"{len(missing)} looked-up questions are not in {QUIZ_MEMORY} (e.g. {missing[:2]})")
    memory_wrong = np.array([graded[_key(r.qid)] for r in records])

    out = {
        "store": QUIZ, "questions": len(records), "corpus": "trivia",
        "passages_searched": searched, "passages_handed_over": handed_over,
        "mean_words_handed_over": float(np.mean([len(passage_of(r).split()) for r in records])),
        "text_has_an_accepted_answer": share(has),
        "text_has_an_accepted_answer_on_training_questions":
            float(np.mean([bool(r.meta["lookup"]["has_answer"]) for r in train])),
        "best_passage_from_an_own_page": share(own),
        "wrong_unguarded": {
            "looked_up": share(wrong), "from_memory": share(memory_wrong),
            "looked_up_when_the_text_has_the_answer": share(wrong, has),
            "looked_up_when_it_does_not": share(wrong, ~has),
            "from_memory_when_the_text_has_the_answer": share(memory_wrong, has),
            "from_memory_when_it_does_not": share(memory_wrong, ~has),
        },
        # the same questions, both ways
        "both_ways": {
            "right_both_ways": int((~wrong & ~memory_wrong).sum()),
            "made_right_by_the_lookup": int((~wrong & memory_wrong).sum()),
            "made_wrong_by_the_lookup": int((wrong & ~memory_wrong).sum()),
            "wrong_both_ways": int((wrong & memory_wrong).sum()),
        },
        "ranking": {
            "fused_for_a_wrong_answer": _auroc(scores, wrong),
            "lookup_ambiguity_for_a_text_without_the_answer": _auroc(built["lookup_ambiguity"].score_many(records), ~has),
            "lookup_weakness_for_a_text_without_the_answer": _auroc(built["lookup_weakness"].score_many(records), ~has),
            "fused_for_a_text_without_the_answer": _auroc(scores, ~has),
        },
        "fused_weights": dict(sorted(fused.inner.weights.items(), key=lambda kv: -abs(kv[1]))),
        "splits": SPLITS, "promises": [],
    }

    fractions = cli._split_fractions(train)
    ratio = lambda a, b: a / b if b else float("nan")  # noqa: E731
    for alpha in (float(a) for a in PROMISES[QUIZ]):
        tally = dict.fromkeys(("test", "test_has", "answered", "answered_has", "errors", "errors_has"), 0)
        certified = 0
        for k in range(SPLITS):
            parts = make_splits(records, seed=k, **fractions)
            cal_idx = np.array([by_qid[r.qid] for r in parts.calibration])
            test_idx = np.array([by_qid[r.qid] for r in parts.test])
            cal = calibrate(scores[cal_idx], wrong[cal_idx].astype(float), alpha=alpha, delta=0.05, method=method)
            certified += bool(cal.feasible)
            admitted = scores[test_idx] <= cal.threshold if cal.feasible else np.zeros(len(test_idx), bool)
            h, w = has[test_idx], wrong[test_idx]
            tally["test"] += len(test_idx)
            tally["test_has"] += int(h.sum())
            tally["answered"] += int(admitted.sum())
            tally["answered_has"] += int((admitted & h).sum())
            tally["errors"] += int((admitted & w).sum())
            tally["errors_has"] += int((admitted & w & h).sum())
        without = {key: tally[key] - tally[f"{key}_has"] for key in ("test", "answered", "errors")}
        row = {
            "alpha": alpha, "certified_in": certified, "held_out_questions": tally["test"],
            "answered": ratio(tally["answered"], tally["test"]), "wrong": ratio(tally["errors"], tally["answered"]),
            "answers_whose_text_had_the_answer": ratio(tally["answered_has"], tally["answered"]),
            "wrong_when_it_had": ratio(tally["errors_has"], tally["answered_has"]),
            "wrong_when_it_had_not": ratio(without["errors"], without["answered"]),
            "answered_of_texts_with_the_answer": ratio(tally["answered_has"], tally["test_has"]),
            "answered_of_texts_without": ratio(without["answered"], without["test"]),
            "counts": {**tally, **{f"{key}_without": value for key, value in without.items()}},
        }
        out["promises"].append(row)
        print(f"  promise {alpha:.0%}: certified in {certified} of {SPLITS}; answered {row['answered']:.1%} at "
              f"{row['wrong']:.1%} wrong; {row['answers_whose_text_had_the_answer']:.1%} of the answers had the "
              f"answer in the text ({row['wrong_when_it_had']:.1%} of those wrong, "
              f"{row['wrong_when_it_had_not']:.1%} of the rest); answered "
              f"{row['answered_of_texts_with_the_answer']:.1%} of questions whose text had the answer and "
              f"{row['answered_of_texts_without']:.1%} of the others", flush=True)

    unguarded = out["wrong_unguarded"]
    print(f"  the text has an accepted answer for {out['text_has_an_accepted_answer']:.1%} of {len(records)} "
          f"questions; wrong unguarded {unguarded['looked_up']:.1%} (from memory {unguarded['from_memory']:.1%}); "
          f"{unguarded['looked_up_when_the_text_has_the_answer']:.1%} when the text has it, "
          f"{unguarded['looked_up_when_it_does_not']:.1%} when it does not", flush=True)
    path = ROUND6 / f"{QUIZ}_by_lookup.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {path}", flush=True)


def steps(method: str, device: str | None, skip_semantic: bool = False) -> list[tuple[str, Path, object]]:
    """(name, the file the step writes, a function giving `abstain` arguments or a callable)."""
    common = ["--method", method] + (["--device", device] if device else [])
    common += ["--no-semantic"] if skip_semantic else []
    new_rule = ["--grader", NEW_GRADER]
    plan: list[tuple[str, Path, object]] = []

    def analyze(name, alpha, *, tag=None, extra=()):
        label = f"{name} at {alpha}" + (f" ({tag})" if tag else "")
        report = ROUND6 / f"{name}{'_' + tag if tag else ''}_alpha{float(alpha):g}_{method}_report.json"
        plan.append((
            label, report,
            lambda: ["analyze", "--store", store(name), "--train", *stores(TRAINING[name]), "--alpha", alpha,
                     "--sweep-scorer", SCORER, *(["--tag", tag] if tag else []), *extra, *common],
        ))

    def grouped(name, alpha, *, merged=False, extra=(), label=None):
        """One threshold beside one per kind; `merged` gives passages handed over one, and looked up another."""
        tail = label or ("given and looked up apart" if merged else "kind by kind")
        out = ROUND6 / f"{name}_groups{'_merged' if merged else ''}_alpha{float(alpha):g}.json"
        plan.append((
            f"{name} at {alpha}, {tail}", out,
            lambda: ["groups", "--store", store(name), "--train", *stores(TRAINING[name]), "--scorer", SCORER,
                     "--alpha", alpha, *(GIVEN_OR_LOOKED_UP if merged else []), *extra, *common],
        ))

    def when_ready(*names):
        """A step that is a function waits for its question sets like any other."""
        return lambda work: None if waiting_for(stores(names)) else work

    def pooled(name):
        sources = [source for source, _ in KINDS[name]]
        plan.append((f"{name}, as a store", Path(store(name)), lambda: when_ready(*sources)(lambda: pool(name))))

    # Part K: both draws of explanation questions, as one set. The new grader, then the old for the record.
    pooled(EXPLAIN_BOTH)
    explain = ["--sweep", EXPLAIN_SWEEP, "--no-plots"]
    analyze(EXPLAIN_BOTH, EXPLAIN_PROMISE, tag=NEW_GRADER, extra=[*new_rule, *explain])
    analyze(EXPLAIN_BOTH, EXPLAIN_PROMISE, extra=explain)
    grouped(EXPLAIN_BOTH, EXPLAIN_PROMISE, extra=new_rule, label="draw by draw")
    # a certificate on all 5,240, and what it does on the fresh test's 407, which have several references each
    issued = ROUND6 / f"{EXPLAIN_BOTH}_{NEW_GRADER}.calib.json"
    plan.append((
        "explanation certificate, both draws", issued,
        lambda: ["certify", "--store", store(EXPLAIN_BOTH), "--train", *stores(TRAINING[EXPLAIN_BOTH]),
                 "--scorer", SCORER, "--alpha", EXPLAIN_PROMISE, "--out", str(issued), *new_rule, *common],
    ))
    for label, grader, suffix in (
        ("that certificate on the fresh test's explanation questions", new_rule, ""),
        ("that certificate on those questions, graded by the old rule", [], "_old_grader"),
    ):
        out = ROUND6 / f"check_{EXPLAIN_BOTH}_{NEW_GRADER}_on_{EARLIER_EXPLANATION.stem}{suffix}.json"
        plan.append((
            label, out,
            lambda grader=grader, out=out: [
                "check", "--calibration", str(issued), "--store", str(EARLIER_EXPLANATION),
                "--out", str(out), *grader, *common,
            ] if issued.exists() else None,
        ))

    def explanations_read(name, how):
        """Part K's set with labels checked by reading, a certificate on it, and that certificate on the
        outside questions, whose labels were not read."""
        analyze(name, EXPLAIN_PROMISE, tag=NEW_GRADER, extra=[*new_rule, *explain])
        read_issued = ROUND6 / f"{name}_{NEW_GRADER}.calib.json"
        plan.append((
            f"explanation certificate, {how}", read_issued,
            lambda: ["certify", "--store", store(name), "--train", *stores(TRAINING[name]),
                     "--scorer", SCORER, "--alpha", EXPLAIN_PROMISE, "--out", str(read_issued), *new_rule, *common],
        ))
        for label, grader, suffix in (
            (f"the {how.replace(' ', '-', 1)} certificate on the fresh test's explanation questions", new_rule, ""),
            (f"the {how.replace(' ', '-', 1)} certificate on those questions, graded by the old rule", [], "_old_grader"),
        ):
            out = ROUND6 / f"check_{name}_{NEW_GRADER}_on_{EARLIER_EXPLANATION.stem}{suffix}.json"
            plan.append((
                label, out,
                lambda grader=grader, out=out: [
                    "check", "--calibration", str(read_issued), "--store", str(EARLIER_EXPLANATION),
                    "--out", str(out), *grader, *common,
                ] if read_issued.exists() else None,
            ))

    # Part N: one reader's verdicts
    explanations_read(EXPLAIN_READ, "labels read")

    # Part L: round 5's mixed set at the strict promises, one threshold for passages given and one for looked up
    for alpha in PROMISES[MIXED]:
        grouped(MIXED, alpha, merged=True)

    # Part J: quiz questions from memory, then the same questions looked up
    quiz = ["--sweep", QUIZ_SWEEP]
    for alpha in PROMISES[QUIZ_MEMORY]:
        analyze(QUIZ_MEMORY, alpha, extra=[*quiz, "--no-plots"])
    for alpha in PROMISES[QUIZ]:
        analyze(QUIZ, alpha, extra=quiz)
    ready = when_ready(QUIZ, QUIZ_TRAIN, QUIZ_MEMORY)
    quiz_certificate = ROUND6 / f"{QUIZ}.calib.json"
    plan.append((
        f"{QUIZ} certificate", quiz_certificate,
        lambda: ["certify", "--store", store(QUIZ), "--train", *stores(TRAINING[QUIZ]), "--scorer", SCORER,
                 "--alpha", QUIZ_CERTIFICATE, "--out", str(quiz_certificate), *common],
    ))
    plan.append((
        f"{QUIZ}, by whether the text had the answer", ROUND6 / f"{QUIZ}_by_lookup.json",
        lambda: ready(lambda: by_lookup(method, device, skip_semantic)),
    ))

    # Part J, last step: every kind of question pooled, the quiz kind with it
    pooled(ANYTHING)
    for alpha in PROMISES[ANYTHING]:
        analyze(ANYTHING, alpha)
    for alpha in PROMISES[ANYTHING]:
        grouped(ANYTHING, alpha)
        grouped(ANYTHING, alpha, merged=True)

    # Part P: part N over again, with a label changed only where two readings agree (bench/read_labels.py agree)
    explanations_read(EXPLAIN_TWICE, "labels read twice")

    # Part O: the mixed set read the same way. A certificate on all of it fixes the score that
    # ranks what is read; then part L's promises on the labels the two readings agree on.
    mixed_issued = ROUND6 / f"{MIXED}.calib.json"
    plan.append((
        f"{MIXED} certificate, to rank what is read", mixed_issued,
        lambda: ["certify", "--store", store(MIXED), "--train", *stores(TRAINING[MIXED]), "--scorer", SCORER,
                 "--alpha", MIXED_CERTIFICATE, "--out", str(mixed_issued), *common],
    ))
    for alpha in PROMISES[MIXED]:
        grouped(MIXED_TWICE, alpha, merged=True)

    # Part Q: the looked-up quiz questions with the labels two readings agree on, over part J's promises
    analyze(QUIZ_TWICE, QUIZ_CERTIFICATE, extra=[*quiz, "--no-plots"])
    return plan


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--method", default=cli.DEFAULT_METHOD)
    parser.add_argument("--device", default=None, help="where the entailment model runs")
    parser.add_argument("--only", nargs="*", help="run only steps whose name contains one of these")
    parser.add_argument("--list", action="store_true", help="show the steps and stop")
    parser.add_argument("--no-semantic", action="store_true",
                        help="leave the entailment model out: for a smoke run, not for results")
    parser.add_argument("--pause-at", type=float, default=75.0, help="GPU C at which the entailment model pauses")
    parser.add_argument("--resume-at", type=float, default=68.0, help="GPU C at which it resumes")
    parser.add_argument("--log", default="analysis.log", help="the log's name under artifacts/round6/")
    args = parser.parse_args(argv)
    cli.ANALYSIS_PAUSE_AT, cli.ANALYSIS_RESUME_AT = args.pause_at, args.resume_at

    plan = steps(args.method, args.device, args.no_semantic)
    if args.list:
        for name, output, _ in plan:
            print(f"[{'x' if output.exists() else ' '}] {name:<66} {output.name}")
        return {}

    ROUND6.mkdir(parents=True, exist_ok=True)
    # Entailment judgements for every earlier question are already on disk; this
    # round starts from a copy of round 5's and adds its own.
    for cache in ROUND5.glob("*.deberta-*.json"):
        if not (ROUND6 / cache.name).exists():
            shutil.copy2(cache, ROUND6 / cache.name)
    cli.ARTIFACTS = ROUND6

    outcome = {}
    with (ROUND6 / args.log).open("a", encoding="utf-8") as log, \
            contextlib.redirect_stdout(Tee(sys.stdout, log)):
        print(f"\n================ round 6, {time.strftime('%Y-%m-%d %H:%M')} ================", flush=True)
        for name, output, build in plan:
            if args.only and not any(piece in name for piece in args.only):
                continue
            if output.exists():
                print(f"\n######## {name}: already done ({output.name})", flush=True)
                outcome[name] = "already done"
                continue
            started = time.time()
            heading = f"\n######## {name}"
            try:
                work = build()
                if work is None:
                    print(f"{heading}: skipped, an earlier step or a question set is not there yet", flush=True)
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
