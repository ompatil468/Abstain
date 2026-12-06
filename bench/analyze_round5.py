"""Round 5, parts F to I: every step artifacts/round5/PROTOCOL.md lists, once.

    python bench/analyze_round5.py            # run what has not been run yet
    python bench/analyze_round5.py --list     # show the steps and which are done

Part G is explanation questions again, on 2,240 new ones, under the grader every
earlier round used and under the one that round 5's reading of confident "wrong"
answers led to (`--grader clause`), side by side on the same answers. Part I puts
the two draws of science questions with a passage together. Part F asks the
passage-removed questions once more, with a passage that was looked up instead
of remembered or handed over; part H does the same for the science questions
that round 4's mixed set answered from memory, and then mixes the kinds again.

Each step writes one file under artifacts/round5/ and is skipped once that file
exists. A step is also skipped while its question set is still being generated:
a result on the first half of a set is not the result the protocol describes.
Everything printed is also appended to artifacts/round5/analysis.log.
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
from abstain.eval.correctness import GRADERS
from abstain.thermal import TooHot

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_all import Tee  # noqa: E402

ARTIFACTS = Path("artifacts")
ROUND4 = ARTIFACTS / "round4"
ROUND5 = ARTIFACTS / "round5"
SCORER = "fused"
NEW_GRADER = "clause"
EXPLAIN = "squad_explain_fresh2"
LOOKUP, LOOKUP_TRAIN = "squad_lookup_fresh", "squad_lookup_train"
SCIENCE_LOOKUP, SCIENCE_LOOKUP_TRAIN = "sciq_lookup_fresh", "sciq_lookup_train"
# stores this round puts together itself, under artifacts/round5/
MIXED, EVERY, BOTH_DRAWS = "mixed_lookup", "every_kind", "sciq_open_both_draws"
# round 4's mix again, from the science questions that were also looked up: a check on the rerun
MIXED_BEFORE = "mixed_memory"

# every retired question that has a passage, handed over or looked up
WITH_A_PASSAGE = ["squad_open_train", "squad_open", "sciq_open_train", "sciq_open", LOOKUP_TRAIN, SCIENCE_LOOKUP_TRAIN]
# evaluation store -> the stores its score is fitted on (PROTOCOL.md)
TRAINING = {
    EXPLAIN: ["squad_open_train", "squad_open"],
    LOOKUP: [LOOKUP_TRAIN], SCIENCE_LOOKUP: [SCIENCE_LOOKUP_TRAIN],
    MIXED: WITH_A_PASSAGE, EVERY: WITH_A_PASSAGE,
    # round 4's own score for its mix: every retired question of every kind
    MIXED_BEFORE: ["squad_open_train", "squad_open", "sciq_train", "sciq", "sciq_open_train", "sciq_open",
                   "squad_closed_train", "squad_closed"],
    # the fresh test's science score: the only one neither draw helped to fit
    BOTH_DRAWS: ["sciq_open_train", "sciq_open"],
}
PROMISES = {
    EXPLAIN: ["0.05", "0.075", "0.10"], LOOKUP: ["0.05", "0.10", "0.20"], SCIENCE_LOOKUP: ["0.05", "0.10", "0.20"],
    MIXED: ["0.05", "0.10"], EVERY: ["0.05", "0.10"], BOTH_DRAWS: ["0.05", "0.03", "0.02"],
    MIXED_BEFORE: ["0.05", "0.10"],
}
EXPECTED = {EXPLAIN: 2240, LOOKUP: 2000, LOOKUP_TRAIN: 1000, SCIENCE_LOOKUP: 3002, SCIENCE_LOOKUP_TRAIN: 800}
# What each pooled store is made of: (store, what the kind is called). In the pool of
# every kind a general question is taken once: looked up if it is one of part F's
# 2,000, with its passage handed over otherwise.
KINDS = {
    MIXED: (("squad_open_fresh", "general_passage"), ("sciq_open_fresh", "science_passage"),
            (SCIENCE_LOOKUP, "science_lookup")),
    EVERY: (("squad_open_fresh", "general_passage"), (LOOKUP, "general_lookup"),
            ("sciq_open_fresh", "science_passage"), (SCIENCE_LOOKUP, "science_lookup")),
    BOTH_DRAWS: (("sciq_open_fresh", "first_draw"), ("sciq_open_fresh2", "second_draw")),
    # the science questions answered from memory, but only the ones that were also looked up
    MIXED_BEFORE: (("squad_open_fresh", "general_passage"), ("sciq_open_fresh", "science_passage"),
                   ("sciq_fresh", "science_memory")),
}
GIVEN_OR_LOOKED_UP = ["--merge", "given=general_passage,science_passage", "--rest", "looked_up"]
# the 407 explanation questions of the fresh test, written out by round 4
EARLIER_EXPLANATION = ROUND4 / "squad_open_fresh_explanation.jsonl"
GRADER_EFFECT = "grader_effect.json"
# Part G, step 4: every fresh set an earlier round reported, and the one the rule was read on.
REPORTED_FRESH = ("squad_open_fresh", "squad_closed_fresh", "sciq_open_fresh", "sciq_fresh",
                  "sciq_open_fresh2", "trivia_fresh", "squad_explain_fresh")
READ_FOR_THE_RULE = ("squad_explain_fresh",)
# a looked-up set -> (what it searched, the same questions from memory, the same with the right passage or None)
LOOKED_UP = {
    LOOKUP: ("squad", "squad_closed_fresh", "squad_open_fresh"),
    SCIENCE_LOOKUP: ("sciq", "sciq_fresh", None),
}
SPLITS = 50


def store(name: str) -> str:
    return str((ROUND5 if name in KINDS else ARTIFACTS) / f"{name}.jsonl")


def stores(names) -> list[str]:
    return [store(n) for n in names]


def certificate(name: str, grader: str | None = None) -> Path:
    return ROUND5 / f"{name}{'_' + grader if grader else ''}.calib.json"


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


def certify_strictest(name: str, out: Path, common: list[str], extra=()) -> None:
    """A certificate on every question of a set, at the strictest of its promises that can be issued."""
    for alpha in PROMISES[name]:
        try:
            cli.main(["certify", "--store", store(name), "--train", *stores(TRAINING[name]),
                      "--scorer", SCORER, "--alpha", alpha, "--out", str(out), *extra, *common])
        except SystemExit as exc:
            print(f"  no certificate at {float(alpha):.1%}: {exc}", flush=True)
            continue
        if out.exists():
            return
    print(f"  {name} cannot be certified at any of {', '.join(PROMISES[name])}", flush=True)


def _key(qid: str) -> str:
    """What a question is called in every set that asks it: its id without the set's name."""
    return qid.split(":", 1)[1]


def pool(name: str) -> None:
    """Several stores as one, each record marked with its kind instead of its question type."""
    def keys(source_name: str) -> set[str]:
        with open(store(source_name), encoding="utf-8") as source:
            return {_key(json.loads(line)["qid"]) for line in source if line.strip()}

    looked_up = keys(LOOKUP) if name == EVERY else set()
    same_science = keys(SCIENCE_LOOKUP) if name == MIXED_BEFORE else set()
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
                    if kind == "science_memory" and _key(row["qid"]) not in same_science:
                        continue  # the comparison is on the same science questions, answered both ways
                    row["meta"] = {**(row.get("meta") or {}), "question_type": row.get("group")}
                    row["group"] = kind
                    out.write(json.dumps(row) + "\n")
                    counts[kind] = counts.get(kind, 0) + 1
    total = sum(counts.values())
    print("  " + ", ".join(f"{kind}: {n:,} ({n / total:.0%})" for kind, n in counts.items())
          + f" -> {store(name)}", flush=True)


def grader_effect() -> None:
    """Part G, step 4: the share graded wrong under the old rule and the new, set by set. Grading only."""
    new = GRADERS[NEW_GRADER]
    rows = []
    for name in (*REPORTED_FRESH, EXPLAIN):
        records = cli._load_records(store(name))  # graded by the frozen rule
        old = np.array([not r.correct for r in records])
        now = np.array([not new.grade_record(r) for r in records])
        row = {
            "store": name, "n": len(records), "wrong_old": float(old.mean()), "wrong_new": float(now.mean()),
            "made_right": int((old & ~now).sum()), "made_wrong": int((~old & now).sum()),
            "the_rule_was_read_on_these": name in READ_FOR_THE_RULE, "new_this_round": name == EXPLAIN,
        }
        rows.append(row)
        print(f"  {name:<22} {row['n']:>5} questions: {row['wrong_old']:.1%} wrong under the old rule, "
              f"{row['wrong_new']:.1%} under the new ({row['made_right']} answers made right, "
              f"{row['made_wrong']} made wrong)", flush=True)
    out = ROUND5 / GRADER_EFFECT
    out.write_text(json.dumps({"old": "short_answer", "new": NEW_GRADER, "sets": rows}, indent=2), encoding="utf-8")
    print(f"\nwrote {out}", flush=True)


def corpus_size(corpus: str) -> int:
    """How many paragraphs a lookup searched."""
    from abstain.retrieval import CORPORA

    return len(CORPORA[corpus]())


def _auroc(scores, positive) -> float:
    """The chance that a positive item scores above a negative one (ties count half)."""
    from scipy.stats import rankdata

    scores, positive = np.asarray(scores, float), np.asarray(positive, bool)
    if positive.all() or not positive.any():
        return float("nan")
    ranks = rankdata(scores)
    n_pos = int(positive.sum())
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(scores) - n_pos)))


def by_lookup(name: str, method: str, device: str | None, skip_semantic: bool) -> None:
    """What the lookup found for a set, and who gets answered, split by whether it found the right paragraph.

    The promises are examined on the same 50 partitions the analysis uses (seeds 0
    to 49, the same share for calibration, the same search), with the same fused
    score. Whether the lookup was right is read here, after the decision, and by
    nothing that makes one.
    """
    from abstain.conformal.selective import calibrate
    from abstain.experiment import make_splits

    corpus, from_memory, right_passage = LOOKED_UP[name]
    records = cli._load_records(store(name))
    train = cli._load_records(store(TRAINING[name][0]))
    built = {s.name: s for s in cli._build_scorers(
        records, nli_model=cli.DEFAULT_NLI, skip_semantic=skip_semantic, device=device, train_records=train)}
    fused = built[SCORER]
    scores = np.asarray(fused.score_many(records), dtype=float)
    wrong = np.array([r.loss for r in records]) == 1.0
    hit = np.array([bool(r.meta["lookup"]["hit"]) for r in records])
    by_qid = {r.qid: i for i, r in enumerate(records)}
    everyone = np.ones(len(records), bool)

    def share(mask, of=everyone) -> float:
        return float((mask & of).sum() / of.sum()) if of.any() else float("nan")

    def the_same_questions(other: str) -> np.ndarray:
        """Whether each of these questions was answered wrongly in another set that asks it."""
        graded = {_key(r.qid): not r.correct for r in cli._load_records(store(other))}
        missing = [r.qid for r in records if _key(r.qid) not in graded]
        if missing:
            raise SystemExit(f"{len(missing)} looked-up questions are not in {other} (e.g. {missing[:2]})")
        return np.array([graded[_key(r.qid)] for r in records])

    unguarded = {
        "looked_up": share(wrong), "from_memory": share(the_same_questions(from_memory)),
        "looked_up_when_lookup_right": share(wrong, hit), "looked_up_when_lookup_wrong": share(wrong, ~hit),
    }
    out = {
        "store": name, "questions": len(records), "corpus": corpus, "paragraphs_searched": corpus_size(corpus),
        "lookup_right": share(hit),
        "lookup_right_on_training_questions": float(np.mean([bool(r.meta["lookup"]["hit"]) for r in train])),
        "wrong_unguarded": unguarded,
        "right_although_lookup_wrong": int((~wrong & ~hit).sum()),
    }
    if right_passage:
        given_wrong = the_same_questions(right_passage)
        unguarded["right_passage_given"] = share(given_wrong)
        # of the answers that are wrong with a looked-up passage, how many were right when the passage was given
        out["wrong_looked_up_but_right_when_given"] = int((wrong & ~given_wrong).sum())
        out["wrong_looked_up_and_wrong_when_given"] = int((wrong & given_wrong).sum())
    if all("has_answer" in r.meta["lookup"] for r in records):
        has = np.array([bool(r.meta["lookup"]["has_answer"]) for r in records])
        out["returned_paragraph_has_the_answer"] = share(has)
        out["has_the_answer_when_lookup_wrong"] = share(has, ~hit)
        unguarded["looked_up_when_paragraph_has_the_answer"] = share(wrong, has)
        unguarded["looked_up_when_it_does_not"] = share(wrong, ~has)
    out["ranking"] = {
        "fused_for_a_wrong_answer": _auroc(scores, wrong),
        "lookup_ambiguity_for_a_wrong_lookup": _auroc(built["lookup_ambiguity"].score_many(records), ~hit),
        "lookup_weakness_for_a_wrong_lookup": _auroc(built["lookup_weakness"].score_many(records), ~hit),
        "fused_for_a_wrong_lookup": _auroc(scores, ~hit),
    }
    out["fused_weights"] = dict(sorted(fused.inner.weights.items(), key=lambda kv: -abs(kv[1])))
    out["splits"], out["promises"] = SPLITS, []

    fractions = cli._split_fractions(train)
    ratio = lambda a, b: a / b if b else float("nan")  # noqa: E731
    for alpha in (float(a) for a in PROMISES[name]):
        tally = dict.fromkeys(("test", "test_hit", "answered", "answered_hit", "errors", "errors_hit"), 0)
        certified = 0
        for k in range(SPLITS):
            parts = make_splits(records, seed=k, **fractions)
            cal_idx = np.array([by_qid[r.qid] for r in parts.calibration])
            test_idx = np.array([by_qid[r.qid] for r in parts.test])
            cal = calibrate(scores[cal_idx], wrong[cal_idx].astype(float), alpha=alpha, delta=0.05, method=method)
            certified += bool(cal.feasible)
            admitted = scores[test_idx] <= cal.threshold if cal.feasible else np.zeros(len(test_idx), bool)
            h, w = hit[test_idx], wrong[test_idx]
            tally["test"] += len(test_idx)
            tally["test_hit"] += int(h.sum())
            tally["answered"] += int(admitted.sum())
            tally["answered_hit"] += int((admitted & h).sum())
            tally["errors"] += int((admitted & w).sum())
            tally["errors_hit"] += int((admitted & w & h).sum())
        miss = {key: tally[key] - tally[f"{key}_hit"] for key in ("test", "answered", "errors")}
        row = {
            "alpha": alpha, "certified_in": certified, "held_out_questions": tally["test"],
            "answered": ratio(tally["answered"], tally["test"]), "wrong": ratio(tally["errors"], tally["answered"]),
            "answers_from_a_right_lookup": ratio(tally["answered_hit"], tally["answered"]),
            "wrong_when_lookup_right": ratio(tally["errors_hit"], tally["answered_hit"]),
            "wrong_when_lookup_wrong": ratio(miss["errors"], miss["answered"]),
            "answered_of_right_lookups": ratio(tally["answered_hit"], tally["test_hit"]),
            "answered_of_wrong_lookups": ratio(miss["answered"], miss["test"]),
            "counts": {**tally, **{f"{key}_miss": value for key, value in miss.items()}},
        }
        out["promises"].append(row)
        print(f"  promise {alpha:.0%}: certified in {certified} of {SPLITS}; answered {row['answered']:.1%} at "
              f"{row['wrong']:.1%} wrong; {row['answers_from_a_right_lookup']:.1%} of the answers came with the right "
              f"paragraph ({row['wrong_when_lookup_right']:.1%} of those wrong) and the rest with a wrong one "
              f"({row['wrong_when_lookup_wrong']:.1%} wrong); answered {row['answered_of_right_lookups']:.1%} of "
              f"right lookups and {row['answered_of_wrong_lookups']:.1%} of wrong ones", flush=True)

    print(f"  lookup right for {out['lookup_right']:.1%} of {len(records)} questions; wrong unguarded "
          f"{unguarded['looked_up']:.1%} (from memory {unguarded['from_memory']:.1%}); "
          f"{unguarded['looked_up_when_lookup_right']:.1%} when the lookup was right, "
          f"{unguarded['looked_up_when_lookup_wrong']:.1%} when it was not", flush=True)
    path = ROUND5 / f"{name}_by_lookup.json"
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
        report = ROUND5 / f"{name}{'_' + tag if tag else ''}_alpha{float(alpha):g}_{method}_report.json"
        plan.append((
            label, report,
            lambda: ["analyze", "--store", store(name), "--train", *stores(TRAINING[name]), "--alpha", alpha,
                     "--sweep-scorer", SCORER, *(["--tag", tag] if tag else []), *extra, *common],
        ))

    def grouped(name, alpha, *, merged=False):
        """One threshold beside one per kind; `merged` gives passages handed over one, and looked up another."""
        tail = "given and looked up apart" if merged else "kind by kind"
        out = ROUND5 / f"{name}_groups{'_merged' if merged else ''}_alpha{float(alpha):g}.json"
        plan.append((
            f"{name} at {alpha}, {tail}", out,
            lambda: ["groups", "--store", store(name), "--train", *stores(TRAINING[name]), "--scorer", SCORER,
                     "--alpha", alpha, *(GIVEN_OR_LOOKED_UP if merged else []), *common],
        ))

    def when_ready(*names):
        """A step that is a function waits for its question sets like any other."""
        return lambda work: None if waiting_for(stores(names)) else work

    def pooled(name):
        sources = [source for source, _ in KINDS[name]] + ([SCIENCE_LOOKUP] if name == MIXED_BEFORE else [])
        plan.append((f"{name}, as a store", Path(store(name)), lambda: when_ready(*sources)(lambda: pool(name))))

    def looked_up(name):
        """The promises, a certificate, and the answers split by whether the lookup was right."""
        for alpha in PROMISES[name]:
            analyze(name, alpha)
        ready = when_ready(name, *TRAINING[name])
        out = certificate(name)
        plan.append((
            f"{name} certificate", out,
            lambda: ready(lambda: certify_strictest(name, out, common)),
        ))
        plan.append((
            f"{name}, by whether the lookup was right", ROUND5 / f"{name}_by_lookup.json",
            lambda: ready(lambda: by_lookup(name, method, device, skip_semantic)),
        ))

    # Part G, step 1: the old grader. Step 2: the new one, training answers regraded too.
    for alpha in PROMISES[EXPLAIN]:
        analyze(EXPLAIN, alpha)
    for alpha in PROMISES[EXPLAIN]:
        analyze(EXPLAIN, alpha, tag=NEW_GRADER, extra=[*new_rule, "--no-plots"])
    # Step 3: a certificate under each grader, and each on the fresh test's explanation questions
    ready = when_ready(EXPLAIN)
    old_certificate, new_certificate = certificate(EXPLAIN), certificate(EXPLAIN, NEW_GRADER)
    plan.append((
        "explanation certificate, old grader", old_certificate,
        lambda: ready(lambda: certify_strictest(EXPLAIN, old_certificate, common)),
    ))
    plan.append((
        "explanation certificate, new grader", new_certificate,
        lambda: ready(lambda: certify_strictest(EXPLAIN, new_certificate, common, new_rule)),
    ))
    earlier = EARLIER_EXPLANATION.stem
    for label, issued, grader, suffix in (
        ("old-grader certificate on the fresh test's explanation questions", old_certificate, [], ""),
        ("new-grader certificate on the fresh test's explanation questions", new_certificate, new_rule, ""),
        # the new certificate's answers, as the old rule grades them: the same answers, the other verdict
        ("new-grader certificate on those questions, graded by the old rule", new_certificate, [], "_old_grader"),
    ):
        out = ROUND5 / f"check_{issued.name.replace('.calib.json', '')}_on_{earlier}{suffix}.json"
        plan.append((
            label, out,
            lambda issued=issued, grader=grader, out=out: [
                "check", "--calibration", str(issued), "--store", str(EARLIER_EXPLANATION),
                "--out", str(out), *grader, *common,
            ] if issued.exists() else None,
        ))
    # Step 4: what the new rule changes on every set already reported
    plan.append((
        "what the new grading rule changes, set by set", ROUND5 / GRADER_EFFECT,
        lambda: when_ready(EXPLAIN)(grader_effect),
    ))

    # Part I: both draws of science questions with a passage, as one set
    pooled(BOTH_DRAWS)
    for alpha in PROMISES[BOTH_DRAWS]:
        analyze(BOTH_DRAWS, alpha)
    for alpha in PROMISES[BOTH_DRAWS]:
        grouped(BOTH_DRAWS, alpha)

    # Part F: general questions with the passage looked up. Part H, step 1: science questions.
    looked_up(LOOKUP)
    looked_up(SCIENCE_LOOKUP)

    # Part H, step 2, first what it is compared with: round 4's mix and round 4's score, on the
    # same science questions answered from memory.
    pooled(MIXED_BEFORE)
    for alpha in PROMISES[MIXED_BEFORE]:
        analyze(MIXED_BEFORE, alpha, extra=["--no-plots"])
    for alpha in PROMISES[MIXED_BEFORE]:
        grouped(MIXED_BEFORE, alpha)

    # Part H, step 2: round 4's mixed set with the from-memory kind looked up. Step 3: every kind.
    for name in (MIXED, EVERY):
        pooled(name)
        for alpha in PROMISES[name]:
            analyze(name, alpha)
        for alpha in PROMISES[name]:
            grouped(name, alpha)
            grouped(name, alpha, merged=True)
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
    parser.add_argument("--pause-at", type=float, default=75.0, help="GPU C at which the entailment model pauses")
    parser.add_argument("--resume-at", type=float, default=68.0, help="GPU C at which it resumes")
    args = parser.parse_args(argv)
    cli.ANALYSIS_PAUSE_AT, cli.ANALYSIS_RESUME_AT = args.pause_at, args.resume_at

    plan = steps(args.method, args.device, args.no_semantic)
    if args.list:
        for name, output, _ in plan:
            print(f"[{'x' if output.exists() else ' '}] {name:<66} {output.name}")
        return {}

    ROUND5.mkdir(parents=True, exist_ok=True)
    # Entailment judgements for every earlier question are already on disk; this
    # round starts from a copy of round 4's and adds its own.
    for cache in ROUND4.glob("*.deberta-*.json"):
        if not (ROUND5 / cache.name).exists():
            shutil.copy2(cache, ROUND5 / cache.name)
    cli.ARTIFACTS = ROUND5

    outcome = {}
    with (ROUND5 / "analysis.log").open("a", encoding="utf-8") as log, \
            contextlib.redirect_stdout(Tee(sys.stdout, log)):
        print(f"\n================ round 5, {time.strftime('%Y-%m-%d %H:%M')} ================", flush=True)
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
