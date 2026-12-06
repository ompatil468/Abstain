"""Round 6, part R: two routes to an answer, and the surer one taken.

    python bench/two_routes.py quiz              # writes artifacts/round6/two_routes_quiz.json, once
    python bench/two_routes.py general science   # the two other kinds that have been asked both ways
    python bench/two_routes.py --rule agree quiz general science    # part S, below

Every looked-up question in this project has also been asked from memory, and
each way has its own fused score, fitted on its own training questions. A fused
score is a predicted chance that the answer is wrong. So a system that asks both
ways can keep the answer whose predicted chance is lower, and that lower chance
is its score. There is nothing to fit and nothing to choose: ties go to the
looked-up answer.

Part S, written after part R's result: never swap the answer. Give the looked-up
answer always, and where the from-memory answer agrees with it multiply its score
by the from-memory answer's. Again nothing is fitted.

The combined score is a fixed function of a question, like any other score here,
so a threshold calibrated on it carries the same guarantee. It is measured on
stored answers, with the 50 partitions and the search the rest of the round
uses. Nothing is generated. Each kind writes one file and is skipped once that
file exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from abstain import cli

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_round5 import _auroc, _key  # noqa: E402

ARTIFACTS = Path("artifacts")
ROUND6 = ARTIFACTS / "round6"
SCORER = "fused"
SPLITS = 50
SWEEP = (0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)
# kind -> (asked from memory, the questions that score learns from, looked up, the questions that score learns from)
KINDS = {
    "quiz": ("trivia_wiki_fresh", "trivia_train", "trivia_lookup_fresh", "trivia_lookup_train"),
    "general": ("squad_closed_fresh", "squad_closed_train", "squad_lookup_fresh", "squad_lookup_train"),
    "science": ("sciq_fresh", "sciq_train", "sciq_lookup_fresh", "sciq_lookup_train"),
}
SYSTEMS = ("looked_up", "from_memory", "the_surer_of_the_two")
RULE = ("ask both ways; keep the from-memory answer only if its fused score (a predicted chance of being wrong) is "
        "strictly lower than the looked-up answer's; the lower of the two is the system's score")


def surer(looked, looked_wrong, remembered, remembered_wrong):
    """The combined system's score and label for each question, and which answers it took from memory."""
    looked, remembered = np.asarray(looked, dtype=float), np.asarray(remembered, dtype=float)
    from_memory = remembered < looked
    wrong = np.where(from_memory, np.asarray(remembered_wrong, dtype=bool), np.asarray(looked_wrong, dtype=bool))
    return np.where(from_memory, remembered, looked), wrong, from_memory


def agreeing(looked_answers, remembered_answers) -> np.ndarray:
    """Whether a question's two answers say the same thing: the frozen grading rule, each as the other's reference."""
    from abstain.eval.correctness import GRADERS

    rule = GRADERS["short_answer"]
    return np.array([bool(a.strip()) and bool(b.strip()) and bool(rule.grade(a, [b]) or rule.grade(b, [a]))
                     for a, b in zip(looked_answers, remembered_answers)], dtype=bool)


def sharpened(looked, remembered, agree) -> np.ndarray:
    """The looked-up answer's score, multiplied by the from-memory answer's where the two answers agree.

    The answer given is always the looked-up one. Agreement can only lower its
    score, and by more the surer the from-memory answer was.
    """
    looked = np.asarray(looked, dtype=float)
    return np.where(np.asarray(agree, dtype=bool), looked * np.asarray(remembered, dtype=float), looked)


def sweep(scores, wrong, partitions, alphas, *, method: str = "fallback", delta: float = 0.05, subset=None) -> list[dict]:
    """What abstain.experiment's sweep reports for a fixed score, over the given (calibration, test) index pairs.

    With `subset`, a mask over the questions, each row also says how much of that
    subset is answered and how often those answers are wrong, pooled over the
    partitions.
    """
    from abstain.conformal.selective import calibrate
    from abstain.eval.risk_coverage import coverage_at_risk

    scores, losses = np.asarray(scores, dtype=float), np.asarray(wrong, dtype=float)
    rows = []
    for alpha in alphas:
        coverage, risk, ceiling, certified = [], [], [], []
        inside = dict.fromkeys(("test", "answered", "errors"), 0)
        for cal_idx, test_idx in partitions:
            cal = calibrate(scores[cal_idx], losses[cal_idx], alpha=alpha, delta=delta, method=method)
            admitted = scores[test_idx] <= cal.threshold
            certified.append(bool(cal.feasible))
            coverage.append(float(admitted.mean()))
            ceiling.append(coverage_at_risk(scores[test_idx], losses[test_idx], alpha))
            if admitted.any():
                risk.append(float(losses[test_idx][admitted].mean()))
            if subset is not None:
                member = np.asarray(subset, dtype=bool)[test_idx]
                inside["test"] += int(member.sum())
                inside["answered"] += int((admitted & member).sum())
                inside["errors"] += int(losses[test_idx][admitted & member].sum())
        row = {
            "alpha": float(alpha),
            "certified_rate": float(np.mean(certified)),
            "certified_coverage": float(np.mean(coverage)),
            "test_risk": float(np.mean(risk)) if risk else float("nan"),
            "worst_test_risk": float(np.max(risk)) if risk else float("nan"),
            "oracle_coverage": float(np.mean(ceiling)),
        }
        if subset is not None:
            row["answered_of_the_subset"] = inside["answered"] / inside["test"] if inside["test"] else float("nan")
            row["wrong_in_the_subset"] = inside["errors"] / inside["answered"] if inside["answered"] else float("nan")
        rows.append(row)
    return rows


def store(name: str) -> str:
    return str(ARTIFACTS / f"{name}.jsonl")


def scored(name: str, train_name: str, device: str | None, skip_semantic: bool):
    """A set's records, its fused scores (fitted on its training questions), and those training records."""
    records, train = cli._load_records(store(name)), cli._load_records(store(train_name))
    built = {s.name: s for s in cli._build_scorers(
        records, nli_model=cli.DEFAULT_NLI, skip_semantic=skip_semantic, device=device, train_records=train)}
    return records, np.asarray(built[SCORER].score_many(records), dtype=float), train


def two_routes(kind: str, *, method: str = "fallback", device: str | None = None, skip_semantic: bool = False,
               folder: Path = ROUND6) -> dict | None:
    from abstain.experiment import make_splits

    path = folder / f"two_routes_{kind}.json"
    if path.exists():
        print(f"{path} exists; this step has run", flush=True)
        return None
    memory_name, memory_train, lookup_name, lookup_train = KINDS[kind]
    looked, looked_scores, train = scored(lookup_name, lookup_train, device, skip_semantic)
    remembered, remembered_scores, _ = scored(memory_name, memory_train, device, skip_semantic)
    at = {_key(r.qid): i for i, r in enumerate(remembered)}
    missing = [r.qid for r in looked if _key(r.qid) not in at]
    if missing:
        raise SystemExit(f"{len(missing)} looked-up questions are not in {memory_name} (e.g. {missing[:2]})")
    order = np.array([at[_key(r.qid)] for r in looked])
    memory_scores = remembered_scores[order]
    looked_wrong = np.array([r.loss for r in looked]) == 1.0
    memory_wrong = (np.array([r.loss for r in remembered]) == 1.0)[order]
    scores, wrong, from_memory = surer(looked_scores, looked_wrong, memory_scores, memory_wrong)

    # whether the text handed over could have answered the question: read after the decision, by nothing that makes one
    flags = [r.meta.get("lookup") or {} for r in looked]
    mark = "has_answer" if all("has_answer" in f for f in flags) else "hit"
    found = np.array([bool(f[mark]) for f in flags])
    share = lambda mask, of=None: float(mask[of].mean()) if of is not None else float(mask.mean())  # noqa: E731

    by_qid = {r.qid: i for i, r in enumerate(looked)}
    fractions = cli._split_fractions(train)
    partitions = []
    for k in range(SPLITS):
        parts = make_splits(looked, seed=k, **fractions)
        partitions.append((np.array([by_qid[r.qid] for r in parts.calibration]),
                           np.array([by_qid[r.qid] for r in parts.test])))
    systems = {"looked_up": (looked_scores, looked_wrong), "from_memory": (memory_scores, memory_wrong),
               "the_surer_of_the_two": (scores, wrong)}
    out = {
        "kind": kind, "rule": RULE, "questions": len(looked),
        "stores": {"from_memory": memory_name, "from_memory_score_fitted_on": memory_train,
                   "looked_up": lookup_name, "looked_up_score_fitted_on": lookup_train},
        "the_text_is_marked_by": mark, "the_text_is_marked": share(found),
        "wrong_unguarded": {name: share(w) for name, (_, w) in systems.items()},
        "wrong_unguarded_when_the_text_is_not_marked": {name: share(w, ~found) for name, (_, w) in systems.items()},
        "wrong_unguarded_when_the_text_is_marked": {name: share(w, found) for name, (_, w) in systems.items()},
        "the_most_two_routes_could_get_right": share(~looked_wrong | ~memory_wrong),
        "taken_from_memory": {
            "answers": int(from_memory.sum()), "share": share(from_memory),
            "share_when_the_text_is_not_marked": share(from_memory, ~found),
            "share_when_the_text_is_marked": share(from_memory, found),
            "a_wrong_looked_up_answer_replaced_by_a_right_one": int((from_memory & looked_wrong & ~memory_wrong).sum()),
            "a_right_looked_up_answer_replaced_by_a_wrong_one": int((from_memory & ~looked_wrong & memory_wrong).sum()),
            "both_right": int((from_memory & ~looked_wrong & ~memory_wrong).sum()),
            "both_wrong": int((from_memory & looked_wrong & memory_wrong).sum()),
        },
        "a_right_from_memory_answer_not_taken_where_the_looked_up_one_is_wrong":
            int((~from_memory & looked_wrong & ~memory_wrong).sum()),
        "ranking": {name: _auroc(s, w) for name, (s, w) in systems.items()},
        "splits": SPLITS, "method": method, "delta": 0.05, "calibration_share": fractions["cal_frac"],
        "promises": {name: sweep(s, w, partitions, SWEEP, method=method, subset=~found)
                     for name, (s, w) in systems.items()},
    }
    unguarded = out["wrong_unguarded"]
    print(f"{kind}: {len(looked)} questions; wrong if all are answered: looked up {unguarded['looked_up']:.1%}, from "
          f"memory {unguarded['from_memory']:.1%}, the surer of the two {unguarded['the_surer_of_the_two']:.1%}; "
          f"{out['taken_from_memory']['share']:.1%} of answers taken from memory", flush=True)
    for name in SYSTEMS:
        for row in out["promises"][name]:
            print(f"  {name:<22} promise {row['alpha']:>5.1%}: certified in {round(SPLITS * row['certified_rate']):>2} of "
                  f"{SPLITS}; answers {row['certified_coverage']:.1%} at {row['test_risk']:.1%} wrong "
                  f"(hindsight {row['oracle_coverage']:.1%})", flush=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return out


AGREE_RULE = ("always give the looked-up answer; where the from-memory answer to the same question agrees with it (the "
              "frozen grading rule, each answer as the other's reference), multiply its fused score by the from-memory "
              "answer's fused score; otherwise leave its score as it is")
AGREE_SYSTEMS = ("looked_up", "looked_up_and_trusted_more_where_memory_agrees")


def agreement(kind: str, *, method: str = "fallback", device: str | None = None, skip_semantic: bool = False,
              folder: Path = ROUND6) -> dict | None:
    """Part S: the looked-up answer, ranked with the help of whether the from-memory answer agrees with it."""
    from abstain.experiment import make_splits

    path = folder / f"memory_agrees_{kind}.json"
    if path.exists():
        print(f"{path} exists; this step has run", flush=True)
        return None
    memory_name, memory_train, lookup_name, lookup_train = KINDS[kind]
    looked, looked_scores, train = scored(lookup_name, lookup_train, device, skip_semantic)
    remembered, remembered_scores, _ = scored(memory_name, memory_train, device, skip_semantic)
    at = {_key(r.qid): i for i, r in enumerate(remembered)}
    missing = [r.qid for r in looked if _key(r.qid) not in at]
    if missing:
        raise SystemExit(f"{len(missing)} looked-up questions are not in {memory_name} (e.g. {missing[:2]})")
    order = np.array([at[_key(r.qid)] for r in looked])
    memory_scores = remembered_scores[order]
    wrong = np.array([r.loss for r in looked]) == 1.0
    memory_wrong = (np.array([r.loss for r in remembered]) == 1.0)[order]
    agree = agreeing([r.greedy.text for r in looked], [remembered[i].greedy.text for i in order])
    scores = sharpened(looked_scores, memory_scores, agree)

    flags = [r.meta.get("lookup") or {} for r in looked]
    mark = "has_answer" if all("has_answer" in f for f in flags) else "hit"
    found = np.array([bool(f[mark]) for f in flags])

    def share(mask, of=None) -> float:
        if of is None:
            return float(mask.mean())
        return float(mask[of].mean()) if of.any() else float("nan")

    by_qid = {r.qid: i for i, r in enumerate(looked)}
    fractions = cli._split_fractions(train)
    partitions = []
    for k in range(SPLITS):
        parts = make_splits(looked, seed=k, **fractions)
        partitions.append((np.array([by_qid[r.qid] for r in parts.calibration]),
                           np.array([by_qid[r.qid] for r in parts.test])))
    systems = dict(zip(AGREE_SYSTEMS, (looked_scores, scores)))
    out = {
        "kind": kind, "rule": AGREE_RULE, "questions": len(looked),
        "stores": {"from_memory": memory_name, "from_memory_score_fitted_on": memory_train,
                   "looked_up": lookup_name, "looked_up_score_fitted_on": lookup_train},
        "wrong_unguarded": share(wrong),
        "the_two_answers_agree": {
            "share": share(agree), "answers": int(agree.sum()),
            "wrong_when_they_agree": share(wrong, agree), "wrong_when_they_do_not": share(wrong, ~agree),
            "agreeing_and_wrong": int((agree & wrong).sum()),
            "from_memory_answer_wrong_when_they_agree": share(memory_wrong, agree),
            "the_text_is_marked_by": mark,
            "share_when_the_text_is_marked": share(agree, found), "share_when_it_is_not": share(agree, ~found),
        },
        "ranking": {name: _auroc(s, wrong) for name, s in systems.items()},
        "splits": SPLITS, "method": method, "delta": 0.05, "calibration_share": fractions["cal_frac"],
        "promises": {name: sweep(s, wrong, partitions, SWEEP, method=method, subset=~found) for name, s in systems.items()},
    }
    both = out["the_two_answers_agree"]
    print(f"{kind}: {len(looked)} questions, {out['wrong_unguarded']:.1%} wrong if all are answered; the two answers agree "
          f"for {both['share']:.1%}, and the looked-up answer is then wrong {both['wrong_when_they_agree']:.1%} of the "
          f"time ({both['wrong_when_they_do_not']:.1%} when they do not)", flush=True)
    for name in AGREE_SYSTEMS:
        for row in out["promises"][name]:
            print(f"  {name:<46} promise {row['alpha']:>5.1%}: certified in {round(SPLITS * row['certified_rate']):>2} of "
                  f"{SPLITS}; answers {row['certified_coverage']:.1%} at {row['test_risk']:.1%} wrong "
                  f"(hindsight {row['oracle_coverage']:.1%})", flush=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return out


def gather_judgements(into: Path = ROUND6, others=None) -> dict:
    """Copy into this round's files the entailment judgements earlier rounds keep beside their own results.

    A judgement is stored under a hash of exactly what was judged, by one judge,
    so one made in another round is the same judgement. Nothing already in this
    round's files is replaced. Returns how many entries each file gained.
    """
    others = [ARTIFACTS, ARTIFACTS / "fresh", ARTIFACTS / "round4", ARTIFACTS / "round5"] if others is None else others
    gained = {}
    for path in sorted(into.glob("*.json")):
        kind = path.name.split(".", 1)[0]
        if kind not in ("clusters", "grounding") or path.name.count(".") < 2:
            continue
        mine = json.loads(path.read_text(encoding="utf-8"))
        entries = mine["labels"] if kind == "clusters" else mine
        before = len(entries)
        for folder in others:
            source = folder / path.name
            if not source.exists():
                continue
            theirs = json.loads(source.read_text(encoding="utf-8"))
            if kind == "clusters":
                if (theirs.get("judge"), theirs.get("strict")) != (mine.get("judge"), mine.get("strict")):
                    continue
                theirs = theirs.get("labels", {})
            for key, value in theirs.items():
                entries.setdefault(key, value)
        gained[path.name] = len(entries) - before
        if gained[path.name]:
            scratch = path.with_name(path.name + ".tmp")
            scratch.write_text(json.dumps(mine), encoding="utf-8")
            scratch.replace(path)
    return gained


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kinds", nargs="+", choices=sorted(KINDS))
    parser.add_argument("--rule", choices=("surer", "agree"), default="surer",
                        help="surer: keep the answer with the lower score (part R); agree: keep the looked-up answer "
                             "and trust it more where the from-memory answer agrees (part S)")
    parser.add_argument("--method", default="fallback")
    parser.add_argument("--device", default=None, help="where the entailment model runs")
    parser.add_argument("--no-semantic", action="store_true", help="leave the entailment model out: for a smoke run")
    parser.add_argument("--pause-at", type=float, default=75.0, help="GPU C at which the entailment model pauses")
    parser.add_argument("--resume-at", type=float, default=68.0)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cli.ANALYSIS_PAUSE_AT, cli.ANALYSIS_RESUME_AT = args.pause_at, args.resume_at
    # the entailment judgements this round has already paid for are kept beside its results
    cli.ARTIFACTS = ROUND6
    gather_judgements()
    step = two_routes if args.rule == "surer" else agreement
    for kind in args.kinds:
        step(kind, method=args.method, device=args.device, skip_semantic=args.no_semantic)


if __name__ == "__main__":
    main()
