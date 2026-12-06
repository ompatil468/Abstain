"""The Explorer's data: real questions, answered or refused at each promise. Read from stored answers.

For each kind of question the registered fused score is fitted on its training questions and
frozen, exactly as round 7 reproduced the shipped results (week 4's sets: as round 10's proof
fitted it), and the evaluation questions are split as in partition 1 of the 50 every result
table averages over (60% calibrating, seed 0).
A certificate is issued on the calibrating 60% at each promise; the Explorer shows the other
40%, every one of them counted, and a fixed sample of them listed with the model's answer.

CPU only; cached judgements only.

    python bench/explorer_data.py   # -> site/explorer-data.js (a script, so the page also opens from disk)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "src")
import round7_cascade as b  # noqa: E402
import round10_proof as proof  # noqa: E402  (week 4's sets and their training questions)
from abstain import cli, entailment  # noqa: E402
from abstain.conformal.selective import calibrate  # noqa: E402
from abstain.experiment import make_splits  # noqa: E402
from abstain.scorers.fused import Frozen  # noqa: E402
from abstain.scorers.signals import passage_of  # noqa: E402

OUT = Path("site/explorer-data.js")
PROMISES = (0.02, 0.03, 0.05, 0.10, 0.20)
LISTED = 240  # questions listed per kind; every shown question is counted
KINDS = {
    "squad_open_fresh": ("Passage given", "SQuAD v1.1 (CC BY-SA 4.0)", "passage"),
    "sciq_open_fresh": ("Science, passage given", "SciQ (CC BY-NC 3.0)", "passage"),
    "squad_lookup_fresh": ("Passage removed, looked up", "SQuAD v1.1 (CC BY-SA 4.0)", "lookup"),
    "sciq_lookup_fresh": ("Science, looked up", "SciQ (CC BY-NC 3.0)", "lookup"),
    "trivia_lookup_fresh": ("Quiz, looked up", "TriviaQA (Apache 2.0)", "lookup"),
}
# Week 4's fresh sets, scored as round 10's proof scored them (the same training questions,
# `round10_proof.SETS`), from round 10's caches. Each carries a note shown beside its numbers;
# {holds} is the share whose looked-up text held an answer, counted from the records.
WEEK4 = {
    "squad_open_fresh3": ("Passage given, week 4", "SQuAD v1.1 (CC BY-SA 4.0)", "passage",
                          "From SQuAD's training split, which lists one accepted answer per question: a right answer "
                          "worded differently counts as wrong here."),
    "nq_enwiki_fresh": ("Natural Questions, Wikipedia", "Natural Questions (CC BY-SA 3.0)", "lookup",
                        "Real search-engine queries, a dataset abstain had never used, with three passages looked up "
                        "in all of English Wikipedia. The text held an answer for {holds} of them."),
    "trivia_enwiki_fresh": ("Quiz, Wikipedia", "TriviaQA (Apache 2.0)", "lookup",
                            "Three passages looked up in all of English Wikipedia. The text held an answer for {holds} of them."),
}
ROUND10 = Path("artifacts/round10")


def clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def kind_data(name: str, label: str, source: str, how: str, training_names: list[str], note: str | None = None) -> dict:
    evaluation, training = b.load([name]), b.load(training_names)
    full, _ = b.fresh_pair(evaluation, training)
    b.fitted(full, training)
    scorer = Frozen(full)
    splits = make_splits(evaluation, seed=0, probe_frac=0.0, cal_frac=0.60)
    cal, shown = splits.calibration, splits.test
    cal_scores, shown_scores = scorer.score_many(cal), scorer.score_many(shown)
    cal_losses = np.array([r.loss for r in cal])
    shown_wrong = np.array([r.loss for r in shown]).astype(bool)

    promises = []
    for alpha in PROMISES:
        c = calibrate(cal_scores, cal_losses, alpha=alpha, delta=0.05, method="fallback")
        answered = (shown_scores <= c.threshold) if c.feasible else np.zeros(len(shown), dtype=bool)
        promises.append({"promise": alpha, "certified": bool(c.feasible),
                         "threshold": float(c.threshold) if c.feasible else None,
                         "answered": int(answered.sum()), "wrong": int((answered & shown_wrong).sum())})

    order = np.random.default_rng(1).permutation(len(shown))[:LISTED]
    listed = []
    for i in sorted(order, key=lambda i: shown_scores[i]):
        r = shown[i]
        lookup = r.meta.get("lookup") or {}
        context = (lookup.get("title") or "").replace("_", " ") if how == "lookup" else clip(passage_of(r), 220)
        listed.append({"q": clip(r.question, 200), "a": clip(r.greedy.text, 120), "gold": [clip(g, 60) for g in r.gold[:3]],
                       "ok": bool(r.correct), "s": round(float(shown_scores[i]), 5), "ctx": context})
    print(f"{name}: {len(cal)} calibrating, {len(shown)} shown; " + ", ".join(
        f"{p['promise']:.0%}: {p['answered']} answered, {p['wrong']} wrong" for p in promises), flush=True)
    out = {"id": name, "label": label, "source": source, "how": how, "calibrating": len(cal),
           "shown": len(shown), "wrong_if_all": int(shown_wrong.sum()), "promises": promises, "questions": listed}
    if note:
        lookups = [r.meta.get("lookup") for r in evaluation]
        holds = np.mean([bool(f["has_answer"]) for f in lookups]) if all(lookups) else None
        out["note"] = note.format(holds=f"{holds:.0%}") if holds is not None else note
    return out


def main() -> None:
    entailment.NLIEntailment = b.NoNewJudgements
    cli.ARTIFACTS = b.ROUND7
    kinds = [kind_data(name, *KINDS[name], b.PAIRS[name]) for name in KINDS]
    cli.ARTIFACTS = ROUND10
    kinds += [kind_data(name, *WEEK4[name][:3], proof.SETS[name][0], note=WEEK4[name][3]) for name in WEEK4]
    data = {"model": "Qwen2.5-1.5B-Instruct", "samples": 10, "delta": 0.05, "partition": 1, "of": 50,
            "kinds": kinds}
    script = "window.ABSTAIN_EXPLORER = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n"
    OUT.write_text(script, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
