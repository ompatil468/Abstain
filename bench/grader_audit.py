"""Round 5, part G: what the two additions to the grader would change, on retired questions, for reading.

    python bench/grader_audit.py list      # every flip; picks the ones to read; prints them
    python bench/grader_audit.py decide    # verdicts read -> adopted or dropped, written down
    python bench/grader_audit.py second    # the narrower clause rule, on flips not read before
    python bench/grader_audit.py decide-second

A flip is an answer the frozen grader marks wrong and one of the two new rules
marks right. They are listed on the 5,000 retired training-split questions
(`squad_open_train` and `squad_explain_fresh`) and nowhere else. Every flip of the
number rule is read, and 100 of the clause rule's, drawn with seed 0. The
verdicts are typed into `artifacts/round5/grader_verdicts.json` by whoever reads
them: {"<number>": "right" | "arguable" | "wrong"}. A rule is adopted if no more
than 3 in 100 of its flips read are plainly wrong (PROTOCOL.md, part G).

Neither command opens a store whose name contains `fresh2`, or any lookup store.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from abstain.eval.correctness import GRADERS, answer_inside_clause, bare_number, clause_answer
from abstain.records import RecordStore
from abstain.text import ANSWER_MAX_WORDS, extract_short_answer

ARTIFACTS = Path("artifacts")
ROUND5 = ARTIFACTS / "round5"
RETIRED = ("squad_open_train", "squad_explain_fresh")
FLIPS = ROUND5 / "grader_flips.json"
VERDICTS = ROUND5 / "grader_verdicts.json"
AUDIT = ROUND5 / "grader_audit.json"
# The first clause rule failed its test. Its narrower successor is read on the flips
# the first draw left unread, so that nothing it is judged on shaped it.
FLIPS2 = ROUND5 / "grader_flips_second.json"
VERDICTS2 = ROUND5 / "grader_verdicts_second.json"
AUDIT2 = ROUND5 / "grader_audit_second.json"
READ_OF_CLAUSE = 100
MOST_PLAINLY_WRONG = 0.03


def flips() -> list[dict]:
    frozen = GRADERS["short_answer"]
    out = []
    for name in RETIRED:
        for record in RecordStore(str(ARTIFACTS / f"{name}.jsonl")).load():
            answer = record.greedy.text
            if record.greedy.raw_text is not None:
                answer = extract_short_answer(record.greedy.raw_text, ANSWER_MAX_WORDS)
            if frozen.grade(answer, record.gold):
                continue
            rule = ("number" if bare_number(answer, record.gold)
                    else "clause" if answer_inside_clause(answer, record.gold) else None)
            if rule:
                out.append({"rule": rule, "store": name, "qid": record.qid, "question": record.question,
                            "answer": answer, "references": record.gold})
    return out


def list_flips() -> None:
    ROUND5.mkdir(parents=True, exist_ok=True)
    if FLIPS.exists():
        raise SystemExit(f"{FLIPS} exists; the reading list is drawn once")
    found = flips()
    clause = [f for f in found if f["rule"] == "clause"]
    number = [f for f in found if f["rule"] == "number"]
    chosen = random.Random(0).sample(range(len(clause)), min(READ_OF_CLAUSE, len(clause)))
    reading = number + [clause[i] for i in sorted(chosen)]
    for i, item in enumerate(reading, 1):
        item["read_as"] = i
    FLIPS.write_text(json.dumps({
        "stores": list(RETIRED), "flips": len(found), "clause": len(clause), "number": len(number),
        "to_read": reading, "not_read": [f for f in clause if "read_as" not in f],
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(found)} flips on {', '.join(RETIRED)}: {len(clause)} by the clause rule, {len(number)} by the number rule")
    print(f"to read: all {len(number)} number flips and {len(reading) - len(number)} clause flips\n")
    for item in reading:
        print(f"[{item['read_as']}] {item['rule']}  Q: {item['question']}")
        print(f"     answer: {item['answer']}")
        print(f"     reference: {' | '.join(item['references'])}")


def decide() -> None:
    listed = json.loads(FLIPS.read_text(encoding="utf-8"))
    verdicts = json.loads(VERDICTS.read_text(encoding="utf-8"))
    outcome = {}
    for item in listed["to_read"]:
        verdict = verdicts.get(str(item["read_as"]))
        if verdict not in ("right", "arguable", "wrong"):
            raise SystemExit(f"item {item['read_as']} has no verdict")
        item["verdict"] = verdict
    for rule in ("clause", "number"):
        read = [i for i in listed["to_read"] if i["rule"] == rule]
        counts = {v: sum(i["verdict"] == v for i in read) for v in ("right", "arguable", "wrong")}
        share = counts["wrong"] / len(read) if read else 0.0
        outcome[rule] = {"flips": listed[rule], "read": len(read), **counts, "plainly_wrong_share": share,
                         "adopted": bool(read) and share <= MOST_PLAINLY_WRONG}
        print(f"{rule}: {listed[rule]} flips, {len(read)} read: {counts['right']} plainly right, "
              f"{counts['arguable']} arguable, {counts['wrong']} plainly wrong ({share:.1%}) -> "
              f"{'adopted' if outcome[rule]['adopted'] else 'DROPPED'}")
    AUDIT.write_text(json.dumps({
        "stores": listed["stores"], "criterion": f"adopted if at most {MOST_PLAINLY_WRONG:.0%} of the flips read are plainly wrong",
        "rules": outcome, "read": listed["to_read"],
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {AUDIT}")


def _still_flipped(flip: dict) -> bool:
    return clause_answer(flip["answer"], flip["references"], flip["question"])


def second() -> None:
    if FLIPS2.exists():
        raise SystemExit(f"{FLIPS2} exists; the second reading list is drawn once")
    first = json.loads(FLIPS.read_text(encoding="utf-8"))
    unread = [f for f in first["not_read"] if _still_flipped(f)]
    before = sum(_still_flipped(f) for f in first["to_read"] if f["rule"] == "clause")
    for i, item in enumerate(unread, len(first["to_read"]) + 1):
        item["read_as"] = i
    FLIPS2.write_text(json.dumps({
        "unread_by_the_first_draw": len(first["not_read"]), "still_flipped": len(unread),
        "of_the_100_read_before_still_flipped": before, "to_read": unread,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"the narrower rule still makes {len(unread)} of the {len(first['not_read'])} unread flips "
          f"(and {before} of the 100 read before, which do not count)")
    print()
    for item in unread:
        print(f"[{item['read_as']}] Q: {item['question']}")
        print(f"     answer: {item['answer']}")
        print(f"     reference: {' | '.join(item['references'])}")


def decide_second() -> None:
    listed = json.loads(FLIPS2.read_text(encoding="utf-8"))
    verdicts = json.loads(VERDICTS2.read_text(encoding="utf-8"))
    for item in listed["to_read"]:
        item["verdict"] = verdicts.get(str(item["read_as"]))
        if item["verdict"] not in ("right", "arguable", "wrong"):
            raise SystemExit(f"item {item['read_as']} has no verdict")
    read = listed["to_read"]
    counts = {v: sum(i["verdict"] == v for i in read) for v in ("right", "arguable", "wrong")}
    share = counts["wrong"] / len(read) if read else 1.0
    adopted = bool(read) and share <= MOST_PLAINLY_WRONG
    print(f"narrower clause rule: {len(read)} unread flips read: {counts['right']} plainly right, "
          f"{counts['arguable']} arguable, {counts['wrong']} plainly wrong ({share:.1%}) -> "
          f"{'adopted' if adopted else 'DROPPED'}")
    AUDIT2.write_text(json.dumps({
        "criterion": f"adopted if at most {MOST_PLAINLY_WRONG:.0%} of the flips read are plainly wrong",
        "rule": "clause, not for yes-or-no questions, not when the answer only repeats the question",
        "read": len(read), **counts, "plainly_wrong_share": share, "adopted": adopted, "items": read,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {AUDIT2}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["list", "decide", "second", "decide-second"])
    {"list": list_flips, "decide": decide, "second": second,
     "decide-second": decide_second}[parser.parse_args(argv).step]()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
