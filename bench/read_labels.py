"""Round 6, parts N, O, P and Q: labels checked by reading, for the most confident answers of a set.

    python bench/read_labels.py items [explain|mix|quiz]       # choose what is read, once
    python bench/read_labels.py show [explain|mix|quiz] 0 60   # print items 0-59 for reading
    python bench/read_labels.py apply                          # part N: the store with one reader's verdicts in it
    python bench/read_labels.py agree [explain|mix|quiz]       # parts P, O, Q: the store with what two readers agree on

`items` takes the share of a set that a saved certificate's score is most
confident about, every answer among them the certificate's rule grades wrong,
and 100 of the ones it grades right (seed 0), and writes them in one shuffled
list. `show` prints them without saying how the rule graded each, so a reader
meets wrongly failed and wrongly passed answers the same way. A reader's
verdicts go into a file of their own:

    {"verdicts": {"0": ["right", "same reason, reworded"], "1": ["wrong", "names the wrong treaty"], ...}}

with "right", "arguable" or "wrong". `apply` overturns the rule only where a
graded-wrong answer was read as right or a graded-right one as wrong. `agree`
asks more: a label changes only where two readings, neither shown the other,
both say so. Either way each overturned record carries `meta["read_label"]`.

What is read (PROTOCOL.md says why): `explain`, the most confident 40% of both
draws of explanation questions; `mix`, the most confident 65% of round 5's mixed
set; `quiz`, the most confident 50% of the quiz questions that were looked up.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

from abstain import cli
from abstain.eval.correctness import READ_LABEL, alias_contained, exact_match
from abstain.scorers import Fused
from abstain.scorers.signals import passage_of
from abstain.text import content_tokens

ARTIFACTS = Path("artifacts")
ROUND5, ROUND6 = ARTIFACTS / "round5", ARTIFACTS / "round6"
SAMPLE, SEED = 100, 0
SHOWN = 12  # accepted answers shown to a reader for one question
VERDICTS = ("right", "arguable", "wrong")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class Reading(NamedTuple):
    store: Path  # the answers
    certificate: Path  # its score ranks them, and its rule is the one read against
    share: float  # how much of the most confident end is read
    items: Path  # what was chosen, with the rule's verdicts
    first: Path  # one reader's verdicts
    second: Path  # another's, who saw neither the rule's nor the first's
    agreed: Path  # the store with the labels both readings overturn
    alone: Path | None = None  # the store with the first reading's labels by themselves (part N)
    # read every passed answer the rule accepted on word overlap alone, not a sample of them (part Q)
    every_loose_pass: bool = False


READINGS = {
    "explain": Reading(
        store=ROUND6 / "explain_both_draws.jsonl", certificate=ROUND6 / "explain_both_draws_clause.calib.json",
        share=0.40, items=ROUND6 / "label_reading_items.json", first=ROUND6 / "label_reading.json",
        second=ROUND6 / "label_reading_second.json", agreed=ROUND6 / "explain_both_draws_read_twice.jsonl",
        alone=ROUND6 / "explain_both_draws_read.jsonl",
    ),
    "mix": Reading(
        store=ROUND5 / "mixed_lookup.jsonl", certificate=ROUND6 / "mixed_lookup.calib.json",
        share=0.65, items=ROUND6 / "label_reading_mix_items.json", first=ROUND6 / "label_reading_mix.json",
        second=ROUND6 / "label_reading_mix_second.json", agreed=ROUND6 / "mixed_lookup_read_twice.jsonl",
    ),
    "quiz": Reading(
        store=ARTIFACTS / "trivia_lookup_fresh.jsonl", certificate=ROUND6 / "trivia_lookup_fresh.calib.json",
        share=0.50, items=ROUND6 / "label_reading_quiz_items.json", first=ROUND6 / "label_reading_quiz.json",
        second=ROUND6 / "label_reading_quiz_second.json", agreed=ROUND6 / "trivia_lookup_fresh_read_twice.jsonl",
        every_loose_pass=True,
    ),
}


def around(passage: str, references: list[str], answer: str, clip: int = 70) -> list[str]:
    """The sentences that hold a reference, and the one closest to the answer if it is another."""
    sentences = _SENTENCE.split(passage)
    lowered = [s.lower() for s in sentences]
    keep = {i for i, s in enumerate(lowered) if any(ref.lower() in s for ref in references)}
    wanted = set(content_tokens(answer))
    overlap = [len(wanted & set(content_tokens(s))) for s in sentences]
    if overlap and max(overlap) > 0:
        keep.add(int(np.argmax(overlap)))
    if not keep:  # a reference that runs across sentences: the sentences sharing most words with it
        target = {t for ref in references for t in content_tokens(ref)}
        ranked = sorted(range(len(sentences)), key=lambda i: -len(target & set(content_tokens(sentences[i]))))
        keep = set(ranked[:2])
    return [" ".join(sentences[i].split()[:clip]) for i in sorted(keep)][:3]


def loosely_passed(record) -> bool:
    """Passed without matching an accepted answer exactly or containing one: on shared words, or as an initialism."""
    answer = record.greedy.text
    return bool(record.correct) and not exact_match(answer, record.gold) and not alias_contained(answer, record.gold)


def choose(reading: Reading) -> int:
    if reading.items.exists():
        print(f"{reading.items} exists: what is read has been chosen", file=sys.stderr)
        return 1
    certificate = json.loads(reading.certificate.read_text(encoding="utf-8"))
    # a certificate names its rule only when it is not the frozen one
    cli.GRADER, cli.ARTIFACTS = certificate.get("grader", cli.GRADER), ROUND6
    records = cli._load_records(str(reading.store))
    by_name = {s.name: s for s in cli._build_scorers(
        records, nli_model=cli.DEFAULT_NLI, skip_semantic=False, device="cpu")}
    scorer = Fused.load(reading.certificate.parent / certificate["scorer_file"], lambda name: by_name[name])
    scores = np.asarray(scorer.score_many(records), dtype=float)
    region = [int(i) for i in np.argsort(scores, kind="stable")[: int(round(reading.share * len(records)))]]
    failed = [i for i in region if not records[i].correct]
    passed = [i for i in region if records[i].correct]
    loose = [i for i in passed if loosely_passed(records[i])] if reading.every_loose_pass else []
    held = set(loose)
    passed = [i for i in passed if i not in held]  # the passed answers a sample is drawn from
    rng = random.Random(SEED)
    chosen = failed + loose + rng.sample(passed, SAMPLE)
    rng.shuffle(chosen)
    items = [
        {
            "qid": records[i].qid, "graded_right": bool(records[i].correct), "score": round(float(scores[i]), 4),
            "question": records[i].question, "reference": records[i].gold, "answer": records[i].greedy.text,
            "passage": around(passage_of(records[i]), records[i].gold, records[i].greedy.text),
            **({"passed_on_overlap_alone": True} if i in held else {}),
        }
        for i in chosen
    ]
    reading.items.write_text(json.dumps({
        "store": reading.store.name, "grader": cli.GRADER, "share": reading.share, "region": len(region),
        "graded_wrong_in_region": len(failed), "graded_right_sampled": SAMPLE, "seed": SEED,
        **({"passed_on_overlap_alone": len(loose), "graded_right_sampled_from": len(passed)}
           if reading.every_loose_pass else {}),
        "items": items,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(region)} most confident answers; {len(failed)} graded wrong, all to be read, "
          + (f"all {len(loose)} passed on word overlap alone, " if reading.every_loose_pass else "")
          + f"and {SAMPLE} of the {len(passed)} {'others ' if reading.every_loose_pass else ''}graded right "
          f"-> {reading.items}")
    return 0


def show(reading: Reading, start: int, stop: int) -> int:
    items = json.loads(reading.items.read_text(encoding="utf-8"))["items"]
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the passages are not all in the console's alphabet
    for i, item in enumerate(items[start:stop], start):
        print(f"#{i} Q: {item['question']}")
        # a quiz question's accepted answers can run to dozens; the reader gets the first of them
        shown = item["reference"][:SHOWN]
        more = len(item["reference"]) - len(shown)
        print(f"   REF: {' | '.join(shown)}" + (f" | (+{more} more)" if more > 0 else ""))
        print(f"   ANS: {item['answer']}")
        for sentence in item["passage"]:
            print(f"   .. {sentence}")
    return 0


def verdicts_of(path: Path, items: list[dict]) -> list[str]:
    """One reader's verdict on every item, in the items' order."""
    verdicts = json.loads(path.read_text(encoding="utf-8"))["verdicts"]
    missing = [i for i in range(len(items)) if str(i) not in verdicts]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} items have no verdict (e.g. {missing[:5]})")
    out = [verdicts[str(i)][0] for i in range(len(items))]
    unknown = sorted(set(out) - set(VERDICTS))
    if unknown:
        raise SystemExit(f"{path}: verdicts must be one of {VERDICTS}, not {unknown}")
    return out


def overturned_by(items: list[dict], *readings: list[str]) -> dict[str, bool]:
    """The labels every one of these readings overturns: a failed answer all call right, a passed one all call wrong."""
    out: dict[str, bool] = {}
    for i, item in enumerate(items):
        said = {reading[i] for reading in readings}
        if not item["graded_right"] and said == {"right"}:
            out[item["qid"]] = True
        elif item["graded_right"] and said == {"wrong"}:
            out[item["qid"]] = False
    return out


def table(items: list[dict], reading: list[str]) -> dict:
    """How one reader's verdicts fell against the rule's."""
    out = {graded: dict.fromkeys(VERDICTS, 0) for graded in ("graded_wrong", "graded_right")}
    for item, verdict in zip(items, reading):
        out["graded_right" if item["graded_right"] else "graded_wrong"][verdict] += 1
    if any(item.get("passed_on_overlap_alone") for item in items):
        # the passed answers apart: the ones accepted on word overlap alone, all read, and the sample of the rest
        loose, sampled = dict.fromkeys(VERDICTS, 0), dict.fromkeys(VERDICTS, 0)
        for item, verdict in zip(items, reading):
            if item["graded_right"]:
                (loose if item.get("passed_on_overlap_alone") else sampled)[verdict] += 1
        out["passed_on_overlap_alone"], out["passed_otherwise_sampled"] = loose, sampled
    return out


def write_store(source: Path, out: Path, overturned: dict[str, bool]) -> None:
    done = 0
    with source.open(encoding="utf-8") as lines, out.open("w", encoding="utf-8") as target:
        for line in lines:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["qid"] in overturned:
                row["meta"] = {**(row.get("meta") or {}), READ_LABEL: overturned[row["qid"]]}
                done += 1
            target.write(json.dumps(row) + "\n")
    assert done == len(overturned)


def add_summary(path: Path, summary: dict) -> None:
    saved = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**saved, "summary": summary}, indent=1, ensure_ascii=False), encoding="utf-8")


def apply(reading: Reading) -> int:
    """Part N: the first reading's verdicts by themselves."""
    if reading.alone is None:
        raise SystemExit("this set is only ever relabelled where two readings agree: use `agree`")
    if reading.alone.exists():
        print(f"{reading.alone} exists", file=sys.stderr)
        return 1
    items = json.loads(reading.items.read_text(encoding="utf-8"))["items"]
    first = verdicts_of(reading.first, items)
    overturned = overturned_by(items, first)
    write_store(reading.store, reading.alone, overturned)
    summary = {
        "read": len(items), "verdicts": table(items, first),
        "made_right": sum(overturned.values()), "made_wrong": sum(not v for v in overturned.values()),
    }
    add_summary(reading.first, summary)
    print(json.dumps(summary, indent=2), f"-> {reading.alone}")
    return 0


def agree(reading: Reading) -> int:
    """Parts P and O: a label changes only where two readings, neither shown the other, both overturn the rule."""
    if reading.agreed.exists():
        print(f"{reading.agreed} exists", file=sys.stderr)
        return 1
    items = json.loads(reading.items.read_text(encoding="utf-8"))["items"]
    first, second = verdicts_of(reading.first, items), verdicts_of(reading.second, items)
    overturned = overturned_by(items, first, second)
    write_store(reading.store, reading.agreed, overturned)
    # first reader's verdict -> second reader's verdict, for the answers the rule failed and the ones it passed
    cross = {graded: {a: dict.fromkeys(VERDICTS, 0) for a in VERDICTS} for graded in ("graded_wrong", "graded_right")}
    for item, a, b in zip(items, first, second):
        cross["graded_right" if item["graded_right"] else "graded_wrong"][a][b] += 1
    summary = {
        "read": len(items), "same_verdict": sum(a == b for a, b in zip(first, second)),
        "verdicts": table(items, second), "first_reading": table(items, first), "first_then_second": cross,
        "made_right_by_the_first_alone": sum(overturned_by(items, first).values()),
        "made_right_by_the_second_alone": sum(overturned_by(items, second).values()),
        "made_right": sum(overturned.values()), "made_wrong": sum(not v for v in overturned.values()),
    }
    if any(item.get("passed_on_overlap_alone") for item in items):
        loose = {item["qid"] for item in items if item.get("passed_on_overlap_alone")}
        summary["made_wrong_among_those_passed_on_overlap_alone"] = sum(
            not v for qid, v in overturned.items() if qid in loose)
        summary["made_wrong_among_the_sample_of_other_passed_answers"] = sum(
            not v for qid, v in overturned.items() if qid not in loose)
    add_summary(reading.second, summary)
    if "summary" not in json.loads(reading.first.read_text(encoding="utf-8")):
        add_summary(reading.first, {"read": len(items), "verdicts": table(items, first),
                                    "made_right": summary["made_right_by_the_first_alone"],
                                    "made_wrong": sum(not v for v in overturned_by(items, first).values())})
    print(json.dumps(summary, indent=2), f"-> {reading.agreed}")
    return 0


def main(argv=None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    if not argv:
        raise SystemExit(__doc__)
    command, rest = argv[0], argv[1:]
    reading = READINGS[rest.pop(0)] if rest and rest[0] in READINGS else READINGS["explain"]
    if command == "items":
        return choose(reading)
    if command == "show":
        return show(reading, int(rest[0]), int(rest[1]))
    if command == "apply":
        return apply(reading)
    if command == "agree":
        return agree(reading)
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
