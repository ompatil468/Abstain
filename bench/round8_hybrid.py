"""Round 8, part B: keyword, meaning, and both, on the three libraries already searched. Once.

Training questions only, rebuilt with the paragraph or pages each came with. Each way ranks
the keyword lookup's 50 best passages; the text handed over is the best one (SQuAD, SciQ) or
the best three joined (TriviaQA), as before. The rule that decides is in PROTOCOL.md part B.

As a check that the questions were rebuilt right, the keyword way must hand over exactly the
text the stored records were generated with.

    python bench/round8_hybrid.py   # -> artifacts/round8/hybrid.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from abstain import cli, data  # noqa: E402
from abstain.library import Library, ListSource  # noqa: E402
from abstain.retrieval import TRIVIA_JOIN, sciq_paragraphs, squad_paragraphs, trivia_paragraphs  # noqa: E402
from abstain.scorers.signals import passage_of  # noqa: E402
from abstain.search import MeaningReader, fused_ranks, passage_text  # noqa: E402

OUT = Path("artifacts/round8")
CANDIDATES = 50
WAYS = ("keyword", "meaning", "both")
MIN_GAIN, MAX_LOSS = 0.02, 0.01


def squad_truth():
    examples = data.load_squad(1000, with_context=True, split="train", seed=0, name="squad_lookup_train")
    return [(e.question, e.gold, e.context, None) for e in examples]


def sciq_truth():
    out, own = [], {}
    for e in data.load_sciq(800, split="train", seed=0):
        _, split, position = e.qid.split(":")
        if split not in own:
            own[split] = data._sciq_supports(split, 0)
        out.append((e.question, e.gold, own[split][int(position)], None))
    return out


def trivia_truth():
    rows = data._trivia_wiki_rows(0)[data.TRIVIA_WIKI_FRESH:data.TRIVIA_WIKI_FRESH + 1000]
    return [(row["question"], data._trivia_golds(row), None, set(row["pages"])) for row in rows]


STORES = {
    "squad": ("squad_lookup_train", squad_paragraphs, squad_truth, 1),
    "sciq": ("sciq_lookup_train", sciq_paragraphs, sciq_truth, 1),
    "trivia": ("trivia_lookup_train", trivia_paragraphs, trivia_truth, TRIVIA_JOIN),
}


def library_for(name, paragraphs):
    folder = OUT / f"{name}_index"
    source = ListSource(paragraphs.paragraphs, paragraphs.titles)
    if (folder / "library.json").exists():
        return Library(folder, source)  # trivia's was built and checked in part A
    return Library.build(folder, source)


def run_store(name, reader):
    store, make, truth, join = STORES[name]
    paragraphs = make()
    lib = library_for(name, paragraphs)
    questions = truth()
    stored = cli._load_records(f"artifacts/{store}.jsonl")
    if [r.question for r in stored] != [q for q, *_ in questions]:
        raise SystemExit(f"{name}: the rebuilt questions are not the stored ones, in order")

    rows, seconds = [], {w: 0.0 for w in WAYS}
    matches_stored = 0
    for (question, golds, own, pages), record in zip(questions, stored):
        began = time.perf_counter()
        ids, keyword = lib.top(question, CANDIDATES)
        if not len(ids):
            ids, keyword = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.float32)
        lookup_s = time.perf_counter() - began
        texts = [passage_text(paragraphs.titles[i], paragraphs.paragraphs[i]) for i in ids]
        began = time.perf_counter()
        meaning = reader.cosines(question, texts)
        meaning_s = time.perf_counter() - began
        orders = {
            "keyword": np.arange(len(ids)),
            "meaning": np.argsort(-meaning, kind="stable"),
            "both": np.argsort(-fused_ranks(keyword, meaning), kind="stable"),
        }
        seconds["keyword"] += lookup_s
        seconds["meaning"] += lookup_s + meaning_s
        seconds["both"] += lookup_s + meaning_s
        row = {}
        for way, order in orders.items():
            chosen = ids[order[:join]]
            handed = "\n\n".join(paragraphs.paragraphs[i] for i in chosen)
            best = int(chosen[0])
            row[way] = {
                "has_answer": any(g.lower() in handed.lower() for g in golds),
                "own_first": (paragraphs.paragraphs[best] == own) if own is not None
                else (paragraphs.titles[best] in pages),
            }
            if way == "keyword":
                matches_stored += handed.strip() == passage_of(record)
        rows.append(row)

    n = len(rows)
    halves = {"first": rows[: n // 2], "second": rows[n // 2:], "all": rows}
    report = {"questions": n, "join": join, "keyword_text_is_the_stored_text": matches_stored / n,
              "ms_per_question": {w: 1000 * s / n for w, s in seconds.items()}}
    for half, part in halves.items():
        report[half] = {w: {"has_answer": float(np.mean([r[w]["has_answer"] for r in part])),
                            "own_first": float(np.mean([r[w]["own_first"] for r in part]))} for w in WAYS}
    print(name, json.dumps(report, indent=1), flush=True)
    if matches_stored != n:
        raise SystemExit(f"{name}: keyword handed over other text than the stored records for "
                         f"{n - matches_stored} questions; the rebuild is wrong")
    return report


def verdict(reports):
    def mean(way, half):
        return float(np.mean([reports[s][half][way]["has_answer"] for s in STORES]))

    qualified = []
    for way in ("meaning", "both"):
        gains = {h: mean(way, h) - mean("keyword", h) for h in ("first", "second")}
        worst = max(reports[s]["all"]["keyword"]["has_answer"] - reports[s]["all"][way]["has_answer"] for s in STORES)
        ok = all(g >= MIN_GAIN - 1e-9 for g in gains.values()) and worst <= MAX_LOSS + 1e-9
        print(f"{way}: mean gain {gains['first']:+.1%} / {gains['second']:+.1%} (halves), "
              f"worst loss on one library {worst:+.1%}: {'qualifies' if ok else 'does not qualify'}")
        if ok:
            qualified.append(way)
    chosen = max(qualified, key=lambda w: mean(w, "all")) if qualified else "keyword"
    print(f"chosen: {chosen}")
    return {"qualified": qualified, "chosen": chosen,
            "mean_has_answer": {w: mean(w, "all") for w in WAYS}}


def main() -> None:
    reader = MeaningReader()
    reports = {name: run_store(name, reader) for name in STORES}
    reports["verdict"] = verdict(reports)
    (OUT / "hybrid.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
