"""Round 8, part D: English Wikipedia as the library. Once. PROTOCOL.md part D.

Part B's training questions, looked up in the whole of English Wikipedia (snapshot 20231101)
instead of the libraries prepared for them. Two ways: keyword (BM25), and both (keyword and
meaning fused over the keyword lookup's 50 best, as in part B). The text handed over is the best
passage (SQuAD, SciQ) or the best three joined (TriviaQA), as before; the measure is whether it
contains an accepted answer and, for SQuAD and TriviaQA, whether the best passage comes from the
question's own article or pages. The rule that decides is part B's.

In three steps, so that 3,000 questions take an hour or two rather than a day: every keyword
lookup first (several processes, each with the library open), then every candidate passage fetched
in one pass over the files, then the meaning reader over them. The keyword step's results are kept
(`wikipedia_candidates.npz`), so a run stopped after it resumes from it instead of searching again.
`abstain ask` looks up one question at a time; that is timed apart, on 20 questions of each kind.
The order "both" gives each question's candidates is kept too (`wikipedia_orders.npz`).

    python bench/round8_wikipedia.py [--workers 4]   # -> artifacts/round8/wikipedia.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from abstain import cli, data  # noqa: E402
from abstain.library import Library  # noqa: E402
from abstain.retrieval import TRIVIA_JOIN  # noqa: E402
from abstain.search import MeaningReader, fused_ranks, passage_text  # noqa: E402
from abstain.wikipedia import WikipediaSource  # noqa: E402

OUT = Path("artifacts/round8")
INDEX = Path("data/wikipedia/index")
FILES = sorted(Path("data/wikipedia/20231101.en").glob("train-*-of-00041.parquet"))
CANDIDATES = 50
WAYS = ("keyword", "both")
MIN_GAIN, MAX_LOSS = 0.02, 0.01
TIMED = 20  # questions of each kind looked up one at a time, as `abstain ask` does


def squad_truth():
    examples = data.load_squad(1000, with_context=True, split="train", seed=0, name="squad_lookup_train")
    return [(e.question, e.gold, {e.meta["title"]}) for e in examples]


def sciq_truth():
    return [(e.question, e.gold, None) for e in data.load_sciq(800, split="train", seed=0)]


def trivia_truth():
    rows = data._trivia_wiki_rows(0)[data.TRIVIA_WIKI_FRESH:data.TRIVIA_WIKI_FRESH + 1000]
    return [(row["question"], data._trivia_golds(row), set(row["pages"])) for row in rows]


STORES = {
    "squad": ("squad_lookup_train", squad_truth, 1),
    "sciq": ("sciq_lookup_train", sciq_truth, 1),
    "trivia": ("trivia_lookup_train", trivia_truth, TRIVIA_JOIN),
}


def title_key(title: str) -> str:
    return title.replace("_", " ").strip().casefold()


_library = None


def _open(folder):
    global _library
    _library = Library(folder, None)  # the keyword step reads no text


def _lookups(questions):
    out = []
    for question in questions:
        began = time.perf_counter()
        ids, scores = _library.top(question, CANDIDATES)
        out.append((ids, scores, time.perf_counter() - began))
    return out


def keyword_step(questions, workers):
    """The 50 best passages of every question, as numbers and scores; -1 pads a short list."""
    ids = np.full((len(questions), CANDIDATES), -1, dtype=np.int64)
    scores = np.full((len(questions), CANDIDATES), np.nan, dtype=np.float32)
    seconds = np.zeros(len(questions))
    chunks = [questions[i:i + 25] for i in range(0, len(questions), 25)]
    began, row = time.time(), 0
    with ProcessPoolExecutor(workers, initializer=_open, initargs=(str(INDEX),)) as pool:
        for c, results in enumerate(pool.map(_lookups, chunks)):
            for got, score, s in results:
                ids[row, :len(got)], scores[row, :len(got)], seconds[row] = got, score, s
                row += 1
            if c % 8 == 7 or row == len(questions):
                print(f"[{time.strftime('%H:%M:%S')}] looked up {row:,} of {len(questions):,} "
                      f"({(time.time() - began) / row:.2f} s a question with {workers} at once)", flush=True)
    return ids, scores, seconds


def complete() -> bool:
    return len(FILES) == 41 and (INDEX / "library.json").exists()


def build_minutes():
    """Minutes each file took to index, from the build log (the last run of each file)."""
    pattern = re.compile(r"file\s+(\d+): ([\d,]+) passages in (\d+) shards, ([\d.]+) min")
    minutes = {}
    for line in Path(OUT / "wikipedia_build.log").read_text(encoding="utf-8").splitlines():
        match = pattern.search(line)
        if match:
            minutes[int(match.group(1))] = float(match.group(4))
    return minutes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not complete():
        raise SystemExit("the library is not complete: all 41 files fetched and indexed come first")

    truths, names = {}, list(STORES)
    for name in names:
        store, truth, _ = STORES[name]
        truths[name] = truth()
        stored = [r.question for r in cli._load_records(f"artifacts/{store}.jsonl")]
        if stored != [q for q, *_ in truths[name]]:
            raise SystemExit(f"{name}: the rebuilt questions are not the stored ones, in order")
    questions = [q for name in names for q, *_ in truths[name]]

    kept = OUT / "wikipedia_candidates.npz"
    if kept.exists():
        saved = np.load(kept)
        if list(saved["questions"]) != questions:
            raise SystemExit(f"{kept} holds other questions")
        ids, scores, lookup_s = saved["ids"], saved["scores"], saved["seconds"]
        print(f"keyword step resumed from {kept}", flush=True)
    else:
        ids, scores, lookup_s = keyword_step(questions, args.workers)
        np.savez(kept, ids=ids, scores=scores, seconds=lookup_s, questions=np.array(questions))

    library = Library(INDEX, WikipediaSource(FILES))
    began = time.time()
    numbers = np.unique(ids[ids >= 0])
    if (ids[:, 0] < 0).any():
        numbers = np.union1d(numbers, [0])  # a question sharing no word is handed passage 0
    docs, parts = library.locate(numbers)
    fetched = library.source.passages(zip(docs.tolist(), parts.tolist()))
    text = {int(n): fetched[(int(d), int(p))] for n, d, p in zip(numbers, docs, parts)}
    fetch_s = time.time() - began
    print(f"[{time.strftime('%H:%M:%S')}] fetched {len(text):,} passages in {fetch_s / 60:.1f} min", flush=True)

    reader = MeaningReader()
    reports, row = {}, 0
    both_order = np.full(ids.shape, -1, dtype=np.int16)  # kept for building stores from these lookups
    for name in names:
        _, _, join = STORES[name]
        rows, meaning_s = [], 0.0
        for question, golds, own in truths[name]:
            got = ids[row][ids[row] >= 0]
            keyword = scores[row][: len(got)]
            row += 1
            if not len(got):
                got, keyword = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.float32)
            began = time.perf_counter()
            meaning = reader.cosines(question, [passage_text(*text[int(i)]) for i in got])
            meaning_s += time.perf_counter() - began
            orders = {"keyword": np.arange(len(got)),
                      "both": np.argsort(-fused_ranks(keyword, meaning), kind="stable")}
            both_order[row - 1, :len(got)] = orders["both"]
            result = {}
            for way, order in orders.items():
                chosen = got[order[:join]]
                handed = "\n\n".join(text[int(i)][1] for i in chosen).lower()
                result[way] = {"has_answer": any(g.lower() in handed for g in golds)}
                if own is not None:
                    result[way]["own_first"] = title_key(text[int(chosen[0])][0]) in {title_key(t) for t in own}
            rows.append(result)
        n = len(rows)
        report = {"questions": n, "join": join, "no_word_shared": int(sum(ids[row - n:row, 0] < 0)),
                  "ms_per_question": {"keyword_lookup": 1000 * float(np.mean(lookup_s[row - n:row])),
                                      "meaning_rerank": 1000 * meaning_s / n}}
        for half, part in {"first": rows[: n // 2], "second": rows[n // 2:], "all": rows}.items():
            report[half] = {w: {k: float(np.mean([r[w][k] for r in part])) for k in rows[0][w]} for w in WAYS}
        reports[name] = report
        print(name, json.dumps(report, indent=1), flush=True)

    np.savez(OUT / "wikipedia_orders.npz", both=both_order, questions=np.array(questions))
    prepared = json.loads((OUT / "hybrid.json").read_text(encoding="utf-8"))

    def mean(way, half):
        return float(np.mean([reports[s][half][way]["has_answer"] for s in names]))

    gains = {h: mean("both", h) - mean("keyword", h) for h in ("first", "second")}
    worst = max(reports[s]["all"]["keyword"]["has_answer"] - reports[s]["all"]["both"]["has_answer"] for s in names)
    qualifies = all(g >= MIN_GAIN - 1e-9 for g in gains.values()) and worst <= MAX_LOSS + 1e-9
    verdict = {"both_mean_gain_by_half": gains, "both_worst_loss_on_one_kind": worst,
               "both_qualifies": qualifies, "chosen": "both" if qualifies else "keyword",
               "mean_has_answer": {w: mean(w, "all") for w in WAYS},
               "prepared_library_keyword": {s: prepared[s]["all"]["keyword"]["has_answer"] for s in names}}
    print(f"both: mean gain {gains['first']:+.1%} / {gains['second']:+.1%} (halves), worst loss on one "
          f"kind {worst:+.1%}: {'qualifies' if qualifies else 'does not qualify'}", flush=True)

    # one question at a time, as `abstain ask --lookup wikipedia` would: lookup, then text fetched
    single = {}
    for name in names:
        _, _, join = STORES[name]
        one = Library(INDEX, WikipediaSource(FILES), join=join)
        times = {"keyword": [], "both": []}
        for question, *_ in truths[name][:TIMED]:
            began = time.perf_counter()
            one.find(question)
            times["keyword"].append(time.perf_counter() - began)
            began = time.perf_counter()
            got, _ = one.top(question, CANDIDATES)
            fresh = MeaningReader.__new__(MeaningReader)  # nothing kept from earlier questions
            fresh.model, fresh.batch_size, fresh._kept = reader.model, reader.batch_size, {}
            fresh.cosines(question, [passage_text(*one.passage(int(i))) for i in got])
            times["both"].append(time.perf_counter() - began)
        single[name] = {w: {"median_s": float(np.median(t)), "max_s": float(np.max(t))} for w, t in times.items()}
        print(name, "one at a time:", single[name], flush=True)

    manifest = json.loads((INDEX / "library.json").read_text(encoding="utf-8"))
    minutes = build_minutes()
    library_facts = {
        "files": len(FILES), "articles_bytes": sum(f.stat().st_size for f in FILES),
        "passages": manifest["passages"], "postings": manifest["postings"], "shards": len(manifest["shards"]),
        "capped_postings": manifest["capped"],
        "index_bytes": sum(f.stat().st_size for f in INDEX.rglob("*") if f.is_file()),
        "build_worker_minutes": sum(minutes.values()), "build_files_timed": len(minutes), "build_workers": 2,
        "keyword_step": {"workers": args.workers, "seconds": float(lookup_s.sum())},
        "fetch_step": {"passages": len(text), "seconds": fetch_s},
    }
    result = {"library": library_facts, **reports, "verdict": verdict, "one_at_a_time": single}
    (OUT / "wikipedia.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(library_facts, indent=1), flush=True)


if __name__ == "__main__":
    main()
