"""Round 8, part D, first step: the Wikipedia build checked on its first file. PROTOCOL.md part D.

The first file's articles cut into passages and indexed both ways, by the on-disk writer the
whole library is built with and by the in-memory `Paragraphs`; the 1,000 trivia_lookup_train
questions looked up in both, three passages joined. Every difference is listed; a tie under
1e-4 is the only one excused.

    python bench/round8_wikipedia_check.py   # -> artifacts/round8/wikipedia_check.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, "src")
from abstain import cli  # noqa: E402
from abstain.library import Library  # noqa: E402
from abstain.retrieval import TRIVIA_JOIN, Paragraphs, passages_of  # noqa: E402
from abstain.wikipedia import WikipediaSource, index_file  # noqa: E402

FILE = Path("data/wikipedia/20231101.en/train-00000-of-00041.parquet")
FOLDER = Path("data/wikipedia/check_index")
OUT = Path("artifacts/round8/wikipedia_check.json")
TIE = 1e-4


def main() -> None:
    if FOLDER.exists():
        raise SystemExit(f"{FOLDER} exists: this check runs once, on an index it builds itself")
    began = time.perf_counter()
    passages, titles = [], []
    for batch in pq.ParquetFile(FILE).iter_batches(batch_size=2000, columns=["title", "text"]):
        for title, text in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):
            for passage in passages_of(text or ""):
                passages.append(passage)
                titles.append(title or "")
    memory = Paragraphs(passages, titles, join=TRIVIA_JOIN)
    memory_build = time.perf_counter() - began

    began = time.perf_counter()
    Library.combine(FOLDER, index_file(0, FILE, FOLDER))
    disk = Library(FOLDER, WikipediaSource([FILE]), join=TRIVIA_JOIN)
    disk_build = time.perf_counter() - began

    questions = [r.question for r in cli._load_records("artifacts/trivia_lookup_train.jsonl")]
    differences, ties, memory_s, disk_s = [], 0, 0.0, 0.0
    for question in questions:
        t = time.perf_counter()
        a = memory.find(question)
        memory_s += time.perf_counter() - t
        t = time.perf_counter()
        b = disk.find(question)
        disk_s += time.perf_counter() - t
        if (a.index, a.passage, a.title) == (b.index, b.passage, b.title):
            continue
        near = abs(a.score - a.runner_up) < TIE or abs(b.score - b.runner_up) < TIE
        ties += near
        differences.append({"question": question, "memory": [a.index, a.score, a.runner_up, a.title],
                            "disk": [b.index, b.score, b.runner_up, b.title], "near_tie": bool(near)})
        print("DIFFERENT", differences[-1], flush=True)
    manifest = json.loads((FOLDER / "library.json").read_text(encoding="utf-8"))
    size = sum(f.stat().st_size for f in FOLDER.rglob("*") if f.is_file())
    report = {"articles_file": FILE.name, "passages": len(disk), "shards": len(disk.shards),
              "postings": manifest["postings"], "bytes_on_disk": size, "bytes_per_posting": size / manifest["postings"],
              "build_seconds": {"in_memory": memory_build, "on_disk": disk_build},
              "questions": len(questions), "different": len(differences), "of_which_near_ties": ties,
              "differences": differences,
              "ms_per_question": {"in_memory": 1000 * memory_s / len(questions), "on_disk": 1000 * disk_s / len(questions)}}
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "differences"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
