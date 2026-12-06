"""Round 8, part A: the on-disk library against the in-memory index. PROTOCOL.md part A, once.

The TriviaQA pages already on this machine, cut into passages as in round 6, indexed both
ways; the first 2,000 questions of trivia_lookup_train looked up both ways, three passages
joined. Every difference is listed; one counts as a tie only where the two best scores
differ by less than 1e-4.

    python bench/round8_library_check.py   # -> artifacts/round8/library_check.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
from abstain import cli  # noqa: E402
from abstain.library import Library, ListSource  # noqa: E402
from abstain.retrieval import TRIVIA_JOIN, trivia_paragraphs  # noqa: E402

OUT = Path("artifacts/round8")
INDEX = OUT / "trivia_index"
N = 2000
TIE = 1e-4


def main() -> None:
    began = time.perf_counter()
    memory = trivia_paragraphs()
    memory_build = time.perf_counter() - began
    source = ListSource(memory.paragraphs, memory.titles)

    if INDEX.exists():
        raise SystemExit(f"{INDEX} exists: this check runs once, on an index it builds itself")
    began = time.perf_counter()
    disk = Library.build(INDEX, source, join=TRIVIA_JOIN)
    disk_build = time.perf_counter() - began
    size = sum(f.stat().st_size for f in INDEX.iterdir())
    manifest = json.loads((INDEX / "library.json").read_text(encoding="utf-8"))

    questions = [r.question for r in cli._load_records("artifacts/trivia_lookup_train.jsonl")[:N]]
    differences, ties, memory_s, disk_s = [], 0, 0.0, 0.0
    for question in questions:
        t = time.perf_counter()
        a = memory.find(question)
        memory_s += time.perf_counter() - t
        t = time.perf_counter()
        b = disk.find(question)
        disk_s += time.perf_counter() - t
        if (a.index, a.passage) == (b.index, b.passage):
            continue
        near = abs(a.score - a.runner_up) < TIE or abs(b.score - b.runner_up) < TIE
        ties += near
        differences.append({"question": question, "memory": [a.index, a.score, a.runner_up],
                            "disk": [b.index, b.score, b.runner_up], "near_tie": bool(near)})
        print("DIFFERENT", question, differences[-1], flush=True)

    report = {
        "passages": len(disk), "shards": len(disk.shards), "postings": manifest["postings"],
        "postings_per_passage": manifest["postings"] / len(disk),
        "bytes_on_disk": size, "bytes_per_posting": size / manifest["postings"],
        "build_seconds": {"in_memory": memory_build, "on_disk": disk_build},
        "questions": len(questions), "different": len(differences), "of_which_near_ties": ties,
        "differences": differences,
        "ms_per_question": {"in_memory": 1000 * memory_s / len(questions), "on_disk": 1000 * disk_s / len(questions)},
    }
    (OUT / "library_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "differences"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
