"""Round 8, part D's sanity check: is SQuAD's low share a bug, or the library being hard?

Part D found that only 23 to 26% of SQuAD training questions get a passage holding the answer
from all of English Wikipedia (73% from the library built for them). A bug in the index or in
the read-back (wrong passage numbers, wrong titles) would look the same. This reads the 50
keyword candidates part D kept for each question and counts, for SQuAD and TriviaQA, how often
the question's own article (pages) is among them at any rank, and at which rank it first comes;
and whether the own article exists in the library at all (its title among the dump's titles).
If the index were broken, the own article would almost never be among the 50, even for the
quiz questions whose part D share matched the prepared library. Nothing here is graded or decides.

    python bench/round8_own_article.py   # -> artifacts/round8/own_article.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "src")
import round8_wikipedia as d  # noqa: E402  (part D's questions, unchanged)
from abstain import wikipedia  # noqa: E402

OUT = Path("artifacts/round8")


def norm(title: str) -> str:
    return title.replace("_", " ").casefold()


def main() -> None:
    saved = np.load(OUT / "wikipedia_candidates.npz")
    at = {q: i for i, q in enumerate(saved["questions"].tolist())}
    library = wikipedia.library()
    titles = set()
    for f in wikipedia.FILES.glob("train-*-of-00041.parquet"):
        titles.update(norm(t) for t in pq.read_table(f, columns=["title"]).column("title").to_pylist())
    report = {"library_titles": len(titles)}
    for kind, truth in (("squad", d.squad_truth()), ("trivia", d.trivia_truth())):
        rows = [(q, own) for q, _, own in truth]
        ids = saved["ids"][[at[q] for q, _ in rows]]
        docs, _ = library.locate(np.where(ids >= 0, ids, 0).ravel())
        doc_title = {doc: norm(title) for doc, title, _ in library.source._rows(set(int(x) for x in docs))}
        ranks, exists = [], []
        for (q, own), row_ids, row_docs in zip(rows, ids, docs.reshape(ids.shape)):
            wanted = {norm(t) for t in own}
            exists.append(bool(wanted & titles))
            found = [r for r, (i, doc) in enumerate(zip(row_ids, row_docs)) if i >= 0 and doc_title[int(doc)] in wanted]
            ranks.append(found[0] + 1 if found else None)
        got = [r for r in ranks if r is not None]
        report[kind] = {
            "questions": len(rows),
            "own_article_in_library": float(np.mean(exists)),
            "own_in_top_1": float(np.mean([r == 1 for r in ranks])),
            "own_in_top_10": float(np.mean([r is not None and r <= 10 for r in ranks])),
            "own_in_top_50": float(np.mean([r is not None for r in ranks])),
            "median_rank_when_found": float(np.median(got)) if got else None,
        }
        print(kind, json.dumps(report[kind]), flush=True)
    (OUT / "own_article.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
