"""Look many questions up in the English Wikipedia library at once, as round 8 part D did.

The same three steps as `round8_wikipedia.py`: every keyword lookup first (several processes, each
with the library open), then every candidate passage fetched in one pass over the dump, then the
meaning reader's order. Writes what `wikipedia.StoredLookups` reads back: the 50 candidates and
their keyword scores (`<name>_candidates.npz`) and the order keyword and meaning give them
(`<name>_orders.npz`), each with the questions they belong to, in order. Nothing is judged here:
whether a lookup holds the answer is worked out when the store is built.

    python bench/lookup_many.py <dataset> <n> <out folder> [--workers 4]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "src")
import round8_wikipedia as w  # noqa: E402  (its keyword step, unchanged)
from abstain import wikipedia  # noqa: E402
from abstain.search import MeaningReader, fused_ranks, passage_text  # noqa: E402


def questions_of(dataset: str, n: int) -> list[str]:
    from abstain.data import enwiki_questions

    return [q for _, q, *_ in enwiki_questions(dataset, n)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("n", type=int)
    parser.add_argument("out")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    candidates, orders = out / f"{args.dataset}_candidates.npz", out / f"{args.dataset}_orders.npz"
    if orders.exists():
        raise SystemExit(f"{orders} exists: these questions were looked up already")
    questions = questions_of(args.dataset, args.n)
    print(f"{args.dataset}: {len(questions):,} questions", flush=True)

    if candidates.exists():
        saved = np.load(candidates)
        if saved["questions"].tolist() != questions:
            raise SystemExit(f"{candidates} holds other questions")
        ids, scores = saved["ids"], saved["scores"]
    else:
        w.INDEX = wikipedia.INDEX
        ids, scores, seconds = w.keyword_step(questions, args.workers)
        np.savez(candidates, ids=ids, scores=scores, seconds=seconds, questions=np.array(questions))

    library = wikipedia.library()
    began = time.time()
    numbers = np.unique(ids[ids >= 0])
    docs, parts = library.locate(numbers)
    fetched = library.source.passages(zip(docs.tolist(), parts.tolist()))
    text = {int(n): fetched[(int(d), int(p))] for n, d, p in zip(numbers, docs, parts)}
    print(f"[{time.strftime('%H:%M:%S')}] fetched {len(text):,} passages in {(time.time() - began) / 60:.1f} min", flush=True)

    reader = MeaningReader()
    both = np.full(ids.shape, -1, dtype=np.int16)
    began = time.time()
    for row, question in enumerate(questions):
        got = ids[row][ids[row] >= 0]
        if not len(got):
            continue  # nothing shares a word with the question: StoredLookups hands over passage 0
        meaning = reader.cosines(question, [passage_text(*text[int(i)]) for i in got])
        both[row, :len(got)] = np.argsort(-fused_ranks(scores[row][:len(got)], meaning), kind="stable")
        if row % 500 == 499:
            print(f"[{time.strftime('%H:%M:%S')}] ordered {row + 1:,} ({(time.time() - began) / (row + 1):.2f} s each)", flush=True)
    np.savez(orders, both=both, questions=np.array(questions))
    print(f"[{time.strftime('%H:%M:%S')}] wrote {candidates} and {orders}", flush=True)


if __name__ == "__main__":
    main()
