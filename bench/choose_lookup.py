"""Round 6: how many passages a quiz question is handed, chosen on training questions only.

The rule was written before this ran (artifacts/round6/PROTOCOL.md, part J). For
1, 2 and 3 of the best passages, joined in rank order, count the training
questions whose text then contains an accepted answer word for word. One passage
is used unless two raise that share by 5 points or more; three only if they add
a further 5 points over two. No model is involved, and no question the round is
measured on is read.

    python bench/choose_lookup.py

Writes artifacts/round6/lookup_choice.json, once. The choice is then written into
`abstain.retrieval.TRIVIA_JOIN` by hand.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from abstain.data import TRIVIA_WIKI_FRESH, _trivia_golds, _trivia_wiki_rows
from abstain.retrieval import PASSAGE_WORDS, trivia_paragraphs

OUT = Path("artifacts/round6/lookup_choice.json")
TRAINING = 1000
GAIN = 0.05
MOST = 3


def choose(share: dict[int, float], gain: float = GAIN) -> int:
    """One passage, unless the next one adds `gain` or more; and so on, one at a time."""
    chosen = 1
    for k in sorted(share)[1:]:
        if k != chosen + 1 or share[k] - share[chosen] < gain:
            break
        chosen = k
    return chosen


def main() -> int:
    if OUT.exists():
        print(f"{OUT} exists: the choice has been made", file=sys.stderr)
        return 1
    start = time.time()
    paragraphs = trivia_paragraphs()
    built = time.time() - start
    rows = _trivia_wiki_rows(0)[TRIVIA_WIKI_FRESH:TRIVIA_WIKI_FRESH + TRAINING]
    has = {k: 0 for k in range(1, MOST + 1)}
    words = {k: 0 for k in range(1, MOST + 1)}
    own = 0
    for row in rows:
        scores = paragraphs.scores(row["question"])
        ranked = [int(i) for i in np.argsort(-scores, kind="stable")[:MOST]]
        golds = [g.lower() for g in _trivia_golds(row)]
        own += paragraphs.titles[ranked[0]] in row["pages"]
        for k in has:
            text = "\n\n".join(paragraphs.paragraphs[i] for i in ranked[:k] if i == ranked[0] or scores[i] > 0)
            has[k] += any(g in text.lower() for g in golds)
            words[k] += len(text.split())
    share = {k: has[k] / len(rows) for k in has}
    lengths = sorted(len(p.split()) for p in paragraphs.paragraphs)
    result = {
        "rule": f"one passage unless two contain an accepted answer for {GAIN:.0%} more of the training questions; "
                f"three only if they add a further {GAIN:.0%} over two",
        "training_questions": len(rows),
        "contains_an_accepted_answer": {str(k): round(v, 4) for k, v in share.items()},
        "mean_words_handed_over": {str(k): round(words[k] / len(rows), 1) for k in words},
        "best_passage_from_an_own_page": round(own / len(rows), 4),
        "chosen": choose(share),
        "corpus": {
            "pages": len(set(paragraphs.titles)), "passages": len(paragraphs), "passage_words": PASSAGE_WORDS,
            "median_words": lengths[len(lengths) // 2], "longest": lengths[-1],
            "distinct_words": len(paragraphs._vocabulary), "build_seconds": round(built),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
