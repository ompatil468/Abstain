"""Round 8, part D: why is SQuAD's share so low over Wikipedia? A check after the fact, not a measurement.

Over the whole dump the handed-over text held the answer for 23% of SQuAD training questions,
against 73% over SQuAD's own paragraphs. A first look found that many SQuAD articles ("New York
City", "Detroit", "Energy") are not in the `wikimedia/wikipedia` 20231101.en dump at all, a known
fault of that dump (its discussion #59). This splits part D's own lookups by whether the
question's article (SQuAD) or any of its pages (TriviaQA) is in the dump, matched by title
(underscores as spaces, %-escapes decoded, Unicode NFC, case folded), and for the questions whose
article is there: is it among the 50 candidates, and does its text hold an accepted answer.

    python bench/round8_squad_sanity.py   # -> artifacts/round8/squad_sanity.json
"""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "src")
import round8_wikipedia as w  # noqa: E402
from abstain import wikipedia  # noqa: E402
from abstain.retrieval import TRIVIA_JOIN  # noqa: E402


def key(title: str) -> str:
    return unicodedata.normalize("NFC", unquote(title).replace("_", " ").strip()).casefold()


def main() -> None:
    saved, orders = np.load(w.OUT / "wikipedia_candidates.npz"), np.load(w.OUT / "wikipedia_orders.npz")
    at = {q: i for i, q in enumerate(saved["questions"].tolist())}
    kinds = {"squad": (w.squad_truth(), 1), "trivia": (w.trivia_truth(), TRIVIA_JOIN)}
    wanted = {key(t) for truth, _ in kinds.values() for _, _, own in truth for t in own}

    files = sorted(wikipedia.FILES.glob("train-*-of-00041.parquet"))
    place = {}
    for f, path in enumerate(files):
        for row, title in enumerate(pq.read_table(path, columns=["title"]).column("title").to_pylist()):
            k = key(title or "")
            if k in wanted and k not in place:
                place[k] = wikipedia.document_number(f, row)
    library = wikipedia.library()
    article_text = {d: " ".join(p) for d, (_, p) in library.source.documents(place.values()).items()}

    # the passages part D handed over, both ways, read back
    handed_ids = {}
    for truth, join in kinds.values():
        for question, *_ in truth:
            row = at[question]
            n = int((saved["ids"][row] >= 0).sum())
            ids = saved["ids"][row][:n]
            handed_ids[question] = {"keyword": ids[:join], "both": ids[orders["both"][row][:n][:join]]}
    numbers = np.unique(np.concatenate([v for h in handed_ids.values() for v in h.values()]))
    docs, parts = library.locate(numbers)
    fetched = library.source.passages(zip(docs.tolist(), parts.tolist()))
    text = {int(n): fetched[(int(d), int(p))][1] for n, d, p in zip(numbers, docs, parts)}

    report = {}
    for kind, (truth, join) in kinds.items():
        groups = {"own_in_dump": [], "own_missing": []}
        for question, golds, own in truth:
            present = [place[key(t)] for t in own if key(t) in place]
            row = at[question]
            n = int((saved["ids"][row] >= 0).sum())
            cand_docs, _ = library.locate(saved["ids"][row][:n])
            entry = {way: any(g.lower() in "\n\n".join(text[int(i)] for i in ids).lower() for g in golds)
                     for way, ids in handed_ids[question].items()}
            if present:
                entry["among_50"] = bool(np.isin(cand_docs, present).any())
                entry["answer_in_own"] = any(g.lower() in article_text[d].lower() for d in present for g in golds)
            groups["own_in_dump" if present else "own_missing"].append(entry)
        out = {"questions": len(truth), "share_with_own_in_dump": len(groups["own_in_dump"]) / len(truth)}
        for name, rows in groups.items():
            if rows:
                out[name] = {"questions": len(rows),
                             **{f"has_answer_{w_}": float(np.mean([r[w_] for r in rows])) for w_ in ("keyword", "both")},
                             **({k: float(np.mean([r[k] for r in rows])) for k in ("among_50", "answer_in_own")}
                                if name == "own_in_dump" else {})}
        report[kind] = out
    report["titles_named"], report["titles_found"] = len(wanted), len(place)
    (w.OUT / "squad_sanity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
