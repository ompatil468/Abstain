"""Reading the keyword lookup's best passages again, by meaning.

BM25 finds passages that share the question's words. A quiz question was not written from
any passage, so the passage that answers it often says the same thing in other words. A small
sentence encoder, run only on the keyword lookup's best few passages, can rank those by
meaning instead, or the two rankings can be combined. Nothing here is a second index:
the encoder never sees the rest of the library, so it costs a few dozen short passages a
question, whatever the library's size.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = ["DEFAULT_ENCODER", "CANDIDATES", "BothLookup", "MeaningReader", "fused_ranks", "handed_over",
           "passage_text"]

DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
CANDIDATES = 50  # the keyword lookup's best passages that the meaning reader ranks again


def passage_text(title: str, passage: str) -> str:
    """What the encoder reads for a passage: its article's title, then the passage."""
    title = title.replace("_", " ").strip()
    return f"{title}. {passage}" if title else passage


class MeaningReader:
    """Cosines between a question and passages, from a sentence encoder.

    Embeddings of passages are kept by their text, so a passage met again by a later
    question is not encoded twice. (Kept by a passage's number, as at first, they
    were handed from one library to another whose passages share those numbers.)
    """

    def __init__(self, model_name: str = DEFAULT_ENCODER, *, device: str = "cpu", batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self._kept: dict[str, np.ndarray] = {}

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

    def cosines(self, question: str, texts: Sequence[str]) -> np.ndarray:
        """The cosine of the question with each passage."""
        missing = list(dict.fromkeys(t for t in texts if t not in self._kept))
        if missing:
            for text, vector in zip(missing, self.encode(missing)):
                self._kept[text] = vector
        if not len(texts):
            return np.zeros(0, dtype=np.float32)
        passages = np.stack([self._kept[t] for t in texts])
        return passages @ self.encode([question])[0]


def fused_ranks(*scores: np.ndarray, k: float = 60.0) -> np.ndarray:
    """Reciprocal-rank fusion: each list ranks the candidates, higher scores first.

    A candidate's fused score is the sum over lists of 1 / (k + its rank), ranks from 1.
    Ties within a list are ranked in candidate order. Returns the fused scores.
    """
    total = np.zeros(len(scores[0]), dtype=np.float64)
    for values in scores:
        order = np.argsort(-np.asarray(values, dtype=np.float64), kind="stable")
        ranks = np.empty(len(order), dtype=np.float64)
        ranks[order] = np.arange(1, len(order) + 1)
        total += 1.0 / (k + ranks)
    return total


def handed_over(library, question: str, ids, scores, order=None):
    """The `Lookup` a question is handed from ranked candidates, as `Library.find` gives it.

    `ids` and `scores` are the keyword lookup's candidates, best first; `order` reorders them
    (None keeps the keyword order), and the first `library.join` in that order are handed over.
    The lookup's score is the keyword score of the passage handed first, and its runner-up the
    best keyword score among the other candidates. In keyword order those are the two best
    scores, as always; in another order they still say how clearly keyword search singled out
    the passage that was handed over.
    """
    from abstain.retrieval import Lookup, query_terms

    if not len(ids):  # no passage shares a word with the question: the first is handed over
        ids, scores = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.float32)
    order = np.arange(len(ids)) if order is None else np.asarray(order)
    chosen = ids[order[: library.join]]
    title, passage = library.passage(int(chosen[0]))
    if library.join > 1:
        passage = "\n\n".join(library.passage(int(i))[1] for i in chosen)
    first = int(order[0])
    others = np.delete(np.asarray(scores), first)
    return Lookup(passage=passage, title=title, index=int(chosen[0]), score=float(scores[first]),
                  runner_up=float(others.max()) if len(others) else 0.0, terms=len(query_terms(question)))


def _candidates(library, ids) -> list[tuple[str, str]]:
    """(title, text) of each candidate, fetched together where the library's source can."""
    source = library.source
    if callable(getattr(source, "passages", None)):  # ListSource keeps a list under that name
        docs, parts = library.locate(ids)
        got = source.passages(zip(docs.tolist(), parts.tolist()))
        return [got[(int(d), int(p))] for d, p in zip(docs, parts)]
    return [library.passage(int(i)) for i in ids]


class BothLookup:
    """Keyword and meaning together: what round 8, part D chose for English Wikipedia.

    The keyword lookup's 50 best passages, put in the order of the reciprocal-rank fusion of
    their keyword scores and the meaning reader's cosines (title, then passage). The encoder is
    loaded at the first question, not before.
    """

    def __init__(self, library, reader: MeaningReader | None = None, *, candidates: int = CANDIDATES):
        self.library, self.join, self.candidates = library, library.join, candidates
        self._reader = reader

    @property
    def reader(self) -> MeaningReader:
        if self._reader is None:
            self._reader = MeaningReader()
        return self._reader

    def rank(self, question: str):
        """The keyword candidates, their keyword scores, and the order both give them."""
        ids, scores = self.library.top(question, self.candidates)
        if not len(ids):
            return ids, scores, None
        meaning = self.reader.cosines(question, [passage_text(*c) for c in _candidates(self.library, ids)])
        return ids, scores, np.argsort(-fused_ranks(scores, meaning), kind="stable")

    def find(self, question: str):
        return handed_over(self.library, question, *self.rank(question))
