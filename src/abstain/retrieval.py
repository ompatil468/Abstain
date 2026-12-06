"""Looking a passage up for a question that arrived without one.

With its passage taken away, the model in this project is wrong on seven
questions in eight, and no threshold can make a set of answers out of that. A
wrapper cannot make a model know things. It can go and find the passage.

This is the plainest lookup there is: BM25 over paragraphs, by keyword. It needs
no second model, nothing downloaded and no graphics card, and it is wrong about
three times in ten, which is the point of pairing it with a certificate. The
two numbers it returns beside the paragraph (the best score, and the runner-up's)
are kept with the question, because how clearly one paragraph beat the rest is
evidence about whether it is the right one, and it is available before the model
has said anything.
"""

from __future__ import annotations

import math
import re
from array import array
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

__all__ = [
    "Lookup", "Paragraphs", "squad_paragraphs", "sciq_paragraphs", "trivia_paragraphs", "passages_of",
    "CORPORA", "query_terms", "K1", "B", "PASSAGE_WORDS", "TRIVIA_JOIN",
]

# Textbook constants. Four settings were tried on training questions and differed
# by under two points; these are the ones everybody starts from.
K1 = 1.2
B = 0.75

_TOKEN = re.compile(r"[a-z0-9]+")
# Words a question is made of rather than about.
_STOPWORDS = frozenset(
    "a an the of in on at to for from by with and or is are was were be been being what which who whom "
    "whose when where why how did do does that this these those it its as into than then".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def query_terms(question: str) -> list[str]:
    """The distinct words of a question that the lookup searches for."""
    return list(dict.fromkeys(_tokens(question)))


@dataclass(frozen=True)
class Lookup:
    """What came back for one question."""

    passage: str
    title: str
    index: int
    score: float      # the best paragraph's BM25 score
    runner_up: float  # the second best paragraph's
    terms: int        # how many distinct words of the question were searched for

    def as_meta(self) -> dict:
        """The part that is stored with the question and read by the lookup scorers."""
        return {"score": self.score, "runner_up": self.runner_up, "terms": self.terms, "title": self.title}


class Paragraphs:
    """A BM25 index over paragraphs, each indexed with its article's title in front.

    `join` is how many of the best paragraphs a question is handed, in rank order
    with a blank line between them. The scores kept beside them are still the
    best paragraph's and the second best's.
    """

    def __init__(
        self, paragraphs: list[str], titles: list[str] | None = None, *, k1: float = K1, b: float = B, join: int = 1,
    ):
        if not paragraphs:
            raise ValueError("a lookup needs at least one paragraph")
        titles = list(titles) if titles is not None else [""] * len(paragraphs)
        if len(titles) != len(paragraphs):
            raise ValueError("one title per paragraph")
        if join < 1:
            raise ValueError("a question is handed at least one paragraph")
        self.paragraphs, self.titles = list(paragraphs), titles
        self.k1, self.b, self.join = k1, b, join
        # Every (word, paragraph, count) goes into three flat arrays that are sorted
        # by word once at the end. A Python list of pairs per word costs about a
        # hundred bytes a pair, which is gigabytes for a few hundred thousand passages.
        vocabulary: dict[str, int] = {}
        words, where, counts = array("i"), array("i"), array("f")
        lengths = np.empty(len(self.paragraphs), dtype=np.float32)
        for i, (title, text) in enumerate(zip(titles, self.paragraphs)):
            document = _tokens(f"{title.replace('_', ' ')} {text}")
            lengths[i] = len(document)
            for term, count in Counter(document).items():
                words.append(vocabulary.setdefault(term, len(vocabulary)))
                where.append(i)
                counts.append(count)
        self._norm = k1 * (1 - b + b * lengths / max(float(lengths.mean()), 1.0))
        words = np.array(words, dtype=np.int32)
        order = np.argsort(words, kind="stable")  # stable: each word's paragraphs stay in order
        self._where = np.array(where, dtype=np.int32)[order]
        self._counts = np.array(counts, dtype=np.float32)[order]
        self._bounds = np.searchsorted(words[order], np.arange(len(vocabulary) + 1))
        n = len(self.paragraphs)
        self._idf = [math.log(1 + (n - found + 0.5) / (found + 0.5)) for found in np.diff(self._bounds).tolist()]
        self._vocabulary = vocabulary

    def __len__(self) -> int:
        return len(self.paragraphs)

    def scores(self, question: str) -> np.ndarray:
        """Every paragraph's BM25 score for this question."""
        out = np.zeros(len(self.paragraphs), dtype=np.float32)
        for term in query_terms(question):
            word = self._vocabulary.get(term)
            if word is not None:
                start, stop = self._bounds[word], self._bounds[word + 1]
                ids, counts = self._where[start:stop], self._counts[start:stop]
                out[ids] += self._idf[word] * counts * (self.k1 + 1) / (counts + self._norm[ids])
        return out

    def find(self, question: str) -> Lookup:
        """The best paragraph for a question, with how clearly it won."""
        scores = self.scores(question)
        best = int(np.argmax(scores))
        runner_up = float(np.partition(scores, -2)[-2]) if len(scores) > 1 else 0.0
        passage = self.paragraphs[best]
        if self.join > 1:
            # the next best after it; one that shares no word with the question is left out
            ranked = np.argsort(-scores, kind="stable")[: self.join]
            passage = "\n\n".join(self.paragraphs[i] for i in ranked if i == best or scores[i] > 0)
        return Lookup(
            passage=passage, title=self.titles[best], index=best,
            score=float(scores[best]), runner_up=runner_up, terms=len(query_terms(question)),
        )


@lru_cache(maxsize=1)
def squad_paragraphs() -> Paragraphs:
    """Every distinct paragraph of SQuAD v1.1, both splits: 20,958 of them, from 490 articles."""
    from datasets import load_dataset

    paragraphs: dict[str, str] = {}
    for split in ("train", "validation"):
        rows = load_dataset("rajpurkar/squad", split=split)
        for context, title in zip(rows["context"], rows["title"]):
            paragraphs.setdefault(context, title)
    return Paragraphs(list(paragraphs), list(paragraphs.values()))


@lru_cache(maxsize=1)
def sciq_paragraphs() -> Paragraphs:
    """Every distinct supporting paragraph of SciQ, all three splits: 12,241 of them. They have no titles."""
    from datasets import load_dataset

    paragraphs: dict[str, None] = {}
    for split in ("train", "validation", "test"):
        for support in load_dataset("allenai/sciq", split=split)["support"]:
            if support.strip():
                paragraphs.setdefault(support.strip())
    return Paragraphs(list(paragraphs))


# A whole Wikipedia page is too long to hand to the model, so a page is cut into
# passages of about this many words. Fixed before anything was looked up.
PASSAGE_WORDS = 100
# A passage shorter than this is not closed yet: a heading stays with what follows it.
_PASSAGE_MIN_WORDS = 20
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def passages_of(text: str, words: int = PASSAGE_WORDS) -> list[str]:
    """A page cut into passages of whole sentences, each up to about `words` words.

    Sentences are added to a passage until the next one would take it past the
    limit. A sentence longer than the limit on its own (a table, a list) is cut
    every `words` words.
    """
    out: list[str] = []
    current: list[str] = []
    size = 0

    def close() -> None:
        nonlocal size
        if current:
            out.append(" ".join(current))
            current.clear()
            size = 0

    for line in text.split("\n"):
        for sentence in _SENTENCE_BREAK.split(line.strip()):
            tokens = sentence.split()
            if not tokens:
                continue
            if len(tokens) > words:
                close()
                out.extend(" ".join(tokens[i:i + words]) for i in range(0, len(tokens), words))
                continue
            if size + len(tokens) > words and size >= _PASSAGE_MIN_WORDS:
                close()
            current.append(" ".join(tokens))
            size += len(tokens)
    close()
    return out


# How many of the best passages a quiz question is handed. Chosen once, on training
# questions, by the rule in artifacts/round6/PROTOCOL.md: the text contains an accepted
# answer for 55.6% of them with one passage, 67.7% with two and 74.3% with three
# (artifacts/round6/lookup_choice.json).
TRIVIA_JOIN = 3


@lru_cache(maxsize=1)
def trivia_paragraphs() -> Paragraphs:
    """The Wikipedia pages TriviaQA supplies with its validation questions, cut into passages.

    10,033 pages. The questions were written by quiz setters and the pages were
    gathered afterwards, so unlike SQuAD's and SciQ's these questions were not
    written from the text that is searched. Building the index takes a couple of
    minutes; it is kept for the life of the process.
    """
    import pyarrow.parquet as pq

    from abstain.data import trivia_wiki_file

    pages: dict[str, str] = {}
    for batch in pq.ParquetFile(trivia_wiki_file()).iter_batches(batch_size=200, columns=["entity_pages"]):
        for entry in batch.column("entity_pages").to_pylist():
            for title, text in zip(entry["title"], entry["wiki_context"]):
                pages.setdefault(title, text)
    passages, titles = [], []
    for title, text in pages.items():
        for passage in passages_of(text):
            passages.append(passage)
            titles.append(title)
    return Paragraphs(passages, titles, join=TRIVIA_JOIN)


# What `abstain ask --lookup` can search, by name.
CORPORA = {"squad": squad_paragraphs, "sciq": sciq_paragraphs, "trivia": trivia_paragraphs}
