"""A lookup over a library too big to keep in memory.

`retrieval.Paragraphs` holds every passage and every posting in memory: right for
SQuAD's twenty thousand paragraphs, impossible for an encyclopedia on a laptop
with 16 GB. A `Library` is the same BM25 -- the same words, the same constants and
statistics over the whole library, so the same scores up to float rounding --
written to disk once, in shards, and memory-mapped when a question arrives.

Only the postings are stored. The text stays where it came from (a list in memory,
or the downloaded files of an encyclopedia), and a passage is fetched from there
when it is handed over: a `source` turns a document number back into its title and
passages, cut the same way they were cut when indexed.

Each shard holds at most 65,536 passages, so a passage's number inside its shard
fits in 16 bits; a posting costs three bytes. A count is one byte, so a word repeated
more than 255 times in one passage (a table of numbers, in practice) counts 255 times;
the shards record how many postings that touched, and BM25 has long saturated by then. Words are found by a 64-bit hash.
Within a shard every hash is checked to be distinct; across shards two different
words would have to share one of 2^64 values, about a one-in-100,000 chance for
twenty million distinct words, and the only effect would be that a question about
one also finds the other.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np

from abstain.retrieval import B, K1, Lookup, _tokens, query_terms

__all__ = ["Library", "LibraryWriter", "ListSource", "SHARD_PASSAGES", "term_hashes"]

SHARD_PASSAGES = 65_536
MAX_COUNT = 255  # a count is one byte: a word repeated more often in one passage counts this many times
_FORMAT = 2  # 1 kept each shard in one .npz archive, which cannot be memory-mapped
_ARRAYS = ("keys", "bounds", "where", "counts", "lengths", "docs", "parts")


def term_hashes(terms: Iterable[str]) -> np.ndarray:
    """A 64-bit hash of each word, the key a shard finds it by."""
    return np.array(
        [int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest(), "little") for t in terms],
        dtype=np.uint64,
    )


class Source(Protocol):
    """Where a library's text lives."""

    def document(self, doc: int) -> tuple[str, list[str]]:
        """The title of document `doc` and its passages, cut as they were indexed."""
        ...


class ListSource:
    """Passages held in memory, each its own document: for tests and small libraries."""

    def __init__(self, passages: Sequence[str], titles: Sequence[str] | None = None):
        self.passages = list(passages)
        self.titles = list(titles) if titles is not None else [""] * len(self.passages)

    def document(self, doc: int) -> tuple[str, list[str]]:
        return self.titles[doc], [self.passages[doc]]

    def documents(self) -> Iterable[tuple[int, str, list[str]]]:
        for doc, (title, passage) in enumerate(zip(self.titles, self.passages)):
            yield doc, title, [passage]


class LibraryWriter:
    """Index documents into shards under `folder`, in the order they are added.

    `prefix` names this writer's shards, so that several writers (one per input
    file, in separate processes) can fill one folder; `Library.combine` then lists
    them in a fixed order.
    """

    def __init__(self, folder: str | Path, prefix: str = "s"):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shards: list[dict] = []
        self.capped = 0  # postings whose count was cut to MAX_COUNT, in the shard being written
        self._reset()

    def _reset(self) -> None:
        self._terms: dict[str, int] = {}
        self._words, self._where, self._counts = [], [], []
        self._lengths, self._docs, self._parts = [], [], []

    def add(self, doc: int, title: str, passages: Sequence[str]) -> None:
        """Index one document's passages, each with the document's title in front."""
        heading = title.replace("_", " ")
        for part, passage in enumerate(passages):
            if len(self._lengths) == SHARD_PASSAGES:
                self._flush()
            local = len(self._lengths)
            document = _tokens(f"{heading} {passage}")
            for term, count in Counter(document).items():
                if count > MAX_COUNT:
                    # a table of numbers written without spaces is one "word" to the passage
                    # cutter and hundreds of words here; past 255 BM25 has long saturated
                    self.capped += 1
                    count = MAX_COUNT
                self._words.append(self._terms.setdefault(term, len(self._terms)))
                self._where.append(local)
                self._counts.append(count)
            self._lengths.append(len(document))
            self._docs.append(doc)
            self._parts.append(part)

    def _flush(self) -> None:
        if not self._lengths:
            return
        name = f"{self.prefix}-{len(self.shards):05d}"
        hashes = term_hashes(self._terms)
        if len(np.unique(hashes)) != len(hashes):
            raise ValueError(f"two words of shard {name} share a hash")
        words = hashes[np.asarray(self._words, dtype=np.int64)]
        order = np.lexsort((np.asarray(self._where, dtype=np.int64), words))  # by word, then passage
        keys, starts = np.unique(words[order], return_index=True)
        # one plain .npy file per array, so that a reader can memory-map each one; an
        # .npz archive is read whole into memory, which an encyclopedia's index cannot be
        folder = self.folder / name
        folder.mkdir()
        arrays = {
            "keys": keys,
            "bounds": np.append(starts, len(order)).astype(np.uint32),
            "where": np.asarray(self._where, dtype=np.uint16)[order],
            "counts": np.asarray(self._counts, dtype=np.uint8)[order],
            "lengths": np.asarray(self._lengths, dtype=np.uint32),
            "docs": np.asarray(self._docs, dtype=np.int64),
            "parts": np.asarray(self._parts, dtype=np.uint16),
        }
        for key, array in arrays.items():
            np.save(folder / f"{key}.npy", array)
        self.shards.append({"name": name, "passages": len(self._lengths), "length": int(sum(self._lengths)),
                            "postings": len(order), "capped": self.capped})
        self.capped = 0
        self._reset()

    def close(self) -> list[dict]:
        """Write the last shard; return what was written, for `Library.combine`."""
        self._flush()
        return self.shards


@dataclass
class _Shard:
    keys: np.ndarray
    bounds: np.ndarray
    where: np.ndarray
    counts: np.ndarray
    lengths: np.ndarray
    docs: np.ndarray
    parts: np.ndarray
    offset: int  # the library-wide number of this shard's first passage


class Library:
    """BM25 over shards on disk, scoring as `retrieval.Paragraphs` does.

    `join` is how many of the best passages a question is handed, in rank order with
    a blank line between them, as in `Paragraphs`.
    """

    def __init__(self, folder: str | Path, source: Source, *, join: int = 1):
        self.folder = Path(folder)
        manifest = json.loads((self.folder / "library.json").read_text(encoding="utf-8"))
        if manifest.get("format") != _FORMAT:
            raise ValueError(f"{folder} is not a library this version can read")
        self.k1, self.b = manifest["k1"], manifest["b"]
        self.source, self.join = source, join
        self.shards: list[_Shard] = []
        offset = 0
        for entry in manifest["shards"]:
            folder = self.folder / entry["name"]
            arrays = {key: np.load(folder / f"{key}.npy", mmap_mode="r") for key in _ARRAYS}
            self.shards.append(_Shard(**arrays, offset=offset))
            offset += entry["passages"]
        self.n = offset
        self.average_length = max(manifest["length"] / max(self.n, 1), 1.0)

    @staticmethod
    def combine(folder: str | Path, shards: list[dict], *, k1: float = K1, b: float = B) -> None:
        """Write the manifest that makes the listed shards, in this order, one library."""
        manifest = {
            "format": _FORMAT, "k1": k1, "b": b, "shards": shards,
            "passages": sum(s["passages"] for s in shards), "length": sum(s["length"] for s in shards),
            "postings": sum(s["postings"] for s in shards),
            "capped": sum(s.get("capped", 0) for s in shards),
        }
        Path(folder, "library.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    @classmethod
    def build(cls, folder: str | Path, source: ListSource, **kw) -> "Library":
        """Index a source that can list its documents, in one process."""
        writer = LibraryWriter(folder)
        for doc, title, passages in source.documents():
            writer.add(doc, title, passages)
        cls.combine(folder, writer.close())
        return cls(folder, source, **kw)

    def __len__(self) -> int:
        return self.n

    def top(self, question: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The k best passages' library-wide numbers and BM25 scores, best first.

        Passages that share no word with the question are never returned. Ties go
        to the lower number, as `np.argmax` gives them in `Paragraphs`.
        """
        terms = query_terms(question)
        hashes = term_hashes(terms)
        found = []
        df = np.zeros(len(terms), dtype=np.int64)
        for shard in self.shards:
            at = np.searchsorted(shard.keys, hashes)
            hit = (at < len(shard.keys)) & (shard.keys[np.minimum(at, len(shard.keys) - 1)] == hashes)
            spans = [(t, int(shard.bounds[a]), int(shard.bounds[a + 1])) for t, (a, h) in enumerate(zip(at, hit)) if h]
            for t, start, stop in spans:
                df[t] += stop - start
            found.append(spans)
        idf = [math.log(1 + (self.n - d + 0.5) / (d + 0.5)) for d in df.tolist()]

        best_ids, best_scores = [], []
        for shard, spans in zip(self.shards, found):
            if not spans:
                continue
            out = np.zeros(len(shard.lengths), dtype=np.float32)
            touched = []
            for t, start, stop in spans:  # in the question's word order, as Paragraphs adds them
                ids = np.asarray(shard.where[start:stop], dtype=np.int64)
                counts = np.asarray(shard.counts[start:stop], dtype=np.float32)
                lengths = shard.lengths[ids].astype(np.float32)  # float32 throughout, as Paragraphs
                norm = self.k1 * (1 - self.b + self.b * lengths / self.average_length)
                out[ids] += idf[t] * counts * (self.k1 + 1) / (counts + norm)
                touched.append(ids)
            ids = np.unique(np.concatenate(touched))
            if len(ids) > k:
                ids = ids[np.argsort(-out[ids], kind="stable")[:k]]
            best_ids.append(ids + shard.offset)
            best_scores.append(out[ids])
        if not best_ids:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        ids, scores = np.concatenate(best_ids), np.concatenate(best_scores)
        order = np.lexsort((ids, -scores))[:k]
        return ids[order], scores[order]

    def passage(self, index: int) -> tuple[str, str]:
        """The title and text of passage `index`, fetched from the source."""
        position = np.searchsorted([s.offset for s in self.shards], index, side="right") - 1
        shard = self.shards[int(position)]
        local = index - shard.offset
        title, passages = self.source.document(int(shard.docs[local]))
        return title, passages[int(shard.parts[local])]

    def locate(self, indices) -> tuple[np.ndarray, np.ndarray]:
        """The document and part of each passage number, so that many can be fetched at once."""
        indices = np.asarray(indices, dtype=np.int64)
        position = np.searchsorted([s.offset for s in self.shards], indices, side="right") - 1
        docs, parts = np.empty(len(indices), dtype=np.int64), np.empty(len(indices), dtype=np.int64)
        for p in np.unique(position):
            mask = position == p
            shard = self.shards[int(p)]
            local = indices[mask] - shard.offset
            docs[mask], parts[mask] = shard.docs[local], shard.parts[local]
        return docs, parts

    def find(self, question: str) -> Lookup:
        """The best passage for a question, with how clearly it won, as `Paragraphs.find` gives it."""
        ids, scores = self.top(question, max(self.join, 2))
        if not len(ids):
            # no passage shares a word with the question: Paragraphs hands over the first
            ids, scores = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.float32)
        title, passage = self.passage(int(ids[0]))
        if self.join > 1:
            passage = "\n\n".join(self.passage(int(i))[1] for i in ids[: self.join])
        runner_up = float(scores[1]) if len(scores) > 1 else 0.0
        return Lookup(passage=passage, title=title, index=int(ids[0]), score=float(scores[0]),
                      runner_up=runner_up, terms=len(query_terms(question)))
