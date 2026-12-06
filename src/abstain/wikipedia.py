"""English Wikipedia as a library nobody prepared for the questions.

The text is the `wikimedia/wikipedia` dump on the Hugging Face hub: one row per article
(`id`, `url`, `title`, `text`) in a few dozen parquet files. Each article is cut into passages
by `retrieval.passages_of`, as the TriviaQA pages were, and indexed by `library.LibraryWriter`,
one writer per file so that files can be indexed in parallel. A document number is the file's
position in the sorted file list times 2^32 plus the article's row in that file; fetching a
passage back reads that one row's row group from the file.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Sequence

__all__ = ["WikipediaSource", "StoredLookups", "index_file", "document_number", "library", "FILES", "INDEX"]

_ROW_BITS = 32

# Where round 8 put the dump and its index.
FILES = Path("data/wikipedia/20231101.en")
INDEX = Path("data/wikipedia/index")


def library(*, join: int = 1):
    """The whole English Wikipedia index, its text read back from the dump."""
    from abstain.library import Library

    files = sorted(FILES.glob("train-*-of-00041.parquet"))
    if len(files) != 41 or not (INDEX / "library.json").exists():
        raise FileNotFoundError(f"the Wikipedia library is not built: {FILES} and {INDEX} (round 8, part D)")
    return Library(INDEX, WikipediaSource(files), join=join)


def document_number(file_index: int, row: int) -> int:
    return (file_index << _ROW_BITS) | row


class WikipediaSource:
    """Titles and passages of articles, read back from the parquet files they were indexed from."""

    def __init__(self, files: Sequence[str | Path], *, keep: int = 64):
        import pyarrow.parquet as pq

        self.files = [Path(f) for f in files]
        self._readers = [pq.ParquetFile(f) for f in self.files]
        self._starts = []
        for reader in self._readers:
            sizes = [reader.metadata.row_group(i).num_rows for i in range(reader.num_row_groups)]
            starts, total = [], 0
            for size in sizes:
                starts.append(total)
                total += size
            self._starts.append(starts)
        self._groups: OrderedDict = OrderedDict()  # (file, group) -> (titles, texts), the latest kept
        self._keep = keep

    def _group(self, file_index: int, group: int):
        key = (file_index, group)
        if key in self._groups:
            self._groups.move_to_end(key)
            return self._groups[key]
        table = self._readers[file_index].read_row_group(group, columns=["title", "text"])
        value = (table.column("title").to_pylist(), table.column("text").to_pylist())
        self._groups[key] = value
        if len(self._groups) > self._keep:
            self._groups.popitem(last=False)
        return value

    def article(self, doc: int) -> tuple[str, str]:
        from bisect import bisect_right

        file_index, row = doc >> _ROW_BITS, doc & ((1 << _ROW_BITS) - 1)
        starts = self._starts[file_index]
        group = bisect_right(starts, row) - 1
        titles, texts = self._group(file_index, group)
        return titles[row - starts[group]], texts[row - starts[group]]

    def document(self, doc: int) -> tuple[str, list[str]]:
        from abstain.retrieval import passages_of

        title, text = self.article(doc)
        return title, passages_of(text)

    def _rows(self, docs):
        """(doc, title, text) for each distinct document, in file order, each row group read once.

        A row group holds 1,000 articles and must be read whole to reach one of them, so
        fetching the candidates of thousands of questions one by one would read the same
        groups over and over; sorted, each is read once.
        """
        from bisect import bisect_right

        wanted: dict[tuple[int, int], list[int]] = {}
        for doc in sorted(set(int(d) for d in docs)):
            file_index, row = doc >> _ROW_BITS, doc & ((1 << _ROW_BITS) - 1)
            group = bisect_right(self._starts[file_index], row) - 1
            wanted.setdefault((file_index, group), []).append(doc)
        for (file_index, group), group_docs in sorted(wanted.items()):
            table = self._readers[file_index].read_row_group(group, columns=["title", "text"])
            titles, texts = table.column("title").to_pylist(), table.column("text").to_pylist()
            start = self._starts[file_index][group]
            for doc in group_docs:
                row = (doc & ((1 << _ROW_BITS) - 1)) - start
                yield doc, titles[row], texts[row]

    def documents(self, docs) -> dict[int, tuple[str, list[str]]]:
        """Many documents at once: doc -> (title, passages)."""
        from abstain.retrieval import passages_of

        return {doc: (title, passages_of(text or "")) for doc, title, text in self._rows(docs)}

    def passages(self, pairs) -> dict[tuple[int, int], tuple[str, str]]:
        """Many single passages at once: (doc, part) -> (title, text).

        As `documents`, keeping only the passages asked for: the candidates of thousands
        of questions come from most of the encyclopedia, and their articles whole would
        not fit in memory.
        """
        from abstain.retrieval import passages_of

        parts: dict[int, set[int]] = {}
        for doc, part in pairs:
            parts.setdefault(int(doc), set()).add(int(part))
        out = {}
        for doc, title, text in self._rows(parts):
            cut = passages_of(text or "")
            for part in parts[doc]:
                out[(doc, part)] = (title, cut[part])
        return out

def index_file(file_index: int, path: str | Path, folder: str | Path, *, batch_rows: int = 2000,
               rows: int | None = None) -> list[dict]:
    """Index one parquet file of articles (its first `rows`, if given) into shards named after it.

    Returns the shards written, for `Library.combine`.
    """
    import pyarrow.parquet as pq

    from abstain.library import LibraryWriter
    from abstain.retrieval import passages_of

    writer = LibraryWriter(folder, prefix=f"f{file_index:03d}")
    row = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=["title", "text"]):
        for title, text in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):
            if rows is not None and row >= rows:
                return writer.close()
            passages = passages_of(text or "")
            if passages:
                writer.add(document_number(file_index, row), title or "", passages)
            row += 1
    return writer.close()


class StoredLookups:
    """Lookups already made over a library, read back instead of searched again.

    `bench/round8_wikipedia.py` kept the 50 best passages of every question it searched, with
    their keyword scores (`artifacts/round8/wikipedia_candidates.npz`) and the order keyword and
    meaning together give them (`wikipedia_orders.npz`). A search over 37 million passages takes
    about a second; building stores from those questions reads the result back. With no orders
    the keyword order is kept, which is what `Library.find` returns: both order passages by
    score and then by number. A question not in the files goes to `searcher` (by default the
    library's own keyword lookup).
    """

    def __init__(self, library, candidates_file: str | Path, *, orders_file: str | Path | None = None,
                 searcher=None):
        import numpy as np

        saved = np.load(candidates_file)
        questions = saved["questions"].tolist()
        self._at = {q: i for i, q in enumerate(questions)}
        self._ids, self._scores, self._orders = saved["ids"], saved["scores"], None
        if orders_file is not None:
            orders = np.load(orders_file)
            if orders["questions"].tolist() != questions:
                raise ValueError(f"{orders_file} does not hold the questions of {candidates_file}, in order")
            self._orders = orders["both"]
        self.library, self.join = library, library.join
        self.searcher = searcher or library
        self.stored = self.live = 0

    def find(self, question: str):
        from abstain.search import handed_over

        at = self._at.get(question)
        if at is None:
            self.live += 1
            return self.searcher.find(question)
        self.stored += 1
        n = int((self._ids[at] >= 0).sum())
        order = None if self._orders is None or not n else self._orders[at][:n]
        return handed_over(self.library, question, self._ids[at][:n], self._scores[at][:n], order)
