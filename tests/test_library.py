"""The on-disk library: the same lookups as the in-memory one, split across shards."""

import json

import numpy as np
import pytest

import abstain.library as library
from abstain.library import Library, LibraryWriter, ListSource
from abstain.retrieval import Paragraphs

WORDS = ("river castle king queen battle treaty harbour mountain canal bridge poet novel "
         "physics enzyme planet comet glacier volcano senate empire bishop cathedral").split()


def corpus(n=120, seed=0):
    rng = np.random.default_rng(seed)
    passages = [" ".join(rng.choice(WORDS, size=int(rng.integers(5, 30)))) + f" number{i}" for i in range(n)]
    titles = [f"Article_{i // 4}" for i in range(n)]
    passages[7] = passages[3]  # an exact tie, which must go to the lower number
    titles[7] = titles[3]
    return passages, titles


def questions(seed=1, n=60):
    rng = np.random.default_rng(seed)
    out = [f"What is the {' '.join(rng.choice(WORDS, size=int(rng.integers(1, 5))))}?" for _ in range(n)]
    return out + ["Which number17 river?", "Who wrote zzzz?", "What is it?", "number3 castle"]


@pytest.fixture
def small_shards(monkeypatch):
    monkeypatch.setattr(library, "SHARD_PASSAGES", 7)  # many shards, so the statistics must be pooled


@pytest.mark.parametrize("join", [1, 3])
def test_every_lookup_matches_the_in_memory_index(tmp_path, small_shards, join):
    passages, titles = corpus()
    memory = Paragraphs(passages, titles, join=join)
    disk = Library.build(tmp_path, ListSource(passages, titles), join=join)
    assert len(disk) == len(memory) and len(disk.shards) == 18
    for question in questions():
        a, b = memory.find(question), disk.find(question)
        assert (a.index, a.title, a.passage, a.terms) == (b.index, b.title, b.passage, b.terms), question
        assert a.score == pytest.approx(b.score, rel=1e-5, abs=1e-6)
        assert a.runner_up == pytest.approx(b.runner_up, rel=1e-5, abs=1e-6)


def test_scores_of_the_best_passages_match(tmp_path, small_shards):
    passages, titles = corpus()
    memory = Paragraphs(passages, titles)
    disk = Library.build(tmp_path, ListSource(passages, titles))
    for question in questions():
        everything = memory.scores(question)
        ids, scores = disk.top(question, 10)
        expected = np.lexsort((np.arange(len(everything)), -everything))[:10]
        expected = expected[everything[expected] > 0]
        assert ids.tolist() == expected.tolist(), question
        assert np.allclose(scores, everything[expected], rtol=1e-5)


def test_a_tie_goes_to_the_lower_number(tmp_path, small_shards):
    passages, titles = corpus()
    disk = Library.build(tmp_path, ListSource(passages, titles))
    ids, scores = disk.top(passages[3], 2)
    assert ids.tolist() == [3, 7] and scores[0] == scores[1]


def test_a_question_sharing_no_word_gets_the_first_passage(tmp_path):
    disk = Library.build(tmp_path, ListSource(["alpha beta", "gamma"]))
    found = disk.find("Who is zzzz?")
    assert (found.index, found.score, found.runner_up, found.passage) == (0, 0.0, 0.0, "alpha beta")


def test_a_document_of_several_passages_is_fetched_by_part(tmp_path):
    class Pages:
        pages = {10: ("Moon", ["The moon orbits.", "Tides follow the moon."]), 11: ("Sun", ["The sun shines."])}

        def document(self, doc):
            return self.pages[doc]

    writer = LibraryWriter(tmp_path)
    for doc, (title, parts) in Pages.pages.items():
        writer.add(doc, title, parts)
    Library.combine(tmp_path, writer.close())
    disk = Library(tmp_path, Pages())
    found = disk.find("What do tides follow?")
    assert (found.title, found.passage, found.index) == ("Moon", "Tides follow the moon.", 1)


def test_a_word_repeated_past_one_byte_counts_255_times_and_is_recorded(tmp_path):
    writer = LibraryWriter(tmp_path)
    writer.add(0, "", ["echo " * 400])
    writer.add(1, "", ["echo once"])
    shards = writer.close()
    assert shards[0]["capped"] == 1
    Library.combine(tmp_path, shards)
    disk = Library(tmp_path, ListSource(["echo " * 400, "echo once"]))
    assert int(disk.shards[0].counts.max()) == 255
    assert json.loads((tmp_path / "library.json").read_text(encoding="utf-8"))["capped"] == 1


def test_an_unknown_format_is_refused(tmp_path):
    Library.build(tmp_path, ListSource(["one passage"]))
    manifest = tmp_path / "library.json"
    manifest.write_text(manifest.read_text(encoding="utf-8").replace('"format": 2', '"format": 99'), encoding="utf-8")
    with pytest.raises(ValueError, match="not a library"):
        Library(tmp_path, ListSource(["one passage"]))


def test_fused_ranks_reward_agreement_and_keep_ties_in_order():
    from abstain.search import fused_ranks

    keyword = np.array([9.0, 5.0, 5.0, 1.0])
    meaning = np.array([0.1, 0.9, 0.2, 0.8])
    fused = fused_ranks(keyword, meaning, k=1.0)
    # ranks: keyword 1,2,3,4 (the tie in candidate order); meaning 4,1,3,2
    assert np.allclose(fused, [1 / 2 + 1 / 5, 1 / 3 + 1 / 2, 1 / 4 + 1 / 4, 1 / 5 + 1 / 3])
    assert int(np.argmax(fused)) == 1


def test_passage_text_puts_the_title_first():
    from abstain.search import passage_text

    assert passage_text("Hubble_Space_Telescope", "It was launched.") == "Hubble Space Telescope. It was launched."
    assert passage_text("", "No title.") == "No title."


def test_wikipedia_files_are_indexed_and_read_back(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from abstain.retrieval import passages_of
    from abstain.wikipedia import WikipediaSource, index_file

    articles = [
        ("Hubble Space Telescope", "The telescope was launched in 1990. It is named after Edwin Hubble."),
        ("Empty page", ""),
        ("Glacier", "A glacier is a persistent body of dense ice.\nGlaciers move slowly under their own weight."),
    ]
    files = []
    for f in range(2):
        path = tmp_path / f"train-{f:05d}.parquet"
        rows = articles if f == 0 else list(reversed(articles))
        table = pa.table({"id": [str(i) for i in range(3)], "url": [""] * 3,
                          "title": [t for t, _ in rows], "text": [x for _, x in rows]})
        pq.write_table(table, path, row_group_size=2)  # several row groups, as in the real files
        files.append(path)
    folder = tmp_path / "index"
    shards = [shard for i, path in enumerate(files) for shard in index_file(i, path, folder)]
    Library.combine(folder, shards)
    wiki = Library(folder, WikipediaSource(files))
    assert len(wiki) == 2 * sum(len(passages_of(x)) for _, x in articles)
    found = wiki.find("Who is the telescope named after?")
    assert found.title == "Hubble Space Telescope" and "Edwin Hubble" in found.passage
    assert wiki.passage(len(wiki) - 1) == ("Hubble Space Telescope", passages_of(articles[0][1])[-1])
    source = WikipediaSource(files)
    docs = [int(shard.docs[i]) for shard in wiki.shards for i in range(len(shard.docs))]
    together = source.documents(docs)
    assert all(together[d] == source.document(d) for d in docs) and len(together) == len(set(docs))
    numbers = np.arange(len(wiki))[::-1]
    docs, parts = wiki.locate(numbers)
    single = source.passages(zip(docs, parts))
    assert [single[(int(d), int(p))] for d, p in zip(docs, parts)] == [wiki.passage(int(i)) for i in numbers]
    assert len(single) == len(wiki)


def test_meaning_reader_keeps_embeddings_by_text_not_by_number():
    from abstain.search import MeaningReader

    class Encoder:  # a vector per text: its length and its number of e's
        def __init__(self):
            self.seen = []

        def encode(self, texts, **kw):
            self.seen += list(texts)
            vectors = np.array([[len(t), t.count("e")] for t in texts], dtype=np.float32)
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    reader = object.__new__(MeaningReader)
    reader.model, reader.batch_size, reader._kept = Encoder(), 64, {}
    first = reader.cosines("eee", ["aaaa", "eeee"])
    second = reader.cosines("eee", ["eeee", "bbbbbbbb"])  # another library: same places, other passages
    assert first[1] == pytest.approx(second[0]) and first[0] == pytest.approx(second[1])
    assert reader.model.seen.count("eeee") == 1  # met twice, encoded once


def test_a_shard_is_memory_mapped_not_read_whole(tmp_path):
    Library.build(tmp_path, ListSource(["one passage", "another passage"]))
    shard = Library(tmp_path, ListSource(["one passage", "another passage"])).shards[0]
    assert all(isinstance(getattr(shard, key), np.memmap) for key in library._ARRAYS)


def test_a_file_can_be_indexed_up_to_a_row(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from abstain.wikipedia import index_file

    path = tmp_path / "train-00000-of-00041.parquet"
    pq.write_table(pa.table({"title": ["A", "B", "C"], "text": ["alpha one.", "beta two.", "gamma three."]}), path)
    shards = index_file(0, path, tmp_path / "index", rows=2)
    assert sum(s["passages"] for s in shards) == 2


@pytest.mark.parametrize("join", [1, 3])
def test_stored_lookups_give_what_a_live_lookup_gives(tmp_path, small_shards, join):
    from abstain.wikipedia import StoredLookups

    passages, titles = corpus()
    lib = Library.build(tmp_path / "index", ListSource(passages, titles), join=join)
    asked = questions()
    ids = np.full((len(asked), 50), -1, dtype=np.int64)
    scores = np.full((len(asked), 50), np.nan, dtype=np.float32)
    for row, question in enumerate(asked):
        got, score = lib.top(question, 50)
        ids[row, :len(got)], scores[row, :len(got)] = got, score
    np.savez(tmp_path / "candidates.npz", ids=ids, scores=scores, questions=np.array(asked))
    stored = StoredLookups(lib, tmp_path / "candidates.npz")
    for question in asked + ["A castle never stored?"]:
        assert stored.find(question) == lib.find(question)
    assert (stored.stored, stored.live) == (len(asked), 1)


class _Letters:
    """A stand-in sentence encoder: a vector per text from how often a few letters occur."""

    def encode(self, texts, **kw):
        vectors = np.array([[t.count(c) + 0.1 for c in "aeiourst"] for t in texts], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _letters_reader():
    from abstain.search import MeaningReader

    reader = object.__new__(MeaningReader)
    reader.model, reader.batch_size, reader._kept = _Letters(), 64, {}
    return reader


@pytest.mark.parametrize("join", [1, 3])
def test_stored_lookups_in_the_fused_order_give_what_both_gives(tmp_path, small_shards, join):
    from abstain.search import BothLookup
    from abstain.wikipedia import StoredLookups

    passages, titles = corpus()
    lib = Library.build(tmp_path / "index", ListSource(passages, titles), join=join)
    both = BothLookup(lib, _letters_reader())
    asked = questions()
    ids = np.full((len(asked), 50), -1, dtype=np.int64)
    scores = np.full((len(asked), 50), np.nan, dtype=np.float32)
    orders = np.full((len(asked), 50), -1, dtype=np.int16)
    reordered = 0
    for row, question in enumerate(asked):
        got, score, order = both.rank(question)
        ids[row, :len(got)], scores[row, :len(got)] = got, score
        if order is not None:
            orders[row, :len(got)] = order
            reordered += int(order[0] != 0)
    assert reordered  # the fused order is not the keyword order everywhere, or this tests nothing
    np.savez(tmp_path / "candidates.npz", ids=ids, scores=scores, questions=np.array(asked))
    np.savez(tmp_path / "orders.npz", both=orders, questions=np.array(asked))
    stored = StoredLookups(lib, tmp_path / "candidates.npz", orders_file=tmp_path / "orders.npz", searcher=both)
    for question in asked + ["A castle never stored?"]:
        assert stored.find(question) == both.find(question)
    assert (stored.stored, stored.live) == (len(asked), 1)


def test_a_reordered_lookup_scores_the_passage_it_hands_over():
    from abstain.search import handed_over

    lib = Library.__new__(Library)
    lib.join = 1
    lib.passage = lambda i: (f"T{i}", f"passage {i}")
    found = handed_over(lib, "which river", np.array([7, 3, 9]), np.array([5.0, 4.0, 1.0]), np.array([2, 0, 1]))
    assert (found.index, found.passage, found.score, found.runner_up) == (9, "passage 9", 1.0, 5.0)
    kept = handed_over(lib, "which river", np.array([7, 3, 9]), np.array([5.0, 4.0, 1.0]))
    assert (kept.index, kept.score, kept.runner_up) == (7, 5.0, 4.0)
