"""The question sets: what goes into each, and that the fresh ones really are fresh.

Nothing here downloads anything. `datasets.load_dataset` is replaced by small
in-memory tables, so the tests pin the selection logic, not the datasets.
"""

from __future__ import annotations

import sys
import types

import pytest

from abstain import data
from abstain.data import (
    EXPLANATION,
    SCIQ_TRAIN_SEEN,
    SCIQ_TRAIN_SEEN_ROUND4,
    SQUAD_SEEN,
    SQUAD_TRAIN_SEEN,
    load_examples,
    load_sciq,
    load_squad,
    load_trivia,
    question_type,
)


class Table(list):
    """Enough of a `datasets.Dataset` for the loaders: iterable, shuffle-able, column access."""

    def shuffle(self, seed=0):
        return self

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self]
        return super().__getitem__(key)


def squad_rows(n, prefix="q"):
    return Table(
        {
            "id": f"{prefix}{i}",
            "question": f"What is {prefix} number {i}?",
            "context": f"passage {i}",
            "title": "t",
            "answers": {"text": [f"answer {i}"]},
        }
        for i in range(n)
    )


def trivia_rows(n, prefix):
    return Table(
        {
            "question_id": f"{prefix}_{i}",
            "question": f"Which {prefix} quiz answer is number {i}?",
            "answer": {"value": f"Answer {i}", "aliases": [f"answer {i}", f"the answer {i}", f"Answer {i}"]},
        }
        for i in range(n)
    )


def asked_as(rows, openings):
    """Reword the questions at these positions so that they open with the given word."""
    for i, opening in openings.items():
        rows[i]["question"] = f"{opening} is it number {i}, exactly"


def sciq_rows(n, prefix, support=True):
    return Table(
        {
            "question": f"Which {prefix} thing is number {i}?",
            "correct_answer": f"answer {i}",
            "support": f"support {i}" if support else "",
        }
        for i in range(n)
    )


@pytest.fixture
def tables(monkeypatch):
    """Install fake datasets; the test fills `tables[(repo, split)]`."""
    store: dict[tuple[str, str], Table] = {}
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda repo, *configuration, split: store[(repo, split)]
    monkeypatch.setitem(sys.modules, "datasets", fake)
    from abstain.retrieval import sciq_paragraphs, squad_paragraphs

    # the paragraph indexes are built once per process; not across fake datasets
    squad_paragraphs.cache_clear(), sciq_paragraphs.cache_clear()
    yield store
    squad_paragraphs.cache_clear(), sciq_paragraphs.cache_clear()


class TestQuestionType:
    @pytest.mark.parametrize(
        "question, kind",
        [
            ("Why did it rain?", "why"),
            ("How many moons are there?", "how_many"),
            ("In what year was it built?", "what"),
            ("Name the largest planet.", "other"),
        ],
    )
    def test_groups(self, question, kind):
        assert question_type(question) == kind


class TestSquad:
    def test_first_n_in_order(self, tables):
        tables[("rajpurkar/squad", "validation")] = squad_rows(10)
        out = load_squad(4, with_context=True)
        assert [e.qid for e in out] == [f"squad_open:q{i}" for i in range(4)]
        assert out[0].context == "passage 0" and out[0].dataset == "squad_open"

    def test_without_context_drops_the_passage(self, tables):
        tables[("rajpurkar/squad", "validation")] = squad_rows(3)
        out = load_squad(3, with_context=False)
        assert all(e.context == "" and e.dataset == "squad_closed" for e in out)

    def test_excluded_ranges_are_passed_over(self, tables):
        tables[("rajpurkar/squad", "validation")] = squad_rows(12)
        out = load_squad(100, with_context=True, exclude=((0, 3), (5, 7)), name="fresh")
        assert [e.qid for e in out] == [f"fresh:q{i}" for i in (3, 4, 7, 8, 9, 10, 11)]
        assert {e.dataset for e in out} == {"fresh"}

    def test_n_counts_the_questions_kept(self, tables):
        tables[("rajpurkar/squad", "validation")] = squad_rows(12)
        out = load_squad(2, with_context=True, exclude=((0, 3),))
        assert [e.qid for e in out] == ["squad_open:q3", "squad_open:q4"]

    def test_positions_count_after_duplicates_and_unanswered_are_dropped(self, tables):
        rows = squad_rows(6)
        rows[1]["question"] = rows[0]["question"].upper()  # a duplicate of the first
        rows[2]["answers"] = {"text": []}  # no reference answer
        tables[("rajpurkar/squad", "validation")] = rows
        # usable questions are q0, q3, q4, q5, at positions 0-3
        out = load_squad(100, with_context=True, exclude=((1, 2),))
        assert [e.qid for e in out] == ["squad_open:q0", "squad_open:q4", "squad_open:q5"]

    def test_the_fresh_set_shares_nothing_with_what_was_already_used(self, tables):
        tables[("rajpurkar/squad", "validation")] = squad_rows(5000)
        seen = load_squad(4500, with_context=True)
        used = {e.question for e in seen[:3000]} | {e.question for e in seen[4000:4500]}
        fresh = load_examples("squad_open_fresh", 10**6)
        assert len(fresh) == 5000 - 3500
        assert not used & {e.question for e in fresh}
        assert {e.dataset for e in fresh} == {"squad_open_fresh"}

    def test_closed_fresh_is_the_same_questions_without_passages(self, tables):
        tables[("rajpurkar/squad", "validation")] = squad_rows(5000)
        opened = load_examples("squad_open_fresh", 50)
        closed = load_examples("squad_closed_fresh", 50)
        assert [e.question for e in opened] == [e.question for e in closed]
        assert all(e.context == "" for e in closed)

    def test_seen_ranges_are_the_documented_ones(self):
        assert SQUAD_SEEN == ((0, 3000), (4000, 4500))
        assert SCIQ_TRAIN_SEEN == ((0, 1500),)
        assert SCIQ_TRAIN_SEEN_ROUND4 == ((0, 4505),)
        assert SQUAD_TRAIN_SEEN == ((0, 2000),)
        assert EXPLANATION == ("why", "how", "other")

    def test_groups_keeps_those_question_types_only(self, tables):
        rows = squad_rows(10)
        asked_as(rows, {1: "Why", 4: "How", 6: "Name", 8: "Why"})
        tables[("rajpurkar/squad", "validation")] = rows
        out = load_squad(100, with_context=True, groups=EXPLANATION)
        assert [e.qid for e in out] == [f"squad_open:q{i}" for i in (1, 4, 6, 8)]
        assert [e.group for e in out] == ["why", "how", "other", "why"]

    def test_positions_are_counted_before_the_group_filter(self, tables):
        rows = squad_rows(10)
        asked_as(rows, {1: "Why", 4: "How", 6: "Name", 8: "Why"})
        tables[("rajpurkar/squad", "validation")] = rows
        # an excluded range means the same questions whatever the filter: q1 goes with it
        out = load_squad(100, with_context=True, exclude=((0, 2),), groups=EXPLANATION)
        assert [e.qid for e in out] == [f"squad_open:q{i}" for i in (4, 6, 8)]
        assert [e.qid for e in load_squad(2, with_context=True, groups=EXPLANATION)] == [
            "squad_open:q1", "squad_open:q4"
        ]

    def test_explain_fresh_is_explanation_questions_past_the_training_ones(self, tables):
        rows = squad_rows(2020, "tr")
        asked_as(rows, {5: "Why", 1999: "How", 2001: "Why", 2004: "How", 2010: "Name"})
        tables[("rajpurkar/squad", "train")] = rows
        fitted_on = {e.question for e in load_examples("squad_open_train", 2000)}
        out = load_examples("squad_explain_fresh", 100)
        assert [e.qid for e in out] == [f"squad_explain_fresh:tr{i}" for i in (2001, 2004, 2010)]
        assert [e.group for e in out] == ["why", "how", "other"]
        assert {e.dataset for e in out} == {"squad_explain_fresh"} and all(e.context for e in out)
        assert not fitted_on & {e.question for e in out}

    def test_explain_fresh2_starts_where_the_first_explanation_set_stopped(self, tables, monkeypatch):
        import abstain.data as data

        rows = squad_rows(2030, "tr")
        asked_as(rows, {2001: "Why", 2004: "How", 2010: "Name", 2015: "Why", 2020: "How"})
        tables[("rajpurkar/squad", "train")] = rows
        monkeypatch.setattr(data, "EXPLANATION_USED", 3)  # the first set's size, in miniature
        first = load_examples("squad_explain_fresh", 3)
        second = load_examples("squad_explain_fresh2", 100)
        assert [e.qid for e in second] == ["squad_explain_fresh2:tr2015", "squad_explain_fresh2:tr2020"]
        assert not {e.question for e in first} & {e.question for e in second}
        assert {e.dataset for e in second} == {"squad_explain_fresh2"} and all(e.context for e in second)

    def test_the_real_explanation_sets_are_3000_apart(self):
        from abstain.data import EXPLANATION_USED

        assert EXPLANATION_USED == 3000  # what round 4 generated and analysed


class TestSciq:
    def test_ids_carry_split_and_position(self, tables):
        tables[("allenai/sciq", "validation")] = sciq_rows(5, "v")
        out = load_sciq(3)
        assert [e.qid for e in out] == ["sciq:validation:0", "sciq:validation:1", "sciq:validation:2"]

    def test_with_context_skips_questions_that_have_no_support(self, tables):
        rows = sciq_rows(4, "v")
        rows[1]["support"] = ""
        tables[("allenai/sciq", "validation")] = rows
        out = load_sciq(10, with_context=True)
        assert [e.qid for e in out] == ["sciq_open:validation:0", "sciq_open:validation:2", "sciq_open:validation:3"]

    def test_avoid_passes_over_question_texts(self, tables):
        tables[("allenai/sciq", "test")] = sciq_rows(4, "t")
        out = load_sciq(10, split="test", avoid={"which t thing is number 2?"})
        assert [e.qid for e in out] == ["sciq:test:0", "sciq:test:1", "sciq:test:3"]

    def test_fresh_takes_the_test_split_then_unused_training_questions(self, tables):
        tables[("allenai/sciq", "validation")] = sciq_rows(20, "v")
        tables[("allenai/sciq", "test")] = sciq_rows(30, "t")
        tables[("allenai/sciq", "train")] = sciq_rows(1600, "r")
        out = load_examples("sciq_fresh", 50)
        assert [e.qid for e in out[:30]] == [f"sciq:test:{i}" for i in range(30)]
        assert [e.qid for e in out[30:]] == [f"sciq:train:{i}" for i in range(1500, 1520)]
        assert {e.dataset for e in out} == {"sciq_fresh"}

    def test_fresh_drops_questions_repeated_from_sets_already_used(self, tables):
        validation = sciq_rows(20, "v")
        train = sciq_rows(1600, "r")
        test = sciq_rows(10, "t")
        test[3]["question"] = validation[7]["question"]  # evaluated before
        test[5]["question"] = train[12]["question"]  # fitted on before
        train[1502]["question"] = test[0]["question"].upper()  # already in the fresh set
        tables[("allenai/sciq", "validation")] = validation
        tables[("allenai/sciq", "test")] = test
        tables[("allenai/sciq", "train")] = train
        out = load_examples("sciq_fresh", 12)
        assert [e.qid for e in out] == (
            [f"sciq:test:{i}" for i in (0, 1, 2, 4, 6, 7, 8, 9)]
            + [f"sciq:train:{i}" for i in (1500, 1501, 1503, 1504)]
        )

    def test_open_fresh_is_the_test_split_with_passages(self, tables):
        tables[("allenai/sciq", "validation")] = sciq_rows(5, "v")
        tables[("allenai/sciq", "train")] = sciq_rows(5, "r")
        tables[("allenai/sciq", "test")] = sciq_rows(6, "t")
        out = load_examples("sciq_open_fresh", 100)
        assert len(out) == 6 and all(e.context for e in out)
        assert {e.dataset for e in out} == {"sciq_open_fresh"}


    def test_open_fresh2_starts_where_the_first_fresh_test_stopped(self, tables):
        validation, test, train = sciq_rows(5, "v"), sciq_rows(5, "t"), sciq_rows(4520, "r")
        train[4507]["support"] = ""  # no passage to answer from
        train[4509]["question"] = test[2]["question"]  # the first fresh test asked this one
        train[4511]["question"] = validation[1]["question"].upper()  # and version 2 this one
        tables[("allenai/sciq", "validation")] = validation
        tables[("allenai/sciq", "test")] = test
        tables[("allenai/sciq", "train")] = train
        out = load_examples("sciq_open_fresh2", 6)
        assert [e.qid for e in out] == [f"sciq_open:train:{i}" for i in (4505, 4506, 4508, 4510, 4512, 4513)]
        assert {e.dataset for e in out} == {"sciq_open_fresh2"} and all(e.context for e in out)

    def test_open_fresh2_shares_nothing_with_any_earlier_science_set(self, tables):
        # the splits at their real sizes, and each earlier set at the size it was generated at:
        # where the first fresh test stopped in the training shuffle depends on both
        tables[("allenai/sciq", "validation")] = sciq_rows(1000, "v")
        tables[("allenai/sciq", "test")] = sciq_rows(1000, "t")
        tables[("allenai/sciq", "train")] = sciq_rows(4600, "r")
        generated = {"sciq": 1000, "sciq_train": 1500, "sciq_open": 1000, "sciq_open_train": 1000,
                     "sciq_fresh": 4000, "sciq_open_fresh": 883}
        earlier = set()
        for name, n in generated.items():
            earlier |= {e.question for e in load_examples(name, n)}
        out = load_examples("sciq_open_fresh2", 10**6)
        assert len(out) == 4600 - 4505
        assert not earlier & {e.question for e in out}


class TestTrivia:
    def test_ids_carry_the_split_and_every_accepted_answer_is_kept_once(self, tables):
        tables[("mandarjoshi/trivia_qa", "validation")] = trivia_rows(5, "v")
        out = load_trivia(3)
        assert [e.qid for e in out] == ["trivia:validation:v_0", "trivia:validation:v_1", "trivia:validation:v_2"]
        assert out[1].gold == ["Answer 1", "answer 1", "the answer 1"]  # the answer first, no repeats
        assert all(e.context == "" and e.dataset == "trivia" for e in out)

    def test_repeated_questions_and_questions_without_an_answer_are_passed_over(self, tables):
        rows = trivia_rows(6, "v")
        rows[1]["question"] = rows[0]["question"].upper()
        rows[3]["answer"] = {"value": " ", "aliases": []}
        tables[("mandarjoshi/trivia_qa", "validation")] = rows
        assert [e.qid.rsplit(":", 1)[1] for e in load_trivia(10)] == ["v_0", "v_2", "v_4", "v_5"]

    def test_the_question_printed_by_the_download_check_is_never_drawn(self, tables):
        rows = trivia_rows(4, "tc")  # ids tc_0 .. tc_3; tc_1 is the one that was seen
        tables[("mandarjoshi/trivia_qa", "train")] = rows
        out = load_examples("trivia_train", 10)
        assert [e.qid for e in out] == ["trivia:train:tc_0", "trivia:train:tc_2", "trivia:train:tc_3"]
        assert data.TRIVIA_SEEN == {"tc_1"}

    def test_fitting_and_evaluation_come_from_different_splits(self, tables):
        tables[("mandarjoshi/trivia_qa", "train")] = trivia_rows(8, "r")
        tables[("mandarjoshi/trivia_qa", "validation")] = trivia_rows(8, "v")
        train, fresh = load_examples("trivia_train", 5), load_examples("trivia_fresh", 5)
        assert {e.dataset for e in train} == {"trivia_train"} and {e.dataset for e in fresh} == {"trivia_fresh"}
        assert not {e.question for e in train} & {e.question for e in fresh}
        assert all(e.qid.startswith("trivia:validation:") for e in fresh)


class TestLoadExamples:
    def test_unknown_name_is_refused_with_the_choices(self):
        with pytest.raises(ValueError, match="squad_open_fresh"):
            load_examples("nonsense", 1)

    def test_every_generated_set_has_a_loader(self, tables, monkeypatch, tmp_path):
        import importlib.util
        from pathlib import Path

        monkeypatch.setattr(data, "EXPLANATION_USED", 1)  # the toy table has two explanation questions

        spec = importlib.util.spec_from_file_location(
            "generate_all", Path(data.__file__).resolve().parents[2] / "bench" / "generate_all.py"
        )
        tables[("rajpurkar/squad", "validation")] = squad_rows(4600)
        train = squad_rows(2010, "tr")
        asked_as(train, {2003: "Why", 2006: "How"})
        tables[("rajpurkar/squad", "train")] = train
        tables[("allenai/sciq", "validation")] = sciq_rows(5, "v")
        tables[("allenai/sciq", "test")] = sciq_rows(5, "t")
        tables[("allenai/sciq", "train")] = sciq_rows(4510, "r")
        tables[("mandarjoshi/trivia_qa", "train")] = trivia_rows(5, "r")
        tables[("mandarjoshi/trivia_qa", "validation")] = trivia_rows(5, "v")
        source = Path(spec.origin).read_text(encoding="utf-8")
        plan_text = source[source.index("PLAN = ["): source.index("]\n", source.index("PLAN = [")) + 1]
        names = [entry[0] for entry in eval(plan_text.split("=", 1)[1])]
        assert "squad_open_fresh" in names and "sciq_fresh" in names
        assert "sciq_open_fresh2" in names and "squad_explain_fresh" in names
        assert "trivia_train" in names and "trivia_fresh" in names

        class ToyLookup:  # the English Wikipedia library is not part of the tests; any lookup will do
            stored = live = 0

            def __init__(self, name, join):
                from abstain.retrieval import Paragraphs

                self.library = Paragraphs(["A passage about rivers.", "One about castles."], ["River", "Castle"], join=join)
                self.find = self.library.find
                self.searcher = self.library

        monkeypatch.setattr(data, "_enwiki_lookup", ToyLookup)
        import pyarrow as pa
        import pyarrow.parquet as pq

        for split, prefix in (("train", "nt"), ("validation", "nv")):
            pq.write_table(pa.table({"question": [f"{prefix} question {i}" for i in range(4)],
                                     "answer": [[f"answer {i}"] for i in range(4)]}), tmp_path / f"nq-{split}.parquet")
        monkeypatch.setattr(data, "NQ_FILES", str(tmp_path / "nq-{split}.parquet"))
        for name in names:
            assert load_examples(name, 2), name


class TestScienceLookup:
    """Science questions once asked from memory, each with the paragraph a keyword lookup returns."""

    def science(self, tables):
        tables[("allenai/sciq", "validation")] = sciq_rows(5, "v")
        tables[("allenai/sciq", "test")] = sciq_rows(5, "t")
        train = sciq_rows(4510, "r")
        for i, row in enumerate(train):
            # a paragraph that shares its question's words, so the lookup has something to find
            row["support"] = f"The r thing that is number {i} is answer {i}."
        train[3]["support"] = ""  # about one question in ten ships without its paragraph
        tables[("allenai/sciq", "train")] = train
        return train

    def test_the_corpus_is_every_distinct_paragraph_of_every_split(self, tables):
        from abstain.retrieval import sciq_paragraphs

        self.science(tables)
        # one training question has no paragraph; the two small toy splits repeat each other's five
        assert len(sciq_paragraphs()) == 4510 - 1 + 5
        assert set(sciq_paragraphs().titles) == {""}

    def test_training_questions_come_back_with_the_paragraph_found_for_them(self, tables):
        self.science(tables)
        out = load_examples("sciq_lookup_train", 6)
        plain = load_examples("sciq_train", 6)
        assert [e.question for e in out] == [e.question for e in plain] and [e.gold for e in out] == [e.gold for e in plain]
        assert [e.qid for e in out] == [f"sciq_lookup:train:{i}" for i in range(6)]
        assert {e.dataset for e in out} == {"sciq_lookup_train"} and all(e.context for e in out)
        found = [e.meta["lookup"] for e in out]
        assert [f["hit"] for f in found] == [True, True, True, False, True, True]  # the fourth has none to find
        assert found[0]["has_answer"] is True and out[0].context == "The r thing that is number 0 is answer 0."

    def test_the_fresh_set_is_the_from_memory_science_questions_of_the_mixed_pool(self, tables):
        self.science(tables)
        from_memory = [e for e in load_examples("sciq_fresh", data.SCIQ_FRESH_SIZE) if e.qid.startswith("sciq:train:")]
        out = load_examples("sciq_lookup_fresh", 3002)
        from_memory = from_memory[:3002]
        assert len(out) == len(from_memory) == 3002
        assert [e.qid.split(":", 1)[1] for e in out] == [e.qid.split(":", 1)[1] for e in from_memory]
        assert [e.question for e in out] == [e.question for e in from_memory]
        assert all(e.context and e.meta["lookup"]["hit"] for e in out)
        # nothing a score was fitted on: the training shuffle's first 1,500 places are the training sets
        assert min(int(e.qid.rsplit(":", 1)[1]) for e in out) >= SCIQ_TRAIN_SEEN[0][1]

    def test_fewer_can_be_asked_for_and_they_are_the_first(self, tables):
        self.science(tables)
        assert [e.qid for e in load_examples("sciq_lookup_fresh", 4)] == [
            e.qid for e in load_examples("sciq_lookup_fresh", 3002)[:4]]
