"""Looking a passage up: the index, the question sets built on it, and the two scores that read it."""

import math

import numpy as np
import pytest

from abstain import cli
from abstain.data import Example, looked_up
from abstain.retrieval import Lookup, Paragraphs, query_terms
from abstain.scorers import Fused, LookupAmbiguity, LookupWeakness, fixed_scorer
from conftest import make_record

PARAGRAPHS = [
    "The Hubble Space Telescope was launched into low Earth orbit in 1990 aboard the Space Shuttle Discovery.",
    "The Denver Broncos defeated the Carolina Panthers to win Super Bowl 50 in Santa Clara.",
    "Genghis Khan founded the Mongol Empire, which became the largest contiguous empire in history.",
    "A prime number is a natural number greater than 1 that has no positive divisors other than 1 and itself.",
]
TITLES = ["Hubble_Space_Telescope", "Super_Bowl_50", "Genghis_Khan", "Prime_number"]


@pytest.fixture
def paragraphs():
    return Paragraphs(PARAGRAPHS, TITLES)


class TestParagraphs:
    def test_it_finds_the_paragraph_that_shares_the_questions_words(self, paragraphs):
        found = paragraphs.find("Which team won Super Bowl 50?")
        assert isinstance(found, Lookup) and found.index == 1 and found.passage == PARAGRAPHS[1]
        assert found.title == "Super_Bowl_50"
        assert found.score > found.runner_up >= 0.0

    def test_the_title_is_searched_too(self, paragraphs):
        # "telescope" is in the paragraph; "prime" and "number" win on title and text together
        assert paragraphs.find("What is a prime number?").index == 3
        bare = Paragraphs(["It was launched in 1990.", "It has no divisors."], ["Hubble telescope", "Prime number"])
        assert bare.find("When was the Hubble telescope launched?").index == 0
        assert bare.find("prime number").index == 1  # found by its title alone

    def test_question_words_are_not_searched_for(self):
        assert query_terms("What is the capital of the Mongol Empire?") == ["capital", "mongol", "empire"]
        assert query_terms("Who was who?") == []

    def test_terms_counts_distinct_words(self, paragraphs):
        assert paragraphs.find("Khan, Khan and the Mongol empire").terms == 3

    def test_a_question_that_matches_nothing_still_gets_a_paragraph_and_says_so(self, paragraphs):
        found = paragraphs.find("Who was who?")
        assert found.score == 0.0 and found.runner_up == 0.0 and found.terms == 0
        assert found.passage in PARAGRAPHS

    def test_a_single_paragraph_has_no_runner_up(self):
        found = Paragraphs(["Only the Hubble telescope is here."]).find("Hubble telescope")
        assert found.index == 0 and found.runner_up == 0.0 and found.score > 0

    def test_it_refuses_an_empty_corpus_and_mismatched_titles(self):
        with pytest.raises(ValueError):
            Paragraphs([])
        with pytest.raises(ValueError):
            Paragraphs(["one", "two"], ["only one title"])

    def test_scores_are_bm25(self):
        """One term, two paragraphs of equal length: idf times the saturated term count."""
        index = Paragraphs(["alpha beta", "gamma beta"], k1=1.2, b=0.75)
        scores = index.scores("alpha")
        idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
        assert scores[0] == pytest.approx(idf * 1 * 2.2 / (1 + 1.2), rel=1e-5) and scores[1] == 0.0


class TestLookedUp:
    def examples(self):
        return [
            Example(qid="s:1", question="Which team won Super Bowl 50?", gold=["Denver Broncos"],
                    context=PARAGRAPHS[1], dataset="s", group="which", meta={"title": "Super_Bowl_50"}),
            # asked about the telescope paragraph in words that fit the empire one better
            Example(qid="s:2", question="What became the largest in history?", gold=["Hubble"],
                    context=PARAGRAPHS[0], dataset="s", group="what", meta={"title": "Hubble_Space_Telescope"}),
        ]

    def test_each_question_gets_the_paragraph_the_lookup_returns(self, paragraphs):
        hit, miss = looked_up(self.examples(), paragraphs)
        assert hit.context == PARAGRAPHS[1] and hit.meta["lookup"]["hit"] is True
        assert miss.context == PARAGRAPHS[2] and miss.meta["lookup"]["hit"] is False
        # whether the paragraph that came back has the reference answer in it, whichever paragraph it is
        assert hit.meta["lookup"]["has_answer"] is True and miss.meta["lookup"]["has_answer"] is False
        assert (hit.qid, hit.gold, hit.group, hit.dataset) == ("s:1", ["Denver Broncos"], "which", "s")

    def test_what_the_scores_may_read_is_stored_with_the_question(self, paragraphs):
        hit, _ = looked_up(self.examples(), paragraphs)
        lookup = hit.meta["lookup"]
        assert set(lookup) == {"score", "runner_up", "terms", "title", "hit", "has_answer"}
        assert lookup["score"] > lookup["runner_up"] and lookup["terms"] == 5
        assert hit.meta["title"] == "Super_Bowl_50"  # what the question already carried is kept

    def test_the_original_examples_are_left_alone(self, paragraphs):
        originals = self.examples()
        looked_up(originals, paragraphs)
        assert originals[1].context == PARAGRAPHS[0] and "lookup" not in originals[1].meta


def with_lookup(record, score, runner_up, terms=4):
    record.meta["lookup"] = {"score": score, "runner_up": runner_up, "terms": terms, "title": "t", "hit": True}
    return record


class TestLookupScores:
    def test_ambiguity_is_how_close_the_runner_up_came(self):
        assert LookupAmbiguity().score(with_lookup(make_record(), 20.0, 5.0)) == pytest.approx(0.25)
        assert LookupAmbiguity().score(with_lookup(make_record(), 20.0, 20.0)) == 1.0
        assert LookupAmbiguity().score(with_lookup(make_record(), 0.0, 0.0)) == 1.0  # nothing matched at all

    def test_weakness_is_minus_the_score_per_word_searched(self):
        assert LookupWeakness().score(with_lookup(make_record(), 20.0, 5.0, terms=4)) == -5.0
        assert LookupWeakness().score(with_lookup(make_record(), 0.0, 0.0, terms=0)) == 0.0

    def test_both_are_missing_when_nothing_was_looked_up(self):
        assert math.isnan(LookupAmbiguity().score(make_record())) and math.isnan(LookupWeakness().score(make_record()))

    def test_neither_reads_whether_the_lookup_was_right(self):
        hit, miss = with_lookup(make_record(), 20.0, 5.0), with_lookup(make_record(), 20.0, 5.0)
        miss.meta["lookup"]["hit"], miss.meta["lookup"]["has_answer"] = False, False
        hit.meta["lookup"]["has_answer"] = True
        for scorer in (LookupAmbiguity(), LookupWeakness()):
            assert scorer.score(hit) == scorer.score(miss)

    def test_a_certificate_can_rebuild_them_by_name(self):
        assert isinstance(fixed_scorer("lookup_ambiguity"), LookupAmbiguity)
        assert isinstance(fixed_scorer("lookup_weakness"), LookupWeakness)


def records(n, *, lookups, seed=0):
    """Wrong answers come with scattered samples; with `lookups`, also with an ambiguous lookup."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        wrong = bool(rng.random() < 0.3)
        texts = ("Lyon", "Nice", "Rome", "Lyon", "Oslo", "Bonn") if wrong and rng.random() < 0.5 else ("Paris",) * 6
        record = make_record(qid=f"r{seed}-{i}", correct=not wrong, sample_texts=texts, dim=8, seed=i)
        if wrong:
            record.greedy.text = record.greedy.raw_text = "Lyon"
        gap = rng.normal(1.0 if wrong else -1.0, 1.0)
        record.meta["check"] = {"informed": [0.0, float(gap)], "plain": [0.0, float(gap)]}
        if lookups:
            best = float(rng.uniform(15, 25))
            with_lookup(record, best, best * float(rng.uniform(0.8, 1.0) if wrong else rng.uniform(0.1, 0.5)))
        out.append(record)
    return out


class TestScoresBuiltForAStore:
    def names(self, evaluated, trained):
        built = cli._build_scorers(evaluated, nli_model="none", skip_semantic=True, device=None, train_records=trained)
        return {s.name: s for s in built}

    def test_a_store_without_lookups_gets_exactly_the_scores_it_always_had(self):
        plain = self.names(records(300, lookups=False), records(300, lookups=False, seed=1))
        assert "lookup_ambiguity" not in plain and "lookup_weakness" not in plain
        assert "lookup_ambiguity" not in plain["fused"].inner.weights

    def test_a_looked_up_store_gets_the_two_and_the_fused_score_leans_on_them(self):
        looked = self.names(records(300, lookups=True), records(300, lookups=True, seed=1))
        assert {"lookup_ambiguity", "lookup_weakness"} <= set(looked)
        weights = looked["fused"].inner.weights
        assert weights["lookup_ambiguity"] > 0  # an ambiguous lookup counts against the answer

    def test_a_signal_missing_on_the_training_questions_is_left_out_not_guessed(self):
        """Fitted without lookups, then shown a looked-up question: the fit has no use for the new columns."""
        train = records(300, lookups=False, seed=1)
        fused = Fused([LookupAmbiguity(), LookupWeakness(), *[s for s in self.names(train, None).values()
                                                             if s.name in ("lexical_diversity", "self_check")]])
        fused.fit(train)
        assert [fused.members[i].name for i in fused.used] == ["lexical_diversity", "self_check"]
        asked = records(5, lookups=True, seed=2)
        without = [r for r in records(5, lookups=False, seed=2)]
        assert np.allclose(fused.score_many(asked), fused.score_many(without))
