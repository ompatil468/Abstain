import json

import numpy as np
import pytest

from abstain.scorers import (
    ActivationProbe,
    AnswerLength,
    AnswerSupport,
    FirstTokenLogprob,
    Grounding,
    GroundingCache,
    MinTokenLogprob,
    NotInPassage,
    SelfCheck,
    SumLogprob,
)
from abstain.records import _encode_vector
from abstain.scorers.signals import passage_of
from conftest import make_record

PASSAGE = "The treaty was signed in Vienna in 1815, after months of talks."
QUESTION = "Where was the treaty signed?"


def passage_record(qid="p0", *, answer="Vienna", samples=("Vienna", "Vienna"), **kw):
    """A record whose prompt has the shape the backend builds for a passage question."""
    record = make_record(qid=qid, question=QUESTION, sample_texts=samples, **kw)
    record.greedy.text = answer
    record.prompt = (
        "<|im_start|>system\nYou answer questions about a passage.<|im_end|>\n"
        "<|im_start|>user\nAn example passage about bees.\n\nQuestion: How do bees talk?<|im_end|>\n"
        "<|im_start|>assistant\nthe waggle dance<|im_end|>\n"
        f"<|im_start|>user\n{PASSAGE}\n\nQuestion: {QUESTION}<|im_end|>\n<|im_start|>assistant\n"
    )
    return record


class TestPassageRecovery:
    def test_reads_the_passage_of_the_final_turn_only(self):
        # the worked examples are earlier user turns and must not be mistaken for it
        assert passage_of(passage_record()) == PASSAGE

    def test_stored_context_wins_over_the_prompt(self):
        record = passage_record()
        record.meta["context"] = "a different passage"
        assert passage_of(record) == "a different passage"

    def test_a_question_asked_without_a_passage_has_none(self):
        assert passage_of(make_record()) == ""

    def test_reads_the_passage_from_a_connector_conversation(self):
        # a connector stores the conversation as JSON; its line breaks are escaped there
        from abstain.generators.remote import OpenAIBackend

        backend = OpenAIBackend("any", base_url="http://127.0.0.1:1/v1")
        passage = "The treaty was signed in Vienna.\n\nIt ended a long war."
        record = make_record()
        record.question = "Where was it signed?"
        record.prompt = backend.build_prompt(record.question, passage)
        assert passage_of(record) == passage
        record.prompt = backend.build_prompt(record.question)
        assert passage_of(record) == ""


class TestAnswerSupport:
    def test_counts_samples_that_differ_from_the_answer_given(self):
        record = make_record(sample_texts=("1862", "1862", "1862", "1815"))
        record.greedy.text = "1815"
        # the samples agree with each other three to one -- and against the answer
        assert AnswerSupport().score(record) == pytest.approx(0.75)

    def test_wording_differences_do_not_count_as_disagreement(self):
        record = make_record(sample_texts=("the Paris", "paris.", "PARIS"))
        record.greedy.text = "Paris"
        assert AnswerSupport().score(record) == 0.0

    def test_a_long_answer_is_compared_at_the_length_samples_were_kept(self):
        words = [f"w{i}" for i in range(20)]
        record = make_record(sample_texts=(" ".join(words[:12]),) * 3)
        record.greedy.text = " ".join(words)
        assert AnswerSupport().score(record) == 0.0

    def test_no_samples_is_missing_not_zero(self):
        record = make_record(sample_texts=())
        assert np.isnan(AnswerSupport().score(record))


class TestSimpleSignals:
    def test_answer_length_counts_words(self):
        record = make_record()
        record.greedy.text = "the Congress of Vienna"
        assert AnswerLength().score(record) == 4.0

    def test_not_in_passage(self):
        assert NotInPassage().score(passage_record(answer="Vienna")) == 0.0
        assert NotInPassage().score(passage_record(answer="in VIENNA")) == 0.0
        assert NotInPassage().score(passage_record(answer="Paris")) == 1.0

    def test_not_in_passage_is_missing_without_a_passage(self):
        assert np.isnan(NotInPassage().score(make_record()))

    def test_token_probability_scores(self):
        record = make_record()
        record.greedy.token_logprobs = [-0.1, -2.0, -0.4]
        assert MinTokenLogprob().score(record) == pytest.approx(2.0)
        assert SumLogprob().score(record) == pytest.approx(2.5)
        assert FirstTokenLogprob().score(record) == pytest.approx(0.1)

    def test_token_probability_scores_are_missing_without_logprobs(self):
        record = make_record()
        record.greedy.token_logprobs = None
        for scorer in (MinTokenLogprob(), SumLogprob(), FirstTokenLogprob()):
            assert np.isnan(scorer.score(record))


class TestSelfCheck:
    def record(self, plain, informed):
        record = make_record()
        record.meta["check"] = {"plain": plain, "informed": informed}
        return record

    def test_score_is_how_much_more_the_model_says_no_than_yes(self):
        record = self.record(plain=[-0.1, -3.0], informed=[-2.0, -0.2])
        assert SelfCheck(informed=False).score(record) == pytest.approx(-2.9)
        assert SelfCheck(informed=True).score(record) == pytest.approx(1.8)

    def test_a_confident_yes_scores_below_a_confident_no(self):
        sure = self.record([-0.01, -6.0], [-0.01, -6.0])
        doubtful = self.record([-4.0, -0.05], [-4.0, -0.05])
        assert SelfCheck().score(sure) < SelfCheck().score(doubtful)

    def test_the_two_passes_have_different_names(self):
        assert SelfCheck(informed=True).name == "self_check"
        assert SelfCheck(informed=False).name == "self_check_plain"

    def test_records_without_a_check_are_missing(self):
        assert np.isnan(SelfCheck().score(make_record()))


def counting_judge(table):
    """A stand-in entailment model that records what it was asked."""
    calls = []

    def judge(premises, hypotheses):
        calls.append(list(hypotheses))
        return np.array([table(p, h) for p, h in zip(premises, hypotheses)])

    return judge, calls


class TestGrounding:
    @staticmethod
    def supports_vienna(_premise, hypothesis):
        return (0.9, 0.02) if '"Vienna"' in hypothesis else (0.05, 0.7)

    def cache(self, tmp_path, table=None, **kw):
        judge, calls = counting_judge(table or self.supports_vienna)
        built = []

        def factory():
            built.append(1)
            return judge

        return GroundingCache(tmp_path / "grounding.json", factory, **kw), calls, built

    def test_an_unsupported_answer_scores_higher_than_a_supported_one(self, tmp_path):
        cache, _, _ = self.cache(tmp_path)
        right = passage_record("a", answer="Vienna")
        wrong = passage_record("b", answer="Paris")
        scores = Grounding(cache).score_many([right, wrong])
        assert scores[0] == pytest.approx(0.1)
        assert scores[1] == pytest.approx(0.95)
        contradicted = Grounding(cache, contradiction=True).score_many([right, wrong])
        assert contradicted[0] < contradicted[1]

    def test_the_hypothesis_names_the_question_and_the_answer(self, tmp_path):
        cache, calls, _ = self.cache(tmp_path)
        Grounding(cache).score(passage_record(answer="Vienna"))
        assert calls == [[f'The answer to the question "{QUESTION}" is "Vienna".']]

    def test_judgements_are_made_once_and_kept_on_disk(self, tmp_path):
        cache, calls, _ = self.cache(tmp_path)
        records = [passage_record("a", answer="Vienna"), passage_record("b", answer="Paris")]
        first = Grounding(cache).score_many(records)
        Grounding(cache).score_many(records)
        assert sum(len(c) for c in calls) == 2

        # a fresh process finds them on disk and never builds the judge
        reopened, calls_again, built = self.cache(tmp_path)
        assert np.allclose(Grounding(reopened).score_many(records), first)
        assert not calls_again and not built

    def test_only_new_pairs_reach_the_judge(self, tmp_path):
        cache, calls, _ = self.cache(tmp_path)
        Grounding(cache).score(passage_record("a", answer="Vienna"))
        Grounding(cache).score_many(
            [passage_record("a", answer="Vienna"), passage_record("b", answer="Paris")]
        )
        assert [len(c) for c in calls] == [1, 1]

    def test_work_is_saved_batch_by_batch(self, tmp_path):
        cache, calls, _ = self.cache(tmp_path, batch=2)
        records = [passage_record(f"q{i}", answer=f"answer {i}") for i in range(5)]
        Grounding(cache).score_many(records)
        assert [len(c) for c in calls] == [2, 2, 1]
        assert len(json.loads((tmp_path / "grounding.json").read_text(encoding="utf-8"))) == 5

    def test_no_passage_or_no_answer_is_missing_and_never_judged(self, tmp_path):
        cache, calls, built = self.cache(tmp_path)
        scores = Grounding(cache).score_many([make_record(), passage_record(answer="  ")])
        assert np.all(np.isnan(scores))
        assert not calls and not built

    def test_a_corrupt_cache_file_is_rebuilt_rather_than_trusted(self, tmp_path):
        (tmp_path / "grounding.json").write_text("{not json", encoding="utf-8")
        cache, calls, _ = self.cache(tmp_path)
        assert Grounding(cache).score(passage_record(answer="Vienna")) == pytest.approx(0.1)
        assert len(calls) == 1


class TestCheckProbe:
    """The probe can read the state in which the model is about to judge its answer."""

    def records(self, n=240, dim=12):
        rng = np.random.default_rng(3)
        out = []
        for i in range(n):
            wrong = bool(rng.random() < 0.4)
            record = make_record(qid=f"q{i}", correct=not wrong)
            vector = rng.normal(1.5 if wrong else -1.5, 1.0, size=dim).astype(np.float32)
            record.meta["check_hidden"] = _encode_vector(vector)
            out.append(record)
        return out

    def test_reads_the_stored_check_state_not_the_answer_state(self):
        records = self.records()
        probe = ActivationProbe(source="check").fit(records[:160])
        assert probe.name == "check_probe" and probe.dim == 12
        held = records[160:]
        scores = probe.score_many(held)
        losses = np.array([r.loss for r in held])
        # ranking is what a threshold uses; the probabilities themselves may be squeezed
        assert np.quantile(scores[losses == 1], 0.05) > np.quantile(scores[losses == 0], 0.95)
        # none of these records has an answer-state vector at all
        assert all(r.greedy.hidden_state is None for r in records)

    def test_missing_check_state_is_an_error_not_a_silent_zero(self):
        records = self.records(60)
        del records[5].meta["check_hidden"]
        with pytest.raises(ValueError, match="no hidden state"):
            ActivationProbe(source="check").fit(records)

    def test_rejects_an_unknown_source(self):
        with pytest.raises(ValueError, match="source"):
            ActivationProbe(source="elsewhere")


def test_meaning_signals_read_the_lookup_and_are_missing_without_it():
    from abstain.scorers import LookupMeaning, LookupMeaningRival
    from conftest import make_record

    looked = make_record()
    looked.meta["lookup"] = {"score": 9.0, "runner_up": 3.0, "terms": 3, "meaning": 0.75, "meaning_rival": -0.1}
    assert LookupMeaning().score(looked) == pytest.approx(0.25)
    assert LookupMeaningRival().score(looked) == pytest.approx(-0.1)
    handed = make_record()
    older = make_record()
    older.meta["lookup"] = {"score": 9.0, "runner_up": 3.0, "terms": 3}  # looked up before the cosine existed
    for record in (handed, older):
        assert np.isnan(LookupMeaning().score(record)) and np.isnan(LookupMeaningRival().score(record))
