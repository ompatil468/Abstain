import pytest

from abstain.abstainer import Abstainer
from abstain.records import Generation
from abstain.scorers import LexicalDiversity
from conftest import make_record


class FakeBackend:
    """A backend with scripted answers, so the wrapper is testable without a GPU."""

    name = "fake"
    returns_logprobs = True
    returns_hidden_states = False

    def __init__(self, answer="Paris", samples=("Paris", "Paris", "Paris")):
        self.answer = answer
        self.samples = samples

    def build_prompt(self, question, context="", system=None):
        return f"<|user|>{context}{question}"

    def greedy(self, prompt, **kw):
        return Generation(self.answer, [-0.1, -0.1])

    def generate(self, prompt, *, n=1, temperature=1.0, **kw):
        return [Generation(t, [-0.1, -0.1]) for t in list(self.samples)[:n]]


@pytest.fixture
def graded():
    """300 records where sample disagreement predicts error perfectly."""
    out = []
    for i in range(300):
        wrong = i % 4 == 0
        texts = ("a", "b", "c", "d") if wrong else ("a", "a", "a", "a")
        out.append(make_record(qid=f"q{i}", correct=not wrong, sample_texts=texts))
    return out


class TestAskRequiresACertificate:
    def test_ask_without_calibration_raises(self):
        ab = Abstainer(FakeBackend(), LexicalDiversity())
        with pytest.raises(RuntimeError, match="no calibration"):
            ab.ask("Who wrote Dune?")

    def test_guarantee_says_so_before_calibration(self):
        ab = Abstainer(FakeBackend(), LexicalDiversity())
        assert "uncalibrated" in ab.guarantee

    def test_calibrating_on_ungraded_records_raises(self, graded):
        graded[5].correct = None
        ab = Abstainer(FakeBackend(), LexicalDiversity())
        with pytest.raises(ValueError, match="ungraded"):
            ab.calibrate(graded, alpha=0.10)


class TestAskDecides:
    def test_agreeing_samples_are_answered(self, graded):
        ab = Abstainer(FakeBackend(samples=("Paris",) * 4), LexicalDiversity(), k=4)
        ab.calibrate(graded, alpha=0.10, delta=0.10)
        answer = ab.ask("What is the capital of France?")
        assert answer.answered
        assert answer.text == "Paris"
        assert answer.score <= answer.threshold

    def test_disagreeing_samples_are_refused(self, graded):
        ab = Abstainer(FakeBackend(samples=("Paris", "Lyon", "Nice", "Rome")), LexicalDiversity(), k=4)
        ab.calibrate(graded, alpha=0.10, delta=0.10)
        answer = ab.ask("What did he eat on his birthday?")
        assert not answer.answered
        assert answer.text is None
        assert "refused" in str(answer)

    def test_guarantee_is_stated_in_words(self, graded):
        ab = Abstainer(FakeBackend(), LexicalDiversity(), k=4)
        ab.calibrate(graded, alpha=0.10, delta=0.05)
        text = ab.guarantee
        assert "10.0%" in text and "95%" in text
        assert "resembles" in text  # the exchangeability caveat is not hidden


class TestLookingThePassageUp:
    """With a lookup, a question that arrives alone is answered from the paragraph found for it."""

    PARAGRAPHS = [
        "The Denver Broncos defeated the Carolina Panthers to win Super Bowl 50.",
        "Genghis Khan founded the Mongol Empire.",
    ]

    def looking(self, graded, **settings):
        from abstain.retrieval import Paragraphs

        ab = Abstainer(FakeBackend(samples=("Paris",) * 4), LexicalDiversity(), k=4,
                       lookup=Paragraphs(self.PARAGRAPHS, ["Super_Bowl_50", "Genghis_Khan"]), **settings)
        ab.calibrate(graded, alpha=0.10, delta=0.10)
        return ab

    def test_the_model_is_shown_the_paragraph_that_was_found(self, graded):
        ab = self.looking(graded)
        record = None

        def remember(question, context="", *, meta=None, original=ab.record_for):
            nonlocal record
            record = original(question, context, meta=meta)
            return record

        ab.record_for = remember
        answer = ab.ask("Who founded the Mongol Empire?")
        assert answer.lookup.title == "Genghis_Khan" and answer.lookup.passage == self.PARAGRAPHS[1]
        assert self.PARAGRAPHS[1] in record.prompt
        assert set(record.meta["lookup"]) == {"score", "runner_up", "terms", "title"}
        assert record.meta["lookup"]["score"] > record.meta["lookup"]["runner_up"]

    def test_without_a_lookup_nothing_is_looked_up(self, graded):
        ab = Abstainer(FakeBackend(samples=("Paris",) * 4), LexicalDiversity(), k=4)
        ab.calibrate(graded, alpha=0.10, delta=0.10)
        assert ab.ask("Who founded the Mongol Empire?").lookup is None
        assert "lookup" not in ab.record_for("Who founded the Mongol Empire?").meta

    def test_a_question_that_brings_its_own_passage_is_not_what_was_certified(self, graded):
        with pytest.raises(ValueError, match="looks its passages up"):
            self.looking(graded).ask("Who founded the Mongol Empire?", "Some passage.")

    def test_the_certificate_says_its_passages_were_looked_up(self, graded, tmp_path):
        import json

        path = tmp_path / "c.calib.json"
        self.looking(graded).save_calibration(path)
        assert json.loads(path.read_text())["passage"] == "looked_up"
        plain = Abstainer(FakeBackend(), LexicalDiversity(), k=4)
        plain.calibrate(graded, alpha=0.10, delta=0.10)
        plain.save_calibration(tmp_path / "plain.calib.json")
        assert "passage" not in json.loads((tmp_path / "plain.calib.json").read_text())

    def test_each_kind_of_certificate_only_loads_into_its_own_kind_of_wrapper(self, graded, tmp_path):
        from abstain.retrieval import Paragraphs

        looked, given = tmp_path / "looked.calib.json", tmp_path / "given.calib.json"
        self.looking(graded).save_calibration(looked)
        plain = Abstainer(FakeBackend(), LexicalDiversity(), k=4)
        plain.calibrate(graded, alpha=0.10, delta=0.10)
        plain.save_calibration(given)

        with pytest.raises(ValueError, match="has no lookup"):
            Abstainer(FakeBackend(), LexicalDiversity(), k=4).load_calibration(looked)
        with_lookup = Abstainer(FakeBackend(), LexicalDiversity(), k=4, lookup=Paragraphs(self.PARAGRAPHS))
        with pytest.raises(ValueError, match="came with their passage"):
            with_lookup.load_calibration(given)
        with_lookup.load_calibration(looked)
        Abstainer(FakeBackend(), LexicalDiversity(), k=4).load_calibration(given)


class TestTripwire:
    """The wrapper stops answering when the questions stop looking like calibration."""

    AGREE, SCATTER = ("Paris",) * 4, ("Paris", "Lyon", "Nice", "Rome")

    def armed(self, graded, **settings):
        ab = Abstainer(FakeBackend(samples=self.AGREE), LexicalDiversity(), k=4)
        ab.calibrate(graded, alpha=0.10, delta=0.10)
        ab.arm_tripwire(graded, **settings)
        return ab

    def test_unarmed_is_the_default_and_changes_nothing(self, graded):
        ab = Abstainer(FakeBackend(samples=self.AGREE), LexicalDiversity(), k=4)
        ab.calibrate(graded, alpha=0.10, delta=0.10)
        assert ab.tripwire is None
        answer = ab.ask("What is the capital of France?")
        assert answer.answered and not answer.stopped

    def test_questions_like_the_calibration_ones_do_not_trip_it(self, graded):
        ab = self.armed(graded, block=8, p_alarm=1e-2)
        for i in range(40):  # one question in four scatters, as in calibration
            ab.backend = FakeBackend(samples=self.SCATTER if i % 4 == 0 else self.AGREE)
            answer = ab.ask(f"question {i}")
            assert answer.answered == (i % 4 != 0) and not answer.stopped
        assert ab.tripwire.seen == 40 and not ab.tripwire.tripped

    def test_once_tripped_everything_is_refused_whatever_its_score(self, graded):
        ab = self.armed(graded, block=10, p_alarm=1e-2)
        ab.backend = FakeBackend(samples=self.SCATTER)  # the traffic changes
        for i in range(10):
            answer = ab.ask(f"changed question {i}")
            assert not answer.answered and not answer.stopped  # refused on its own score
        assert ab.tripwire.tripped_at == 10
        ab.backend = FakeBackend(samples=self.AGREE)  # a question it would have answered
        answer = ab.ask("What is the capital of France?")
        assert not answer.answered and answer.stopped and answer.text is None
        assert answer.score <= answer.threshold and "recalibrate" in str(answer)

    def test_the_question_that_completes_the_block_is_decided_before_the_trip(self, graded):
        ab = self.armed(graded, block=10, p_alarm=1e-2)
        ab.backend = FakeBackend(samples=self.SCATTER)
        for i in range(9):
            ab.ask(f"changed question {i}")
        ab.backend = FakeBackend(samples=self.AGREE)
        tenth = ab.ask("What is the capital of France?")
        assert tenth.answered and ab.tripwire.tripped
        assert ab.ask("What is the capital of France?").stopped

    def test_a_reset_lets_it_answer_again(self, graded):
        ab = self.armed(graded, block=10, p_alarm=1e-2)
        ab.backend = FakeBackend(samples=self.SCATTER)
        for i in range(10):
            ab.ask(f"changed question {i}")
        ab.backend = FakeBackend(samples=self.AGREE)
        assert ab.ask("What is the capital of France?").stopped
        ab.tripwire.reset()
        assert ab.ask("What is the capital of France?").answered

    def test_the_defaults_are_the_settings_chosen_in_advance(self, graded):
        ab = self.armed(graded)
        assert (ab.tripwire.block, ab.tripwire.p_alarm) == (50, 1e-3)


class TestCertificateSerialisation:
    def test_round_trip(self, graded, tmp_path):
        ab = Abstainer(FakeBackend(), LexicalDiversity(), k=4)
        original = ab.calibrate(graded, alpha=0.10, delta=0.05)
        path = tmp_path / "c.json"
        ab.save_calibration(path)

        fresh = Abstainer(FakeBackend(), LexicalDiversity(), k=4)
        loaded = fresh.load_calibration(path)
        assert loaded.threshold == original.threshold
        assert loaded.alpha == original.alpha
        assert loaded.n_calibration == original.n_calibration

    def test_saving_without_calibration_raises(self, tmp_path):
        ab = Abstainer(FakeBackend(), LexicalDiversity())
        with pytest.raises(RuntimeError, match="calibrate first"):
            ab.save_calibration(tmp_path / "c.json")

    def test_refuses_a_certificate_from_a_different_scorer(self, graded, tmp_path):
        ab = Abstainer(FakeBackend(), LexicalDiversity(), k=4)
        ab.calibrate(graded, alpha=0.10, delta=0.05)
        path = tmp_path / "c.json"
        ab.save_calibration(path)

        from abstain.scorers import PredictiveEntropy

        other = Abstainer(FakeBackend(), PredictiveEntropy(), k=4)
        with pytest.raises(ValueError, match="not transferable"):
            other.load_calibration(path)

    def test_refuses_a_certificate_issued_for_a_different_model(self, graded, tmp_path):
        issuer = FakeBackend()
        issuer.name = r"models\Qwen2.5-1.5B-Instruct"
        ab = Abstainer(issuer, LexicalDiversity(), k=4)
        ab.calibrate(graded, alpha=0.10, delta=0.05)
        path = tmp_path / "c.json"
        ab.save_calibration(path)

        # the same weights, loaded from somewhere else, are the same model
        same = FakeBackend()
        same.name = "Qwen/Qwen2.5-1.5B-Instruct"
        Abstainer(same, LexicalDiversity(), k=4).load_calibration(path)

        bigger = FakeBackend()
        bigger.name = "Qwen/Qwen2.5-7B-Instruct"
        with pytest.raises(ValueError, match="another model"):
            Abstainer(bigger, LexicalDiversity(), k=4).load_calibration(path)

    def test_refuses_a_certificate_sampled_at_a_different_temperature(self, graded, tmp_path):
        ab = Abstainer(FakeBackend(), LexicalDiversity(), k=4)
        ab.calibrate(graded, alpha=0.10, delta=0.05)
        path = tmp_path / "c.json"
        ab.save_calibration(path)

        cooler = Abstainer(FakeBackend(), LexicalDiversity(), k=4, temperature=0.7)
        with pytest.raises(ValueError, match="temperature"):
            cooler.load_calibration(path)

    def test_refuses_a_certificate_fitted_at_a_different_k(self, graded, tmp_path):
        ab = Abstainer(FakeBackend(), LexicalDiversity(), k=4)
        ab.calibrate(graded, alpha=0.10, delta=0.05)
        path = tmp_path / "c.json"
        ab.save_calibration(path)

        other = Abstainer(FakeBackend(), LexicalDiversity(), k=10)
        with pytest.raises(ValueError, match="sample count"):
            other.load_calibration(path)
