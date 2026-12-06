import numpy as np
import pytest

from abstain.data import Example
from abstain.pipeline import _question_seed, build_records, check_request
from abstain.records import Generation, RecordStore, _decode_vector
from abstain.scorers import ActivationProbe, AnswerSupport, SelfCheck


def examples(n, *, context="The treaty was signed in Vienna."):
    return [
        Example(
            qid=f"q{i}", question=f"Where was treaty {i} signed?", gold=["Vienna"],
            context=context, dataset="unit", group="where",
        )
        for i in range(n)
    ]


class BatchedBackend:
    """Stands in for the model: answers, samples, yes/no and a rating, several at a time."""

    probe_layers = (3, 5)
    check_layer = 5

    def __init__(self, *, fail_on=(), answer="Vienna"):
        self.fail_on = set(fail_on)
        self.answer = answer
        self.windows: list[int] = []
        self.seeds: dict[str, int] = {}
        self.check_prompts: list[str] = []
        self.rating_prompts: list[str] = []
        self.cache_frees = 0

    def build_prompt(self, question, context=""):
        return f"{context}\n\nQuestion: {question}"

    def build_raw_prompt(self, user_content, system=None):
        return f"[{system}] {user_content}"

    def answer_and_sample_many(self, prompts, *, n, temperature, seeds, with_hidden_state=True):
        self.windows.append(len(prompts))
        if any(marker in prompt for prompt in prompts for marker in self.fail_on):
            raise RuntimeError("out of memory on a long passage")
        out = []
        for prompt, seed in zip(prompts, seeds):
            self.seeds[prompt] = seed
            greedy = Generation(text=self.answer, token_logprobs=[-0.1], raw_text=self.answer)
            if with_hidden_state:
                greedy.hidden_state = np.full(6, 0.5, dtype=np.float32)
            samples = [Generation(text=f"s{j % 2}", token_logprobs=[-0.5]) for j in range(n)]
            out.append((greedy, samples))
        return out

    def yes_no_many(self, prompts, *, with_hidden_state=True):
        self.check_prompts += prompts
        hidden = np.arange(4, dtype=np.float32) if with_hidden_state else None
        return [(-0.25, -1.5, hidden) for _ in prompts]

    def greedy_many(self, prompts, *, max_new_tokens=None, trim=None):
        self.rating_prompts += prompts
        return [Generation(text="85") for _ in prompts]

    def free_cache(self):
        self.cache_frees += 1


class OneAtATimeBackend:
    """A backend with only the portable interface: `greedy` and `generate`."""

    def __init__(self):
        self.asked: list[str] = []

    def build_prompt(self, question, context=""):
        return question

    def build_raw_prompt(self, user_content, system=None):
        return user_content

    def greedy(self, prompt, with_hidden_state=True):
        self.asked.append(prompt)
        return Generation(text="Vienna", token_logprobs=[-0.1])

    def generate(self, prompt, *, n=1, temperature=1.0, seed=None, max_new_tokens=None, trim=None):
        return [Generation(text="72" if temperature == 0.0 else "Vienna") for _ in range(n)]


def build(tmp_path, backend, items, **kw):
    path = tmp_path / "records.jsonl"
    stats = build_records(items, backend, path, k=4, log_every=1000, **kw)
    return stats, RecordStore(path).load()


class TestBatchedPath:
    def test_every_question_gets_a_graded_record_with_all_its_signals(self, tmp_path):
        stats, records = build(tmp_path, BatchedBackend(), examples(5), window=4)
        assert stats.generated == 5 and stats.failed == 0
        assert [r.qid for r in records] == [f"q{i}" for i in range(5)]
        record = records[0]
        assert record.correct is True
        assert len(record.samples) == 4
        assert record.meta["hidden_layers"] == [3, 5]
        assert record.meta["check"] == {"plain": [-0.25, -1.5], "informed": [-0.25, -1.5]}
        assert record.meta["check_layer"] == 5
        assert np.allclose(_decode_vector(record.meta["check_hidden"]), np.arange(4))
        assert record.meta["verbalized"] == "85"
        assert record.greedy.hidden_state.shape == (6,)

    def test_the_stored_records_feed_the_scorers_that_need_them(self, tmp_path):
        _, records = build(tmp_path, BatchedBackend(), examples(3))
        assert SelfCheck().score(records[0]) == pytest.approx(-1.25)
        assert AnswerSupport().score(records[0]) == 1.0  # no sample said "Vienna"
        assert ActivationProbe(source="check")._vector(records[0]).shape == (4,)

    def test_questions_are_sent_in_windows(self, tmp_path):
        backend = BatchedBackend()
        build(tmp_path, backend, examples(10), window=4)
        assert backend.windows == [4, 4, 2]
        assert backend.cache_frees == 3

    def test_each_question_is_checked_twice_once_shown_its_rivals(self, tmp_path):
        backend = BatchedBackend()
        build(tmp_path, backend, examples(2), window=2)
        plain, informed = backend.check_prompts[:2], backend.check_prompts[2:]
        assert all("Proposed answer: Vienna" in p for p in plain + informed)
        assert all("Other answers considered" not in p for p in plain)
        assert all("Other answers considered: s0; s1" in p for p in informed)
        assert all(p.startswith("[You check answers.") for p in plain + informed)

    def test_a_failed_window_is_retried_question_by_question(self, tmp_path):
        """One bad question costs only itself, not the seven that shared its window."""
        backend = BatchedBackend(fail_on=("treaty 5 ",))
        stats, records = build(tmp_path, backend, examples(8), window=8)
        assert backend.windows == [8] + [1] * 8
        assert stats.generated == 7 and stats.failed == 1
        assert [r.qid for r in records] == [f"q{i}" for i in range(8) if i != 5]

    def test_the_optional_passes_can_be_switched_off(self, tmp_path):
        backend = BatchedBackend()
        _, records = build(
            tmp_path, backend, examples(2), with_verbalized=False, with_self_check=False,
            with_hidden_state=False,
        )
        assert not backend.check_prompts and not backend.rating_prompts
        meta = records[0].meta
        assert "check" not in meta and "verbalized" not in meta and "hidden_layers" not in meta
        assert records[0].greedy.hidden_state is None

    def test_progress_is_reported_with_resumed_questions_counted(self, tmp_path):
        seen = []
        build(tmp_path, BatchedBackend(), examples(4), window=4)
        path = tmp_path / "records.jsonl"
        build_records(
            examples(10), BatchedBackend(), path, k=4, window=3, log_every=1,
            on_progress=lambda **kw: seen.append(kw),
        )
        assert [s["done"] for s in seen] == [7, 10]
        assert all(s["total"] == 10 and s["failed"] == 0 for s in seen)


class TestResumeAndSeeds:
    def test_a_resumed_run_only_generates_what_is_missing(self, tmp_path):
        build(tmp_path, BatchedBackend(), examples(4))
        backend = BatchedBackend()
        stats, records = build(tmp_path, backend, examples(9), window=8)
        assert stats.skipped == 4 and stats.generated == 5
        assert backend.windows == [5]
        assert len(records) == 9

    def test_a_question_draws_the_same_samples_wherever_it_falls_in_a_run(self, tmp_path):
        first, second = BatchedBackend(), BatchedBackend()
        items = examples(6)
        build_records(items, first, tmp_path / "a.jsonl", k=4, window=6)
        build_records(items[::-1], second, tmp_path / "b.jsonl", k=4, window=2)
        assert first.seeds == second.seeds
        assert len(set(first.seeds.values())) == 6

    def test_the_seed_depends_on_the_question_and_the_run_seed(self):
        assert _question_seed(0, "q1") == _question_seed(0, "q1")
        assert _question_seed(0, "q1") != _question_seed(0, "q2")
        assert _question_seed(1, "q1") == _question_seed(0, "q1") + 1


class TestPortablePath:
    def test_a_backend_without_batching_is_driven_one_question_at_a_time(self, tmp_path):
        backend = OneAtATimeBackend()
        stats, records = build(tmp_path, backend, examples(3), window=24)
        assert stats.generated == 3
        assert len(backend.asked) == 3
        assert records[0].meta["verbalized"] == "72"
        assert "check" not in records[0].meta  # nothing to read a yes/no from


class TestCheckRequest:
    def test_names_the_question_and_the_answer(self):
        text = check_request("Where?", " Vienna ", "A passage.")
        assert text.startswith("Passage: A passage.\n\nQuestion: Where?\n")
        assert "Proposed answer: Vienna\n" in text
        assert text.endswith("Answer Yes or No.")

    def test_rivals_are_listed_once_each_and_capped(self):
        text = check_request("Where?", "Vienna", alternatives=["Paris", "Paris ", "", "Rome"] + list("abcdefg"))
        line = next(l for l in text.splitlines() if l.startswith("Other answers"))
        assert line == "Other answers considered: Paris; Rome; a; b; c; d"

    def test_no_passage_and_no_rivals_adds_nothing(self):
        text = check_request("Where?", "Vienna", alternatives=["", " "])
        assert "Passage" not in text and "Other answers" not in text
