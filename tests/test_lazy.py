"""The lazy live path: answer and plain check first, the samples only when the rule needs them."""

import json

import numpy as np
import pytest

from abstain.abstainer import Abstainer
from abstain.data import Example
from abstain.pipeline import _records_batched, cheap_records, complete_records
from abstain.records import Generation
from abstain.scorers import ActivationProbe, Fused, LexicalDiversity, SelfCheck, fixed_scorer
from abstain.scorers.cascade import EarlyDecisions, is_early_decisions
from abstain.scorers.fused import Frozen
from conftest import make_record

DIM = 10


def level(text):
    """How hard a fake question is: 0 easy, 1 in between, 2 hard."""
    return 2 if "hard" in text else 1 if "middle" in text else 0


class TwoStepBackend:
    """A batched backend whose samples depend on the seed, and that can draw them later."""

    name = "two-step-fake"
    probe_layers = (3, 5)
    check_layer = 5

    def __init__(self):
        self.sampled, self.check_prompts = [], []

    def build_prompt(self, question, context=""):
        return f"{context}\n\nQuestion: {question}"

    def build_raw_prompt(self, user_content, system=None):
        return user_content

    def answer_and_sample_many(self, prompts, *, n, temperature=1.0, seeds, with_hidden_state=True,
                               include_greedy=True):
        out = []
        for prompt, seed in zip(prompts, seeds):
            hardness = level(prompt)
            greedy = Generation(text="city0", token_logprobs=[-0.2, -0.2])
            greedy.hidden_state = np.full(DIM, (-0.8, 0.0, 0.8)[hardness], dtype=np.float32)
            texts = [f"city{(seed + j) % (1 + 2 * hardness)}" for j in range(n)]
            samples = [Generation(text=t, token_logprobs=[-0.2]) for t in texts]
            out.append((greedy if include_greedy else None, samples))
        return out

    def sample_many(self, prompts, *, n=10, temperature=1.0, seeds=None, trim=None):
        self.sampled += prompts
        return [s for _, s in self.answer_and_sample_many(prompts, n=n, temperature=temperature, seeds=seeds,
                                                          include_greedy=False)]

    def yes_no_many(self, prompts, *, with_hidden_state=True):
        self.check_prompts += prompts
        gaps = {0: (-0.2, -2.0), 1: (-1.0, -1.0), 2: (-2.0, -0.2)}
        hidden = np.arange(4, dtype=np.float32) if with_hidden_state else None
        return [gaps[level(p)] + (hidden,) for p in prompts]


class PlainBackend(TwoStepBackend):
    """The same model, but one that can only draw the samples together with the answer."""

    @property
    def sample_many(self):
        raise AttributeError("this backend draws the samples only together with the answer")


def examples():
    return [Example(qid=f"q:{kind}", question=f"A {kind} question?", gold=[], context=f"A passage, {kind}.")
            for kind in ("easy", "middle", "hard")]


def test_cheap_then_complete_is_the_record_the_joint_loop_makes():
    backend = TwoStepBackend()
    cheap = cheap_records(examples(), backend, seed=3)
    completed = complete_records(cheap, [e.context for e in examples()], backend, k=6, seed=3)
    joint = _records_batched(examples(), TwoStepBackend(), k=6, temperature=1.0, with_verbalized=False,
                             with_hidden_state=True, with_self_check=True, seed=3)
    for a, b in zip(completed, joint):
        assert (a.qid, a.prompt, a.greedy.text) == (b.qid, b.prompt, b.greedy.text)
        assert a.sample_texts == b.sample_texts and len(a.samples) == 6
        assert a.meta["check"] == b.meta["check"]
        assert a.meta["check_hidden"] == b.meta["check_hidden"] and a.meta["check_layer"] == b.meta["check_layer"]
        assert a.meta["hidden_layers"] == b.meta["hidden_layers"]
        assert np.array_equal(a.greedy.hidden_state, b.greedy.hidden_state)


def test_cheap_records_draw_no_samples_and_list_none():
    backend = TwoStepBackend()
    records = cheap_records(examples(), backend)
    assert all(r.samples == [] and set(r.meta["check"]) == {"plain"} for r in records)
    assert "check_hidden" not in records[0].meta and backend.sampled == []
    assert not any("Other answers considered" in p for p in backend.check_prompts)


def training(n=400, seed=1):
    """Records like the fake backend's, with correctness tied to how hard they are."""
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        hardness = int(rng.integers(0, 3))
        wrong = bool(rng.random() < (0.05, 0.4, 0.9)[hardness])
        texts = tuple(f"city{j % (1 + 2 * hardness)}" for j in range(6))
        record = make_record(qid=f"t{i}", correct=not wrong, sample_texts=texts)
        gap = (-1.8, 0.0, 1.8)[hardness] + rng.normal(0, 0.5)
        record.meta["check"] = {"plain": [0.0, -gap], "informed": [0.0, -gap]}
        centre = (-0.8, 0.0, 0.8)[hardness]
        record.greedy.hidden_state = rng.normal(centre, 0.4, size=DIM).astype(np.float32)
        records.append(record)
    return records


@pytest.fixture
def rule(tmp_path):
    train = training()
    cheap = Fused([SelfCheck(informed=False), ActivationProbe()], name="fused_cheap").fit(train)
    full = Fused([LexicalDiversity(), SelfCheck(), ActivationProbe()]).fit(train)
    cheap.save(tmp_path / "cheap.scorer.npz")
    full.save(tmp_path / "full.scorer.npz")
    # the cuts sit between the three kinds of live question
    scores = Frozen(cheap).score_many(cheap_records(examples(), TwoStepBackend()))
    easy, middle, hard = scores
    assert easy < middle < hard
    guarded = EarlyDecisions(Frozen(cheap), Frozen(full), (easy + middle) / 2, (middle + hard) / 2)
    return guarded, tmp_path


def test_a_lazy_score_is_the_score_of_the_completed_record(rule):
    guarded, _ = rule
    backend = TwoStepBackend()
    for example in examples():
        cheap = cheap_records([example], backend)[0]
        complete = lambda r: complete_records([r], [example.context], backend, k=6)[0]  # noqa: E731
        lazy, used_full = guarded.score_lazily(cheap, complete)
        assert lazy == pytest.approx(float(guarded.score_many([complete(cheap)])[0]), abs=1e-12)
        assert used_full == ("middle" in example.question)


def test_the_rule_is_saved_with_both_scores_and_refuses_a_changed_one(rule):
    guarded, folder = rule
    digest = guarded.save(folder / "rule.json", cheap_file="cheap.scorer.npz", full_file="full.scorer.npz", alpha=0.05)
    assert is_early_decisions(folder / "rule.json") and not is_early_decisions(folder / "cheap.scorer.npz")
    loaded = EarlyDecisions.load(folder / "rule.json", fixed_scorer)
    records = complete_records(cheap_records(examples(), TwoStepBackend()), [e.context for e in examples()],
                               TwoStepBackend(), k=6)
    assert np.allclose(loaded.score_many(records), guarded.score_many(records), atol=1e-12)
    assert (loaded.accept_at, loaded.reject_at, loaded.name) == (guarded.accept_at, guarded.reject_at, "guarded")
    assert len(digest) == 64

    Fused([SelfCheck(informed=False)], name="fused_cheap").fit(training(seed=2)).save(folder / "cheap.scorer.npz")
    with pytest.raises(ValueError, match="not the cheap score"):
        EarlyDecisions.load(folder / "rule.json", fixed_scorer)


def test_a_side_without_early_decisions_is_saved_as_none(rule):
    guarded, folder = rule
    open_ended = EarlyDecisions(guarded.cheap, guarded.full, float("-inf"), guarded.reject_at)
    open_ended.save(folder / "open.json", cheap_file="cheap.scorer.npz", full_file="full.scorer.npz", alpha=0.02)
    assert json.loads((folder / "open.json").read_text(encoding="utf-8"))["accept_at"] is None
    assert EarlyDecisions.load(folder / "open.json", fixed_scorer).accept_at == float("-inf")


def calibrated(ab):
    """The wrapper with a certificate from questions the scores never saw."""
    held = training(seed=4)
    for r in held:
        r.qid = "c" + r.qid
    ab.calibrate(held, alpha=0.2, delta=0.1, method="fallback")
    return ab


def test_the_wrapper_draws_samples_only_for_the_undecided(rule):
    guarded, _ = rule
    backend = TwoStepBackend()
    ab = calibrated(Abstainer(backend, guarded, k=6))
    assert ab.lazy
    easy, middle, hard = (ab.ask(e.question, e.context) for e in examples())
    assert easy.decided_early and hard.decided_early and not middle.decided_early
    assert easy.samples == [] and len(middle.samples) == 6
    assert backend.sampled == [backend.build_prompt(examples()[1].question, examples()[1].context)]
    assert not hard.answered


def test_lazy_and_eager_asking_decide_alike(rule):
    guarded, _ = rule
    lazy = calibrated(Abstainer(TwoStepBackend(), guarded, k=6))
    eager = Abstainer(PlainBackend(), guarded, k=6, calibration=lazy.calibration)
    assert not eager.lazy
    for example in examples():
        a, b = lazy.ask(example.question, example.context), eager.ask(example.question, example.context)
        assert a.score == pytest.approx(b.score, abs=1e-12) and a.status == b.status
        assert not b.decided_early
