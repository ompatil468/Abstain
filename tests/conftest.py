import numpy as np
import pytest

from abstain.records import Generation, QueryRecord


def make_generation(text="Paris", logprobs=(-0.1, -0.2), dim=0, seed=0):
    hidden = None
    if dim:
        hidden = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return Generation(
        text=text,
        token_logprobs=list(logprobs) if logprobs else None,
        hidden_state=hidden,
    )


def make_record(
    qid="q0",
    *,
    correct=True,
    sample_texts=("Paris", "Paris"),
    question="What is the capital of France?",
    gold=("Paris",),
    group="what",
    dim=0,
    seed=0,
    verbalized=None,
    logprob=-0.2,
):
    """A record with hand-set correctness, for testing scoring and calibration."""
    return QueryRecord(
        qid=qid,
        question=question,
        prompt=f"<|user|>{question}",
        gold=list(gold),
        greedy=make_generation(sample_texts[0] if sample_texts else "Paris",
                               (logprob, logprob), dim=dim, seed=seed),
        samples=[make_generation(t, (logprob, logprob)) for t in sample_texts],
        dataset="unit",
        group=group,
        correct=correct,
        meta={"verbalized": verbalized} if verbalized else {},
    )


@pytest.fixture
def separable_records():
    """600 records where uncertainty genuinely predicts error.

    Correct answers get agreeing samples, wrong answers get disagreeing ones, so
    every sample-based scorer should find real signal and the probe gets a hidden
    state that carries it too.
    """
    rng = np.random.default_rng(7)
    records = []
    for i in range(600):
        wrong = rng.random() < 0.35
        n_distinct = rng.integers(3, 6) if wrong else 1
        texts = [f"city{j % n_distinct}" for j in range(6)]
        vec = rng.normal(2.0 if wrong else -2.0, 1.0, size=16).astype(np.float32)
        rec = make_record(
            qid=f"q{i}",
            correct=not wrong,
            sample_texts=tuple(texts),
            group=["who", "what", "when"][i % 3],
            verbalized=f"CONFIDENCE: {rng.integers(10, 60) if wrong else rng.integers(60, 100)}",
            logprob=-1.2 if wrong else -0.15,
        )
        rec.greedy.hidden_state = vec
        records.append(rec)
    return records
