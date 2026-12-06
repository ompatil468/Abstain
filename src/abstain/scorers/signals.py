"""Signals that look at the answer itself rather than at how the samples spread.

Agreement between samples cannot see one kind of mistake at all: the answer the
model gives the same way ten times and still gets wrong. On passage questions those
were the errors left over once the agreeing-but-right answers stopped being graded
as wrong -- a starting salary given for a salary after six years, the right city
for the wrong park. Each scorer here asks something the samples do not: does the
passage back this answer, does the model stand by it when asked directly, did the
samples agree with *this* answer rather than merely with each other.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Callable

import numpy as np

from abstain.records import QueryRecord
from abstain.scorers.base import Scorer
from abstain.text import SAMPLE_MAX_WORDS, extract_short_answer, normalize_answer

__all__ = [
    "AnswerLength",
    "AnswerSupport",
    "Grounding",
    "GroundingCache",
    "LookupAmbiguity",
    "LookupMeaning",
    "LookupMeaningRival",
    "LookupWeakness",
    "NotInPassage",
    "SelfCheck",
    "passage_of",
]

_LAST_USER_TURN = re.compile(r"<\|im_start\|>user\n(?!.*<\|im_start\|>user\n)(.*)", re.DOTALL)


def _last_user_turn(prompt: str) -> str:
    if prompt.startswith("["):
        try:
            turns = json.loads(prompt)
        except ValueError:
            turns = None
        if isinstance(turns, list):
            said = [t.get("content") for t in turns if isinstance(t, dict) and t.get("role") == "user"]
            if said and isinstance(said[-1], str):
                return said[-1]
    turn = _LAST_USER_TURN.search(prompt)
    return turn.group(1) if turn else prompt


def passage_of(record: QueryRecord) -> str:
    """The passage a question was asked about, or "" if it was asked without one.

    Read from `meta["context"]` when the record carries it, otherwise recovered
    from the stored prompt: the passage is whatever precedes the question in the
    final user turn. Earlier turns are worked examples and are ignored. A connector
    stores its prompt as the conversation in JSON, not as templated text.
    """
    stored = record.meta.get("context")
    if stored is not None:
        return str(stored)
    body = _last_user_turn(record.prompt)
    marker = "\n\nQuestion: " + record.question.strip()
    cut = body.rfind(marker)
    return body[:cut].strip() if cut > 0 else ""


def _answer_key(text: str) -> str:
    # compare the answer to the samples at the length the samples were kept at
    return normalize_answer(extract_short_answer(text, SAMPLE_MAX_WORDS))


class AnswerSupport(Scorer):
    """Fraction of samples that did not come out as the answer actually given.

    The agreement scores ask whether the samples agree with one another. This asks
    whether they agree with the greedy answer, which is the one the user will see:
    nine samples can agree on "1862" while the answer returned was "1815".
    """

    name = "answer_support"

    def score(self, record: QueryRecord) -> float:
        samples = [normalize_answer(t) for t in record.sample_texts if t.strip()]
        if not samples:
            return float("nan")
        answer = _answer_key(record.greedy.text)
        return 1.0 - sum(1 for s in samples if s == answer) / len(samples)


class LookupAmbiguity(Scorer):
    """How close the runner-up paragraph came to the one that was looked up.

    1.0 when two paragraphs matched the question equally well, near 0 when one
    stood alone. NaN for a question whose passage was handed over, or that had
    none: there was no lookup to be unsure about. Known before the model answers.
    """

    name = "lookup_ambiguity"

    def score(self, record: QueryRecord) -> float:
        lookup = record.meta.get("lookup")
        if not lookup or not lookup.get("score"):
            return float("nan") if not lookup else 1.0
        return float(min(max(lookup["runner_up"] / lookup["score"], 0.0), 1.0))


class LookupWeakness(Scorer):
    """How poorly the looked-up paragraph matches, for the number of words searched for.

    Minus the best paragraph's score per word of the question, so that higher is
    less certain like every other score here. NaN when nothing was looked up.
    """

    name = "lookup_weakness"

    def score(self, record: QueryRecord) -> float:
        lookup = record.meta.get("lookup")
        if not lookup:
            return float("nan")
        return -float(lookup.get("score", 0.0)) / max(int(lookup.get("terms", 0)), 1)


class LookupMeaning(Scorer):
    """How far the looked-up passage's meaning is from the question's.

    One minus the cosine of the two, embedded by a small sentence encoder
    (`search.MeaningReader`), stored with the lookup as `meaning`. NaN when nothing
    was looked up or the cosine was not taken. Known before the model answers.
    """

    name = "lookup_meaning"

    def score(self, record: QueryRecord) -> float:
        lookup = record.meta.get("lookup") or {}
        value = lookup.get("meaning")
        return float("nan") if value is None else 1.0 - float(value)


class LookupMeaningRival(Scorer):
    """How much better, by meaning, the best of the other candidate passages matched.

    The highest cosine among the keyword lookup's other best passages minus the
    handed-over passage's, stored with the lookup as `meaning_rival`: above zero when
    the meaning reader would have chosen another passage. NaN when not taken.
    """

    name = "lookup_meaning_rival"

    def score(self, record: QueryRecord) -> float:
        lookup = record.meta.get("lookup") or {}
        value = lookup.get("meaning_rival")
        return float("nan") if value is None else float(value)


class AnswerLength(Scorer):
    """Words in the answer. A long answer to a short-answer question is a restated
    question more often than it is a fact, and it is cheap to notice."""

    name = "answer_length"

    def score(self, record: QueryRecord) -> float:
        return float(len(record.greedy.text.split()))


class NotInPassage(Scorer):
    """1.0 when the answer is not a phrase of the passage, NaN without a passage.

    Crude, and only half a signal -- a wrong answer is usually also a phrase from
    the passage -- but an answer that appears nowhere in the text it was supposed
    to be read from came from somewhere else.
    """

    name = "not_in_passage"

    def score(self, record: QueryRecord) -> float:
        passage = passage_of(record)
        if not passage:
            return float("nan")
        answer = normalize_answer(record.greedy.text)
        return 0.0 if answer and answer in normalize_answer(passage) else 1.0


class SelfCheck(Scorer):
    """How strongly the model says "No" when asked if its own answer is right.

    Reads `record.meta["check"]`, the log-probabilities of "Yes" and "No" as the
    next token after a yes/no question about the answer. The score is their
    difference, so it is continuous where a written confidence is not.
    `informed=True` uses the pass in which the model was also shown the other
    answers it had sampled.
    """

    def __init__(self, *, informed: bool = True):
        self.kind = "informed" if informed else "plain"
        self.name = "self_check" if informed else "self_check_plain"

    def score(self, record: QueryRecord) -> float:
        check = record.meta.get("check") or {}
        pair = check.get(self.kind)
        if not pair:
            return float("nan")
        log_yes, log_no = pair
        return float(log_no - log_yes)


class GroundingCache:
    """Entailment of each answer by its passage, computed once and kept on disk.

    The judge is a function from (premises, hypotheses) to an array with one row
    per pair: P(entailed), P(contradicted). It is built lazily, so replaying an
    analysis whose pairs are all cached never loads the entailment model.
    `path=None` keeps the judgements in memory only, for answering live questions.
    """

    TEMPLATE = 'The answer to the question "{question}" is "{answer}".'

    def __init__(
        self, path: str | Path | None, judge_factory: Callable[[], Callable], *, batch: int = 200
    ):
        self.path = Path(path) if path is not None else None
        self._factory = judge_factory
        self._judge = None
        self.batch = batch
        self._store: dict[str, list[float]] = {}
        if self.path is not None and self.path.exists():
            try:
                self._store = json.loads(self.path.read_text(encoding="utf-8"))
            except ValueError:
                self._store = {}

    @staticmethod
    def _key(passage: str, hypothesis: str) -> str:
        return hashlib.sha1(f"{passage}\x1f{hypothesis}".encode("utf-8")).hexdigest()

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        scratch = self.path.with_suffix(".tmp")
        scratch.write_text(json.dumps(self._store), encoding="utf-8")
        os.replace(scratch, self.path)

    def lookup(self, records: list[QueryRecord]) -> np.ndarray:
        """(n, 2) array of P(entailed), P(contradicted); NaN rows where there is no passage."""
        out = np.full((len(records), 2), np.nan)
        pending: dict[str, tuple[str, str]] = {}
        keys: list[str | None] = []
        for record in records:
            passage = passage_of(record)
            if not passage or not record.greedy.text.strip():
                keys.append(None)
                continue
            hypothesis = self.TEMPLATE.format(
                question=record.question.strip(), answer=record.greedy.text.strip()
            )
            key = self._key(passage, hypothesis)
            keys.append(key)
            if key not in self._store:
                pending[key] = (passage, hypothesis)
        if pending:
            if self._judge is None:
                self._judge = self._factory()
            items = list(pending.items())
            for start in range(0, len(items), self.batch):
                chunk = items[start : start + self.batch]
                probabilities = self._judge([p for _, (p, _) in chunk], [h for _, (_, h) in chunk])
                for (key, _), row in zip(chunk, probabilities):
                    self._store[key] = [round(float(row[0]), 5), round(float(row[1]), 5)]
                self._save()
        for i, key in enumerate(keys):
            if key is not None:
                out[i] = self._store[key]
        return out


class Grounding(Scorer):
    """A second reader's opinion: does the passage entail the answer?

    An entailment model is given the passage as premise and the question with the
    proposed answer as hypothesis. It is a different model from the one that
    answered, so it does not share that model's blind spots, which is exactly what
    sample agreement lacks. `contradiction=True` reports P(contradicted) instead of
    1 - P(entailed); the two are not complements, because most wrong answers are
    merely unsupported.
    """

    def __init__(self, cache: GroundingCache, *, contradiction: bool = False):
        self.cache = cache
        self.contradiction = contradiction
        self.name = "grounding_contradicted" if contradiction else "grounding"

    def score(self, record: QueryRecord) -> float:
        return float(self.score_many([record])[0])

    def score_many(self, records: list[QueryRecord]) -> np.ndarray:
        table = self.cache.lookup(records)
        return table[:, 1] if self.contradiction else 1.0 - table[:, 0]
