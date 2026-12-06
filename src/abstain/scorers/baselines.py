"""The two baselines the project exists to beat.

LexicalDiversity is the honest cheap alternative: it measures sample disagreement
by string identity, costs nothing, and if semantic entropy cannot beat it then the
entailment model is not earning its forward passes.

VerbalizedConfidence is what most products actually ship -- ask the model how sure
it is and trust the number. It is here to be measured, not recommended.
"""

from __future__ import annotations

from collections import Counter

from abstain.records import QueryRecord
from abstain.scorers.base import Scorer
from abstain.text import normalize_answer

__all__ = ["LexicalDiversity", "VerbalizedConfidence", "parse_confidence"]


class LexicalDiversity(Scorer):
    """Fraction of samples that disagree with the most common answer string.

    Uses the same normalisation as grading, so it is not penalised for casing or
    punctuation -- only for genuine rephrasing, which is exactly the error that
    semantic clustering is supposed to repair.
    """

    name = "lexical_diversity"

    def score(self, record: QueryRecord) -> float:
        texts = [normalize_answer(t) for t in record.sample_texts if t.strip()]
        if not texts:
            return float("nan")
        modal = Counter(texts).most_common(1)[0][1]
        return 1.0 - modal / len(texts)


def parse_confidence(text: str) -> float | None:
    """Pull a 0-100 self-reported confidence out of a completion.

    Returns None when the model did not state one, which is itself informative:
    an unparseable rate is a measure of how unreliable the technique is in
    practice, so callers should count Nones rather than defaulting them.
    """
    import re

    match = re.search(r"(\d{1,3})(?:\s*%|\s*/\s*100)?", text)
    if match is None:
        return None
    value = float(match.group(1))
    return value if 0.0 <= value <= 100.0 else None


class VerbalizedConfidence(Scorer):
    """1 - (the model's self-reported confidence).

    Reads `record.meta["verbalized"]`, a second completion asking the model to
    rate its own certainty. Requires no samples and no second model, which is why
    it is the default thing teams reach for. When it cannot be parsed the score is
    the worst possible, because an unusable confidence should not read as a
    confident one.
    """

    name = "verbalized_confidence"

    def score(self, record: QueryRecord) -> float:
        raw = record.meta.get("verbalized")
        if not raw:
            return float("nan")
        confidence = parse_confidence(str(raw))
        if confidence is None:
            return 1.0
        return 1.0 - confidence / 100.0
