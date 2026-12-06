"""Deciding whether an answer was right.

Every number in this project is downstream of this file. If grading is noisy, the
calibration is calibrated against noise: a guarantee of "at most 5% error" means
at most 5% of answers the grader dislikes. So grading is kept strict, mechanical,
and measurable -- `grading_disagreement` exists so the README can quote how much
of the residual error is the grader's fault rather than the model's.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from abstain.records import QueryRecord
from abstain.text import _FUNCTION_WORDS, match_tokens, normalize_answer

__all__ = [
    "exact_match",
    "alias_contained",
    "acronym_match",
    "token_f1",
    "answer_inside_clause",
    "clause_answer",
    "bare_number",
    "ShortAnswerGrader",
    "GRADERS",
    "grade_all",
    "grading_disagreement",
]

# Golds this short are not safely searched for inside a prediction: "a" or "us"
# would match almost any sentence by accident.
_MIN_CONTAINMENT_CHARS = 4


def exact_match(prediction: str, golds: list[str]) -> bool:
    """Equal after normalisation, ignoring where the spaces fall.

    Spacing is ignored because it is not content: "9. 1 million" and "9.1 million"
    are one answer, and so are "x-ray" and "xray".
    """
    pred = normalize_answer(prediction)
    if not pred:
        return False
    squeezed = pred.replace(" ", "")
    for gold in golds:
        g = normalize_answer(gold)
        if pred == g or squeezed == g.replace(" ", ""):
            return True
    return False


def alias_contained(prediction: str, golds: list[str]) -> bool:
    """True when a gold alias appears in the prediction at word boundaries.

    Catches answers that are correct but padded ("Paris, France" for "Paris")
    without crediting substring coincidences ("Austria" inside "Australia").
    """
    pred = normalize_answer(prediction)
    if not pred:
        return False
    for gold in golds:
        g = normalize_answer(gold)
        if len(g) < _MIN_CONTAINMENT_CHARS:
            continue
        if re.search(rf"(?<!\w){re.escape(g)}(?!\w)", pred):
            return True
    return False


_ACRONYM = re.compile(r"[A-Z][A-Z0-9]{1,7}")
_LEADING_ARTICLE = re.compile(r"^(the|an|a)\s+", re.IGNORECASE)


def _initials(text: str) -> str:
    words = [w for w in normalize_answer(text).split() if w not in _FUNCTION_WORDS]
    return "".join(w[0] for w in words) if len(words) >= 2 else ""


def acronym_match(prediction: str, golds: list[str]) -> bool:
    """True when one side is the capitalised initialism of the other.

    "United Methodist Church" for a gold answer of "UMC", or the reverse. Only an
    all-capitals string counts as an initialism, so an ordinary short word is
    never matched to a phrase by its first letters.
    """
    for gold in golds:
        for short, long in ((gold, prediction), (prediction, gold)):
            candidate = _LEADING_ARTICLE.sub("", short.strip())
            if _ACRONYM.fullmatch(candidate) and _initials(long) == candidate.lower():
                return True
    return False


def token_f1(prediction: str, golds: list[str]) -> float:
    """Best stemmed content-token F1 against any alias, for partial credit.

    Function words are left out of the overlap, so a dropped connective or
    preposition does not cost an otherwise complete answer its match, and tokens
    are compared by stem, so neither does a plural or a change of tense.
    """
    pred_tokens = match_tokens(prediction)
    if not pred_tokens:
        return 0.0
    best = 0.0
    for gold in golds:
        gold_tokens = match_tokens(gold)
        if not gold_tokens:
            continue
        common = set(pred_tokens) & set(gold_tokens)
        overlap = sum(min(pred_tokens.count(t), gold_tokens.count(t)) for t in common)
        if overlap == 0:
            continue
        precision = overlap / len(pred_tokens)
        recall = overlap / len(gold_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


# What stands in front of a phrase and reverses it. An answer found inside a
# reference right after one of these is not the reference's answer.
_NEGATIONS = frozenset(
    "not no never without neither nor cannot cant didnt doesnt dont wasnt werent isnt arent wont "
    "wouldnt couldnt shouldnt hasnt havent hadnt".split()
)
# After a number these change which number it is: "11 million" is not "11", and
# "3 to 5" is not "3".
_NOT_A_UNIT = frozenset("hundred thousand million billion trillion to or and".split())


def answer_inside_clause(prediction: str, golds: list[str], *, extra: int = 3) -> bool:
    """True when the answer is an unbroken run of a reference that is a whole clause.

    Some reference answers are not answers but the sentence the answer sits in:
    "Up to 2013, the Bill & Melinda Gates Foundation provided $71 million to
    Planned Parenthood" for "how much". The other rules look for the reference
    inside the answer and so can never accept "$71 million". This one looks the
    other way, and only when the reference has at least `extra` more content words
    than the answer, which is what separates a clause from an answer: "Hubble" is
    still wrong for "Edwin Hubble". A run that follows a negation in the reference
    is not accepted ("support the war" inside "did not support the war").
    """
    answer = match_tokens(prediction)
    if not answer:
        return False
    for gold in golds:
        reference = match_tokens(gold)
        if len(reference) < len(answer) + extra:
            continue
        for start in range(len(reference) - len(answer) + 1):
            if reference[start:start + len(answer)] != answer:
                continue
            if start and reference[start - 1] in _NEGATIONS:
                continue
            return True
    return False


# A question that opens with one of these wants yes or no.
_AUXILIARIES = frozenset(
    "is are was were do does did can could has have had will would should may might must".split()
)


def clause_answer(prediction: str, golds: list[str], question: str | None) -> bool:
    """`answer_inside_clause`, where a piece of a clause can settle the question.

    The rule above was read on a hundred answers it accepted and four were plainly
    wrong, one more than it was allowed. Two were yes-or-no questions answered
    with a piece of the reference that says neither ("monotheistic" for "Does
    Hinduism only believe in a single god?", reference "ranging from monotheistic
    to polytheistic to atheistic"), and one gave back a word of the question as
    its answer. So: not for a question that opens with an auxiliary verb, not when
    every content word of the answer is already in the question, and not at all
    when the question is unknown.
    """
    if not question or not question.split():
        return False
    first = re.sub(r"\W", "", question.split()[0].lower())
    if first in _AUXILIARIES:
        return False
    answer = match_tokens(prediction)
    if not answer or set(answer) <= set(match_tokens(question)):
        return False
    return answer_inside_clause(prediction, golds)


def bare_number(prediction: str, golds: list[str], *, max_words: int = 3) -> bool:
    """True when the reference is one number and the answer is that number with its unit.

    "11 years old" for "11". Containment skips references under four characters,
    because a short word matches by accident; a number at the start of a short
    answer does not. An answer that goes on to change the number ("11 million",
    "3 to 5", "11 12") is not accepted.
    """
    answer = normalize_answer(prediction).split()
    if not 1 < len(answer) <= max_words:
        return False
    if any(word in _NOT_A_UNIT or word[0].isdigit() for word in answer[1:]):
        return False
    for gold in golds:
        reference = normalize_answer(gold).split()
        if len(reference) == 1 and reference[0].isdigit() and answer[0] == reference[0]:
            return True
    return False


@dataclass
class ShortAnswerGrader:
    """Exact match, widened to boundary-safe containment and high token overlap.

    Each widening exists because of answers that were right and graded wrong.
    Containment covers padding ("Paris, France" for "Paris"). Token F1 covers the
    cases containment cannot: a gold span with a connective the model dropped
    ("Germany, Switzerland" for "Germany and Switzerland") or a qualifier it left
    off ("Alice Monaghan" for "maid Alice Monaghan"). On an audit of 348 graded
    answers those accounted for 5.7% of everything the model said -- errors no
    uncertainty score could ever filter, because the model was confident and right.

    The F1 threshold is 0.6 rather than the customary 0.5 on purpose. At 0.5 a
    two-word answer that gets one word right passes, and that is exactly
    "external fertilization" for "internal fertilization".

    A second audit, of all 110 answers this grader had marked wrong on the passage
    questions, found a dozen that were plainly right: "Economists" for "Economist",
    "Britain" for "British", "United Methodist Church" for "UMC". They were not
    spread evenly. Nine of the nineteen wrong answers the model was *most* sure of
    were grader misses, which put a floor under the error rate of exactly the
    answers a strict target keeps. Overlap is therefore measured on stems, with
    nationality adjectives mapped to their country, and an initialism matches the
    phrase it abbreviates.
    """

    allow_containment: bool = True
    f1_threshold: float | None = 0.6
    allow_acronym: bool = True
    # Two later widenings, off by default so that every number reported before they
    # existed is still the number this grader gives. See `GRADERS["clause"]`.
    allow_clause: bool = False
    allow_bare_number: bool = False
    name: str = "short_answer"

    def grade(self, prediction: str, golds: list[str], question: str | None = None) -> bool:
        if exact_match(prediction, golds):
            return True
        if self.allow_containment and alias_contained(prediction, golds):
            return True
        if self.allow_acronym and acronym_match(prediction, golds):
            return True
        if self.f1_threshold is not None and token_f1(prediction, golds) >= self.f1_threshold:
            return True
        if self.allow_clause and clause_answer(prediction, golds, question):
            return True
        return self.allow_bare_number and bare_number(prediction, golds)

    def grade_record(self, record: QueryRecord) -> bool:
        return self.grade(record.greedy.text, record.gold, record.question)


# The graders an analysis can be run under, by name. "short_answer" is the one
# every result before round 5 was graded by. "clause" adds the two widenings that
# round's audit of confident "wrong" answers called for.
GRADERS = {
    "short_answer": ShortAnswerGrader(),
    "clause": ShortAnswerGrader(allow_clause=True, allow_bare_number=True, name="clause"),
}


# Where a record carries a verdict somebody reached by reading its answer.
READ_LABEL = "read_label"


def read_labels(records: list[QueryRecord]) -> int:
    """How many of these records carry a label that was read, not computed."""
    return sum(isinstance(r.meta.get(READ_LABEL), bool) for r in records)


def answer_key(records: list[QueryRecord]) -> dict:
    """How many answers each question accepts: the key "wrong" is measured against.

    A right answer worded unlike every accepted one is graded wrong, so the same answers
    are wrong more often under a key that lists fewer. Round 10 found exactly that: a
    certificate calibrated on questions listing 1.7 answers each was refuted on questions
    listing one, and its own questions, graded with one answer each, failed the same way.
    A certificate records this for its calibration questions, and a check compares.
    """
    counts = [len(set(r.gold)) for r in records]
    n = max(len(counts), 1)
    return {
        "questions": len(counts),
        "accepted_per_question": round(sum(counts) / n, 3),
        "more_than_one": round(sum(c > 1 for c in counts) / n, 3),
    }


def grade_all(records: list[QueryRecord], grader: ShortAnswerGrader | None = None) -> list[QueryRecord]:
    """Set `correct` on every record in place and return them.

    A grading rule is a stand-in for a reader. Where a record carries a reader's
    verdict (`meta["read_label"]`, true or false), that verdict is kept and the
    rule is not asked. No store has one unless somebody put it there.
    """
    grader = grader or ShortAnswerGrader()
    for record in records:
        read = record.meta.get(READ_LABEL)
        record.correct = read if isinstance(read, bool) else grader.grade_record(record)
    return records


def grading_disagreement(records: list[QueryRecord]) -> dict[str, float]:
    """How much the measured error rate depends on the grading rule.

    A large spread here is a warning that reported risk is partly an artefact of
    string matching. Quote it alongside any accuracy claim.
    """
    strict = ShortAnswerGrader(allow_containment=False, f1_threshold=None, allow_acronym=False)
    loose = ShortAnswerGrader(allow_containment=True, f1_threshold=None, allow_acronym=False)
    full = ShortAnswerGrader()
    n = len(records)
    if n == 0:
        raise ValueError("no records to grade")
    strict_correct = [strict.grade_record(r) for r in records]
    loose_correct = [loose.grade_record(r) for r in records]
    full_correct = [full.grade_record(r) for r in records]
    return {
        "n": float(n),
        "accuracy_exact_match": sum(strict_correct) / n,
        "accuracy_with_containment": sum(loose_correct) / n,
        "accuracy_default_grader": sum(full_correct) / n,
        "em_vs_containment_gap": (sum(loose_correct) - sum(strict_correct)) / n,
        "strictest_vs_default_gap": (sum(full_correct) - sum(strict_correct)) / n,
    }
