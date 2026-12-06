"""Answer-string normalisation, shared by grading and the lexical baselines.

This is the standard SQuAD normalisation with extensions, each added after finding
correct answers that were being graded wrong: Unicode punctuation, possessives,
number words, and dashes that separate words rather than join them. On top of it
sits `match_tokens`, the stemmed form used only for overlap scoring. The plain
normalisation is used in two places that must agree --
deciding whether a generated answer matches the gold answer, and deciding whether
two samples are the same string. If grading were stricter than the lexical
baseline, the baseline would be scored against a different notion of "same answer"
than the thing it is competing with.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = [
    "ANSWER_MAX_WORDS",
    "SAMPLE_MAX_WORDS",
    "normalize_answer",
    "content_tokens",
    "match_tokens",
    "stem",
    "extract_short_answer",
]

# How much of a completion is kept. The answer shown to the user keeps a full
# sentence: cut at a dozen words, "University City is an example of a business
# district located in San Diego" loses its last word, which is the answer. Samples
# are only ever compared with each other, and a long premise swamps the entailment
# judge, so they stay short.
ANSWER_MAX_WORDS = 30
SAMPLE_MAX_WORDS = 12

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_WHITESPACE = re.compile(r"\s+")
_POSSESSIVE = re.compile(r"(?<=\w)['’]s\b", re.UNICODE)

_NUMBER_WORDS = {
    word: str(value)
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}

# Function words that carry no answer content. Dropped when measuring token
# overlap, so that "Germany, Switzerland" fully matches "Germany and Switzerland"
# and "Malindi" is half, not a third, of "City of Malindi". Pronouns, auxiliaries
# and the connectives that open an explanation ("because", "through") are here for
# the same reason; negations, quantifiers and words of time or place are not,
# because "before the war" and "after the war" are different answers.
_FUNCTION_WORDS = frozenset(
    "of in on at to for by with from and or as is was were be been "
    "are has have had it its they their he she his her this that these those which there "
    "because due through via".split()
)

# The adjective and the place name the same thing as an answer: "Britain" for a
# gold answer of "British". Mapped to one form before tokens are compared.
_DEMONYMS = {
    "british": "britain", "english": "england", "scottish": "scotland", "irish": "ireland",
    "welsh": "wales", "french": "france", "german": "germany", "italian": "italy",
    "spanish": "spain", "portuguese": "portugal", "dutch": "netherlands", "belgian": "belgium",
    "swiss": "switzerland", "austrian": "austria", "swedish": "sweden", "norwegian": "norway",
    "danish": "denmark", "finnish": "finland", "polish": "poland", "russian": "russia",
    "greek": "greece", "turkish": "turkey", "chinese": "china", "japanese": "japan",
    "korean": "korea", "indian": "india", "egyptian": "egypt", "american": "america",
    "canadian": "canada", "mexican": "mexico", "brazilian": "brazil", "australian": "australia",
    "african": "africa", "european": "europe", "asian": "asia", "kenyan": "kenya",
    "israeli": "israel", "iranian": "iran", "iraqi": "iraq", "syrian": "syria",
    "hungarian": "hungary", "ukrainian": "ukraine", "vietnamese": "vietnam",
}


def _strip_punctuation(text: str) -> str:
    """Drop every Unicode punctuation and symbol character; a dash becomes a space.

    ASCII-only stripping leaves typographic characters in place, so a gold answer
    of "AD 0–1250" (en dash) never matches a model that typed "AD 0-1250" -- the
    answer is right and the grader says otherwise.

    Dashes are the one mark that separates words. Deleting them fuses
    "1.6-million-year-old" into a single token that shares nothing with
    "1.6 million years", so they are replaced by a space instead.
    """
    out = []
    for ch in text:
        category = unicodedata.category(ch)
        if category == "Pd":
            out.append(" ")
        elif not category.startswith(("P", "S")):
            out.append(ch)
    return "".join(out)


def normalize_answer(text: str) -> str:
    """Lowercase; strip possessives, punctuation and articles; unify number words.

    "five" and "5" are the same answer, and so are "the endosymbiont's membrane"
    and "endosymbiont membrane". Both sides of every comparison go through this,
    so the mapping only has to be consistent, not linguistically complete.
    """
    lowered = unicodedata.normalize("NFKC", text).lower()
    lowered = _POSSESSIVE.sub("", lowered)
    no_punct = _strip_punctuation(lowered)
    no_articles = _ARTICLES.sub(" ", no_punct)
    tokens = [_NUMBER_WORDS.get(t, t) for t in no_articles.split()]
    return " ".join(tokens)


def content_tokens(text: str) -> list[str]:
    """Normalised tokens with function words removed, for overlap scoring.

    Falls back to every token when nothing else is left, so an answer made only of
    function words is still comparable rather than empty.
    """
    tokens = normalize_answer(text).split()
    content = [t for t in tokens if t not in _FUNCTION_WORDS]
    return content or tokens


# --- Porter (1980) stemmer ---------------------------------------------------
# The standard algorithm, written out so grading needs no extra dependency. Used
# only to compare tokens: "Economists" against "Economist", "electricity" against
# "electric". Nothing is ever displayed in stemmed form.

_VOWELS = "aeiou"
_STEP2 = (
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"), ("izer", "ize"),
    ("abli", "able"), ("alli", "al"), ("entli", "ent"), ("eli", "e"), ("ousli", "ous"),
    ("ization", "ize"), ("ation", "ate"), ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
    ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
)
_STEP3 = (
    ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"), ("ical", "ic"),
    ("ful", ""), ("ness", ""),
)
# longest first, so "ement" is tried before "ment" and "ment" before "ent"
_STEP4 = tuple(sorted(
    "al ance ence er ic able ible ant ement ment ent ion ou ism ate iti ous ive ize".split(),
    key=len, reverse=True,
))
_REPEATS = re.compile(r"(.)\1+")


def _is_consonant(word: str, i: int) -> bool:
    ch = word[i]
    if ch in _VOWELS:
        return False
    if ch == "y":
        return i == 0 or not _is_consonant(word, i - 1)
    return True


def _measure(part: str) -> int:
    """Porter's m: the number of vowel-consonant sequences in a stem."""
    shape = "".join("c" if _is_consonant(part, i) else "v" for i in range(len(part)))
    return _REPEATS.sub(r"\1", shape).count("vc")


def _has_vowel(part: str) -> bool:
    return any(not _is_consonant(part, i) for i in range(len(part)))


def _ends_double_consonant(word: str) -> bool:
    return len(word) >= 2 and word[-1] == word[-2] and _is_consonant(word, len(word) - 1)


def _ends_cvc(word: str) -> bool:
    n = len(word)
    return (
        n >= 3
        and _is_consonant(word, n - 3)
        and not _is_consonant(word, n - 2)
        and _is_consonant(word, n - 1)
        and word[-1] not in "wxy"
    )


def stem(word: str) -> str:
    """Porter stem of one lowercase word; numbers and non-ASCII words pass through."""
    if len(word) <= 2 or not (word.isascii() and word.isalpha()):
        return word
    w = word
    # 1a: plurals
    if w.endswith("sses") or w.endswith("ies"):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    # 1b: -ed, -ing
    stripped = False
    if w.endswith("eed"):
        if _measure(w[:-3]) > 0:
            w = w[:-1]
    elif w.endswith("ed") and _has_vowel(w[:-2]):
        w, stripped = w[:-2], True
    elif w.endswith("ing") and _has_vowel(w[:-3]):
        w, stripped = w[:-3], True
    if stripped:
        if w.endswith(("at", "bl", "iz")):
            w += "e"
        elif _ends_double_consonant(w) and w[-1] not in "lsz":
            w = w[:-1]
        elif _measure(w) == 1 and _ends_cvc(w):
            w += "e"
    # 1c: terminal y
    if w.endswith("y") and _has_vowel(w[:-1]):
        w = w[:-1] + "i"
    # 2, 3: derivational suffixes, at most one each
    for table in (_STEP2, _STEP3):
        for suffix, replacement in table:
            if w.endswith(suffix):
                if _measure(w[: -len(suffix)]) > 0:
                    w = w[: -len(suffix)] + replacement
                break
    # 4: residual suffixes on long stems
    for suffix in _STEP4:
        if w.endswith(suffix):
            base = w[: -len(suffix)]
            if _measure(base) > 1 and (suffix != "ion" or base.endswith(("s", "t"))):
                w = base
            break
    # 5: tidy up
    if w.endswith("e"):
        base = w[:-1]
        if _measure(base) > 1 or (_measure(base) == 1 and not _ends_cvc(base)):
            w = base
    if _measure(w) > 1 and _ends_double_consonant(w) and w.endswith("l"):
        w = w[:-1]
    return w


def match_tokens(text: str) -> list[str]:
    """Content tokens reduced to the form two right answers share.

    Stems inflection away and maps a nationality adjective to its country, so that
    a plural, a tense or "British" for "Britain" does not turn a correct answer
    into a wrong one. For overlap scoring only: wording agreement between samples
    is still measured on the unstemmed text, where a change of wording is signal.
    """
    return [stem(_DEMONYMS.get(token, token)) for token in content_tokens(text)]


_PREAMBLE = re.compile(r"^\s*(the\s+)?(answer|a)\s*(is|:)\s*", re.IGNORECASE)
_CONTROL_TOKEN = re.compile(r"<\|[^<>|\s]{1,40}\|>|</?tool_call>|</?tool_response>")

# A sentence boundary is a period after at least three lowercase letters or digits,
# followed by whitespace. Requiring that run is what keeps initials and
# abbreviations intact: without it "G. H. Hardy" is cut to "G" and "John D.
# Rockefeller" to "John D", and both are then graded as wrong answers.
_SENTENCE_END = re.compile(r"(?<=[a-z0-9]{3})\.\s+")


def extract_short_answer(text: str, max_words: int = SAMPLE_MAX_WORDS) -> str:
    """Pull a short answer out of a chatty completion.

    Small instruction-tuned models ignore "answer in one word" a meaningful
    fraction of the time. Left raw, that hurts two things at once: exact-match
    grading marks correct answers wrong, and the entailment judge gets long
    premises whose extra clauses swamp the part that carries the meaning. Both
    would be charged to the uncertainty score rather than to the formatting.
    """
    # Sampling from the untruncated distribution occasionally emits a chat-control
    # token as text ("...submit<tool_call>"). Whatever follows one is not answer.
    first = _CONTROL_TOKEN.split(text, maxsplit=1)[0]
    first = first.strip().split("\n", 1)[0].strip()
    first = _PREAMBLE.sub("", first)
    first = _SENTENCE_END.split(first, maxsplit=1)[0].strip()
    if first.endswith(".") and not re.search(r"\b[A-Za-z]\.$", first):
        first = first[:-1].rstrip()
    words = first.split()
    return " ".join(words[:max_words]) if len(words) > max_words else first
