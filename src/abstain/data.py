"""Evaluation sets.

Three conditions, chosen so that the comparisons are controlled rather than
merely available:

  squad_open    SQuAD question with its passage. The model can read the answer,
                so accuracy is high and the interesting question is how much
                coverage a strict risk target still costs.
  squad_closed  The same questions with the passage removed. Holding the question
                distribution fixed and varying only whether the model has access
                to the answer isolates "does this score track knowing" from "does
                this score track question difficulty" -- two different datasets
                would have confounded them.
  sciq          Science exam questions, a genuinely different domain. Used as the
                shifted deployment distribution for the drift experiments.

Each has a `_fresh` counterpart drawn from questions the first evaluation never
touched. Once a set of questions has been analysed and reported, anything tuned
afterwards has in effect been tuned on it; the fresh sets exist so that a later
improvement can be measured on questions nobody had looked at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "Example", "question_type", "load_squad", "load_sciq", "load_trivia", "load_examples", "looked_up",
    "load_trivia_wiki", "trivia_wiki_file", "TRIVIA_WIKI_FRESH",
    "SQUAD_SEEN", "SCIQ_TRAIN_SEEN", "SCIQ_TRAIN_SEEN_ROUND4", "SQUAD_TRAIN_SEEN", "EXPLANATION",
    "EXPLANATION_USED",
]

# Positions in the seed-0 shuffle of a split, counted after duplicates are dropped,
# that had already been through the model when the fresh sets were defined: the
# first evaluation set (0-3000) and the questions the prompt wording was chosen on
# (4000-4500) for SQuAD's validation split, and the scorers' training questions
# (0-1500) for SciQ's training split.
SQUAD_SEEN = ((0, 3000), (4000, 4500))
SCIQ_TRAIN_SEEN = ((0, 1500),)

# A later round drew two more sets, for the two settings where the first fresh test
# ran out of data rather than out of method. By then the first fresh test had used
# SciQ's training shuffle up to position 4504 (its no-passage science questions),
# and the scorers' training questions had used SQuAD's training shuffle up to 2000.
SCIQ_TRAIN_SEEN_ROUND4 = ((0, 4505),)
SQUAD_TRAIN_SEEN = ((0, 2000),)
# The question types one shared threshold served worst, grouped before that round.
EXPLANATION = ("why", "how", "other")
# The other question types: the explanation sets took none of them, so past the scorers'
# positions SQuAD's training split still holds tens of thousands no model run has seen.
FACTOID = ("who", "whom", "whose", "what", "which", "when", "where", "how_many", "how_much", "how_long")
# How many of them that round used, counted from the start of the training shuffle
# past the scorers' positions. The round after it takes the ones that follow.
EXPLANATION_USED = 3000


@dataclass
class Example:
    qid: str
    question: str
    gold: list[str]
    context: str = ""
    dataset: str = ""
    group: str = ""
    meta: dict = field(default_factory=dict)


_WH = re.compile(
    r"\b(who|whom|whose|what|which|when|where|why|how many|how much|how long|how)\b",
    re.IGNORECASE,
)


def question_type(question: str) -> str:
    """Coarse question class, used as the group for group-conditional calibration.

    A label-free partition available at inference time, which is the constraint
    that matters: a group you can only compute after seeing the right answer is
    useless for deciding whether to answer.
    """
    match = _WH.search(question)
    return match.group(1).lower().replace(" ", "_") if match else "other"


def _normalized(question: str) -> str:
    return " ".join(question.lower().split())


def _dedupe_questions(rows, key="question"):
    """SQuAD asks several questions per passage and repeats near-identical ones.

    Left in, duplicates break the exchangeability that calibration assumes -- the
    same question landing in both the calibration and test split makes the
    threshold look better than it is.
    """
    seen: set[str] = set()
    for row in rows:
        normalized = _normalized(row[key])
        if normalized in seen:
            continue
        seen.add(normalized)
        yield row


def _excluded(position: int, ranges) -> bool:
    return any(start <= position < stop for start, stop in ranges)


def load_squad(
    n: int,
    *,
    with_context: bool,
    split: str = "validation",
    seed: int = 0,
    exclude=(),
    groups=None,
    name: str | None = None,
) -> list[Example]:
    """The first `n` usable questions of the shuffled split.

    `exclude` is a list of half-open position ranges to pass over, which is how a
    set is drawn that shares no question with an earlier one. `groups` keeps only
    questions of those types; positions are counted before that filter, so an
    excluded range means the same questions whatever the filter.
    """
    from datasets import load_dataset

    raw = load_dataset("rajpurkar/squad", split=split).shuffle(seed=seed)
    if name is None:
        name = "squad_open" if with_context else "squad_closed"
        if split != "validation":
            name = f"{name}_{split}"
    out: list[Example] = []
    position = -1
    for row in _dedupe_questions(raw):
        if len(out) >= n:
            break
        golds = list(dict.fromkeys(row["answers"]["text"]))
        if not golds:
            continue
        position += 1
        if _excluded(position, exclude):
            continue
        if groups is not None and question_type(row["question"]) not in groups:
            continue
        out.append(
            Example(
                qid=f"{name}:{row['id']}",
                question=row["question"],
                gold=golds,
                context=row["context"] if with_context else "",
                dataset=name,
                group=question_type(row["question"]),
                meta={"title": row["title"]},
            )
        )
    return out


def load_sciq(
    n: int,
    *,
    with_context: bool = False,
    split: str = "validation",
    seed: int = 0,
    exclude=(),
    avoid=frozenset(),
    name: str | None = None,
) -> list[Example]:
    """The first `n` usable questions of the shuffled split; `exclude` as in `load_squad`.

    Here a position is the question's place in the shuffle, which is also the number
    in its id, so an excluded range means the same questions with or without passages.
    `avoid` is a set of question texts (as `_normalized` writes them) to pass over:
    SciQ repeats a few questions across its splits.
    """
    from datasets import load_dataset

    raw = load_dataset("allenai/sciq", split=split).shuffle(seed=seed)
    if name is None:
        name = ("sciq_open" if with_context else "sciq") + ("" if split == "validation" else f"_{split}")
    out: list[Example] = []
    for i, row in enumerate(_dedupe_questions(raw)):
        if len(out) >= n:
            break
        if _excluded(i, exclude) or _normalized(row["question"]) in avoid:
            continue
        answer = row["correct_answer"].strip()
        support = row["support"].strip()
        # about one SciQ question in ten ships without its supporting paragraph
        if not answer or (with_context and not support):
            continue
        out.append(
            Example(
                qid=f"{'sciq_open' if with_context else 'sciq'}:{split}:{i}",
                question=row["question"],
                gold=[answer],
                context=support if with_context else "",
                dataset=name,
                group=question_type(row["question"]),
            )
        )
    return out


# The one TriviaQA question that was printed, to check the download, before the
# rules for that set were written. It is kept out of every set drawn from it.
TRIVIA_SEEN = frozenset({"tc_1"})


def load_trivia(n: int, *, split: str = "validation", seed: int = 0, name: str | None = None) -> list[Example]:
    """The first `n` usable questions of the shuffled split of TriviaQA, without documents.

    General knowledge on every subject, to be answered from memory. Each question
    comes with the answer and a list of other accepted ways of writing it; all of
    them are passed to the grader, the answer itself first.
    """
    from datasets import load_dataset

    raw = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split=split).shuffle(seed=seed)
    name = name or ("trivia" if split == "validation" else f"trivia_{split}")
    out: list[Example] = []
    for row in _dedupe_questions(raw):
        if len(out) >= n:
            break
        if row["question_id"] in TRIVIA_SEEN:
            continue
        answer = row["answer"]
        golds = [g.strip() for g in [answer.get("value") or "", *(answer.get("aliases") or [])] if g and g.strip()]
        golds = list(dict.fromkeys(golds))
        if not golds:
            continue
        out.append(
            Example(
                qid=f"trivia:{split}:{row['question_id']}",
                question=row["question"],
                gold=golds,
                dataset=name,
                group=question_type(row["question"]),
            )
        )
    return out


# The part of TriviaQA that comes with something to look answers up in: the
# validation questions whose evidence is Wikipedia pages, in one file with the pages.
TRIVIA_WIKI_FILE = "rc.wikipedia/validation-00000-of-00001.parquet"
# How many of them, from the start of the shuffle, are the evaluation questions.
# The scorer-training questions are the ones that follow.
TRIVIA_WIKI_FRESH = 2500
# How many quiz questions round 5 asked from memory (`trivia_fresh`).
TRIVIA_FRESH_SIZE = 2500


def trivia_wiki_file() -> str:
    """Where that file is on this machine. Fetched once (235 MB); read from the cache after that."""
    from huggingface_hub import hf_hub_download

    where = {"repo_id": "mandarjoshi/trivia_qa", "repo_type": "dataset", "filename": TRIVIA_WIKI_FILE}
    try:
        return hf_hub_download(**where, local_files_only=True)
    except Exception:
        return hf_hub_download(**where)


def _trivia_golds(row: dict) -> list[str]:
    """The answer first, then every other accepted way of writing it."""
    answer = row["answer"]
    golds = [g.strip() for g in [answer.get("value") or "", *(answer.get("aliases") or [])] if g and g.strip()]
    return list(dict.fromkeys(golds))


def _trivia_wiki_rows(seed: int) -> list[dict]:
    """Those questions in one fixed shuffle, each with the titles of its own pages.

    Duplicates, the one question printed in round 4 and questions without an
    answer are dropped. The pages themselves are not read here.
    """
    import random

    import pyarrow.parquet as pq

    # only the titles of the pages: the pages themselves are most of the file
    table = pq.read_table(trivia_wiki_file(), columns=["question", "question_id", "answer", "entity_pages.title"])
    rows = sorted(table.to_pylist(), key=lambda row: row["question_id"])
    random.Random(seed).shuffle(rows)

    def titles(row: dict) -> list[str]:
        # one nested field comes back under its own name or inside its parent, by pyarrow version
        return list(row["entity_pages"]["title"] if "entity_pages" in row else row["title"])

    return [
        {"question_id": row["question_id"], "question": row["question"], "answer": row["answer"], "pages": titles(row)}
        for row in _dedupe_questions(rows)
        if row["question_id"] not in TRIVIA_SEEN and _trivia_golds(row)
    ]


def load_trivia_wiki(n: int, *, start: int = 0, seed: int = 0, name: str = "trivia_wiki_fresh") -> list[Example]:
    """`n` of those questions from position `start` of the shuffle, to be answered from memory."""
    return [
        Example(
            qid=f"trivia:validation:{row['question_id']}", question=row["question"], gold=_trivia_golds(row),
            dataset=name, group=question_type(row["question"]),
        )
        for row in _trivia_wiki_rows(seed)[start:start + n]
    ]


def _trivia_looked_up(n: int, *, start: int, seed: int, name: str, paragraphs=None) -> list[Example]:
    """The same questions, each with what a keyword lookup over those pages returns for it.

    These questions were not written from the passages, so there is no paragraph
    of their own to find. What is kept for the analysis, and read by nothing that
    decides whether to answer: whether the best passage is from one of the
    question's own pages (`hit`), and whether the text handed to the model
    contains an accepted answer word for word (`has_answer`).
    """
    if paragraphs is None:
        from abstain.retrieval import trivia_paragraphs

        paragraphs = trivia_paragraphs()
    out = []
    for row in _trivia_wiki_rows(seed)[start:start + n]:
        golds = _trivia_golds(row)
        found = paragraphs.find(row["question"])
        lookup = {
            **found.as_meta(), "hit": found.title in row["pages"],
            "has_answer": any(g.lower() in found.passage.lower() for g in golds),
        }
        out.append(Example(
            qid=f"trivia_lookup:validation:{row['question_id']}", question=row["question"], gold=golds,
            context=found.passage, dataset=name, group=question_type(row["question"]), meta={"lookup": lookup},
        ))
    return out


# Where each Wikipedia-looked-up set's lookups were kept (`<prefix>_candidates.npz`, `<prefix>_orders.npz`):
# round 8 searched its three training sets together, round 10 searches each of its own sets.
ENWIKI_LOOKUPS = {
    "squad_enwiki_train": "artifacts/round8/wikipedia",
    "sciq_enwiki_train": "artifacts/round8/wikipedia",
    "trivia_enwiki_train": "artifacts/round8/wikipedia",
    "nq_enwiki_train": "artifacts/round10/nq_enwiki_train",
    "nq_enwiki_fresh": "artifacts/round10/nq_enwiki_fresh",
    "trivia_enwiki_fresh": "artifacts/round10/trivia_enwiki_fresh",
}
NQ_FILES = "data/nq_open/nq_open/{split}-00000-of-00001.parquet"


def _enwiki_lookup(name: str, join: int):
    """The English Wikipedia library, searched by keyword and meaning together (round 8, part D's
    choice), the set's lookups read back from where they were kept."""
    from abstain import wikipedia
    from abstain.search import BothLookup

    library = wikipedia.library(join=join)
    prefix = ENWIKI_LOOKUPS[name]
    return wikipedia.StoredLookups(library, f"{prefix}_candidates.npz", orders_file=f"{prefix}_orders.npz",
                                   searcher=BothLookup(library))


def _trivia_join() -> int:
    from abstain.retrieval import TRIVIA_JOIN

    return TRIVIA_JOIN


def _nq_rows(split: str, n: int, seed: int, name: str):
    """Natural Questions (open), questions people typed into a search engine, in one fixed shuffle.

    Training questions that also appear among the validation questions are passed over, so the
    evaluation shares no question with what the score learned from.
    """
    import random

    import pyarrow.parquet as pq

    rows = pq.read_table(NQ_FILES.format(split=split)).to_pylist()
    for i, row in enumerate(rows):
        row["index"] = i
    random.Random(seed).shuffle(rows)
    avoid = set()
    if split == "train":
        avoid = {_normalized(q) for q in pq.read_table(NQ_FILES.format(split="validation")).column("question").to_pylist()}
    out = []
    for row in _dedupe_questions(rows):
        if _normalized(row["question"]) in avoid:
            continue
        golds = list(dict.fromkeys(a for a in row["answer"] if a.strip()))
        if golds:
            out.append((f"{name}:{split}:{row['index']}", row["question"], golds, question_type(row["question"]), None))
        if len(out) >= n:
            break
    return out


def enwiki_questions(name: str, n: int, seed: int = 0) -> list[tuple]:
    """The questions of a set answered from Wikipedia: (qid, question, golds, group, own titles or None)."""
    if name == "squad_enwiki_train":
        return [(f"squad_enwiki_train:{e.qid.split(':', 1)[1]}", e.question, e.gold, e.group, {e.meta["title"]})
                for e in load_squad(n, with_context=True, split="train", seed=seed, name="squad_lookup_train")]
    if name == "sciq_enwiki_train":
        return [(f"sciq_enwiki:{e.qid.split(':', 1)[1]}", e.question, e.gold, e.group, None)
                for e in load_sciq(n, split="train", seed=seed)]
    if name in ("trivia_enwiki_train", "trivia_enwiki_fresh"):
        rows = _trivia_wiki_rows(seed)
        if name == "trivia_enwiki_train":  # round 8's: the 1,000 after round 6's fresh set
            rows = rows[TRIVIA_WIKI_FRESH:TRIVIA_WIKI_FRESH + n]
        else:
            # Round 10's: the ones after those, less every question round 5 asked from memory
            # (`trivia_fresh`, drawn from the same validation split): none has met the model.
            asked = {_normalized(e.question) for e in load_trivia(TRIVIA_FRESH_SIZE, split="validation", seed=seed)}
            rows = [r for r in rows[TRIVIA_WIKI_FRESH + 1000:] if _normalized(r["question"]) not in asked][:n]
        return [(f"trivia_enwiki:validation:{row['question_id']}", row["question"], _trivia_golds(row),
                 question_type(row["question"]), set(row["pages"])) for row in rows]
    if name == "nq_enwiki_train":
        return _nq_rows("train", n, seed, "nq")
    if name == "nq_enwiki_fresh":
        return _nq_rows("validation", n, seed, "nq")
    raise ValueError(f"{name} is not a set answered from Wikipedia")


def _enwiki_looked_up(rows, name: str, join: int) -> list[Example]:
    """Questions with the passage a lookup over all of English Wikipedia returns.

    `rows` are (qid, question, golds, group, own article titles or None). A library nobody
    prepared for these questions holds no paragraph of theirs, so what is kept for the
    analysis (read by nothing that decides) is whether the best passage is from the
    question's own article or pages (`hit`, None where there are none: SciQ) and whether
    the text handed to the model contains an accepted answer word for word (`has_answer`).
    """
    lookup = _enwiki_lookup(name, join)
    out = []
    for i, (qid, question, golds, group, own) in enumerate(rows):
        found = lookup.find(question)
        if i < 3:  # read back must be what a search gives
            again = lookup.searcher.find(question)
            if (again.passage, again.title, again.index) != (found.passage, found.title, found.index):
                raise RuntimeError(f"{name}: the stored lookup of {question!r} is not what a search returns")
        hit = None if own is None else found.title.casefold() in {t.replace("_", " ").casefold() for t in own}
        meta = {**found.as_meta(), "hit": hit,
                "has_answer": any(g.lower() in found.passage.lower() for g in golds)}
        out.append(Example(qid=qid, question=question, gold=golds, context=found.passage,
                           dataset=name, group=group, meta={"lookup": meta}))
    print(f"{name}: {lookup.stored} lookups read back, {lookup.live} searched", flush=True)
    return out


def _sciq_seen(seed: int) -> frozenset[str]:
    """Every SciQ question text that was evaluated or fitted on before the fresh sets."""
    from datasets import load_dataset

    seen = {_normalized(q) for q in load_dataset("allenai/sciq", split="validation")["question"]}
    train = load_dataset("allenai/sciq", split="train").shuffle(seed=seed)
    for i, row in enumerate(_dedupe_questions(train)):
        if not _excluded(i, SCIQ_TRAIN_SEEN):
            break
        seen.add(_normalized(row["question"]))
    return frozenset(seen)


def _sciq_seen_round4(seed: int) -> frozenset[str]:
    """Every SciQ question text any earlier set could have used: both small splits
    whole, and the training shuffle up to where the first fresh test stopped."""
    from datasets import load_dataset

    seen = set()
    for split in ("validation", "test"):
        seen |= {_normalized(q) for q in load_dataset("allenai/sciq", split=split)["question"]}
    train = load_dataset("allenai/sciq", split="train").shuffle(seed=seed)
    for i, row in enumerate(_dedupe_questions(train)):
        if not _excluded(i, SCIQ_TRAIN_SEEN_ROUND4):
            break
        seen.add(_normalized(row["question"]))
    return frozenset(seen)


def _sciq_fresh(n: int, seed: int) -> list[Example]:
    """SciQ's untouched test split, then training-split questions nothing was fitted on."""
    seen = _sciq_seen(seed)
    out = load_sciq(n, split="test", seed=seed, avoid=seen, name="sciq_fresh")
    if len(out) < n:
        seen = seen | {_normalized(e.question) for e in out}
        out += load_sciq(
            n - len(out), split="train", seed=seed,
            exclude=SCIQ_TRAIN_SEEN, avoid=seen, name="sciq_fresh",
        )
    return out


def looked_up(examples: list[Example], paragraphs=None) -> list[Example]:
    """The same questions, each with the paragraph a keyword lookup returns for it.

    The paragraph the question was written about is forgotten, except for one bit
    kept for the analysis: whether the lookup found it (`meta["lookup"]["hit"]`),
    and beside it whether the paragraph that came back contains a reference answer
    word for word (`has_answer`). Nothing that decides whether to answer may read
    either; what it may read is how clearly the paragraph won (`score`,
    `runner_up`, `terms`).
    """
    if paragraphs is None:
        from abstain.retrieval import squad_paragraphs

        paragraphs = squad_paragraphs()
    out = []
    for example in examples:
        found = paragraphs.find(example.question)
        lookup = {
            **found.as_meta(), "hit": found.passage == example.context,
            "has_answer": any(g.lower() in found.passage.lower() for g in example.gold),
        }
        out.append(Example(
            qid=example.qid, question=example.question, gold=example.gold, context=found.passage,
            dataset=example.dataset, group=example.group, meta={**example.meta, "lookup": lookup},
        ))
    return out


# How many questions `sciq_fresh` was generated with: its training-split part, the
# science questions round 4's mixed set answered from memory, is defined by it.
SCIQ_FRESH_SIZE = 4000


def _sciq_supports(split: str, seed: int) -> dict[int, str]:
    """Each question's own supporting paragraph ("" for the one in ten without), by its place in the shuffle."""
    from datasets import load_dataset

    raw = load_dataset("allenai/sciq", split=split).shuffle(seed=seed)
    return {i: row["support"].strip() for i, row in enumerate(_dedupe_questions(raw))}


def _sciq_looked_up(examples: list[Example], seed: int, name: str) -> list[Example]:
    """Science questions that were asked from memory, each with the paragraph a lookup returns.

    Each is first handed the paragraph it was written from, where it has one, so
    that `looked_up` can record whether the lookup found it. A question without
    one gets the best paragraph like any other, and its lookup counts as wrong.
    """
    from abstain.retrieval import sciq_paragraphs

    own: dict[str, dict[int, str]] = {}
    with_own = []
    for example in examples:
        _, split, position = example.qid.split(":")
        if split not in own:
            own[split] = _sciq_supports(split, seed)
        with_own.append(Example(
            qid=f"sciq_lookup:{split}:{position}", question=example.question, gold=example.gold,
            context=own[split][int(position)], dataset=name, group=example.group, meta=dict(example.meta),
        ))
    return looked_up(with_own, sciq_paragraphs())


def load_examples(name: str, n: int, *, seed: int = 0) -> list[Example]:
    loaders = {
        "squad_open": lambda: load_squad(n, with_context=True, seed=seed),
        "squad_closed": lambda: load_squad(n, with_context=False, seed=seed),
        "sciq": lambda: load_sciq(n, seed=seed),
        # Questions the evaluation never sees, for fitting scorers that learn. The
        # training splits are separate documents as well as separate questions.
        "squad_open_train": lambda: load_squad(n, with_context=True, split="train", seed=seed),
        "sciq_train": lambda: load_sciq(n, split="train", seed=seed),
        "sciq_open": lambda: load_sciq(n, with_context=True, seed=seed),
        "sciq_open_train": lambda: load_sciq(n, with_context=True, split="train", seed=seed),
        # Questions that had never been through the model when these were defined.
        "squad_open_fresh": lambda: load_squad(
            n, with_context=True, seed=seed, exclude=SQUAD_SEEN, name="squad_open_fresh"
        ),
        "squad_closed_fresh": lambda: load_squad(
            n, with_context=False, seed=seed, exclude=SQUAD_SEEN, name="squad_closed_fresh"
        ),
        "squad_closed_train": lambda: load_squad(n, with_context=False, split="train", seed=seed),
        "sciq_fresh": lambda: _sciq_fresh(n, seed),
        "sciq_open_fresh": lambda: load_sciq(
            n, with_context=True, split="test", seed=seed,
            avoid=_sciq_seen(seed), name="sciq_open_fresh",
        ),
        # A later round, for the two settings that were short of data.
        "sciq_open_fresh2": lambda: load_sciq(
            n, with_context=True, split="train", seed=seed,
            exclude=SCIQ_TRAIN_SEEN_ROUND4, avoid=_sciq_seen_round4(seed), name="sciq_open_fresh2",
        ),
        "squad_explain_fresh": lambda: load_squad(
            n, with_context=True, split="train", seed=seed,
            exclude=SQUAD_TRAIN_SEEN, groups=EXPLANATION, name="squad_explain_fresh",
        ),
        # The explanation questions after the ones above: the same draw, continued, so
        # the two sets cannot share a question.
        "squad_explain_fresh2": lambda: load_squad(
            EXPLANATION_USED + n, with_context=True, split="train", seed=seed,
            exclude=SQUAD_TRAIN_SEEN, groups=EXPLANATION, name="squad_explain_fresh2",
        )[EXPLANATION_USED:],
        # Round 5: no passage is handed over; one is looked up. The fresh set is the
        # passage-removed questions over again (the same 2,000 as squad_closed_fresh),
        # the training set the first scorer-training questions.
        "squad_lookup_train": lambda: looked_up(load_squad(
            n, with_context=True, split="train", seed=seed, name="squad_lookup_train",
        )),
        "squad_lookup_fresh": lambda: looked_up(load_squad(
            n, with_context=True, seed=seed, exclude=SQUAD_SEEN, name="squad_lookup_fresh",
        )),
        # The same for science: SciQ's own paragraphs are the corpus. The fresh set is
        # the science questions round 4's mixed set answered from memory.
        "sciq_lookup_train": lambda: _sciq_looked_up(
            load_sciq(n, split="train", seed=seed), seed, "sciq_lookup_train"
        ),
        "sciq_lookup_fresh": lambda: _sciq_looked_up(
            [e for e in _sciq_fresh(SCIQ_FRESH_SIZE, seed) if e.qid.startswith("sciq:train:")][:n],
            seed, "sciq_lookup_fresh",
        ),
        # General knowledge from memory: until these, that had only been tested on science.
        "trivia_train": lambda: load_trivia(n, split="train", seed=seed, name="trivia_train"),
        "trivia_fresh": lambda: load_trivia(n, split="validation", seed=seed, name="trivia_fresh"),
        # Round 6: the quiz questions that come with Wikipedia pages. From memory first
        # (the "before"), then the same questions with a passage looked up in those
        # pages, and the questions after them for the looked-up score to learn from.
        "trivia_wiki_fresh": lambda: load_trivia_wiki(n, seed=seed, name="trivia_wiki_fresh"),
        "trivia_lookup_fresh": lambda: _trivia_looked_up(n, start=0, seed=seed, name="trivia_lookup_fresh"),
        "trivia_lookup_train": lambda: _trivia_looked_up(
            n, start=TRIVIA_WIKI_FRESH, seed=seed, name="trivia_lookup_train"
        ),
        # Round 8: the same three training sets, the passage looked up in all of English
        # Wikipedia (snapshot 20231101) instead of a library built for the questions.
        "squad_enwiki_train": lambda: _enwiki_looked_up(enwiki_questions(name, n, seed), name, 1),
        "sciq_enwiki_train": lambda: _enwiki_looked_up(enwiki_questions(name, n, seed), name, 1),
        "trivia_enwiki_train": lambda: _enwiki_looked_up(enwiki_questions(name, n, seed), name, _trivia_join()),
        # Round 10 (week 4), the proof: SQuAD questions never seen, with their passage given.
        "squad_open_fresh3": lambda: load_squad(
            n, with_context=True, split="train", seed=seed,
            exclude=SQUAD_TRAIN_SEEN, groups=FACTOID, name="squad_open_fresh3",
        ),
        # Round 10 (week 4), the proof: questions never seen, looked up in Wikipedia. Natural
        # Questions had never been through the model; the quiz questions are the ones left.
        "nq_enwiki_train": lambda: _enwiki_looked_up(enwiki_questions(name, n, seed), name, _trivia_join()),
        "nq_enwiki_fresh": lambda: _enwiki_looked_up(enwiki_questions(name, n, seed), name, _trivia_join()),
        "trivia_enwiki_fresh": lambda: _enwiki_looked_up(enwiki_questions(name, n, seed), name, _trivia_join()),
    }
    if name not in loaders:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(loaders)}")
    return loaders[name]()
