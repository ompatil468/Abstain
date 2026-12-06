"""Turning examples into graded records: the one expensive pass.

Generating k samples per question dominates the cost of everything here, so it
happens exactly once, streams to disk as it goes, and can be resumed. Scoring,
calibration and plotting all replay from the store, which means a scorer can be
rewritten and re-evaluated in seconds against generations that took an hour.
"""

from __future__ import annotations

import time
import zlib
from dataclasses import dataclass, replace

from abstain.data import Example
from abstain.eval.correctness import ShortAnswerGrader
from abstain.records import QueryRecord, RecordStore, _encode_vector
from abstain.thermal import ThermalGuard, gpu_stats

__all__ = [
    "VERBALIZED_SYSTEM", "CHECK_SYSTEM", "GenerationStats", "build_records", "check_request",
    "cheap_records", "complete_records",
]

# Asks for one number about an answer the model has already produced, rather than
# an answer and a rating together. A 1.5B model cannot hold a two-field output
# format -- it returns the answer again, or an unrelated number -- and scoring that
# confusion as "low confidence" would hand the comparison an unearned win. This is
# the P(True)-style elicitation the technique is supposed to get.
VERBALIZED_SYSTEM = (
    "You judge whether an answer is correct. Reply with a single integer from 0 to "
    "100 giving the percent chance the answer is correct. Output the number only."
)


def rating_request(question: str, answer: str, context: str = "") -> str:
    passage = f"Passage: {context.strip()}\n\n" if context.strip() else ""
    return (
        f"{passage}Question: {question.strip()}\n"
        f"Proposed answer: {answer.strip()}\n\n"
        "What is the percent chance the proposed answer is correct? Answer with one "
        "integer from 0 to 100."
    )


# The self-check: a yes/no question about an answer already given, read off the
# next-token distribution rather than generated. Same idea as the rating above, but
# the probability of "Yes" is a continuous number, where a written rating comes back
# as "100" for four answers in five.
CHECK_SYSTEM = "You check answers. Reply with one word: Yes or No."


def check_request(
    question: str, answer: str, context: str = "", alternatives: list[str] | None = None
) -> str:
    """Ask whether `answer` is right, optionally showing what else was sampled.

    Listing the other sampled answers gives the model the same evidence the
    agreement scores use: it is asked to judge its answer knowing which rivals it
    also produced.
    """
    passage = f"Passage: {context.strip()}\n\n" if context.strip() else ""
    others = ""
    if alternatives:
        distinct = list(dict.fromkeys(a.strip() for a in alternatives if a.strip()))[:6]
        if distinct:
            others = "Other answers considered: " + "; ".join(distinct) + "\n"
    return (
        f"{passage}Question: {question.strip()}\n{others}"
        f"Proposed answer: {answer.strip()}\n\n"
        "Is the proposed answer correct? Answer Yes or No."
    )


@dataclass
class GenerationStats:
    generated: int = 0
    skipped: int = 0
    failed: int = 0
    seconds: float = 0.0

    @property
    def rate(self) -> float:
        return self.generated / self.seconds if self.seconds > 0 else 0.0

    def summary(self) -> str:
        return (
            f"{self.generated} generated, {self.skipped} resumed, {self.failed} failed "
            f"in {self.seconds / 60:.1f} min ({self.rate:.2f} q/s)"
        )


def _question_seed(seed: int, qid: str) -> int:
    # Seeded from the question id, not its position in this run, so a resumed or
    # reordered run draws the same samples for a question.
    return seed + zlib.crc32(qid.encode("utf-8"))


def _records_one_by_one(examples, backend, *, k, temperature, with_verbalized, with_hidden_state, seed):
    """The portable path: one question at a time through `greedy` and `generate`."""
    records = []
    for example in examples:
        prompt = backend.build_prompt(example.question, example.context)
        greedy = backend.greedy(prompt, with_hidden_state=with_hidden_state)
        samples = backend.generate(
            prompt, n=k, temperature=temperature, seed=_question_seed(seed, example.qid)
        )
        meta = dict(example.meta)
        if with_verbalized:
            vp = backend.build_raw_prompt(
                rating_request(example.question, greedy.text, example.context),
                system=VERBALIZED_SYSTEM,
            )
            meta["verbalized"] = backend.generate(
                vp, n=1, temperature=0.0, max_new_tokens=8, trim=False
            )[0].text
        records.append(_record(example, prompt, greedy, samples, meta))
    return records


def _records_batched(
    examples, backend, *, k, temperature, with_verbalized, with_hidden_state, with_self_check, seed
):
    """The fast path: every question in the window shares its forward passes."""
    prompts = [backend.build_prompt(e.question, e.context) for e in examples]
    answered = backend.answer_and_sample_many(
        prompts,
        n=k,
        temperature=temperature,
        seeds=[_question_seed(seed, e.qid) for e in examples],
        with_hidden_state=with_hidden_state,
    )
    metas = [dict(e.meta) for e in examples]
    if with_hidden_state:
        for meta in metas:
            meta["hidden_layers"] = list(backend.probe_layers)

    if with_self_check:
        plain = [
            backend.build_raw_prompt(check_request(e.question, g.text, e.context), system=CHECK_SYSTEM)
            for e, (g, _) in zip(examples, answered)
        ]
        informed = [
            backend.build_raw_prompt(
                check_request(e.question, g.text, e.context, [s.text for s in samples]),
                system=CHECK_SYSTEM,
            )
            for e, (g, samples) in zip(examples, answered)
        ]
        checks = backend.yes_no_many(plain + informed, with_hidden_state=with_hidden_state)
        n = len(examples)
        for i, meta in enumerate(metas):
            (yes_a, no_a, _), (yes_b, no_b, hidden) = checks[i], checks[n + i]
            meta["check"] = {
                "plain": [round(yes_a, 4), round(no_a, 4)],
                "informed": [round(yes_b, 4), round(no_b, 4)],
            }
            if hidden is not None:
                meta["check_hidden"] = _encode_vector(hidden)
                meta["check_layer"] = backend.check_layer

    if with_verbalized:
        ratings = backend.greedy_many(
            [
                backend.build_raw_prompt(
                    rating_request(e.question, g.text, e.context), system=VERBALIZED_SYSTEM
                )
                for e, (g, _) in zip(examples, answered)
            ],
            max_new_tokens=8,
            trim=False,
        )
        for meta, rating in zip(metas, ratings):
            meta["verbalized"] = rating.text

    return [
        _record(example, prompt, greedy, samples, meta)
        for example, prompt, (greedy, samples), meta in zip(examples, prompts, answered, metas)
    ]


def cheap_records(examples, backend, *, seed: int = 0) -> list[QueryRecord]:
    """What the cheap score reads, and nothing more: the answer, its activations, the plain check.

    The first half of `_records_batched`, for questions that may never need the rest:
    the same prompt, the greedy answer with its hidden state, and the self-check that
    does not list the samples. The records have no samples and no informed check;
    `complete_records` adds both to the ones the cheap score leaves undecided.
    """
    prompts = [backend.build_prompt(e.question, e.context) for e in examples]
    answered = backend.answer_and_sample_many(
        prompts, n=0, seeds=[_question_seed(seed, e.qid) for e in examples], with_hidden_state=True,
    )
    plain = backend.yes_no_many(
        [
            backend.build_raw_prompt(check_request(e.question, g.text, e.context), system=CHECK_SYSTEM)
            for e, (g, _) in zip(examples, answered)
        ],
        with_hidden_state=False,
    )
    records = []
    for example, prompt, (greedy, _), (yes, no, _) in zip(examples, prompts, answered, plain):
        meta = dict(example.meta)
        meta["hidden_layers"] = list(backend.probe_layers)
        meta["check"] = {"plain": [round(yes, 4), round(no, 4)]}
        records.append(_record(example, prompt, greedy, [], meta))
    return records


def complete_records(
    records: list[QueryRecord], contexts: list[str], backend, *, k: int = 10, temperature: float = 1.0,
    seed: int = 0,
) -> list[QueryRecord]:
    """The records `cheap_records` made, with the k samples and the informed check added.

    The samples come from each question's own seeded generator, consumed as in the
    joint loop, so a completed record matches one `_records_batched` would have made,
    up to the rounding of a differently shaped batch.
    """
    drawn = backend.sample_many(
        [r.prompt for r in records], n=k, temperature=temperature,
        seeds=[_question_seed(seed, r.qid) for r in records],
    )
    informed = backend.yes_no_many(
        [
            backend.build_raw_prompt(
                check_request(r.question, r.greedy.text, context, [s.text for s in samples]),
                system=CHECK_SYSTEM,
            )
            for r, context, samples in zip(records, contexts, drawn)
        ],
        with_hidden_state=True,
    )
    completed = []
    for record, samples, (yes, no, hidden) in zip(records, drawn, informed):
        meta = dict(record.meta)
        meta["check"] = {**record.meta["check"], "informed": [round(yes, 4), round(no, 4)]}
        if hidden is not None:
            meta["check_hidden"] = _encode_vector(hidden)
            meta["check_layer"] = backend.check_layer
        completed.append(replace(record, samples=samples, meta=meta))
    return completed


def _record(example, prompt, greedy, samples, meta) -> QueryRecord:
    return QueryRecord(
        qid=example.qid,
        question=example.question,
        prompt=prompt,
        gold=example.gold,
        greedy=greedy,
        samples=samples,
        dataset=example.dataset,
        group=example.group,
        meta=meta,
    )


def build_records(
    examples: list[Example],
    backend,
    store_path,
    *,
    k: int = 10,
    temperature: float = 1.0,
    with_verbalized: bool = True,
    with_hidden_state: bool = True,
    with_self_check: bool = True,
    grader: ShortAnswerGrader | None = None,
    resume: bool = True,
    log_every: int = 25,
    seed: int = 0,
    guard: "ThermalGuard | None" = None,
    window: int = 24,
    on_progress=None,
) -> GenerationStats:
    """Generate, grade and persist one record per example.

    Each question gets a greedy answer (what the system would actually return), k
    sampled answers (the distribution the uncertainty scores read), activations
    after the answer, a yes/no self-check and optionally a self-reported rating.
    A backend that can decode several questions together (`answer_and_sample_many`)
    is given a window of them at a time and packs them into as few forward passes
    as its memory allows; any other backend is driven one question at a time.

    Failures are counted and skipped rather than raised: on a laptop GPU an
    out-of-memory on one long passage should not discard an hour of completed
    work. A window that fails is retried question by question, so one bad question
    costs only itself.
    """
    grader = grader or ShortAnswerGrader()
    store = RecordStore(store_path)
    done = store.existing_qids() if resume else set()
    pending = [e for e in examples if e.qid not in done]
    batched = hasattr(backend, "answer_and_sample_many")
    if not batched:
        window = 1

    stats = GenerationStats(skipped=len(examples) - len(pending))
    started = time.time()
    print(
        f"building {len(pending)} records into {store_path} "
        f"({stats.skipped} already present, k={k}, T={temperature})",
        flush=True,
    )

    def make(chunk):
        if batched:
            return _records_batched(
                chunk, backend, k=k, temperature=temperature, with_verbalized=with_verbalized,
                with_hidden_state=with_hidden_state, with_self_check=with_self_check, seed=seed,
            )
        return _records_one_by_one(
            chunk, backend, k=k, temperature=temperature, with_verbalized=with_verbalized,
            with_hidden_state=with_hidden_state, seed=seed,
        )

    def attempt(chunk):
        """Records for the chunk, or None with the failure reported."""
        try:
            return make(chunk)
        except Exception as exc:  # noqa: BLE001 - one bad question must not end the run
            reason = str(exc).splitlines()[0][:160] if str(exc) else ""
            label = chunk[0].qid if len(chunk) == 1 else f"window of {len(chunk)}"
            print(f"  [fail] {label}: {type(exc).__name__}: {reason}", flush=True)
            return None

    processed, last_logged, window_start_t = 0, 0, started
    with store:
        for start in range(0, len(pending), window):
            chunk = pending[start : start + window]
            if guard is not None:
                guard.check()
            records = attempt(chunk)
            if records is None and len(chunk) > 1:
                # outside the handler, so the failed window's tensors are gone
                if hasattr(backend, "free_cache"):
                    backend.free_cache()
                records = []
                for example in chunk:
                    single = attempt([example])
                    if single is None:
                        stats.failed += 1
                    else:
                        records += single
            elif records is None:
                stats.failed += 1
                records = []
            for record in records:
                record.correct = grader.grade_record(record)
                store.append(record)
                stats.generated += 1
            processed += len(chunk)

            # Releasing the allocator's cache is a driver call, and on Windows those
            # are slow enough to show up in the profile, so it is done per window
            # rather than after every question.
            if hasattr(backend, "free_cache"):
                backend.free_cache()

            if processed - last_logged >= log_every or processed == len(pending):
                now_t = time.time()
                rate = processed / (now_t - started)
                # The cumulative rate hides a run that is slowing down, which is how
                # a memory spill first shows up. The recent-window rate is the one
                # to watch; the cumulative one is only for the ETA.
                recent = (processed - last_logged) / max(now_t - window_start_t, 1e-6)
                last_logged, window_start_t = processed, now_t
                eta = (len(pending) - processed) / recent / 60 if recent else 0
                temp = ""
                if guard is not None and guard.available:
                    now = gpu_stats()
                    if now:
                        temp = f"  {now['temperature_c']:.0f}C {now['power_w']:.0f}W"
                retries = getattr(backend, "oom_retries", 0)
                print(
                    f"  {processed}/{len(pending)}  now {recent:.2f} q/s (avg {rate:.2f})  "
                    f"eta {eta:.1f} min  failed {stats.failed}  oom-retries {retries}{temp}",
                    flush=True,
                )
                if on_progress is not None:
                    on_progress(
                        done=stats.skipped + processed, total=len(examples), rate=recent,
                        eta_min=eta, failed=stats.failed,
                    )

    stats.seconds = time.time() - started
    print(stats.summary(), flush=True)
    if guard is not None:
        print(guard.summary(), flush=True)
    return stats


__all__.append("rating_request")
