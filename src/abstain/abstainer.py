"""The wrapper: ask a question, get an answer or a refusal.

Everything else in this package exists to make this object's refusals mean
something. The calibration it carries is a certificate, and it is serialisable, so
the expensive part happens once offline and deployment just compares a number to a
threshold.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from abstain.conformal.drift import Tripwire
from abstain.conformal.selective import Calibration, calibrate
from abstain.data import Example
from abstain.records import QueryRecord
from abstain.scorers.base import Scorer

__all__ = ["Answer", "Abstainer", "LOOKED_UP"]

# What a certificate records under "passage" when its calibration questions had
# their passages looked up instead of handed over.
LOOKED_UP = "looked_up"


@dataclass
class Answer:
    status: Literal["answered", "refused"]
    text: str | None
    score: float
    threshold: float
    question: str
    samples: list[str]
    # refused because the tripwire had tripped, whatever this question's own score
    stopped: bool = False
    # what was looked up for this question, when it arrived without a passage
    lookup: object | None = None
    # decided on the cheap signals alone, without drawing the samples
    decided_early: bool = False

    @property
    def answered(self) -> bool:
        return self.status == "answered"

    def __str__(self) -> str:
        if self.answered:
            return f"{self.text}  [score {self.score:.3f} <= {self.threshold:.3f}]"
        if self.stopped:
            return "(refused: recent questions stopped looking like the calibration questions; recalibrate)"
        return f"(refused: score {self.score:.3f} > {self.threshold:.3f})"


def _model_id(name: object) -> str:
    """A model's own name, without the folder or hub organisation it was loaded from.

    The same weights are a local folder (`models/Qwen2.5-1.5B-Instruct`, with either
    kind of slash) on the machine that issued a certificate and a hub id
    (`Qwen/Qwen2.5-1.5B-Instruct`) on the one that uses it.
    """
    return str(name).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower()


class Abstainer:
    """A backend plus a scorer plus a certified threshold.

    The threshold is not a tuning knob. Setting it by hand, or copying one from
    another dataset, produces a system that refuses things without any claim about
    what it answers -- which is the situation this package exists to replace. So
    `ask` raises until `calibrate` or `load_calibration` has run.
    """

    def __init__(
        self,
        backend,
        scorer: Scorer,
        *,
        k: int = 10,
        temperature: float = 1.0,
        calibration: Calibration | None = None,
        scorer_digest: str | None = None,
        tripwire: Tripwire | None = None,
        lookup=None,
    ):
        self.backend = backend
        self.scorer = scorer
        self.k = k
        self.temperature = temperature
        self.calibration = calibration
        # Optional: stops `ask` answering when incoming questions stop resembling the
        # calibration ones. See `arm_tripwire`.
        self.tripwire = tripwire
        # For a scorer that was fitted and saved: the digest of its file. A
        # certificate is a threshold on that exact function, so the two are tied.
        self.scorer_digest = scorer_digest
        # Optional: an `abstain.retrieval.Paragraphs`. A question that arrives without
        # a passage then gets the one the lookup returns, and the certificate has to
        # have been calibrated on questions answered the same way.
        self.lookup = lookup
        # How many answers the calibration questions accepted (`eval.correctness.answer_key`),
        # once `calibrate` has seen them: the promise is about wrong answers under that key.
        self.answer_key: dict | None = None
        # What has been measured about a certificate since it was issued, if it carries that.
        self.note: str | None = None

    def calibrate(
        self, records: list[QueryRecord], *, alpha: float, delta: float = 0.05, **kwargs
    ) -> Calibration:
        """Certify a threshold from graded records, then adopt it."""
        ungraded = [r.qid for r in records if r.correct is None]
        if ungraded:
            raise ValueError(
                f"{len(ungraded)} records are ungraded (e.g. {ungraded[:3]}); "
                "run abstain.eval.correctness.grade_all first"
            )
        from abstain.eval.correctness import answer_key

        scores = self.scorer.score_many(records)
        losses = [r.loss for r in records]
        self.calibration = calibrate(
            scores, losses, alpha=alpha, delta=delta, scorer=self.scorer.name, **kwargs
        )
        self.answer_key = answer_key(records)
        return self.calibration

    def arm_tripwire(
        self, records: list[QueryRecord], *, block: int = 50, p_alarm: float = 1e-3
    ) -> Tripwire:
        """Stop answering if incoming questions stop looking like these records.

        Pass the records the threshold was calibrated on. Their scores become the
        reference; `ask` then feeds every question's score to the tripwire, answered
        or not, and once it trips every question is refused until `tripwire.reset()`
        is called -- which should follow a recalibration, not replace one.

        The defaults are the settings chosen in advance on retired questions
        (artifacts/round4/tripwire_choice.json). On unchanged traffic they raised a
        false alarm in 5 runs of 50, each 2,812 questions long, and a false alarm
        stops a working system: a lower `p_alarm` buys fewer of them with a slower
        trip. No setting sees a change that leaves the scores looking the same.
        """
        self.tripwire = Tripwire(self.scorer.score_many(records), block=block, p_alarm=p_alarm)
        return self.tripwire

    @staticmethod
    def _example(question: str, context: str, meta: dict | None) -> Example:
        digest = hashlib.sha1(f"{question}{context}".encode("utf-8")).hexdigest()[:16]
        return Example(
            qid=f"live:{digest}", question=question, gold=[], context=context, meta=dict(meta or {})
        )

    @property
    def lazy(self) -> bool:
        """Whether `ask` draws the samples only for questions the cheap signals leave open.

        Needs a scorer that can decide early (`EarlyDecisions`) and a backend that can
        draw the samples after the answer (`sample_many`). Either way the score is the
        same function of the question; only what it costs changes.
        """
        return hasattr(self.scorer, "score_lazily") and hasattr(self.backend, "sample_many")

    def record_for(self, question: str, context: str = "", *, meta: dict | None = None) -> QueryRecord:
        """Run the model and package the result, without deciding anything yet.

        The record is built by the same code that built the calibration records --
        same prompt, same decode loop, same self-check -- because a threshold only
        means something for scores computed the way the calibration scores were.
        The samples are seeded from the question, so asking twice decides twice
        the same way.
        """
        from abstain.pipeline import _records_batched, _records_one_by_one

        example = self._example(question, context, meta)
        if hasattr(self.backend, "answer_and_sample_many"):
            build, extra = _records_batched, {"with_self_check": True}
        else:
            build, extra = _records_one_by_one, {}
        return build(
            [example], self.backend, k=self.k, temperature=self.temperature,
            with_verbalized=False, with_hidden_state=getattr(self.backend, "returns_hidden_states", True),
            seed=0, **extra,
        )[0]

    def ask(self, question: str, context: str = "") -> Answer:
        if self.calibration is None:
            raise RuntimeError(
                "no calibration: call calibrate(records, alpha=...) or "
                "load_calibration(path) before ask()"
            )
        found = None
        if self.lookup is not None:
            if context:
                raise ValueError(
                    "this Abstainer looks its passages up; its certificate says nothing "
                    "about a question that brings its own"
                )
            found = self.lookup.find(question)
            context = found.passage
        # how clearly the paragraph won goes with the question: two scores read it
        meta = {"lookup": found.as_meta()} if found else None
        early = False
        if self.lazy:
            from abstain.pipeline import cheap_records, complete_records

            record = cheap_records([self._example(question, context, meta)], self.backend)[0]
            completed = []

            def complete(cheap: QueryRecord) -> QueryRecord:
                completed.append(complete_records(
                    [cheap], [context], self.backend, k=self.k, temperature=self.temperature,
                )[0])
                return completed[0]

            score, used_full = self.scorer.score_lazily(record, complete)
            record, early = (completed[0] if completed else record), not used_full
        else:
            record = self.record_for(question, context, meta=meta)
            score = float(self.scorer.score(record))
        # This question is decided on what was known before it arrived: its own
        # score may be the one that completes the block the tripwire trips on.
        stopped = self.tripwire is not None and self.tripwire.tripped
        if self.tripwire is not None:
            self.tripwire.observe(score)
        # A model that declined gave no text: there is nothing to pass on, whatever the score.
        admitted = self.calibration.admits(score) and not stopped and bool(record.greedy.text.strip())
        return Answer(
            status="answered" if admitted else "refused",
            text=record.greedy.text if admitted else None,
            score=score,
            threshold=self.calibration.threshold,
            question=question,
            samples=record.sample_texts,
            stopped=stopped,
            lookup=found,
            decided_early=early,
        )

    @property
    def guarantee(self) -> str:
        if self.calibration is None:
            return "uncalibrated: no guarantee"
        c = self.calibration
        if not c.feasible:
            return f"refuses everything: {c.alpha:.1%} risk was not certifiable"
        promise = (
            f"at most {c.alpha:.1%} of answered questions are wrong, with "
            f"{1 - c.delta:.0%} confidence, provided traffic resembles the "
            f"{c.n_calibration} calibration questions"
        )
        return f"{promise}. {self.note}" if self.note else promise

    def save_calibration(self, path: str | Path, *, scorer_file: str | None = None) -> None:
        """Write the certificate. `scorer_file` names the saved scorer it belongs to."""
        if self.calibration is None:
            raise RuntimeError("nothing to save; calibrate first")
        if scorer_file is not None and self.scorer_digest is None:
            raise ValueError("a certificate can only name a scorer file whose digest is known")
        payload = asdict(self.calibration)
        payload.pop("trace", None)  # the search path is large and only useful for plots
        payload["scorer"] = self.scorer.name
        if self.scorer_digest is not None:
            payload["scorer_sha256"] = self.scorer_digest
            payload["scorer_file"] = scorer_file
        payload["backend"] = getattr(self.backend, "name", "unknown")
        payload["k"] = self.k
        payload["temperature"] = self.temperature
        if self.lookup is not None:
            payload["passage"] = LOOKED_UP
        if self.answer_key is not None:
            payload["answer_key"] = self.answer_key
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_calibration(self, path: str | Path) -> Calibration:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("scorer") != self.scorer.name:
            raise ValueError(
                f"calibration was fitted for scorer {payload.get('scorer')!r} but this "
                f"Abstainer uses {self.scorer.name!r}; thresholds are not transferable "
                "between scorers"
            )
        if payload.get("scorer_sha256") != self.scorer_digest:
            raise ValueError(
                "calibration was issued for a different fitted scorer than the one loaded "
                f"(certificate {str(payload.get('scorer_sha256'))[:12]}, scorer "
                f"{str(self.scorer_digest)[:12]}); a refitted scorer needs a new certificate"
            )
        if payload.get("k") != self.k:
            raise ValueError(
                f"calibration used k={payload.get('k')} samples, this Abstainer uses "
                f"k={self.k}; sample count changes the score distribution"
            )
        issued_for, mine = payload.get("backend"), getattr(self.backend, "name", None)
        if (
            issued_for not in (None, "unknown")
            and mine is not None
            and _model_id(issued_for) != _model_id(mine)
        ):
            raise ValueError(
                f"calibration was issued for the model {issued_for!r}, this Abstainer runs "
                f"{mine!r}; a threshold says nothing about another model's answers"
            )
        if "temperature" in payload and payload["temperature"] != self.temperature:
            raise ValueError(
                f"calibration sampled at temperature {payload['temperature']}, this Abstainer "
                f"samples at {self.temperature}; temperature changes the score distribution"
            )
        looked_up = payload.get("passage") == LOOKED_UP
        if looked_up and self.lookup is None:
            raise ValueError(
                "calibration was issued for questions whose passage was looked up; this "
                "Abstainer has no lookup (pass lookup=...)"
            )
        if self.lookup is not None and not looked_up:
            raise ValueError(
                "calibration was issued for questions that came with their passage; a "
                "looked-up passage is sometimes the wrong one, and this threshold never saw that"
            )
        fields = {f for f in Calibration.__dataclass_fields__ if f != "trace"}
        self.calibration = Calibration(**{k: v for k, v in payload.items() if k in fields})
        self.note = payload.get("note")
        return self.calibration
