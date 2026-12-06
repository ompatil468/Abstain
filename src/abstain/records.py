"""Data model and an append-only store for generated samples.

Generating k samples per question is the expensive step -- hours on a laptop GPU
-- and every scorer, calibration run and plot downstream is cheap. So generation
happens once into a resumable store, and experiments replay from it. A crash at
question 1,400 of 2,000 costs nothing but the current question.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

__all__ = ["Generation", "QueryRecord", "RecordStore"]


def _encode_vector(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float16).tobytes()).decode("ascii")


def _decode_vector(blob: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(blob), dtype=np.float16).astype(np.float32)


@dataclass
class Generation:
    """One sampled continuation, with whatever introspection the backend allowed."""

    text: str
    token_logprobs: list[float] | None = None
    hidden_state: np.ndarray | None = None
    finish_reason: str = ""
    # The completion exactly as decoded, before any trimming. `text` is derived
    # from it, and keeping the source means a bug in the trimming rule can be fixed
    # by re-deriving rather than by regenerating an hour of samples.
    raw_text: str | None = None

    @property
    def n_tokens(self) -> int:
        return len(self.token_logprobs) if self.token_logprobs else 0

    @property
    def sum_logprob(self) -> float:
        if not self.token_logprobs:
            return float("nan")
        return float(np.sum(self.token_logprobs))

    @property
    def mean_logprob(self) -> float:
        """Length-normalised sequence logprob.

        Unnormalised joint logprob conflates uncertainty with verbosity -- a long
        correct answer scores worse than a short wrong one -- so every scorer that
        consumes logprobs uses this.
        """
        if not self.token_logprobs:
            return float("nan")
        return float(np.mean(self.token_logprobs))

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"text": self.text}
        if self.token_logprobs is not None:
            d["token_logprobs"] = [round(float(x), 5) for x in self.token_logprobs]
        if self.hidden_state is not None:
            d["hidden_state"] = _encode_vector(self.hidden_state)
        if self.finish_reason:
            d["finish_reason"] = self.finish_reason
        if self.raw_text is not None and self.raw_text != self.text:
            d["raw"] = self.raw_text
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Generation:
        blob = d.get("hidden_state")
        return cls(
            text=d["text"],
            token_logprobs=d.get("token_logprobs"),
            hidden_state=_decode_vector(blob) if blob else None,
            finish_reason=d.get("finish_reason", ""),
            # omitted on disk when identical to the trimmed text
            raw_text=d.get("raw", d["text"]),
        )


@dataclass
class QueryRecord:
    """Everything observed for one question, before any scoring happens."""

    qid: str
    question: str
    prompt: str
    gold: list[str]
    greedy: Generation
    samples: list[Generation] = field(default_factory=list)
    dataset: str = ""
    group: str = ""
    correct: bool | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def loss(self) -> float:
        if self.correct is None:
            raise ValueError(f"record {self.qid} has not been graded")
        return 0.0 if self.correct else 1.0

    @property
    def sample_texts(self) -> list[str]:
        return [s.text for s in self.samples]

    def to_dict(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "question": self.question,
            "prompt": self.prompt,
            "gold": self.gold,
            "greedy": self.greedy.to_dict(),
            "samples": [s.to_dict() for s in self.samples],
            "dataset": self.dataset,
            "group": self.group,
            "correct": self.correct,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> QueryRecord:
        return cls(
            qid=d["qid"],
            question=d["question"],
            prompt=d["prompt"],
            gold=list(d.get("gold", [])),
            greedy=Generation.from_dict(d["greedy"]),
            samples=[Generation.from_dict(s) for s in d.get("samples", [])],
            dataset=d.get("dataset", ""),
            group=d.get("group", ""),
            correct=d.get("correct"),
            meta=d.get("meta", {}),
        )


class RecordStore:
    """Append-only JSONL of QueryRecords, safe to resume into.

    One writer at a time, enforced. A resumable store invites the failure where an
    old run that was thought dead is still appending when its replacement starts:
    both pass the "what is already done" check, both generate the same questions,
    and on a small GPU the two models also evict each other. The first write takes
    an OS-level lock that the kernel releases if the process dies, so a second
    writer is refused outright and a crashed one never leaves a stale lock behind.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._handle = None
        self._lock = None
        self.duplicates_skipped = 0

    def __enter__(self) -> RecordStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def lock_path(self) -> Path:
        return self.path.with_name(self.path.name + ".lock")

    def _acquire_lock(self) -> None:
        handle = self.lock_path.open("a+")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise RuntimeError(
                f"{self.path} is already being written by another process. "
                "Stop that run first; two writers would duplicate records."
            ) from exc
        self._lock = handle

    def _release_lock(self) -> None:
        if self._lock is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._lock.seek(0)
                msvcrt.locking(self._lock.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        self._lock.close()
        self._lock = None
        try:
            self.lock_path.unlink()
        except OSError:
            pass

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        self._release_lock()

    def append(self, record: QueryRecord) -> None:
        if self._handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._acquire_lock()
            # A writer killed mid-record leaves a line without its newline. Appending
            # straight after it would weld the next record onto the fragment and
            # lose both, so the fragment is closed off first.
            cut_short = False
            if self.path.exists() and self.path.stat().st_size:
                with self.path.open("rb") as existing:
                    existing.seek(-1, os.SEEK_END)
                    cut_short = existing.read(1) != b"\n"
            self._handle = self.path.open("a", encoding="utf-8")
            if cut_short:
                self._handle.write("\n")
        self._handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        self._handle.flush()

    def extend(self, records) -> None:
        for record in records:
            self.append(record)

    def __iter__(self) -> Iterator[QueryRecord]:
        """Yield each question once, tolerating truncated lines and repeats.

        A line cut short by a crash is skipped. A question id that appears twice is
        yielded only the first time: duplicates are what two concurrent writers
        leave behind, and passing them on would let the same question land in both
        the calibration and the test split.
        """
        self.duplicates_skipped = 0
        if not self.path.exists():
            return
        seen: set[str] = set()
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = QueryRecord.from_dict(json.loads(line))
                except (json.JSONDecodeError, KeyError):
                    continue
                if record.qid in seen:
                    self.duplicates_skipped += 1
                    continue
                seen.add(record.qid)
                yield record

    def load(self) -> list[QueryRecord]:
        return list(self)

    def existing_qids(self) -> set[str]:
        """Question ids already written, so a resumed run can skip them."""
        return {r.qid for r in self}

    def __len__(self) -> int:
        return sum(1 for _ in self)
