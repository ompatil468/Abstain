"""Grouping answers by meaning rather than by string.

"Paris", "it's Paris" and "The capital is Paris." are one answer sampled three
times, but string equality counts them as three. Any uncertainty measure built on
surface form therefore mistakes a confident model for a confused one: rephrasing
looks like disagreement.

The fix is to cluster samples by semantic equivalence, judged by bidirectional
natural-language inference -- a and b mean the same thing when each entails the
other. The question is spliced into both sides, because bare answers are not
propositions: "Paris" and "Lyon" are unrelated strings, but as answers to "What
is the capital of France?" one contradicts the other.

The clustering algorithm is deliberately separated from the model that judges
entailment, so the algorithm can be tested against a hand-written oracle.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence

import numpy as np

from abstain.text import normalize_answer

__all__ = [
    "EntailmentJudge",
    "DictEntailment",
    "NLIEntailment",
    "cluster_by_meaning",
    "cluster_many_by_meaning",
    "ClusterCache",
    "ClusterResult",
]


class EntailmentJudge(Protocol):
    """Decides, for aligned lists of premises and hypotheses, whether each entails."""

    def entails(self, premises: Sequence[str], hypotheses: Sequence[str]) -> list[bool]: ...


class DictEntailment:
    """Test double: entailment defined by an explicit set of ordered pairs."""

    def __init__(self, pairs: set[tuple[str, str]], reflexive: bool = True):
        self.pairs = pairs
        self.reflexive = reflexive
        self.calls = 0

    def entails(self, premises: Sequence[str], hypotheses: Sequence[str]) -> list[bool]:
        self.calls += len(premises)
        return [
            (self.reflexive and p == h) or (p, h) in self.pairs
            for p, h in zip(premises, hypotheses)
        ]


@dataclass
class ClusterResult:
    """Which samples mean the same thing, and how the clusters were reached."""

    labels: list[int]
    n_clusters: int
    comparisons: int

    def sizes(self) -> list[int]:
        return np.bincount(self.labels).tolist() if self.labels else []

    def probabilities(self, weights: Sequence[float] | None = None) -> np.ndarray:
        """Cluster probabilities: by frequency, or by summed sample weight.

        Frequency treats every sample as one vote, which is what discrete semantic
        entropy wants. Passing per-sample likelihoods instead weights each cluster
        by how much probability mass the model actually put there.
        """
        if not self.labels:
            return np.array([])
        if weights is None:
            counts = np.bincount(self.labels, minlength=self.n_clusters).astype(float)
            return counts / counts.sum()
        w = np.asarray(weights, dtype=float)
        if w.shape != (len(self.labels),):
            raise ValueError(f"expected {len(self.labels)} weights, got {w.shape}")
        if np.any(w < 0):
            raise ValueError("weights must be non-negative")
        mass = np.bincount(self.labels, weights=w, minlength=self.n_clusters)
        total = mass.sum()
        if total <= 0:
            counts = np.bincount(self.labels, minlength=self.n_clusters).astype(float)
            return counts / counts.sum()
        return mass / total


def cluster_by_meaning(
    question: str,
    answers: Sequence[str],
    judge: EntailmentJudge,
    *,
    strict: bool = True,
) -> ClusterResult:
    """Greedily group answers into meaning-equivalence classes.

    Each answer is compared against one representative per existing cluster and
    joins the first it is equivalent to. Comparing against representatives rather
    than all members keeps this at O(k * clusters) judgements instead of O(k^2),
    which matters because a confident model collapses to two or three clusters and
    the quadratic version would spend most of its forward passes re-confirming the
    same cluster.

    The cost is that equivalence is treated as transitive when the model does not
    guarantee it; two answers in one cluster are each equivalent to the
    representative, not necessarily to each other. `strict=False` loosens the test
    to one-directional entailment, which merges more aggressively and is wrong more
    often -- kept only as an ablation.
    """
    return cluster_many_by_meaning([question], [answers], judge, strict=strict)[0]


def cluster_many_by_meaning(
    questions: Sequence[str],
    answers_per_question: Sequence[Sequence[str]],
    judge: EntailmentJudge,
    *,
    strict: bool = True,
) -> list[ClusterResult]:
    """Cluster many questions at once, in lock step.

    Identical output to clustering each question separately -- the greedy
    assignment for one question never depends on another -- but it advances every
    question through answer 1, then answer 2, and so on, pooling the comparisons at
    each step into a single judgement call.

    This is a throughput fix, and a large one. Done per question, a run of 900
    questions with 8 samples issues ~12,600 calls of one to five pairs each, and a
    cross-encoder on a GPU is almost entirely fixed overhead at that size:
    tokenise, launch, synchronise. In lock step the same work is ~16 calls of a few
    thousand pairs, which is what the hardware is actually for.
    """
    n = len(questions)
    if len(answers_per_question) != n:
        raise ValueError(
            f"got {n} questions but {len(answers_per_question)} answer lists"
        )

    prefixes = [q.strip() for q in questions]
    answers_per_question = [list(a) for a in answers_per_question]

    def proposition(i: int, answer: str) -> str:
        text = answer.strip()
        return f"{prefixes[i]} {text}" if prefixes[i] else text

    def key(answer: str) -> str:
        return normalize_answer(answer) or answer.strip()

    labels: list[list[int]] = [[] for _ in range(n)]
    representatives: list[list[str]] = [[] for _ in range(n)]
    # Label already given to each distinct answer string, per question. A repeat
    # of an answer seen before takes that label without consulting the judge: it
    # would be compared against the same representatives in the same order and
    # land in the same place. A confident model repeats itself constantly, so this
    # removes most judgements exactly where there are the most samples to cluster.
    known: list[dict[str, int]] = [{} for _ in range(n)]
    comparisons = [0] * n
    for i, answers in enumerate(answers_per_question):
        if answers:
            labels[i].append(0)
            representatives[i].append(answers[0])
            known[i][key(answers[0])] = 0

    longest = max((len(a) for a in answers_per_question), default=0)
    for step in range(1, longest):
        premises: list[str] = []
        hypotheses: list[str] = []
        spans: list[tuple[int, int, int]] = []
        for i, answers in enumerate(answers_per_question):
            if len(answers) <= step:
                continue
            seen = known[i].get(key(answers[step]))
            if seen is not None:
                labels[i].append(seen)
                continue
            start = len(premises)
            for rep in representatives[i]:
                premises.append(proposition(i, rep))
                hypotheses.append(proposition(i, answers[step]))
            spans.append((i, start, len(premises)))
        if not spans:
            continue

        forward = judge.entails(premises, hypotheses)
        # swapping the lists asks the reverse direction: does the answer entail the
        # representative? Equivalence needs both.
        backward = judge.entails(hypotheses, premises) if strict else None

        for i, start, end in spans:
            if strict:
                equivalent = [
                    f and b for f, b in zip(forward[start:end], backward[start:end])
                ]
                comparisons[i] += 2 * (end - start)
            else:
                equivalent = list(forward[start:end])
                comparisons[i] += end - start

            match = next((idx for idx, ok in enumerate(equivalent) if ok), None)
            if match is None:
                match = len(representatives[i])
                representatives[i].append(answers_per_question[i][step])
            labels[i].append(match)
            known[i][key(answers_per_question[i][step])] = match

    return [
        ClusterResult(
            labels=labels[i],
            n_clusters=len(representatives[i]),
            comparisons=comparisons[i],
        )
        for i in range(n)
    ]


class ClusterCache:
    """Meaning-clusters for stored samples: computed once, kept on disk.

    Clustering is the only expensive step in analysis, and every question worth
    asking of a set of records -- which scorer is best, what a threshold hides in
    subgroups, how a certificate ages under drift -- needs the same clusters. So
    they are computed in resumable batches, written beside the records, and shared
    by every scorer and command. The judge is built lazily, which means a fully
    cached analysis never loads the entailment model at all.

    Entries are keyed by the question and the exact samples, so regenerated
    records miss the cache instead of silently reusing stale clusters, and the
    file is ignored if it was written by a different judge.
    """

    def __init__(
        self,
        path: str | Path,
        judge_factory: Callable[[], EntailmentJudge],
        *,
        judge_name: str,
        strict: bool = True,
        batch: int = 100,
        verbose: bool = True,
    ):
        self.path = Path(path)
        self.judge_name = judge_name
        self.strict = strict
        self.batch = batch
        self.verbose = verbose
        self._factory = judge_factory
        self._judge: EntailmentJudge | None = None
        self._labels: dict[str, list[int]] = {}
        self.computed = 0
        if self.path.exists():
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = {}
            if payload.get("judge") == judge_name and payload.get("strict") == strict:
                self._labels = payload.get("labels", {})

    @staticmethod
    def _key(question: str, answers: Sequence[str]) -> str:
        digest = hashlib.sha1()
        digest.update(question.encode("utf-8"))
        for answer in answers:
            digest.update(b"\x00")
            digest.update(answer.encode("utf-8"))
        return digest.hexdigest()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(
            json.dumps(
                {"judge": self.judge_name, "strict": self.strict, "labels": self._labels}
            ),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def clusters_for(
        self, questions: Sequence[str], answers_per_question: Sequence[Sequence[str]]
    ) -> list[ClusterResult]:
        keys = [self._key(q, a) for q, a in zip(questions, answers_per_question)]
        # dict keyed by cache key: the same question may be asked for twice at once
        missing = list({k: i for i, k in enumerate(keys) if k not in self._labels}.values())

        if missing:
            if self._judge is None:
                self._judge = self._factory()
            for start in range(0, len(missing), self.batch):
                chunk = missing[start : start + self.batch]
                results = cluster_many_by_meaning(
                    [questions[i] for i in chunk],
                    [answers_per_question[i] for i in chunk],
                    self._judge,
                    strict=self.strict,
                )
                for i, result in zip(chunk, results):
                    self._labels[keys[i]] = result.labels
                self.computed += len(chunk)
                self._save()
                if self.verbose:
                    done = min(start + self.batch, len(missing))
                    print(f"    clustered {done}/{len(missing)} questions", flush=True)

        out = []
        for k in keys:
            labels = self._labels[k]
            out.append(
                ClusterResult(
                    labels=list(labels),
                    n_clusters=(max(labels) + 1) if labels else 0,
                    comparisons=0,
                )
            )
        return out


class NLIEntailment:
    """Entailment judged by a pretrained MNLI cross-encoder.

    The label index for "entailment" is read from the checkpoint's own config
    rather than assumed: MNLI checkpoints disagree about ordering, and guessing
    silently inverts the whole semantic-entropy pipeline into a confidence score
    that rewards disagreement.

    `between_batches` is called after every forward pass. An analysis judges
    tens of thousands of pairs back to back, which heats a laptop GPU exactly as
    generation does, so this is where a thermal guard is given its chance to
    pause the work.
    """

    def __init__(
        self,
        model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        *,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 256,
        between_batches: Callable[[], object] | None = None,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.between_batches = between_batches
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, dtype=dtype
        )
        self.model.to(self.device).eval()

        labels = {i: str(v).lower() for i, v in self.model.config.id2label.items()}
        entail = [i for i, v in labels.items() if v.startswith("entail")]
        if len(entail) != 1:
            raise ValueError(
                f"{model_name} has id2label={labels}; cannot identify the entailment "
                "class. Pass a standard MNLI checkpoint."
            )
        self.entail_index = entail[0]
        contra = [i for i, v in labels.items() if v.startswith("contra")]
        self.contradiction_index = contra[0] if len(contra) == 1 else None
        self.n_calls = 0

    def probabilities(self, premises: Sequence[str], hypotheses: Sequence[str], *, max_length: int = 512):
        """P(entailed) and P(contradicted) for each pair, as an (n, 2) array.

        For long premises -- a whole passage rather than a one-line answer -- so
        the length limit is the model's own, and when a pair is too long it is the
        passage that is cut, never the claim being checked against it.
        """
        import numpy as np

        if len(premises) != len(hypotheses):
            raise ValueError("premises and hypotheses must align")
        torch = self._torch
        order = _by_length(premises, hypotheses)
        out = np.zeros((len(premises), 2))
        with torch.inference_mode():
            for start in range(0, len(order), 16):
                chosen = order[start : start + 16]
                batch = self.tokenizer(
                    [premises[i] for i in chosen],
                    [hypotheses[i] for i in chosen],
                    return_tensors="pt",
                    padding=True,
                    truncation="only_first",
                    max_length=max_length,
                ).to(self.device)
                p = torch.softmax(self.model(**batch).logits.float(), dim=-1)
                contra = (
                    p[:, self.contradiction_index]
                    if self.contradiction_index is not None
                    else torch.zeros_like(p[:, 0])
                )
                out[chosen] = torch.stack([p[:, self.entail_index], contra], dim=1).cpu().numpy()
                if self.between_batches is not None:
                    self.between_batches()
        self.n_calls += len(premises)
        return out

    def entails(self, premises: Sequence[str], hypotheses: Sequence[str]) -> list[bool]:
        if len(premises) != len(hypotheses):
            raise ValueError("premises and hypotheses must align")
        if not premises:
            return []
        self.n_calls += len(premises)
        torch = self._torch
        order = _by_length(premises, hypotheses)
        out: list[bool] = [False] * len(premises)
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                chosen = order[start : start + self.batch_size]
                batch = self.tokenizer(
                    [premises[i] for i in chosen],
                    [hypotheses[i] for i in chosen],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                ).to(self.device)
                logits = self.model(**batch).logits
                for i, label in zip(chosen, (logits.argmax(dim=-1) == self.entail_index).tolist()):
                    out[i] = label
                if self.between_batches is not None:
                    self.between_batches()
        return out


def _by_length(premises: Sequence[str], hypotheses: Sequence[str]) -> list[int]:
    """The pairs' positions, shortest first.

    A batch is padded to its longest pair, so batching pairs of similar length wastes
    less of every forward pass. Measured on training questions (round 7, part D) it
    judges every pair exactly as the given order does and takes 15 to 19% less time
    on the processor (artifacts/round7/profile_nli_exact.json).
    """
    return sorted(range(len(premises)), key=lambda i: len(premises[i]) + len(hypotheses[i]))
