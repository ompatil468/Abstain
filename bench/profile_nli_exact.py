"""Round 7, part D (measurement): can the entailment model run faster on the CPU and judge the same?

The full score stays; this asks only whether its slowest stage can be made cheaper
without changing one judgement. On the stored samples of the first 48 training
questions of each store, the pairs the meaning comparison and the passage check
actually ask are recorded, then judged again:

- as today (pairs in the order they come, fixed batches);
- sorted by length, so a batch pads to its own longest pair, not to a random one;
- the same at other thread counts.

A variant counts only if every judgement is identical: the same entailment label for
every pair, and passage-check probabilities within 1e-4. Training questions only.

    python bench/profile_nli_exact.py   # -> artifacts/round7/profile_nli_exact.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from abstain import cli  # noqa: E402
from abstain.entailment import NLIEntailment, cluster_many_by_meaning  # noqa: E402
from abstain.scorers.signals import GroundingCache  # noqa: E402

STORES = {"passage given": "artifacts/squad_open_train.jsonl",
          "three passages looked up": "artifacts/trivia_lookup_train.jsonl"}
N = 48


class Recording:
    """A judge that remembers every pair it was asked, and answers with the real one."""

    def __init__(self, inner):
        self.inner, self.pairs = inner, []

    def entails(self, premises, hypotheses):
        self.pairs += list(zip(premises, hypotheses))
        return self.inner.entails(premises, hypotheses)


def sorted_entails(nli, premises, hypotheses, batch):
    """`entails` with the pairs judged shortest first, answered in the original order."""
    lengths = [len(p) + len(h) for p, h in zip(premises, hypotheses)]
    order = np.argsort(lengths, kind="stable")
    out = [None] * len(premises)
    torch = nli._torch
    with torch.inference_mode():
        for start in range(0, len(order), batch):
            chosen = order[start:start + batch]
            encoded = nli.tokenizer([premises[i] for i in chosen], [hypotheses[i] for i in chosen],
                                    return_tensors="pt", padding=True, truncation=True,
                                    max_length=nli.max_length).to(nli.device)
            labels = (nli.model(**encoded).logits.argmax(dim=-1) == nli.entail_index).tolist()
            for i, label in zip(chosen, labels):
                out[i] = label
    return out


def sorted_probabilities(nli, premises, hypotheses, batch):
    lengths = [len(p) + len(h) for p, h in zip(premises, hypotheses)]
    order = np.argsort(lengths, kind="stable")
    out = np.zeros((len(premises), 2))
    torch = nli._torch
    with torch.inference_mode():
        for start in range(0, len(order), batch):
            chosen = order[start:start + batch]
            encoded = nli.tokenizer([premises[i] for i in chosen], [hypotheses[i] for i in chosen],
                                    return_tensors="pt", padding=True, truncation="only_first",
                                    max_length=512).to(nli.device)
            p = torch.softmax(nli.model(**encoded).logits.float(), dim=-1)
            out[chosen, 0] = p[:, nli.entail_index].numpy()
            out[chosen, 1] = p[:, nli.contradiction_index].numpy()
    return out


def timed(fn):
    began = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - began


def main() -> None:
    import torch

    nli = NLIEntailment(cli.DEFAULT_NLI, device="cpu")
    nli.probabilities(["warm up"], ["warm up"])
    default_threads = torch.get_num_threads()
    out = {"default_threads": default_threads}
    for kind, store in STORES.items():
        records = cli._load_records(store)[:N]
        recorder = Recording(nli)
        cluster_many_by_meaning([r.question for r in records], [[s.text for s in r.samples] for r in records],
                                recorder)
        premises, hypotheses = [p for p, _ in recorder.pairs], [h for _, h in recorder.pairs]
        checks = []
        GroundingCache(None, lambda: lambda p, h: (checks.extend(zip(p, h)), np.zeros((len(p), 2)))[1]).lookup(records)
        passages, claims = [p for p, _ in checks], [h for _, h in checks]

        row = {"questions": N, "clustering_pairs": len(premises), "passage_checks": len(passages), "variants": {}}
        reference_labels, base_c = timed(lambda: nli.entails(premises, hypotheses))
        reference_probs, base_g = timed(lambda: nli.probabilities(passages, claims))
        row["variants"]["as today"] = {"threads": default_threads, "clustering_s": base_c / N,
                                       "passage_check_s": base_g / N, "identical": True}
        for threads in sorted({default_threads, 4, 16} - {0}):
            torch.set_num_threads(threads)
            for batch in (32, 64):
                labels, c = timed(lambda: sorted_entails(nli, premises, hypotheses, batch))
                probs, g = timed(lambda: sorted_probabilities(nli, passages, claims, min(batch, 16)))
                flips = int(sum(a != b for a, b in zip(labels, reference_labels)))
                drift = float(np.abs(probs - reference_probs).max()) if len(probs) else 0.0
                row["variants"][f"sorted, batch {batch}, {threads} threads"] = {
                    "threads": threads, "clustering_s": c / N, "passage_check_s": g / N,
                    "label_flips": flips, "max_probability_change": drift,
                    "identical": flips == 0 and drift <= 1e-4,
                }
                print(kind, threads, batch, f"clustering {c / N:.3f}s (today {base_c / N:.3f}) "
                      f"check {g / N:.3f}s (today {base_g / N:.3f}) flips {flips} drift {drift:.1e}", flush=True)
        torch.set_num_threads(default_threads)
        out[kind] = row
    Path("artifacts/round7/profile_nli_exact.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
