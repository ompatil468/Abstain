"""Round 7, part A (addendum): the CPU cost split between the two jobs of the entailment model.

The cheap path keeps the passage check (one premise-hypothesis pair per question) and
drops the meaning comparison of the ten samples. Part A timed them together; this times
them apart, on the stored samples of the same 48 training questions per store.

    python bench/profile_nli.py   # -> artifacts/round7/profile_nli.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
from abstain import cli  # noqa: E402
from abstain.entailment import NLIEntailment, cluster_many_by_meaning  # noqa: E402
from abstain.scorers.signals import GroundingCache  # noqa: E402

STORES = {"passage given": "artifacts/squad_open_train.jsonl",
          "three passages looked up": "artifacts/trivia_lookup_train.jsonl"}
N = 48


def main() -> None:
    nli = NLIEntailment(cli.DEFAULT_NLI, device="cpu")
    nli.probabilities(["warm up"], ["warm up"])
    out = {}
    for kind, store in STORES.items():
        records = cli._load_records(store)[:N]
        began = time.perf_counter()
        cluster_many_by_meaning([r.question for r in records], [[s.text for s in r.samples] for r in records], nli)
        clustering = time.perf_counter() - began
        began = time.perf_counter()
        GroundingCache(None, lambda: nli.probabilities).lookup(records)
        grounding = time.perf_counter() - began
        out[kind] = {"questions": N, "clustering_seconds_per_question": clustering / N,
                     "passage_check_seconds_per_question": grounding / N}
        print(kind, out[kind], flush=True)
    Path("artifacts/round7/profile_nli.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
