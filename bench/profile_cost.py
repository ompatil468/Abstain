"""Where the time of one question goes: round 7, part A (a measurement, not a result to tune on).

Takes questions from two *training* stores (a passage handed over; three looked-up
passages), and times each stage of what `generate_all.py` does to them, one stage at
a time over the same questions:

  answer    the greedy answer alone, with its hidden state
  samples   the greedy answer plus ten samples, in one decode loop (what is run today)
  plain     the self-check without the samples
  informed  the self-check that lists the samples
  nli       the meaning comparison of the ten samples and the passage check, on the CPU

GPU stages are timed between `torch.cuda.synchronize()` calls and never include a
cooldown; the guard runs between chunks. Prompts are the stored ones, so every stage
reads exactly what the stored answers were made from.

    python bench/profile_cost.py [questions per store] > artifacts/round7/profile_cost.out
"""

from __future__ import annotations

import json
import os
import sys
import time
import zlib
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, "src")

from abstain import cli  # noqa: E402
from abstain.entailment import NLIEntailment, cluster_many_by_meaning  # noqa: E402
from abstain.generators import HFBackend  # noqa: E402
from abstain.pipeline import CHECK_SYSTEM, check_request  # noqa: E402
from abstain.scorers.signals import GroundingCache, passage_of  # noqa: E402
from abstain.thermal import ThermalGuard  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
CHUNK = 24
NLI_QUESTIONS = 48
STORES = {"passage given": "artifacts/squad_open_train.jsonl",
          "three passages looked up": "artifacts/trivia_lookup_train.jsonl"}
OUT = Path("artifacts/round7/profile_cost.json")


def print_progress(kind, start, chunk, records, seconds) -> None:
    print(f"{kind}: {start + len(chunk)}/{len(records)} "
          + " ".join(f"{k} {v:.1f}s" for k, v in seconds.items()), flush=True)


def main() -> None:
    import torch

    guard = ThermalGuard(pause_at=75, resume_at=68, stop_at=86, strict=True)
    backend = HFBackend(cli.DEFAULT_MODEL)
    print(backend.memory_plan(), flush=True)
    nli = NLIEntailment(cli.DEFAULT_NLI, device="cpu")

    def timed(fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        return out, time.perf_counter() - start

    results = {}
    for kind, store in STORES.items():
        records = cli._load_records(store)[:N]
        nli_timed = 0
        seconds = dict.fromkeys(("answer", "samples", "plain", "informed", "nli_cpu"), 0.0)
        tokens = {"prompt": 0, "check_plain": 0, "check_informed": 0}
        for start in range(0, len(records), CHUNK):
            chunk = records[start:start + CHUNK]
            prompts = [r.prompt for r in chunk]
            seeds = [zlib.crc32(r.qid.encode()) for r in chunk]
            guard.check()
            _, t = timed(lambda: backend.answer_and_sample_many(prompts, n=0, seeds=seeds))
            seconds["answer"] += t
            guard.check()
            answered, t = timed(lambda: backend.answer_and_sample_many(prompts, n=10, temperature=1.0, seeds=seeds))
            seconds["samples"] += t
            plain = [backend.build_raw_prompt(check_request(r.question, g.text, passage_of(r)), system=CHECK_SYSTEM)
                     for r, (g, _) in zip(chunk, answered)]
            informed = [backend.build_raw_prompt(check_request(r.question, g.text, passage_of(r), [s.text for s in ss]),
                                                 system=CHECK_SYSTEM)
                        for r, (g, ss) in zip(chunk, answered)]
            guard.check()
            _, t = timed(lambda: backend.yes_no_many(plain, with_hidden_state=False))
            seconds["plain"] += t
            guard.check()
            _, t = timed(lambda: backend.yes_no_many(informed, with_hidden_state=True))
            seconds["informed"] += t
            count = lambda texts: sum(len(ids) for ids in backend.tokenizer(texts, add_special_tokens=False)["input_ids"])
            tokens["prompt"] += count(prompts)
            tokens["check_plain"] += count(plain)
            tokens["check_informed"] += count(informed)
            if start >= NLI_QUESTIONS:  # the CPU stage is slow; two chunks are enough to time it
                print_progress(kind, start, chunk, records, seconds)
                continue
            began = time.perf_counter()
            cluster_many_by_meaning([r.question for r in chunk], [[s.text for s in ss] for _, ss in answered], nli)
            grounding = GroundingCache(None, lambda: nli.probabilities)
            grounding.lookup([r for r in chunk])
            seconds["nli_cpu"] += time.perf_counter() - began
            nli_timed += len(chunk)
            print_progress(kind, start, chunk, records, seconds)
        n = len(records)
        results[kind] = {"questions": n, "nli_questions": nli_timed,
                         "seconds_per_question": {k: v / (nli_timed if k == "nli_cpu" else n) for k, v in seconds.items()},
                         "tokens_per_question": {k: v / n for k, v in tokens.items()}}
    results["thermal"] = guard.summary()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
