"""Round 10: make the judgements the proof will need, ahead of it, while the card is still answering.

The proof's slowest step is the second model on the processor: the meaning comparison of each
question's ten samples and the passage check of its answer. Both depend only on the stored
answers, never on whether an answer is right, and both are kept in round 10's caches whatever
asks for them. This asks for them early, one finished store at a time, and does nothing else:
no score is fitted, no label is read, nothing is reported but how many were judged. The proof
(`bench/round10_proof.py`) then finds them cached and judges nothing itself.

    python bench/round10_judge.py <store> <questions it must hold> [--threads 4]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "src")
import round10_proof as proof  # noqa: E402  (its caches, unchanged)
from abstain import cli  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("store")
    parser.add_argument("size", type=int)
    parser.add_argument("--threads", type=int, default=4, help="processor threads for the judge, to leave the rest to generation")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(args.threads)
    proof.caches(proof.OUT)
    records = cli._load_records(str(proof.ARTIFACTS / f"{args.store}.jsonl"))
    if len(records) != args.size:
        raise SystemExit(f"{args.store}: {len(records):,} records, not the {args.size:,} it must hold; is it still being generated?")
    began = time.time()
    scorers = cli._build_scorers(records, nli_model=cli.DEFAULT_NLI, skip_semantic=False, device="cpu")
    wanted = [s for s in scorers if s.name in ("semantic_entropy", "grounding")]
    if len(wanted) != 2:
        raise SystemExit(f"expected the meaning comparison and the passage check, found {[s.name for s in wanted]}")
    for scorer in wanted:
        print(f"{args.store}: {scorer.name} for {len(records):,} questions", flush=True)
        scorer.score_many(records)
    print(f"{args.store}: judged in {(time.time() - began) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
