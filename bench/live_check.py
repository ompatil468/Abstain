"""Does the live lookup path score a question the way the stored record of it was scored?

Asks the first questions of the calibration store again, live, in the store's own
order, and prints each stored score beside the live one. A check of the plumbing:
no number from it is reported as a result. Run from C:/OP/abstain with the GPU free.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from abstain import cli  # noqa: E402
from abstain.abstainer import Abstainer  # noqa: E402
from abstain.entailment import NLIEntailment  # noqa: E402
from abstain.generators import HFBackend  # noqa: E402
from abstain.generators.hf import CLOSED_EXAMPLES  # noqa: E402
from abstain.retrieval import CORPORA  # noqa: E402
from abstain.scorers import SecondReader  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
path = Path("artifacts/round5/squad_lookup_fresh.calib.json")
certificate = json.loads(path.read_text(encoding="utf-8"))
records = cli._load_records("artifacts/squad_lookup_fresh.jsonl")[:N]

reader = SecondReader(lambda: NLIEntailment(cli.DEFAULT_NLI, device="cpu"))
scorer, digest = cli._scorer_for_certificate(certificate, path.parent, reader)
backend = HFBackend(certificate["backend"], closed_examples=CLOSED_EXAMPLES)
ab = Abstainer(backend, scorer, k=certificate["k"], scorer_digest=digest, lookup=CORPORA["squad"]())
ab.load_calibration(str(path))
threshold = certificate["threshold"]

agree = 0
for record in records:
    stored = float(scorer.score(record))
    answer = ab.ask(record.question)
    same_paragraph = abs(answer.lookup.score - record.meta["lookup"]["score"]) < 1e-6
    live = float(answer.score)
    agree += (stored <= threshold) == (live <= threshold)
    print(f"stored {stored:.3f}  live {live:.3f}  {'same' if (stored <= threshold) == (live <= threshold) else 'DIFFERENT'} decision"
          f" | lookup {'same' if same_paragraph else 'DIFFERENT'} ({answer.lookup.score:.1f} / {record.meta['lookup']['score']:.1f})"
          f" | stored answer {record.greedy.text!r:.40} live samples {sorted(set(answer.samples))[:3]} | {record.question[:60]}", flush=True)
print(f"\nthe same decision for {agree} of {len(records)}; threshold {threshold:.3f}")
