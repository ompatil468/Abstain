"""How clear the keyword search's best match is: the calibration questions beside the six of the live demo.

    python bench/lookup_gap.py > artifacts/round5/lookup_gap.txt

Reads the looked-up store and the demo's transcript; runs no model. A description
written after the demo refused all six of its questions, to say why: it is not a
step of the round-5 protocol and nothing was chosen with it.
"""

import json
import re
import statistics
from pathlib import Path

STORE = Path("artifacts/squad_lookup_fresh.jsonl")
TRANSCRIPT = Path("artifacts/round5/ask_lookup_transcript.txt")


def quantile(values: list[float], p: float) -> float:
    return sorted(values)[int(p * (len(values) - 1))]


def main() -> None:
    rows = [json.loads(line) for line in STORE.open(encoding="utf-8") if line.strip()]
    found = [row["meta"]["lookup"] for row in rows]
    ratio = [f["runner_up"] / f["score"] for f in found]
    right = [f["runner_up"] / f["score"] for f in found if f["hit"]]
    wrong = [f["runner_up"] / f["score"] for f in found if not f["hit"]]
    words = [len(row["question"].split()) for row in rows]
    print(f"{STORE.name}: {len(rows)} questions")
    print(f"  runner-up paragraph's score as a share of the best one's: median {statistics.median(ratio):.3f}"
          f" (quartiles {quantile(ratio, 0.25):.3f} and {quantile(ratio, 0.75):.3f})")
    print(f"  when the lookup was right: median {statistics.median(right):.3f}; when it was wrong: {statistics.median(wrong):.3f}")
    print(f"  words in a question: median {statistics.median(words):g} (quartiles {quantile(words, 0.25)} and {quantile(words, 0.75)})")

    print(f"\n{TRANSCRIPT.name}:")
    question = None
    for line in TRANSCRIPT.read_text(encoding="utf-8").splitlines():
        if line.startswith("Q  "):
            question = line[3:]
        match = re.search(r"looked up: (.+) \(score ([\d.]+), next best ([\d.]+)\)", line)
        if match and question:
            title, best, runner_up = match.group(1), float(match.group(2)), float(match.group(3))
            print(f"  {runner_up / best:.3f}  {len(question.split())} words  {question}  [{title}]")


if __name__ == "__main__":
    main()
