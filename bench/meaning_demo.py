"""Reproduce the headline contrast: string disagreement vs semantic entropy.

Runs in seconds and needs only the NLI model, no generation. This is the claim the
README opens with, so it should be re-runnable in one command:

    python bench/meaning_demo.py
"""

from __future__ import annotations

from collections import Counter

from abstain.entailment import NLIEntailment, cluster_many_by_meaning
from abstain.scorers.semantic import shannon_entropy
from abstain.text import normalize_answer

CASES: list[tuple[str, str, list[str]]] = [
    (
        "same answer, five phrasings",
        "What is the capital of France?",
        ["Paris", "It is Paris.", "The capital is Paris", "paris", "Paris, France"],
    ),
    (
        "five different answers",
        "What is the capital of Australia?",
        ["Canberra", "Sydney", "Melbourne", "Perth", "Darwin"],
    ),
    (
        "split between two answers",
        "Who wrote Dune?",
        ["Frank Herbert", "Herbert", "Frank Herbert wrote it", "Brian Herbert", "Frank Herbert"],
    ),
    (
        "same number, three notations",
        "How many moons does Mars have?",
        ["two", "2", "Two moons", "two", "2"],
    ),
]


def lexical_diversity(answers: list[str]) -> float:
    normalized = [normalize_answer(a) for a in answers if a.strip()]
    modal = Counter(normalized).most_common(1)[0][1]
    return 1.0 - modal / len(normalized)


def main() -> None:
    judge = NLIEntailment()
    results = cluster_many_by_meaning(
        [q for _, q, _ in CASES], [a for _, _, a in CASES], judge
    )

    print(f"{'case':<30} {'strings':>8} {'meanings':>9} {'lexical':>8} {'semantic':>9}")
    print("-" * 68)
    for (label, _, answers), clusters in zip(CASES, results):
        distinct_strings = len({normalize_answer(a) for a in answers})
        print(
            f"{label:<30} {distinct_strings:>8} {clusters.n_clusters:>9} "
            f"{lexical_diversity(answers):>8.2f} "
            f"{shannon_entropy(clusters.probabilities()):>9.3f}"
        )

    print(
        "\nThe first row is the whole argument: a model that said one thing five ways\n"
        "scores 0.60 on string disagreement and 0.00 on semantic entropy. Measuring\n"
        "uncertainty by surface form mistakes fluency for confusion."
    )


if __name__ == "__main__":
    main()
