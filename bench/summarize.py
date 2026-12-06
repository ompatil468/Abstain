"""Print every number the README quotes, straight from the report files.

    python bench/summarize.py                  # every report in artifacts/
    python bench/summarize.py artifacts/v1     # the first version's, for comparison

Nothing here computes a result; it only reads what `abstain analyze` (and `check`,
`groups`, `drift`) wrote, so a figure in the write-up can be checked against the
file it came from.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def pct(value, digits: int = 1) -> str:
    if value is None or value != value:  # None or NaN
        return "-"
    return f"{100 * value:.{digits}f}%"


def summarize(path: Path) -> None:
    report = json.loads(path.read_text(encoding="utf-8"))
    one = report["one_split"]
    sizes = one["split_sizes"]
    grading = one.get("grading", {})
    print(f"\n=== {path.name}")
    print(
        f"{one['dataset']}: {one['n_records']} questions, target {pct(one['alpha'])}, "
        f"delta {pct(one['delta'], 0)}; split {sizes.get('probe_train', 0)} fit / "
        f"{sizes['calibration']} calibration / {sizes['test']} test"
        + (f"; scorers fitted on {fitted_on(report)}" if report.get("train_store") else "")
    )
    if grading and report.get("grader", "short_answer") != "short_answer":
        # a later grading rule: say which, and what the frozen one makes of the same answers
        print(
            f"graded by the '{report['grader']}' rule. wrong if it answers everything: {pct(report['error_rate'])} "
            f"(the frozen rule would say {pct(1 - grading['accuracy_default_grader'])}, "
            f"exact match alone {pct(1 - grading['accuracy_exact_match'])})"
        )
    elif grading:
        print(
            f"wrong if it answers everything: {pct(1 - grading['accuracy_default_grader'])} "
            f"(exact match alone would say {pct(1 - grading['accuracy_exact_match'])})"
        )
    if report.get("read_labels"):
        print(f"{report['read_labels']} of these answers carry a label that was read, which the rule was not asked about")

    rows = sorted(report["repeated_splits"], key=lambda r: -r["expected_coverage"])
    splits = rows[0]["n_splits"] if rows else 0
    print(f"{splits} random splits:")
    print(f"  {'scorer':<26} {'AUROC':>6} {'certified':>9} {'answers':>8} {'when cert.':>10} {'wrong':>7} {'refuted':>8}")
    for row in rows:
        print(
            f"  {row['name']:<26} {row['mean_auroc']:>6.3f} {pct(row['certified_rate'], 0):>9} "
            f"{pct(row['expected_coverage']):>8} {pct(row['mean_coverage']):>10} "
            f"{pct(row['mean_test_risk']):>7} {pct(row['refuted_rate'], 0):>8}"
        )

    sweep = report.get("alpha_sweep")
    if sweep:
        # older reports predate the blocked/kept pair; show it where it exists
        both_sides = all("wrong_blocked" in row for row in sweep["rows"])
        print(f"targets, scorer {sweep['scorer']}:")
        print(
            f"  {'target':>7} {'certified':>9} {'answers':>8} {'wrong':>7} {'hindsight':>10}"
            + (f" {'wrong blocked':>14} {'right kept':>11}" if both_sides else "")
        )
        for row in sweep["rows"]:
            print(
                f"  {pct(row['alpha']):>7} {pct(row['certified_rate'], 0):>9} "
                f"{pct(row['certified_coverage']):>8} {pct(row['test_risk']):>7} "
                f"{pct(row['oracle_coverage']):>10}"
                + (f" {pct(row['wrong_blocked']):>14} {pct(row['right_kept']):>11}" if both_sides else "")
            )


def fitted_on(report: dict) -> str:
    stores = report["train_store"]
    names = ", ".join(Path(s).stem for s in ([stores] if isinstance(stores, str) else stores))
    size = report.get("train_size")
    return f"{names} ({size} questions)" if size else names


def summarize_check(path: Path) -> None:
    c = json.loads(path.read_text(encoding="utf-8"))
    print(f"\n=== {path.name}")
    print(
        f"{c['certificate']} (promise {pct(c['alpha'])}, threshold {c['threshold']:.4f}, calibrated on "
        f"{c['n_calibration']}) applied unchanged to {c['store']}: {c['n']} questions, "
        f"{pct(c['base_error'])} wrong if all are answered"
        + (f"; graded by the '{c['grader']}' rule" if c.get("grader", "short_answer") != "short_answer" else "")
    )
    print(
        f"  answered {c['answered']} ({pct(c['coverage'])}), {c['errors']} wrong = {pct(c['risk'], 2)} "
        f"(95% upper bound {pct(c['risk_upper_95'], 2)}); promise {c['verdict']}; "
        f"wrong answers blocked {pct(c['wrong_blocked'])}, right answers kept {pct(c['right_kept'])}"
    )


def summarize_grader_effect(path: Path) -> None:
    g = json.loads(path.read_text(encoding="utf-8"))
    print(f"\n=== {path.name}")
    print(f"share graded wrong under the '{g['old']}' rule and under the '{g['new']}' rule, the same answers")
    for row in g["sets"]:
        note = ("   (the rule was read on these)" if row["the_rule_was_read_on_these"]
                else "   (new this round)" if row["new_this_round"] else "")
        print(
            f"  {row['store']:<22} {row['n']:>5}  {pct(row['wrong_old'])} -> {pct(row['wrong_new'])}  "
            f"({row['made_right']} answers made right, {row['made_wrong']} made wrong){note}"
        )


def summarize_text_lookup(path: Path, s: dict) -> None:
    """A lookup over pages the questions were not written from: split by whether the text held the answer."""
    u, r, w = s["wrong_unguarded"], s["ranking"], s["both_ways"]
    print(f"\n=== {path.name}")
    print(
        f"{s['store']}: {s['questions']} questions, each asked with the best {s['passages_handed_over']} of "
        f"{s['passages_searched']} {s['corpus']} passages ({s['mean_words_handed_over']:.0f} words on average): an "
        f"accepted answer is in the text for {pct(s['text_has_an_accepted_answer'])} "
        f"({pct(s['text_has_an_accepted_answer_on_training_questions'])} on the training questions); the best "
        f"passage is from one of the question's own pages for {pct(s['best_passage_from_an_own_page'])}"
    )
    print(
        f"  wrong if everything is answered: {pct(u['looked_up'])} looked up, {pct(u['from_memory'])} from memory; "
        f"looked up and the text has the answer {pct(u['looked_up_when_the_text_has_the_answer'])}, has not "
        f"{pct(u['looked_up_when_it_does_not'])} (from memory on the same two groups: "
        f"{pct(u['from_memory_when_the_text_has_the_answer'])}, {pct(u['from_memory_when_it_does_not'])})"
    )
    print(
        f"  the same questions both ways: {w['right_both_ways']} right both ways, {w['made_right_by_the_lookup']} made "
        f"right by the lookup, {w['made_wrong_by_the_lookup']} made wrong by it, {w['wrong_both_ways']} wrong both ways"
    )
    print(
        f"  ranking: fused tells a wrong answer {r['fused_for_a_wrong_answer']:.3f}; a text without the answer is "
        f"told by ambiguity {r['lookup_ambiguity_for_a_text_without_the_answer']:.3f}, weakness "
        f"{r['lookup_weakness_for_a_text_without_the_answer']:.3f}, fused {r['fused_for_a_text_without_the_answer']:.3f}"
    )
    print("  fused leans on: " + ", ".join(f"{k} {v:+.2f}" for k, v in list(s["fused_weights"].items())[:8]))
    for row in s["promises"]:
        print(
            f"  promise {pct(row['alpha'])}: certified in {row['certified_in']} of {s['splits']}; answered "
            f"{pct(row['answered'])} at {pct(row['wrong'])} wrong; {pct(row['answers_whose_text_had_the_answer'])} of "
            f"the answers had the answer in the text ({pct(row['wrong_when_it_had'])} of them wrong; "
            f"{pct(row['wrong_when_it_had_not'])} of the others); answered "
            f"{pct(row['answered_of_texts_with_the_answer'])} of the questions whose text had the answer, "
            f"{pct(row['answered_of_texts_without'])} of the rest"
        )


def summarize_reading(path: Path) -> None:
    """Labels checked by reading: how the reader's verdicts fell against the rule's."""
    reading = json.loads(path.read_text(encoding="utf-8"))
    if "summary" not in reading:  # the list of what was read, or verdicts nothing has been done with yet
        return
    s = reading["summary"]
    print(f"\n=== {path.name}")
    print(f"{s['read']} answers read ({reading.get('blind', 'not blind')})")
    said = {"graded_wrong": "the rule said wrong", "graded_right": "the rule said right",
            "passed_on_overlap_alone": "  of those, passed on word overlap alone, all read",
            "passed_otherwise_sampled": "  and a sample of the other passed answers"}
    for graded, row in s["verdicts"].items():
        print(f"  {said[graded]} ({sum(row.values())}): plainly right {row['right']}, "
              f"arguable {row['arguable']}, plainly wrong {row['wrong']}")
    if "first_then_second" in s:  # a second reading, set beside the first
        print(f"  the two readings give the same verdict on {s['same_verdict']} of {s['read']}; of the answers the rule failed:")
        for first, row in s["first_then_second"]["graded_wrong"].items():
            print(f"    first reader {first:<8} ({sum(row.values())}): second reader right {row['right']}, "
                  f"arguable {row['arguable']}, wrong {row['wrong']}")
        print(f"  labels changed where both overturn the rule: {s['made_right']} to right, {s['made_wrong']} to wrong "
              f"(the first reading alone: {s['made_right_by_the_first_alone']}, the second alone: "
              f"{s['made_right_by_the_second_alone']})")
        if "made_wrong_among_those_passed_on_overlap_alone" in s:
            print(f"  of the labels changed to wrong, {s['made_wrong_among_those_passed_on_overlap_alone']} were passed "
                  f"on word overlap alone and {s['made_wrong_among_the_sample_of_other_passed_answers']} are in the "
                  "sample of the other passed answers")
        return
    print(f"  labels changed: {s['made_right']} to right, {s['made_wrong']} to wrong")


def summarize_choice(path: Path) -> None:
    """How many passages a question is handed, chosen on training questions."""
    c = json.loads(path.read_text(encoding="utf-8"))
    corpus = c["corpus"]
    print(f"\n=== {path.name}")
    print(f"{corpus['pages']} pages cut into {corpus['passages']} passages (median {corpus['median_words']} words, "
          f"longest {corpus['longest']}); the index builds in {corpus['build_seconds']} s")
    print(f"  on {c['training_questions']} training questions an accepted answer is in the text for "
          + ", ".join(f"{pct(share)} with {k}" for k, share in c["contains_an_accepted_answer"].items())
          + f" passage(s); words handed over: {', '.join(str(v) for v in c['mean_words_handed_over'].values())}")
    print(f"  rule: {c['rule']}. Chosen: {c['chosen']}. Best passage from an own page: "
          f"{pct(c['best_passage_from_an_own_page'])}")


def summarize_lookup(path: Path) -> None:
    s = json.loads(path.read_text(encoding="utf-8"))
    if "text_has_an_accepted_answer" in s:
        return summarize_text_lookup(path, s)
    u, r = s["wrong_unguarded"], s["ranking"]
    print(f"\n=== {path.name}")
    print(
        f"{s['store']}: {s['questions']} questions, each asked with the best of {s['paragraphs_searched']} "
        f"{s['corpus']} paragraphs: the question's own for {pct(s['lookup_right'])} "
        f"({pct(s['lookup_right_on_training_questions'])} on the training questions)"
        + (f"; a paragraph with the answer in it for {pct(s['returned_paragraph_has_the_answer'])} "
           f"({pct(s['has_the_answer_when_lookup_wrong'])} of the ones that were not its own)"
           if "returned_paragraph_has_the_answer" in s else "")
    )
    print(
        f"  wrong if everything is answered: {pct(u['looked_up'])} looked up, {pct(u['from_memory'])} from memory"
        + (f", {pct(u['right_passage_given'])} with the right passage given" if "right_passage_given" in u else "")
        + f"; looked up and the lookup right {pct(u['looked_up_when_lookup_right'])}, the lookup wrong "
        f"{pct(u['looked_up_when_lookup_wrong'])}"
        + (f"; the paragraph has the answer {pct(u['looked_up_when_paragraph_has_the_answer'])}, has not "
           f"{pct(u['looked_up_when_it_does_not'])}" if "looked_up_when_it_does_not" in u else "")
    )
    if "wrong_looked_up_but_right_when_given" in s:
        print(
            f"  of the wrong answers, {s['wrong_looked_up_but_right_when_given']} were right when the passage was "
            f"given and {s['wrong_looked_up_and_wrong_when_given']} were wrong then too"
        )
    print(f"  {s['right_although_lookup_wrong']} answers are right although the lookup did not return the own paragraph")
    print(
        f"  ranking: fused tells a wrong answer {r['fused_for_a_wrong_answer']:.3f}; a wrong lookup is told by "
        f"ambiguity {r['lookup_ambiguity_for_a_wrong_lookup']:.3f}, weakness "
        f"{r['lookup_weakness_for_a_wrong_lookup']:.3f}, fused {r['fused_for_a_wrong_lookup']:.3f}"
    )
    print("  fused leans on: " + ", ".join(f"{k} {v:+.2f}" for k, v in list(s["fused_weights"].items())[:8]))
    for row in s["promises"]:
        print(
            f"  promise {pct(row['alpha'])}: certified in {row['certified_in']} of {s['splits']}; answered "
            f"{pct(row['answered'])} at {pct(row['wrong'])} wrong; {pct(row['answers_from_a_right_lookup'])} of the "
            f"answers had the right paragraph ({pct(row['wrong_when_lookup_right'])} of them wrong; "
            f"{pct(row['wrong_when_lookup_wrong'])} of the others); answered "
            f"{pct(row['answered_of_right_lookups'])} of right lookups, {pct(row['answered_of_wrong_lookups'])} of wrong ones"
        )


def summarize_groups(path: Path) -> None:
    g = json.loads(path.read_text(encoding="utf-8"))
    print(f"\n=== {path.name}")
    o = g["overall"]
    print(
        f"scorer {g['scorer']}, target {pct(g['alpha'])}, {g['splits']} splits. One threshold: "
        f"{pct(o['marginal_coverage'])} answered, {pct(o['marginal_risk'])} wrong. One per group: "
        f"{pct(o['grouped_coverage'])} answered, {pct(o['grouped_risk'])} wrong."
    )
    print(f"  {'type':<10} {'n':>5} {'answered':>9} {'wrong':>7}   {'own cert.':>9} {'answered':>9} {'wrong':>7}")
    for row in g["groups"]:
        print(
            f"  {row['group']:<10} {row['n']:>5} {pct(row['marginal_coverage']):>9} "
            f"{pct(row['marginal_risk']):>7}   {pct(row['grouped_certified_rate'], 0):>9} "
            f"{pct(row['grouped_coverage']):>9} {pct(row['grouped_risk']):>7}"
            + (f"   in {row['calibrated_as']}" if row.get("calibrated_as", row["group"]) != row["group"] else "")
        )
    for row in g.get("policy_groups", []):
        print(
            f"  group {row['group']} ({', '.join(row['members'])}; n={row['n']}): one threshold "
            f"{pct(row['marginal_coverage'])} answered at {pct(row['marginal_risk'])} wrong; own threshold "
            f"certified in {pct(row['grouped_certified_rate'], 0)} of splits, "
            f"{pct(row['grouped_coverage'])} answered at {pct(row['grouped_risk'])} wrong"
        )


def summarize_drift(path: Path) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    print(f"\n=== {path.name}")
    print(f"scorer {d['scorer']}, promise {pct(d['alpha'])}; KS {d['ks_statistic']:.3f}, p {d['ks_p_value']:.2g}")
    for name, label in (("fixed", "frozen threshold"), ("adaptive", "adaptive threshold")):
        cells = []
        for when in ("before", "after"):
            cell = d["phases"][name][when]
            rate = pct(cell["errors"] / cell["answered"]) if cell["answered"] else "-"
            cells.append(f"{when} the shift answered {cell['answered']}, {rate} wrong")
        print(f"  {label}: " + "; ".join(cells))


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("artifacts")
    reports = sorted(folder.glob("*_report.json"))
    if not reports:
        raise SystemExit(f"no *_report.json files in {folder}")
    for path in reports:
        summarize(path)
    for pattern, show in (
        ("check_*.json", summarize_check),
        ("*_groups*_alpha*.json", summarize_groups),
        ("drift_*.json", summarize_drift),
        ("grader_effect.json", summarize_grader_effect),
        ("*_by_lookup.json", summarize_lookup),
        ("label_reading*.json", summarize_reading),
        ("lookup_choice.json", summarize_choice),
    ):
        for path in sorted(folder.glob(pattern)):
            show(path)


if __name__ == "__main__":
    main()
