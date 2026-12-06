"""Round 5's runner: explanation questions under two graders, and questions whose passage was looked up.

bench/analyze_round5.py end to end on toy stores named like the real ones: no
model, no judge, no index of real paragraphs.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from abstain import cli
from test_cli import write_looked_up_store, write_store
from test_round4_tools import load_script, read

CLAUSE = ["Lyon was where the old capital of the kingdom stood for centuries"]
PART_G, PART_I, LOOKED_UP_EACH, POOL_EACH, BEFORE = 12, 7, 5, 7, 5


def rewrite(path, change):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    Path(path).write_text("".join(json.dumps(change(i, row)) + "\n" for i, row in enumerate(rows)), encoding="utf-8")


def clause_references(path, every=3):
    """Give some wrongly answered questions a reference that is a whole clause with the answer inside it."""
    rewrite(path, lambda i, row: dict(row, gold=CLAUSE) if i % every == 0 and row["greedy"]["text"] == "Lyon" else row)


class TestRound5Runner:
    # name -> (questions, what its ids start with)
    GIVEN = {
        "squad_explain_fresh2": (900, None), "squad_open_train": (300, None), "squad_open": (300, None),
        "sciq_open_train": (250, None), "sciq_open": (250, None),
        # the sets an earlier round reported; the general ones share their ids with the looked-up set
        "squad_open_fresh": (700, None), "squad_closed_fresh": (600, None), "sciq_open_fresh": (200, None),
        "sciq_fresh": (600, "sciq:train:"), "sciq_open_fresh2": (400, None), "trivia_fresh": (200, None),
        "squad_explain_fresh": (300, None),
        # round 4's score for its mix was fitted on every kind, the from-memory ones included
        "sciq_train": (250, None), "sciq": (250, None), "squad_closed_train": (250, None), "squad_closed": (200, None),
    }
    LOOKED_UP = {
        "squad_lookup_train": (400, None), "squad_lookup_fresh": (600, None),
        "sciq_lookup_train": (300, None), "sciq_lookup_fresh": (500, "sciq_lookup:train:"),
    }

    @pytest.fixture
    def runner(self, tmp_path, monkeypatch):
        module = load_script("analyze_round5")
        round4, round5 = tmp_path / "round4", tmp_path / "round5"
        monkeypatch.setattr(module, "ARTIFACTS", tmp_path)
        monkeypatch.setattr(module, "ROUND4", round4)
        monkeypatch.setattr(module, "ROUND5", round5)
        monkeypatch.setattr(module, "EARLIER_EXPLANATION", round4 / "squad_open_fresh_explanation.jsonl")
        monkeypatch.setattr(module, "EXPECTED", {"squad_explain_fresh2": 900,
                                                 **{name: n for name, (n, _) in self.LOOKED_UP.items()}})
        monkeypatch.setattr(module, "PROMISES", {
            "squad_explain_fresh2": ["0.001", "0.15", "0.20"], "sciq_open_both_draws": ["0.10", "0.15"],
            "squad_lookup_fresh": ["0.001", "0.10", "0.20"], "sciq_lookup_fresh": ["0.001", "0.10", "0.20"],
            "mixed_lookup": ["0.10", "0.15"], "every_kind": ["0.10", "0.15"], "mixed_memory": ["0.10", "0.15"],
        })
        monkeypatch.setattr(module, "SPLITS", 5)
        monkeypatch.setattr(module, "corpus_size", lambda corpus: {"squad": 4, "sciq": 3}[corpus])
        monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
        for i, (name, (n, prefix)) in enumerate(self.GIVEN.items()):
            write_store(tmp_path / f"{name}.jsonl", n, seed=50 + i, prefix=prefix or f"{name}:")
        for i, (name, (n, prefix)) in enumerate(self.LOOKED_UP.items()):
            write_looked_up_store(tmp_path / f"{name}.jsonl", n, seed=70 + i, prefix=prefix or f"{name}:")
        round4.mkdir()
        write_store(round4 / "squad_open_fresh_explanation.jsonl", 240, seed=90, prefix="earlier:")
        for path in (tmp_path / "squad_explain_fresh2.jsonl", tmp_path / "squad_open_train.jsonl",
                     round4 / "squad_open_fresh_explanation.jsonl"):
            clause_references(path)
        return module

    def test_every_step_runs_once_and_is_not_redone(self, runner, tmp_path, capsys):
        outcome = runner.main(["--no-semantic"])
        plan = runner.steps("fallback", None, True)
        assert list(outcome) == [name for name, _, _ in plan]
        # with two promises for each pooled set here, part I and each pool are a step shorter than in the protocol
        assert len(plan) == PART_G + (PART_I - 2) + 2 * LOOKED_UP_EACH + BEFORE + 2 * POOL_EACH
        assert set(outcome.values()) == {"ok"}, outcome
        round5 = tmp_path / "round5"
        assert all(output.exists() and output.parent == round5 for _, output, _ in plan)
        assert len({output for _, output, _ in plan}) == len(plan)

        # part G, steps 1 and 2: the same questions and the same recipe under each grader
        old = read(round5 / "squad_explain_fresh2_alpha0.15_fallback_report.json")
        new = read(round5 / "squad_explain_fresh2_clause_alpha0.15_fallback_report.json")
        assert (old["grader"], new["grader"]) == ("short_answer", "clause")
        assert old["train_store"] == new["train_store"]
        assert [Path(s).stem for s in old["train_store"]] == ["squad_open_train", "squad_open"]
        assert old["one_split"]["split_sizes"] == new["one_split"]["split_sizes"]
        assert new["error_rate"] < old["error_rate"]  # the clause references are no longer all wrong

        # step 3: a certificate under each grader at the strictest promise that can be issued
        for name, grader in (("squad_explain_fresh2", None), ("squad_explain_fresh2_clause", "clause")):
            certificate = read(round5 / f"{name}.calib.json")
            assert certificate["alpha"] == 0.15 and certificate["n_calibration"] == 900
            assert certificate.get("grader") == grader
        assert "no certificate at 0.1%" in (round5 / "analysis.log").read_text(encoding="utf-8")
        by_the_old_certificate = read(round5 / "check_squad_explain_fresh2_on_squad_open_fresh_explanation.json")
        assert by_the_old_certificate["grader"] == "short_answer" and by_the_old_certificate["n"] == 240
        by_new = read(round5 / "check_squad_explain_fresh2_clause_on_squad_open_fresh_explanation.json")
        by_old = read(round5 / "check_squad_explain_fresh2_clause_on_squad_open_fresh_explanation_old_grader.json")
        assert (by_new["grader"], by_old["grader"]) == ("clause", "short_answer")
        # the same certificate answers the same questions; only the verdict on them differs
        assert (by_new["answered"], by_new["threshold"], by_new["n"]) == (by_old["answered"], by_old["threshold"], 240)
        assert by_new["errors"] <= by_old["errors"] and by_new["base_error"] < by_old["base_error"]

        # step 4: grading only, for every set an earlier round reported
        effect = read(round5 / "grader_effect.json")
        rows = {row["store"]: row for row in effect["sets"]}
        assert list(rows) == [*runner.REPORTED_FRESH, "squad_explain_fresh2"]
        assert all(row["made_wrong"] == 0 for row in rows.values())  # the new rule only ever adds
        assert rows["squad_explain_fresh2"]["made_right"] > 0 and rows["squad_explain_fresh2"]["new_this_round"]
        assert rows["squad_explain_fresh2"]["wrong_new"] == pytest.approx(new["error_rate"])
        assert rows["trivia_fresh"]["made_right"] == 0 and rows["trivia_fresh"]["wrong_old"] == rows["trivia_fresh"]["wrong_new"]
        assert rows["squad_explain_fresh"]["the_rule_was_read_on_these"]

        # part I: both draws as one set, each record marked with its draw, the fresh test's score
        both = [json.loads(line) for line in (round5 / "sciq_open_both_draws.jsonl").open(encoding="utf-8")]
        assert {d: sum(row["group"] == d for row in both) for d in ("first_draw", "second_draw")} == {
            "first_draw": 200, "second_draw": 400}
        science = read(round5 / "sciq_open_both_draws_alpha0.1_fallback_report.json")
        assert [Path(s).stem for s in science["train_store"]] == ["sciq_open_train", "sciq_open"]
        assert science["one_split"]["n_records"] == 600
        draws = read(round5 / "sciq_open_both_draws_groups_alpha0.1.json")
        assert {g["group"]: g["n"] for g in draws["groups"]} == {"first_draw": 200, "second_draw": 400}

        # part F: fitted on the looked-up training questions, with the two lookup scores
        looked = read(round5 / "squad_lookup_fresh_alpha0.1_fallback_report.json")
        assert [Path(s).stem for s in looked["train_store"]] == ["squad_lookup_train"]
        assert "lookup_ambiguity" in {row["name"] for row in looked["repeated_splits"]}
        certificate = read(round5 / "squad_lookup_fresh.calib.json")
        assert certificate["alpha"] == 0.10 and certificate["passage"] == "looked_up"
        split = read(round5 / "squad_lookup_fresh_by_lookup.json")
        assert (split["questions"], split["corpus"], split["paragraphs_searched"], split["splits"]) == (600, "squad", 4, 5)
        assert [row["alpha"] for row in split["promises"]] == [0.001, 0.10, 0.20]
        assert split["promises"][0]["certified_in"] == 0 and split["promises"][0]["answered"] == 0.0
        ten = split["promises"][1]
        counts = ten["counts"]
        assert counts["test"] == 5 * 240 and counts["test_hit"] + counts["test_miss"] == counts["test"]
        assert counts["answered_hit"] + counts["answered_miss"] == counts["answered"]
        assert ten["answered"] == pytest.approx(counts["answered"] / counts["test"])
        # in the toy store a wrong lookup is a wrong answer, and both look ambiguous: it is rarely answered
        assert ten["answered_of_right_lookups"] > ten["answered_of_wrong_lookups"]
        unguarded = split["wrong_unguarded"]
        assert unguarded["looked_up_when_lookup_wrong"] == 1.0 and unguarded["looked_up_when_lookup_right"] == 0.0
        assert {"from_memory", "right_passage_given", "looked_up_when_it_does_not"} <= set(unguarded)
        assert split["ranking"]["lookup_ambiguity_for_a_wrong_lookup"] > 0.9
        assert "lookup_ambiguity" in split["fused_weights"]
        wrong = split["wrong_looked_up_but_right_when_given"] + split["wrong_looked_up_and_wrong_when_given"]
        assert wrong == round(unguarded["looked_up"] * 600)
        assert 0 < split["has_the_answer_when_lookup_wrong"] < 1 and split["returned_paragraph_has_the_answer"] < 1

        # part H, step 1: the same for science, beside the same questions from memory; no right-passage figure
        science_split = read(round5 / "sciq_lookup_fresh_by_lookup.json")
        assert (science_split["questions"], science_split["corpus"], science_split["paragraphs_searched"]) == (500, "sciq", 3)
        assert "from_memory" in science_split["wrong_unguarded"]
        assert "right_passage_given" not in science_split["wrong_unguarded"]
        assert "wrong_looked_up_but_right_when_given" not in science_split
        assert read(round5 / "sciq_lookup_fresh.calib.json")["passage"] == "looked_up"

        # step 2, what it is compared with: the same science questions answered from memory, round 4's score
        before = [json.loads(line) for line in (round5 / "mixed_memory.jsonl").open(encoding="utf-8")]
        memory = [row["qid"] for row in before if row["group"] == "science_memory"]
        assert len(memory) == 500 and len(before) == 1400  # 600 were answered from memory; 500 of them looked up
        looked_up_keys = {json.loads(line)["qid"].split(":", 1)[1]
                          for line in (tmp_path / "sciq_lookup_fresh.jsonl").open(encoding="utf-8")}
        assert {qid.split(":", 1)[1] for qid in memory} == looked_up_keys
        earlier = read(round5 / "mixed_memory_alpha0.1_fallback_report.json")
        assert len(earlier["train_store"]) == 8 and earlier["one_split"]["n_records"] == 1400
        assert {g["group"] for g in read(round5 / "mixed_memory_groups_alpha0.1.json")["groups"]} == {
            "general_passage", "science_passage", "science_memory"}

        # step 2: round 4's mix with the from-memory kind looked up; one score for every question with a passage
        pool = [json.loads(line) for line in (round5 / "mixed_lookup.jsonl").open(encoding="utf-8")]
        kinds = lambda rows: {k: sum(row["group"] == k for row in rows) for k in {row["group"] for row in rows}}  # noqa: E731
        assert kinds(pool) == {"general_passage": 700, "science_passage": 200, "science_lookup": 500}
        mixed = read(round5 / "mixed_lookup_alpha0.1_fallback_report.json")
        assert [Path(s).stem for s in mixed["train_store"]] == [
            "squad_open_train", "squad_open", "sciq_open_train", "sciq_open", "squad_lookup_train", "sciq_lookup_train"]
        assert mixed["one_split"]["n_records"] == 1400
        apart = read(round5 / "mixed_lookup_groups_merged_alpha0.1.json")
        assert {g["group"]: sorted(g["members"]) for g in apart["policy_groups"]} == {
            "given": ["general_passage", "science_passage"], "looked_up": ["science_lookup"]}

        # step 3: every kind, each question once: a general question that was looked up is not also handed over
        every = [json.loads(line) for line in (round5 / "every_kind.jsonl").open(encoding="utf-8")]
        assert kinds(every) == {"general_passage": 100, "general_lookup": 600, "science_passage": 200,
                                "science_lookup": 500}
        general = [row["qid"].split(":", 1)[1] for row in every if row["group"].startswith("general")]
        assert len(general) == len(set(general)) == 700
        by_kind = read(round5 / "every_kind_groups_alpha0.1.json")
        assert {g["group"] for g in by_kind["groups"]} == set(kinds(every))
        assert all(row["meta"]["question_type"] in ("who", "what", "when") for row in every)

        capsys.readouterr()
        again = runner.main(["--no-semantic"])
        assert set(again.values()) == {"already done"}

    def test_the_real_plan_has_the_steps_the_protocol_lists(self, tmp_path, monkeypatch):
        module = load_script("analyze_round5")
        plan = module.steps("fallback", None)
        assert len(plan) == PART_G + PART_I + 2 * LOOKED_UP_EACH + BEFORE + 2 * POOL_EACH == 48
        names = [name for name, _, _ in plan]
        assert names[:3] == ["squad_explain_fresh2 at 0.05", "squad_explain_fresh2 at 0.075", "squad_explain_fresh2 at 0.10"]
        assert "sciq_open_both_draws at 0.03" in names and "squad_lookup_fresh at 0.20" in names
        assert "every_kind at 0.05, given and looked up apart" in names
        assert module.EXPECTED == {"squad_explain_fresh2": 2240, "squad_lookup_fresh": 2000, "squad_lookup_train": 1000,
                                   "sciq_lookup_fresh": 3002, "sciq_lookup_train": 800}
        assert all(output.parent == module.ROUND5 for _, output, _ in plan)

    def test_the_number_summary_reads_every_kind_of_file_the_round_writes(self, runner, tmp_path, capsys, monkeypatch):
        runner.main(["--no-semantic"])
        spec = importlib.util.spec_from_file_location(
            "summarize", Path(__file__).parent.parent / "bench" / "summarize.py")
        summarize = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(summarize)
        capsys.readouterr()
        monkeypatch.setattr(sys, "argv", ["summarize.py", str(tmp_path / "round5")])
        summarize.main()
        out = capsys.readouterr().out
        assert "graded by the 'clause' rule" in out
        assert "share graded wrong under the 'short_answer' rule and under the 'clause' rule" in out
        assert "(the rule was read on these)" in out and "(new this round)" in out
        assert "squad_lookup_fresh: 600 questions, each asked with the best of 4 squad paragraphs" in out
        assert "sciq_lookup_fresh: 500 questions, each asked with the best of 3 sciq paragraphs" in out
        assert "with the right passage given" in out and "promise 10.0%: certified in 5 of 5" in out
        assert "group looked_up (science_lookup; n=500)" in out

    def test_half_a_question_set_is_not_analysed(self, runner, tmp_path):
        path = tmp_path / "squad_lookup_fresh.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        path.write_text("".join(lines[:300]), encoding="utf-8")  # generation still under way
        outcome = runner.main(["--no-semantic", "--only", "squad_lookup_fresh", "every_kind"])
        assert set(outcome.values()) == {"skipped"} and len(outcome) == LOOKED_UP_EACH + POOL_EACH
        assert "mixed_memory at 0.10" not in outcome  # not asked for by --only
        log = (tmp_path / "round5" / "analysis.log").read_text(encoding="utf-8")
        assert "squad_lookup_fresh has 300 of 600 questions" in log
        assert sorted(p.name for p in (tmp_path / "round5").iterdir()) == ["analysis.log"]

    def test_what_needs_no_looked_up_question_does_not_wait_for_one(self, runner, tmp_path):
        for name in self.LOOKED_UP:
            (tmp_path / f"{name}.jsonl").unlink()
        outcome = runner.main(["--no-semantic"])
        done = [name for name, state in outcome.items() if state == "ok"]
        assert len(done) == PART_G + PART_I - 2
        assert all(state == "skipped" for name, state in outcome.items() if name not in done)
        assert all("lookup" in name or "every_kind" in name or "mixed_memory" in name
                   for name, state in outcome.items() if state == "skipped")

    def test_without_a_certificate_there_is_nothing_to_check(self, runner, tmp_path, monkeypatch):
        monkeypatch.setitem(runner.PROMISES, "squad_explain_fresh2", ["0.001"])
        outcome = runner.main(["--no-semantic", "--only", "certificate"])
        assert outcome["explanation certificate, new grader"] == "ran, but wrote nothing"
        assert outcome["new-grader certificate on the fresh test's explanation questions"] == "skipped"
        assert outcome["new-grader certificate on those questions, graded by the old rule"] == "skipped"

    def test_the_grading_table_never_regrades_an_earlier_round(self, runner, tmp_path):
        """Step 4 writes one file of its own; no report of an earlier set appears in round 5's folder."""
        runner.main(["--no-semantic", "--only", "grading rule"])
        written = sorted(p.name for p in (tmp_path / "round5").iterdir())
        assert written == ["analysis.log", "grader_effect.json"]

    def test_a_looked_up_question_missing_from_the_other_set_stops_the_comparison(self, runner, tmp_path):
        path = tmp_path / "squad_closed_fresh.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        path.write_text("".join(lines[:-1]), encoding="utf-8")
        outcome = runner.main(["--no-semantic", "--only", "squad_lookup_fresh, by whether"])
        assert "1 looked-up questions are not in squad_closed_fresh" in next(iter(outcome.values()))
