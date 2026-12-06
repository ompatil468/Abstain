"""Round 6: quiz questions with passages looked up among Wikipedia pages, and the runner for the round.

No model, no judge and no download: the pages are a toy file written here, and
bench/analyze_round6.py runs end to end on toy stores named like the real ones.
"""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from abstain import cli, data
from abstain.data import load_examples
from abstain.retrieval import Paragraphs, passages_of, trivia_paragraphs
from test_cli import write_looked_up_store, write_store
from test_round4_tools import load_script, read
from test_round5_tools import clause_references, rewrite


def questions(report):
    """How many questions an analysis was run on: its one partition, added up."""
    return sum(report["one_split"]["split_sizes"].values())


class TestPassagesOf:
    def test_a_page_is_cut_into_whole_sentences_up_to_the_limit(self):
        page = " ".join(f"Sentence {i} has exactly six words." for i in range(10))
        out = passages_of(page, words=24)
        assert all(len(p.split()) <= 24 for p in out)
        assert " ".join(out) == page
        assert all(p.endswith("words.") for p in out)

    def test_a_heading_stays_with_the_text_after_it(self):
        out = passages_of("History\n" + " ".join(["word"] * 29) + ".", words=30)
        assert len(out) == 1 and out[0].startswith("History word")

    def test_a_passage_is_closed_before_the_sentence_that_would_overfill_it(self):
        first, second = " ".join(["one"] * 24) + ".", " ".join(["two"] * 20) + "."
        assert passages_of(f"{first} {second}", words=30) == [first, second]

    def test_a_sentence_longer_than_the_limit_is_cut_by_words(self):
        out = passages_of("Short one. " + " ".join(["cell"] * 25), words=10)
        assert out[0] == "Short one." and [len(p.split()) for p in out[1:]] == [10, 10, 5]

    def test_blank_lines_and_an_empty_page_give_nothing(self):
        assert passages_of("") == [] and passages_of("\n\n  \n") == []


class TestHandingOverSeveral:
    PARAGRAPHS = ["Paris is the capital of France.", "The capital of France has a tower in Paris.",
                  "Oslo is the capital of Norway.", "Bread is baked from flour."]

    def test_the_best_passages_are_joined_in_rank_order(self):
        one, two = Paragraphs(self.PARAGRAPHS), Paragraphs(self.PARAGRAPHS, join=2)
        question = "What is the capital of France called Paris?"
        ranked = sorted(range(4), key=lambda i: -one.scores(question)[i])
        found = two.find(question)
        assert found.passage == f"{self.PARAGRAPHS[ranked[0]]}\n\n{self.PARAGRAPHS[ranked[1]]}"
        assert found.passage.startswith(one.find(question).passage)

    def test_the_scores_kept_beside_them_do_not_change(self):
        one, three = Paragraphs(self.PARAGRAPHS), Paragraphs(self.PARAGRAPHS, join=3)
        a, b = one.find("capital of Norway"), three.find("capital of Norway")
        assert (a.score, a.runner_up, a.terms, a.index, a.title) == (b.score, b.runner_up, b.terms, b.index, b.title)

    def test_a_passage_that_shares_no_word_with_the_question_is_left_out(self):
        found = Paragraphs(self.PARAGRAPHS, join=4).find("Norway")
        assert found.passage == "Oslo is the capital of Norway."

    def test_a_question_that_matches_nothing_still_gets_one_passage(self):
        assert Paragraphs(self.PARAGRAPHS, join=3).find("zebra").passage == self.PARAGRAPHS[0]

    def test_one_is_the_default_and_none_is_refused(self):
        assert Paragraphs(self.PARAGRAPHS).join == 1
        with pytest.raises(ValueError):
            Paragraphs(self.PARAGRAPHS, join=0)


def quiz_file(path, n=12):
    """A toy copy of TriviaQA's Wikipedia file: question i is answered on page i, and one page is shared."""
    rows = []
    for i in range(n):
        rows.append({
            "question": f"Which thing is numbered {i} in the list?",
            "question_id": f"q_{i:02d}" if i else "tc_1",
            "answer": {"value": f"Answer{i}", "aliases": [f"Answer{i}", f"the answer {i}"]},
            "entity_pages": {
                "title": [f"Page {i}", "Shared page"],
                "wiki_context": [f"Heading\nThe thing numbered {i} in the list is Answer{i}. It is not anything else.",
                                 "A page that every question was given. It mentions no thing at all."],
            },
        })
    pq.write_table(pa.Table.from_pylist(rows), path)
    return str(path)


@pytest.fixture
def quiz(tmp_path, monkeypatch):
    path = quiz_file(tmp_path / "pages.parquet")
    monkeypatch.setattr(data, "trivia_wiki_file", lambda: path)
    monkeypatch.setattr(data, "TRIVIA_WIKI_FRESH", 6)
    trivia_paragraphs.cache_clear()
    yield path
    trivia_paragraphs.cache_clear()


class TestQuizQuestions:
    def test_from_memory_they_have_no_passage_and_every_accepted_answer(self, quiz):
        out = load_examples("trivia_wiki_fresh", 6)
        assert len(out) == 6 and not any(e.context for e in out)
        assert all(e.qid.startswith("trivia:validation:q_") and e.dataset == "trivia_wiki_fresh" for e in out)
        number = out[0].qid.rsplit("_", 1)[1].lstrip("0") or "0"
        assert out[0].gold == [f"Answer{number}", f"the answer {number}"]

    def test_the_order_is_fixed_and_the_printed_question_is_never_used(self, quiz):
        everything = load_examples("trivia_wiki_fresh", 100)
        assert len(everything) == 11 and "trivia:validation:tc_1" not in {e.qid for e in everything}
        assert [e.qid for e in everything[:6]] == [e.qid for e in load_examples("trivia_wiki_fresh", 6)]
        assert [e.qid for e in everything] != sorted(e.qid for e in everything)  # shuffled

    def test_the_corpus_is_every_page_once_cut_into_passages(self, quiz):
        corpus = trivia_paragraphs()
        assert len(corpus) == 12 + 1 and corpus.titles.count("Shared page") == 1
        assert corpus.join == 3

    def test_looked_up_they_are_the_same_questions_with_what_the_lookup_found(self, quiz):
        memory, looked = load_examples("trivia_wiki_fresh", 6), load_examples("trivia_lookup_fresh", 6)
        assert [e.qid.split(":", 1)[1] for e in looked] == [e.qid.split(":", 1)[1] for e in memory]
        assert [e.question for e in looked] == [e.question for e in memory] and [e.gold for e in looked] == [e.gold for e in memory]
        assert all(e.qid.startswith("trivia_lookup:validation:") and e.dataset == "trivia_lookup_fresh" for e in looked)
        for example in looked:
            found = example.meta["lookup"]
            assert set(found) == {"score", "runner_up", "terms", "title", "hit", "has_answer"}
            assert found["hit"] and found["has_answer"] and example.gold[0] in example.context
            assert example.context.count("\n\n") == 2  # three passages

    def test_a_best_passage_from_someone_elses_page_is_not_a_hit(self, quiz):
        corpus = Paragraphs(["The thing numbered in the list is here."], ["Nobody's page"])
        looked = data._trivia_looked_up(3, start=0, seed=0, name="x", paragraphs=corpus)
        assert [e.meta["lookup"]["hit"] for e in looked] == [False] * 3
        assert [e.meta["lookup"]["has_answer"] for e in looked] == [False] * 3

    def test_the_training_questions_are_the_ones_after_the_evaluation_questions(self, quiz):
        fresh, train = load_examples("trivia_lookup_fresh", 6), load_examples("trivia_lookup_train", 100)
        assert len(train) == 5 and not {e.qid for e in fresh} & {e.qid for e in train}
        assert {e.dataset for e in train} == {"trivia_lookup_train"}


class TestChoosingHowManyPassages:
    @pytest.fixture
    def choose(self):
        return load_script("choose_lookup").choose

    def test_each_further_passage_has_to_add_five_points(self, choose):
        assert choose({1: 0.556, 2: 0.677, 3: 0.743}) == 3
        assert choose({1: 0.50, 2: 0.56, 3: 0.58}) == 2
        assert choose({1: 0.50, 2: 0.549, 3: 0.58}) == 1

    def test_three_cannot_be_reached_past_a_second_that_added_too_little(self, choose):
        assert choose({1: 0.50, 2: 0.52, 3: 0.70}) == 1


class TestRound6Runner:
    # name -> (questions, what its ids start with)
    GIVEN = {
        "squad_explain_fresh": (500, None), "squad_explain_fresh2": (400, None),
        "squad_open_train": (300, None), "squad_open": (300, None), "sciq_open_train": (250, None), "sciq_open": (250, None),
        "squad_open_fresh": (700, "general:"), "sciq_open_fresh": (200, None),
        "trivia_train": (300, None), "trivia_wiki_fresh": (500, "trivia:validation:"),
    }
    LOOKED_UP = {
        "squad_lookup_train": (300, None), "sciq_lookup_train": (300, None), "trivia_lookup_train": (300, None),
        "squad_lookup_fresh": (300, "general_lookup:"), "sciq_lookup_fresh": (400, None),
        "trivia_lookup_fresh": (500, "trivia_lookup:validation:"),
    }

    @pytest.fixture
    def runner(self, tmp_path, monkeypatch):
        module = load_script("analyze_round6")
        round4, round5, round6 = tmp_path / "round4", tmp_path / "round5", tmp_path / "round6"
        for name, value in (("ARTIFACTS", tmp_path), ("ROUND4", round4), ("ROUND5", round5), ("ROUND6", round6)):
            monkeypatch.setattr(module, name, value)
        monkeypatch.setattr(module, "EARLIER_EXPLANATION", round4 / "squad_open_fresh_explanation.jsonl")
        monkeypatch.setattr(module, "EXPECTED", {"trivia_wiki_fresh": 500, "trivia_lookup_fresh": 500,
                                                 "trivia_lookup_train": 300})
        monkeypatch.setattr(module, "PROMISES", {
            "trivia_wiki_fresh": ["0.15", "0.20"], "trivia_lookup_fresh": ["0.10", "0.20"],
            "anything": ["0.10", "0.15"], "mixed_lookup": ["0.10", "0.15"],
        })
        monkeypatch.setattr(module, "EXPLAIN_PROMISE", "0.15")
        monkeypatch.setattr(module, "EXPLAIN_SWEEP", "0.10,0.15")
        monkeypatch.setattr(module, "QUIZ_SWEEP", "0.10,0.20")
        monkeypatch.setattr(module, "QUIZ_CERTIFICATE", "0.20")
        monkeypatch.setattr(module, "MIXED_CERTIFICATE", "0.15")
        monkeypatch.setattr(module, "SPLITS", 5)
        monkeypatch.setattr(module, "corpus", lambda: (40, 3))
        monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
        for i, (name, (n, prefix)) in enumerate(self.GIVEN.items()):
            write_store(tmp_path / f"{name}.jsonl", n, seed=50 + i, prefix=prefix or f"{name}:")
        for i, (name, (n, prefix)) in enumerate(self.LOOKED_UP.items()):
            write_looked_up_store(tmp_path / f"{name}.jsonl", n, seed=70 + i, prefix=prefix or f"{name}:")
        round4.mkdir(), round5.mkdir()
        write_store(round4 / "squad_open_fresh_explanation.jsonl", 240, seed=90, prefix="earlier:")
        for path in (tmp_path / "squad_explain_fresh.jsonl", tmp_path / "squad_explain_fresh2.jsonl",
                     tmp_path / "squad_open_train.jsonl", round4 / "squad_open_fresh_explanation.jsonl"):
            clause_references(path)
        # round 5's mixed set: questions that brought a passage, and science questions looked up
        write_store(round5 / "given.jsonl", 500, seed=95, prefix="given:")
        write_looked_up_store(round5 / "found.jsonl", 400, seed=96, prefix="found:")
        rewrite(round5 / "given.jsonl", lambda i, row: dict(row, group=["general_passage", "science_passage"][i % 2]))
        rewrite(round5 / "found.jsonl", lambda i, row: dict(row, group="science_lookup"))
        # part N: a store where a reader overturned the rule on some answers it had failed
        round6.mkdir()
        write_store(round6 / "explain_both_draws_read.jsonl", 900, seed=97, prefix="read:")
        rewrite(round6 / "explain_both_draws_read.jsonl", lambda i, row: dict(
            row, meta={**row["meta"], "read_label": True}) if i % 2 == 0 and row["greedy"]["text"] == "Lyon" else row)
        (round5 / "mixed_lookup.jsonl").write_text(
            (round5 / "given.jsonl").read_text(encoding="utf-8") + (round5 / "found.jsonl").read_text(encoding="utf-8"),
            encoding="utf-8")
        # parts P and O: the stores where two readings agreed, fewer labels than one reading changed
        write_store(round6 / "explain_both_draws_read_twice.jsonl", 900, seed=97, prefix="read:")
        rewrite(round6 / "explain_both_draws_read_twice.jsonl", lambda i, row: dict(
            row, meta={**row["meta"], "read_label": True}) if i % 4 == 0 and row["greedy"]["text"] == "Lyon" else row)
        (round6 / "mixed_lookup_read_twice.jsonl").write_text(
            (round5 / "mixed_lookup.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
        rewrite(round6 / "mixed_lookup_read_twice.jsonl", lambda i, row: dict(
            row, meta={**row["meta"], "read_label": True}) if i % 2 == 0 and row["greedy"]["text"] == "Lyon" else row)
        # part Q: the looked-up quiz questions, the same way
        (round6 / "trivia_lookup_fresh_read_twice.jsonl").write_text(
            (tmp_path / "trivia_lookup_fresh.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
        rewrite(round6 / "trivia_lookup_fresh_read_twice.jsonl", lambda i, row: dict(
            row, meta={**row["meta"], "read_label": True}) if i % 2 == 0 and row["greedy"]["text"] == "Lyon" else row)
        return module

    def test_every_step_runs_once_and_is_not_redone(self, runner, tmp_path, capsys):
        outcome = runner.main(["--no-semantic"])
        plan = runner.steps("fallback", None, True)
        assert list(outcome) == [name for name, _, _ in plan]
        assert set(outcome.values()) == {"ok"}, outcome
        round6 = tmp_path / "round6"
        assert all(output.exists() and output.parent == round6 for _, output, _ in plan)
        assert len({output for _, output, _ in plan}) == len(plan)

        # part K: both draws as one set, the same answers under each grader
        both = [json.loads(line) for line in (round6 / "explain_both_draws.jsonl").open(encoding="utf-8")]
        assert len(both) == 900 and {row["group"] for row in both} == {"first_draw", "second_draw"}
        new = read(round6 / "explain_both_draws_clause_alpha0.15_fallback_report.json")
        old = read(round6 / "explain_both_draws_alpha0.15_fallback_report.json")
        assert new["grader"] == "clause" and old["grader"] == "short_answer"
        assert questions(new) == questions(old) == 900
        assert new["one_split"]["split_sizes"]["calibration"] == 540
        assert [row["alpha"] for row in new["alpha_sweep"]["rows"]] == [0.10, 0.15]
        draws = read(round6 / "explain_both_draws_groups_alpha0.15.json")
        assert {g["group"] for g in draws["groups"]} == {"first_draw", "second_draw"}
        issued = read(round6 / "explain_both_draws_clause.calib.json")
        assert issued["alpha"] == 0.15 and issued["grader"] == "clause" and issued["n_calibration"] == 900
        on_earlier = read(round6 / "check_explain_both_draws_clause_on_squad_open_fresh_explanation.json")
        by_old_rule = read(round6 / "check_explain_both_draws_clause_on_squad_open_fresh_explanation_old_grader.json")
        assert on_earlier["n"] == by_old_rule["n"] == 240 and on_earlier["answered"] == by_old_rule["answered"]

        # part N: the reader's verdicts are used, and every file that rests on them says so
        read_report = read(round6 / "explain_both_draws_read_clause_alpha0.15_fallback_report.json")
        assert read_report["read_labels"] > 50 and "read_labels" not in new
        assert read_report["error_rate"] < 0.2 < new["error_rate"]
        read_issued = read(round6 / "explain_both_draws_read_clause.calib.json")
        assert read_issued["read_labels"] == read_report["read_labels"] and "read_labels" not in issued
        outside = read(round6 / "check_explain_both_draws_read_clause_on_squad_open_fresh_explanation.json")
        assert outside["n"] == 240 and outside["certificate"] == "explain_both_draws_read_clause.calib.json"

        # part L: round 5's mixed set, read where round 5 left it, one threshold per kind of passage
        apart = read(round6 / "mixed_lookup_groups_merged_alpha0.1.json")
        assert {g["group"] for g in apart["policy_groups"]} == {"given", "looked_up"}
        assert not (tmp_path / "round5" / "mixed_lookup_groups_merged_alpha0.1.json").exists()

        # part P: the same with fewer labels changed, and its own certificate tried on the same outside questions
        twice = read(round6 / "explain_both_draws_read_twice_clause_alpha0.15_fallback_report.json")
        assert 0 < twice["read_labels"] < read_report["read_labels"]
        assert read_report["error_rate"] < twice["error_rate"]  # the same answers, fewer of them made right
        twice_outside = read(round6 / "check_explain_both_draws_read_twice_clause_on_squad_open_fresh_explanation.json")
        assert twice_outside["n"] == 240
        assert twice_outside["certificate"] == "explain_both_draws_read_twice_clause.calib.json"

        # part O: a certificate on the mixed set as the rule graded it, and the read labels under part L's promises
        ranked_by = read(round6 / "mixed_lookup.calib.json")
        assert ranked_by["alpha"] == 0.15 and ranked_by["n_calibration"] == 900 and "read_labels" not in ranked_by
        read_apart = read(round6 / "mixed_lookup_read_twice_groups_merged_alpha0.1.json")
        assert {g["group"] for g in read_apart["policy_groups"]} == {"given", "looked_up"}
        assert read_apart["read_labels"] > 0 and "read_labels" not in apart  # a report by kind says so too

        # part J: from memory, then looked up, over the same promises
        memory = read(round6 / "trivia_wiki_fresh_alpha0.2_fallback_report.json")
        looked = read(round6 / "trivia_lookup_fresh_alpha0.2_fallback_report.json")
        assert questions(memory) == questions(looked) == 500
        # part Q: the looked-up ones again with labels that were read, over the same promises
        reread = read(round6 / "trivia_lookup_fresh_read_twice_alpha0.2_fallback_report.json")
        assert questions(reread) == 500 and reread["read_labels"] > 0 and "read_labels" not in looked
        assert reread["error_rate"] < looked["error_rate"]
        assert [row["alpha"] for row in reread["alpha_sweep"]["rows"]] == [0.10, 0.20]
        assert [row["alpha"] for row in memory["alpha_sweep"]["rows"]] == [0.10, 0.20]
        assert "lookup_ambiguity" in {row["name"] for row in looked["repeated_splits"]}
        assert "lookup_ambiguity" not in {row["name"] for row in memory["repeated_splits"]}
        certificate = read(round6 / "trivia_lookup_fresh.calib.json")
        assert certificate["passage"] == "looked_up" and certificate["alpha"] == 0.20
        split = read(round6 / "trivia_lookup_fresh_by_lookup.json")
        assert split["questions"] == 500 and split["passages_searched"] == 40 and split["passages_handed_over"] == 3
        ways = split["both_ways"]
        assert sum(ways.values()) == 500
        assert 0 < split["text_has_an_accepted_answer"] < 1
        unguarded = split["wrong_unguarded"]
        assert unguarded["looked_up_when_the_text_has_the_answer"] < unguarded["looked_up_when_it_does_not"]
        assert [row["alpha"] for row in split["promises"]] == [0.10, 0.20]
        for row in split["promises"]:
            counts = row["counts"]
            assert counts["answered"] == counts["answered_has"] + counts["answered_without"]
            assert counts["test"] == 5 * 200

        # every kind pooled: a general question is in it once, looked up if it was looked up
        pool = [json.loads(line) for line in (round6 / "anything.jsonl").open(encoding="utf-8")]
        kinds = {kind: sum(row["group"] == kind for row in pool) for kind in {row["group"] for row in pool}}
        assert kinds == {"general_passage": 400, "general_lookup": 300, "science_passage": 200,
                         "science_lookup": 400, "quiz_lookup": 500}
        assert len({row["qid"].split(":", 1)[1] for row in pool if row["group"].startswith("general")}) == 700
        by_kind = read(round6 / "anything_groups_alpha0.1.json")
        assert {g["group"] for g in by_kind["groups"]} == set(kinds)
        merged = read(round6 / "anything_groups_merged_alpha0.1.json")
        assert {g["group"] for g in merged["policy_groups"]} == {"given", "looked_up"}

        capsys.readouterr()
        again = runner.main(["--no-semantic"])
        assert set(again.values()) == {"already done"}

    def test_the_real_plan_is_the_protocols(self):
        module = load_script("analyze_round6")
        plan = module.steps("fallback", None)
        assert len(plan) == 36 and len({output for _, output, _ in plan}) == 36
        assert plan[-1][0] == "trivia_lookup_fresh_read_twice at 0.10"
        assert module.TRAINING["trivia_lookup_fresh_read_twice"] == ["trivia_lookup_train"]
        names = [name for name, _, _ in plan]
        assert "explanation certificate, labels read" in names and "explanation certificate, labels read twice" in names
        assert "the labels-read certificate on the fresh test's explanation questions" in names
        assert module.store("mixed_lookup_read_twice").replace("\\", "/") == "artifacts/round6/mixed_lookup_read_twice.jsonl"
        assert module.EXPECTED == {"trivia_wiki_fresh": 2500, "trivia_lookup_fresh": 2500, "trivia_lookup_train": 1000}
        assert module.TRAINING["explain_both_draws"] == ["squad_open_train", "squad_open"]
        assert module.TRAINING["trivia_lookup_fresh"] == ["trivia_lookup_train"]
        assert module.PROMISES["mixed_lookup"] == ["0.02", "0.03"]
        assert module.store("mixed_lookup").replace("\\", "/") == "artifacts/round5/mixed_lookup.jsonl"

    def test_a_set_that_is_still_being_generated_is_not_analysed(self, runner, tmp_path, capsys):
        lines = (tmp_path / "trivia_lookup_fresh.jsonl").read_text(encoding="utf-8").splitlines()
        (tmp_path / "trivia_lookup_fresh.jsonl").write_text("\n".join(lines[:200]) + "\n", encoding="utf-8")
        # the answers cannot have been read before they were all generated
        (tmp_path / "round6" / "trivia_lookup_fresh_read_twice.jsonl").unlink()
        outcome = runner.main(["--no-semantic", "--only", "trivia_lookup_fresh", "anything"])
        assert set(outcome.values()) == {"skipped"}, outcome
        assert "trivia_lookup_fresh has 200 of 500 questions" in capsys.readouterr().out
        assert sorted(p.name for p in (tmp_path / "round6").iterdir()) == [
            "analysis.log", "explain_both_draws_read.jsonl", "explain_both_draws_read_twice.jsonl",
            "mixed_lookup_read_twice.jsonl"]


class TestTwoReadings:
    """bench/read_labels.py: a label changes only where two readings, neither shown the other, both overturn the rule."""

    ITEMS = [  # (the rule passed it, first reader, second reader)
        (False, "right", "right"), (False, "right", "arguable"), (False, "arguable", "right"),
        (False, "wrong", "wrong"), (True, "right", "right"), (True, "wrong", "wrong"), (True, "wrong", "right"),
    ]

    @pytest.fixture
    def reading(self, tmp_path):
        module = load_script("read_labels")
        store = tmp_path / "answers.jsonl"
        write_store(store, 20, seed=3, prefix="q:")
        qids = [json.loads(line)["qid"] for line in store.open(encoding="utf-8")]
        items = [{"qid": qids[i], "graded_right": passed} for i, (passed, _, _) in enumerate(self.ITEMS)]
        (tmp_path / "items.json").write_text(json.dumps({"items": items}), encoding="utf-8")
        for name, column in (("first.json", 1), ("second.json", 2)):
            (tmp_path / name).write_text(json.dumps(
                {"verdicts": {str(i): [row[column], "why"] for i, row in enumerate(self.ITEMS)}}), encoding="utf-8")
        return module, module.Reading(
            store=store, certificate=tmp_path / "none.json", share=0.5, items=tmp_path / "items.json",
            first=tmp_path / "first.json", second=tmp_path / "second.json", agreed=tmp_path / "agreed.jsonl"), qids

    def test_one_reading_overturns_what_it_alone_says(self, reading):
        module, r, qids = reading
        items = read(r.items)["items"]
        first = module.verdicts_of(r.first, items)
        assert module.overturned_by(items, first) == {qids[0]: True, qids[1]: True, qids[5]: False, qids[6]: False}

    def test_two_readings_overturn_only_what_both_say(self, reading, capsys):
        module, r, qids = reading
        assert module.agree(r) == 0
        rows = [json.loads(line) for line in r.agreed.open(encoding="utf-8")]
        assert len(rows) == 20
        assert {row["qid"]: row["meta"]["read_label"] for row in rows if "read_label" in row["meta"]} == {
            qids[0]: True, qids[5]: False}
        summary = read(r.second)["summary"]
        assert (summary["made_right"], summary["made_wrong"]) == (1, 1)
        assert (summary["made_right_by_the_first_alone"], summary["made_right_by_the_second_alone"]) == (2, 2)
        assert summary["same_verdict"] == 4 and summary["read"] == 7
        assert summary["first_then_second"]["graded_wrong"]["right"] == {"right": 1, "arguable": 1, "wrong": 0}
        assert summary["verdicts"]["graded_wrong"] == {"right": 2, "arguable": 1, "wrong": 1}
        # the first reading gets its own table if it had none, and neither file loses its verdicts
        assert read(r.first)["summary"]["verdicts"]["graded_right"] == {"right": 1, "arguable": 0, "wrong": 2}
        assert len(read(r.first)["verdicts"]) == len(read(r.second)["verdicts"]) == 7

    def test_it_is_done_once(self, reading, capsys):
        module, r, _ = reading
        assert module.agree(r) == 0 and module.agree(r) == 1
        assert "exists" in capsys.readouterr().err

    def test_a_reading_with_a_gap_or_a_word_of_its_own_is_refused(self, reading):
        module, r, _ = reading
        saved = read(r.second)
        r.second.write_text(json.dumps({"verdicts": {**saved["verdicts"], "3": ["probably", "why"]}}), encoding="utf-8")
        with pytest.raises(SystemExit, match="must be one of"):
            module.agree(r)
        del saved["verdicts"]["3"]
        r.second.write_text(json.dumps(saved), encoding="utf-8")
        with pytest.raises(SystemExit, match="1 items have no verdict"):
            module.agree(r)
        assert not r.agreed.exists()

    def test_a_set_read_twice_from_the_start_has_no_one_reader_version(self, reading):
        module, r, _ = reading
        with pytest.raises(SystemExit, match="two readings agree"):
            module.apply(r)

    def test_passed_answers_accepted_on_shared_words_alone_are_told_apart(self, reading):
        module, r, qids = reading
        from abstain.eval.correctness import grade_all
        from abstain.records import QueryRecord

        rows = [json.loads(line) for line in r.store.open(encoding="utf-8")][:3]
        for row, (answer, gold) in zip(rows, (("Pollock", ["Jackson Pollock"]), ("Jackson Pollock, the painter",
                                              ["Jackson Pollock"]), ("Monet", ["Jackson Pollock"]))):
            row["greedy"]["text"], row["gold"] = answer, gold
        records = grade_all([QueryRecord.from_dict(row) for row in rows])
        # one word of two: passed on overlap; the reference inside the answer: not loose; a wrong answer: not passed
        assert [bool(x.correct) for x in records] == [True, True, False]
        assert [module.loosely_passed(x) for x in records] == [True, False, False]

    def test_the_passed_answers_are_tabled_apart_when_all_the_loose_ones_were_read(self, reading):
        module, r, _ = reading
        items = read(r.items)["items"]
        assert set(module.table(items, module.verdicts_of(r.first, items))) == {"graded_wrong", "graded_right"}
        items[4]["passed_on_overlap_alone"] = items[5]["passed_on_overlap_alone"] = True
        r.items.write_text(json.dumps({"items": items}), encoding="utf-8")
        table = module.table(items, module.verdicts_of(r.first, items))
        assert table["passed_on_overlap_alone"] == {"right": 1, "arguable": 0, "wrong": 1}
        assert table["passed_otherwise_sampled"] == {"right": 0, "arguable": 0, "wrong": 1}
        assert module.agree(r) == 0
        summary = read(r.second)["summary"]
        assert summary["made_wrong"] == 1 and summary["made_wrong_among_those_passed_on_overlap_alone"] == 1
        assert summary["made_wrong_among_the_sample_of_other_passed_answers"] == 0

    def test_the_two_sets_that_are_read(self):
        module = load_script("read_labels")
        explain, mix, quiz = (module.READINGS[name] for name in ("explain", "mix", "quiz"))
        assert (explain.share, mix.share, quiz.share) == (0.40, 0.65, 0.50) and mix.alone is None and quiz.alone is None
        assert quiz.store.as_posix() == "artifacts/trivia_lookup_fresh.jsonl"
        assert quiz.certificate.name == "trivia_lookup_fresh.calib.json"
        assert quiz.every_loose_pass and not explain.every_loose_pass and not mix.every_loose_pass
        assert explain.alone.name == "explain_both_draws_read.jsonl" and explain.first.name == "label_reading.json"
        assert mix.store.as_posix() == "artifacts/round5/mixed_lookup.jsonl"
        assert len({p for r in (explain, mix, quiz) for p in (r.items, r.first, r.second, r.agreed)}) == 12


class TestTwoRoutes:
    """bench/two_routes.py: a question asked both ways, the surer answer kept, and what that is measured with."""

    def test_the_from_memory_answer_is_taken_only_when_its_score_is_strictly_lower(self):
        module = load_script("two_routes")
        scores, wrong, from_memory = module.surer(
            [0.2, 0.5, 0.4], [False, True, True], [0.3, 0.1, 0.4], [True, False, False])
        assert list(from_memory) == [False, True, False]
        assert list(scores) == [0.2, 0.1, 0.4]
        assert list(wrong) == [False, False, True]

    def test_a_looser_promise_never_answers_less_and_the_subset_is_counted(self):
        import numpy as np

        module = load_script("two_routes")
        rng = np.random.default_rng(0)
        scores = rng.random(600)
        wrong = rng.random(600) < 0.6 * scores
        partitions = []
        for k in range(5):
            order = np.random.default_rng(k).permutation(600)
            partitions.append((order[:360], order[360:]))
        rows = module.sweep(scores, wrong, partitions, (0.1, 0.2, 0.3), subset=scores > 0.5)
        answered = [row["certified_coverage"] for row in rows]
        assert answered == sorted(answered) and answered[-1] > 0.5
        for row in rows:
            assert row["test_risk"] <= row["alpha"] + 0.05
            assert 0.0 <= row["answered_of_the_subset"] <= row["certified_coverage"]
            assert row["certified_coverage"] <= row["oracle_coverage"] + 0.05
        assert "answered_of_the_subset" not in module.sweep(scores, wrong, partitions, (0.2,))[0]

    def test_it_runs_end_to_end_on_toy_stores_and_writes_its_file_once(self, tmp_path, monkeypatch):
        module = load_script("two_routes")
        monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
        monkeypatch.setattr(module, "ARTIFACTS", tmp_path)
        write_store(tmp_path / "trivia_wiki_fresh.jsonl", 400, seed=1, prefix="trivia_wiki_fresh:")
        write_store(tmp_path / "trivia_train.jsonl", 300, seed=2, prefix="trivia_train:")
        write_looked_up_store(tmp_path / "trivia_lookup_fresh.jsonl", 400, seed=3, prefix="trivia_lookup_fresh:")
        write_looked_up_store(tmp_path / "trivia_lookup_train.jsonl", 300, seed=4, prefix="trivia_lookup_train:")
        out = module.two_routes("quiz", skip_semantic=True, folder=tmp_path)
        assert out["questions"] == 400 and set(out["promises"]) == set(module.SYSTEMS)
        assert out["the_text_is_marked_by"] == "has_answer"
        taken = out["taken_from_memory"]
        assert taken["answers"] == sum(taken[key] for key in (
            "a_wrong_looked_up_answer_replaced_by_a_right_one", "a_right_looked_up_answer_replaced_by_a_wrong_one",
            "both_right", "both_wrong"))
        each = out["wrong_unguarded"]
        assert 1 - out["the_most_two_routes_could_get_right"] <= min(each.values()) + 1e-9
        saved = read(tmp_path / "two_routes_quiz.json")
        assert saved["rule"] == module.RULE and len(saved["promises"]["the_surer_of_the_two"]) == len(module.SWEEP)
        assert module.two_routes("quiz", skip_semantic=True, folder=tmp_path) is None

    def test_judgements_from_earlier_rounds_are_copied_in_and_nothing_is_replaced(self, tmp_path):
        module = load_script("two_routes")
        mine, other, stranger = tmp_path / "mine", tmp_path / "other", tmp_path / "stranger"
        for folder in (mine, other, stranger):
            folder.mkdir()
        name = "clusters.judge.json"
        (mine / name).write_text(json.dumps({"judge": "j", "strict": True, "labels": {"a": [0]}}), encoding="utf-8")
        (other / name).write_text(
            json.dumps({"judge": "j", "strict": True, "labels": {"a": [9], "b": [0, 1]}}), encoding="utf-8")
        (stranger / name).write_text(json.dumps({"judge": "k", "strict": True, "labels": {"c": [0]}}), encoding="utf-8")
        (mine / "grounding.judge.json").write_text(json.dumps({"x": [0.1, 0.2]}), encoding="utf-8")
        (other / "grounding.judge.json").write_text(json.dumps({"x": [0.9, 0.9], "y": [0.3, 0.4]}), encoding="utf-8")
        (mine / "report.json").write_text("{}", encoding="utf-8")
        gained = module.gather_judgements(mine, [other, stranger, tmp_path / "missing"])
        assert gained == {"clusters.judge.json": 1, "grounding.judge.json": 1}
        assert read(mine / name)["labels"] == {"a": [0], "b": [0, 1]}
        assert read(mine / "grounding.judge.json") == {"x": [0.1, 0.2], "y": [0.3, 0.4]}
        assert module.gather_judgements(mine, [other]) == {"clusters.judge.json": 0, "grounding.judge.json": 0}

    def test_agreement_lowers_a_score_and_never_changes_the_answer(self):
        module = load_script("two_routes")
        agree = module.agreeing(["Paris", "Paris, France", "Lyon", "", "Rome"], ["paris.", "Paris", "Paris", "Lyon", ""])
        assert list(agree) == [True, True, False, False, False]
        scores = module.sharpened([0.2, 0.5, 0.4, 0.3, 0.1], [0.5, 0.1, 0.9, 0.2, 0.2], agree)
        assert [round(float(x), 6) for x in scores] == [0.1, 0.05, 0.4, 0.3, 0.1]

    def test_the_agreement_step_runs_end_to_end_and_reports_the_looked_up_answers_only(self, tmp_path, monkeypatch):
        module = load_script("two_routes")
        monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
        monkeypatch.setattr(module, "ARTIFACTS", tmp_path)
        write_store(tmp_path / "trivia_wiki_fresh.jsonl", 400, seed=1, prefix="trivia_wiki_fresh:")
        write_store(tmp_path / "trivia_train.jsonl", 300, seed=2, prefix="trivia_train:")
        write_looked_up_store(tmp_path / "trivia_lookup_fresh.jsonl", 400, seed=3, prefix="trivia_lookup_fresh:")
        write_looked_up_store(tmp_path / "trivia_lookup_train.jsonl", 300, seed=4, prefix="trivia_lookup_train:")
        out = module.agreement("quiz", skip_semantic=True, folder=tmp_path)
        looked = cli._load_records(str(tmp_path / "trivia_lookup_fresh.jsonl"))
        assert out["wrong_unguarded"] == pytest.approx(sum(not r.correct for r in looked) / 400)
        both = out["the_two_answers_agree"]
        assert 0 < both["share"] < 1 and both["answers"] == round(400 * both["share"])
        assert set(out["promises"]) == set(module.AGREE_SYSTEMS)
        assert read(tmp_path / "memory_agrees_quiz.json")["rule"] == module.AGREE_RULE
        assert module.agreement("quiz", skip_semantic=True, folder=tmp_path) is None


class TestCalibrationShare:
    """bench/calibration_share.py: the registered analyses again, with more of the questions calibrating."""

    def test_every_step_is_a_registered_analysis_with_one_thing_changed(self):
        module = load_script("calibration_share")
        plan = module.steps("fallback", "cpu")
        assert len(plan) == 3 * len(module.SHARES) and 0.6 not in module.SHARES
        outputs = [output for _, output, _ in plan]
        assert len(set(outputs)) == len(outputs)
        for name, output, work in plan:
            share = work[work.index("--cal-frac") + 1]
            assert float(share) in module.SHARES and f"cal{round(100 * float(share))}" in output.name
            assert output.parent == module.ROUND6 and work[0] in ("analyze", "groups")
            assert work[work.index("--method") + 1] == "fallback"
        quiz = [work for name, _, work in plan if name.startswith("quiz")]
        assert all("--grader" not in work for work in quiz)
        mix = [work for name, _, work in plan if name.startswith("mix")]
        assert all(work[0] == "groups" and "--rest" in work and work[work.index("--alpha") + 1] == "0.02" for work in mix)

    def test_no_step_writes_where_a_registered_step_wrote(self):
        module = load_script("calibration_share")
        registered = load_script("analyze_round6")
        taken = {output.name for _, output, _ in registered.steps("fallback", "cpu")}
        assert not taken & {output.name for _, output, _ in module.steps("fallback", "cpu")}

    def test_a_step_that_has_run_is_not_run_again(self, tmp_path, monkeypatch):
        module = load_script("calibration_share")
        monkeypatch.setattr(module, "ROUND6", tmp_path)
        called = []
        monkeypatch.setattr(module.cli, "main", lambda work: called.append(work))
        plan = module.steps("fallback", "cpu")
        plan[0][1].write_text("{}", encoding="utf-8")
        outcome = module.run(plan, deadline=None)
        assert len(called) == len(plan) - 1 and outcome[plan[0][0]] == "already done"

    def test_nothing_is_started_after_the_deadline(self, tmp_path, monkeypatch):
        module = load_script("calibration_share")
        monkeypatch.setattr(module, "ROUND6", tmp_path)
        called = []
        monkeypatch.setattr(module.cli, "main", lambda work: called.append(work))
        outcome = module.run(module.steps("fallback", "cpu"), deadline="00:00", now=lambda: "23:59")
        assert not called and set(outcome.values()) == {"not started: past the deadline"}


class TestConfirmStrict:
    """bench/confirm_strict.py: a certificate on every question, tried on questions it never saw."""

    def test_the_training_store_is_halved_by_position_and_never_rewritten(self, tmp_path):
        module = load_script("confirm_strict")
        source = tmp_path / "train.jsonl"
        source.write_text("".join(f'{{"qid": "q{i}"}}\n' for i in range(7)), encoding="utf-8")
        parts = module.halves(source, tmp_path / "halves", size=3)
        first = parts["first_half"].read_text(encoding="utf-8").splitlines()
        second = parts["second_half"].read_text(encoding="utf-8").splitlines()
        assert first == [f'{{"qid": "q{i}"}}' for i in range(3)] and second == [f'{{"qid": "q{i}"}}' for i in range(3, 7)]
        parts["first_half"].write_text("kept\n", encoding="utf-8")
        assert module.halves(source, tmp_path / "halves", size=3)["first_half"].read_text(encoding="utf-8") == "kept\n"

    def test_every_certificate_is_tried_on_the_half_its_score_did_not_see(self):
        module = load_script("confirm_strict")
        plan = module.steps("fallback", "cpu")
        outputs = [output.name for _, output, _ in plan]
        assert len(set(outputs)) == len(outputs) == 4 * len(module.QUIZ_PROMISES) + 2
        registered = {output.name for _, output, _ in load_script("analyze_round6").steps("fallback", "cpu")}
        assert not registered & set(outputs)
        for (_, issued, certify), (_, _, check) in zip(plan[0::2], plan[1::2]):
            assert certify[0] == "certify" and check[0] == "check" and issued.name.endswith(".calib.json")
            assert check[check.index("--calibration") + 1] == str(issued)
            fitted = set(certify[certify.index("--train") + 1:certify.index("--scorer")])
            assert check[check.index("--store") + 1] not in fitted | {certify[certify.index("--store") + 1]}
        quiz = [work for _, _, work in plan if work[0] == "certify" and "--grader" not in work]
        assert sorted(work[work.index("--alpha") + 1] for work in quiz) == sorted(2 * list(module.QUIZ_PROMISES))

    def test_a_promise_that_cannot_be_certified_leaves_its_check_out(self, tmp_path, monkeypatch):
        module = load_script("confirm_strict")
        monkeypatch.setattr(module, "ROUND6", tmp_path)
        called = []

        def refuse(work):
            called.append(work[0])
            raise SystemExit("nothing to save: this risk target is not certifiable on this data")

        monkeypatch.setattr(module.cli, "main", refuse)
        outcome = module.run(module.steps("fallback", "cpu")[:2], deadline=None)
        assert called == ["certify"]
        assert [result.split(":")[0] for result in outcome.values()] == ["stopped", "skipped"]
        assert set(module.run(module.steps("fallback", "cpu"), deadline="00:00", now=lambda: "23:59").values()) == {
            "not started: past the deadline"}

