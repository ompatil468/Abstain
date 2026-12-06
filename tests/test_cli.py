"""The command line, end to end on synthetic stores: no model, no entailment judge."""

import json
from pathlib import Path

import numpy as np
import pytest

from abstain import cli
from abstain.records import RecordStore
from abstain.scorers import SecondReader, file_digest
from conftest import make_record


def write_store(path, n, *, seed, prefix):
    """Questions whose errors show up as disagreeing samples, a doubtful self-check, or both."""
    rng = np.random.default_rng(seed)
    with RecordStore(path) as store:
        for i in range(n):
            wrong = bool(rng.random() < 0.3)
            scattered = wrong and rng.random() < 0.5
            answer = "Lyon" if wrong else "Paris"
            texts = (answer, "Nice", "Rome", "Bonn", answer, "Oslo") if scattered else (answer,) * 6
            record = make_record(
                qid=f"{prefix}{i}", correct=not wrong, sample_texts=texts,
                group=["who", "what", "when"][i % 3], dim=8, seed=i,
            )
            record.greedy.hidden_state += 1.0 if wrong else -1.0
            gap = rng.normal(1.5 if wrong else -1.5, 1.0)
            record.meta["check"] = {"informed": [0.0, float(gap)], "plain": [0.0, float(gap)]}
            store.append(record)
    return str(path)


@pytest.fixture
def stores(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
    return (
        write_store(tmp_path / "unit.jsonl", 600, seed=1, prefix="e"),
        write_store(tmp_path / "unit_train.jsonl", 500, seed=2, prefix="t"),
    )


COMMON = ["--no-semantic", "--method", "fallback"]


class TestAnalyze:
    def test_scorers_fitted_on_training_questions_use_every_evaluation_record(self, stores, tmp_path, capsys):
        store, train = stores
        cli.main(["analyze", "--store", store, "--train", train, "--alpha", "0.10",
                  "--splits", "4", "--sweep", "0.10,0.20", "--no-plots", *COMMON])
        report = json.loads((tmp_path / "unit_alpha0.1_fallback_report.json").read_text(encoding="utf-8"))
        assert report["split"] == {"probe_frac": 0.0, "cal_frac": 0.6}
        assert report["one_split"]["split_sizes"] == {"probe_train": 0, "calibration": 360, "test": 240}
        rows = {r["name"]: r for r in report["repeated_splits"]}
        assert {"fused", "activation_probe", "self_check", "lexical_diversity"} <= set(rows)
        # the fusion sees both kinds of error; either signal alone sees one
        assert rows["fused"]["mean_auroc"] > max(rows["self_check"]["mean_auroc"],
                                                 rows["lexical_diversity"]["mean_auroc"])
        assert rows["fused"]["certified_rate"] == 1.0
        assert "fused leans on" in capsys.readouterr().out

    def test_the_target_table_can_be_fixed_to_a_scorer_named_in_advance(self, stores, tmp_path):
        store, train = stores
        argv = ["analyze", "--store", store, "--train", train, "--alpha", "0.10",
                "--splits", "2", "--sweep", "0.10", "--no-plots", *COMMON]
        cli.main([*argv, "--sweep-scorer", "lexical_diversity"])
        report = json.loads((tmp_path / "unit_alpha0.1_fallback_report.json").read_text(encoding="utf-8"))
        assert report["alpha_sweep"]["scorer"] == "lexical_diversity"
        # an unknown name falls back to the scorer that answers most
        cli.main([*argv, "--sweep-scorer", "no_such_scorer"])
        report = json.loads((tmp_path / "unit_alpha0.1_fallback_report.json").read_text(encoding="utf-8"))
        assert report["alpha_sweep"]["scorer"] == report["repeated_splits"][0]["name"]

    def test_the_number_summary_reads_a_report_back(self, stores, tmp_path, capsys):
        """bench/summarize.py is where the README's figures are copied from."""
        import importlib.util

        store, train = stores
        cli.main(["analyze", "--store", store, "--train", train, "--alpha", "0.10",
                  "--splits", "2", "--sweep", "0.10", "--sweep-scorer", "fused",
                  "--no-plots", *COMMON])
        report = tmp_path / "unit_alpha0.1_fallback_report.json"
        spec = importlib.util.spec_from_file_location(
            "summarize", Path(__file__).parent.parent / "bench" / "summarize.py"
        )
        summarize = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(summarize)
        capsys.readouterr()
        summarize.summarize(report)
        out = capsys.readouterr().out
        assert "unit: 600 questions, target 10.0%" in out
        assert "360 calibration / 240 test" in out
        assert "targets, scorer fused:" in out
        rows = json.loads(report.read_text(encoding="utf-8"))["repeated_splits"]
        assert all(row["name"] in out for row in rows)

    def test_a_report_is_named_after_its_store_not_its_first_question(self, stores, tmp_path):
        """A store pooled from several datasets once reported itself as the first one's."""
        _, train = stores
        pooled = write_store(tmp_path / "pooled.jsonl", 300, seed=3, prefix="p")  # every row says "unit"
        cli.main(["analyze", "--store", pooled, "--train", train, "--alpha", "0.10",
                  "--splits", "2", "--sweep", "0.10", "--no-plots", *COMMON])
        report = json.loads((tmp_path / "pooled_alpha0.1_fallback_report.json").read_text(encoding="utf-8"))
        assert report["one_split"]["dataset"] == "pooled"

    def test_without_training_questions_a_probe_split_is_held_back(self, stores, tmp_path):
        store, _ = stores
        cli.main(["analyze", "--store", store, "--alpha", "0.10", "--splits", "2",
                  "--sweep", "0.10", "--no-plots", *COMMON])
        report = json.loads((tmp_path / "unit_alpha0.1_fallback_report.json").read_text(encoding="utf-8"))
        assert report["one_split"]["split_sizes"]["probe_train"] == 120


class TestCertify:
    def test_a_fitted_scorer_is_saved_beside_its_certificate(self, stores, tmp_path):
        store, train = stores
        cli.main(["certify", "--store", store, "--train", train, "--scorer", "fused",
                  "--alpha", "0.10", *COMMON])
        certificate = json.loads((tmp_path / "unit.calib.json").read_text(encoding="utf-8"))
        assert certificate["scorer"] == "fused" and certificate["feasible"]
        assert certificate["n_calibration"] == 600 and certificate["method"] == "fallback"
        assert certificate["scorer_file"] == "unit.scorer.npz"
        assert certificate["scorer_sha256"] == file_digest(tmp_path / "unit.scorer.npz")

    def test_the_saved_scorer_is_the_one_ask_rebuilds(self, stores, tmp_path):
        store, train = stores
        cli.main(["certify", "--store", store, "--train", train, "--scorer", "fused",
                  "--alpha", "0.10", *COMMON])
        certificate = json.loads((tmp_path / "unit.calib.json").read_text(encoding="utf-8"))
        scorer, digest = cli._scorer_for_certificate(certificate, tmp_path, SecondReader(lambda: None))
        assert digest == certificate["scorer_sha256"]
        # scored again from the file, the calibration questions give the certified coverage
        scores = scorer.score_many(cli._load_records(store))
        assert np.mean(scores <= certificate["threshold"]) == pytest.approx(certificate["coverage"])

    def test_a_tampered_or_missing_scorer_file_is_refused(self, stores, tmp_path):
        store, train = stores
        cli.main(["certify", "--store", store, "--train", train, "--scorer", "fused",
                  "--alpha", "0.10", *COMMON])
        certificate = json.loads((tmp_path / "unit.calib.json").read_text(encoding="utf-8"))
        reader = SecondReader(lambda: None)
        with (tmp_path / "unit.scorer.npz").open("ab") as handle:
            handle.write(b"\0")
        with pytest.raises(SystemExit, match="not the scorer"):
            cli._scorer_for_certificate(certificate, tmp_path, reader)
        (tmp_path / "unit.scorer.npz").unlink()
        with pytest.raises(SystemExit, match="missing"):
            cli._scorer_for_certificate(certificate, tmp_path, reader)

    def test_a_fixed_scorer_needs_no_file(self, stores, tmp_path):
        store, _ = stores
        cli.main(["certify", "--store", store, "--scorer", "self_check", "--alpha", "0.15", *COMMON])
        certificate = json.loads((tmp_path / "unit.calib.json").read_text(encoding="utf-8"))
        assert "scorer_file" not in certificate and not (tmp_path / "unit.scorer.npz").exists()
        scorer, digest = cli._scorer_for_certificate(certificate, tmp_path, SecondReader(lambda: None))
        assert scorer.name == "self_check" and digest is None

    def test_a_learned_scorer_is_refused_without_training_questions(self, stores):
        store, _ = stores
        with pytest.raises(SystemExit, match="--train"):
            cli.main(["certify", "--store", store, "--scorer", "fused", *COMMON])

    def test_a_fitted_scorer_that_cannot_be_saved_is_refused(self, stores):
        store, train = stores
        with pytest.raises(SystemExit, match="cannot be saved"):
            cli.main(["certify", "--store", store, "--train", train, "--scorer", "ensemble", *COMMON])

    def test_ask_refuses_a_certificate_it_cannot_serve(self, tmp_path):
        reader = SecondReader(lambda: None)
        with pytest.raises(SystemExit, match="self-ratings"):
            cli._scorer_for_certificate({"scorer": "verbalized_confidence"}, tmp_path, reader)
        with pytest.raises(SystemExit, match="cannot rebuild"):
            cli._scorer_for_certificate({"scorer": "activation_probe"}, tmp_path, reader)


class TestAnswerKey:
    """A certificate says how many answers its questions accepted, and `check` compares (round 10)."""

    def certify(self, stores):
        store, train = stores
        cli.main(["certify", "--store", store, "--train", train, "--scorer", "fused", "--alpha", "0.10", *COMMON])

    @staticmethod
    def with_a_second_wording(source, target):
        """The same questions and answers, each question now accepting a second wording too."""
        with RecordStore(target) as store:
            for record in cli._load_records(source):
                record.gold = [*record.gold, f"the city of {record.gold[0]}"]
                store.append(record)
        return str(target)

    def check(self, tmp_path, store):
        cli.main(["check", "--calibration", str(tmp_path / "unit.calib.json"), "--store", store, *COMMON[:1]])
        return json.loads((tmp_path / f"check_unit_on_{Path(store).stem}.json").read_text(encoding="utf-8"))

    def test_the_certificate_records_its_answer_key(self, stores, tmp_path):
        self.certify(stores)
        certificate = json.loads((tmp_path / "unit.calib.json").read_text(encoding="utf-8"))
        assert certificate["answer_key"] == {"questions": 600, "accepted_per_question": 1.0, "more_than_one": 0.0}

    def test_check_says_when_the_key_is_the_same(self, stores, tmp_path, capsys):
        self.certify(stores)
        result = self.check(tmp_path, write_store(tmp_path / "later.jsonl", 300, seed=5, prefix="l"))
        assert result["answer_key"]["differs"] is False
        out = capsys.readouterr().out
        assert "the answer key" in out and "DIFFERENT" not in out

    def test_check_says_when_the_key_differs(self, stores, tmp_path, capsys):
        self.certify(stores)
        later = write_store(tmp_path / "later.jsonl", 300, seed=5, prefix="l")
        same = self.check(tmp_path, later)
        wider = self.check(tmp_path, self.with_a_second_wording(later, tmp_path / "wider.jsonl"))
        assert wider["answer_key"]["differs"] is True
        assert wider["answer_key"]["store"] == {"questions": 300, "accepted_per_question": 2.0, "more_than_one": 1.0}
        assert "DIFFERENT" in capsys.readouterr().out
        # the comparison is reported beside the verdict and changes none of it
        assert {k: wider[k] for k in ("answered", "errors", "verdict")} == {k: same[k] for k in ("answered", "errors", "verdict")}

    def test_a_certificate_from_before_the_key_was_recorded_reads_as_unknown(self, stores, tmp_path, capsys):
        self.certify(stores)
        path = tmp_path / "unit.calib.json"
        certificate = json.loads(path.read_text(encoding="utf-8"))
        del certificate["answer_key"]
        path.write_text(json.dumps(certificate), encoding="utf-8")
        result = self.check(tmp_path, write_store(tmp_path / "later.jsonl", 300, seed=5, prefix="l"))
        assert result["answer_key"]["certificate"] is None and result["answer_key"]["differs"] is None
        assert "not recorded in this certificate" in capsys.readouterr().out

    def test_the_key_counts_distinct_answers(self):
        from abstain.eval.correctness import answer_key

        records = [make_record(qid=f"k{i}", gold=gold) for i, gold in
                   enumerate([("Paris",), ("Paris", "the city of Paris"), ("Paris", "Paris")])]
        assert answer_key(records) == {"questions": 3, "accepted_per_question": 1.333, "more_than_one": 0.333}
        assert answer_key([]) == {"questions": 0, "accepted_per_question": 0.0, "more_than_one": 0.0}


class TestOtherCommands:
    def test_replay_decides_with_a_scorer_fitted_elsewhere(self, stores, capsys):
        store, train = stores
        cli.main(["replay", "--store", store, "--train", train, "--scorer", "fused",
                  "--alpha", "0.10", "-n", "3", *COMMON])
        out = capsys.readouterr().out
        assert "certified on 360 calibration questions" in out
        assert "ALL 240 HELD-OUT QUESTIONS" in out and "with the wrapper" in out

    def test_groups_accepts_a_scorer_fitted_elsewhere(self, stores, tmp_path):
        store, train = stores
        cli.main(["groups", "--store", store, "--train", train, "--scorer", "fused",
                  "--alpha", "0.10", "--splits", "3", *COMMON])
        report = json.loads((tmp_path / "unit_groups_alpha0.1.json").read_text(encoding="utf-8"))
        assert report["scorer"] == "fused" and len(report["groups"]) == 3
        assert report["split"] == {"probe_frac": 0.0, "cal_frac": 0.6}

    def test_groups_with_another_share_to_calibrate_on_writes_a_file_of_its_own(self, stores, tmp_path):
        store, train = stores
        usual = ["groups", "--store", store, "--train", train, "--scorer", "fused",
                 "--alpha", "0.10", "--splits", "3", *COMMON]
        cli.main(usual)
        before = (tmp_path / "unit_groups_alpha0.1.json").read_bytes()
        cli.main([*usual, "--cal-frac", "0.8"])
        assert (tmp_path / "unit_groups_alpha0.1.json").read_bytes() == before
        report = json.loads((tmp_path / "unit_groups_cal80_alpha0.1.json").read_text(encoding="utf-8"))
        assert report["split"] == {"probe_frac": 0.0, "cal_frac": 0.8}
        assert sum(g["n"] for g in report["groups"]) == 600
        usual_report = json.loads(before)
        assert report["overall"] != usual_report["overall"]

    def test_groups_still_refuses_a_scorer_that_would_learn_in_place(self, stores):
        store, _ = stores
        with pytest.raises(SystemExit, match="--train"):
            cli.main(["groups", "--store", store, "--scorer", "fused", *COMMON])


class TestGraderSwitch:
    """`--grader` changes what counts as right for one command and is written into what it saves."""

    def clause_store(self, path):
        """Half the wrong answers are short answers inside a clause-long reference."""
        rng = np.random.default_rng(7)
        with RecordStore(path) as store:
            for i in range(400):
                record = make_record(qid=f"c{i}", correct=True, sample_texts=("Paris",) * 6, dim=8, seed=i)
                if i % 4 == 0:
                    record.greedy.text = record.greedy.raw_text = "71 million"
                    record.gold = ["up to 2013 the foundation provided 71 million to the clinic"]
                gap = rng.normal(-1.5, 1.0)
                record.meta["check"] = {"informed": [0.0, float(gap)], "plain": [0.0, float(gap)]}
                store.append(record)
        return str(path)

    def test_the_rule_applies_to_one_command_and_is_recorded(self, stores, tmp_path):
        _, train = stores
        store = self.clause_store(tmp_path / "clauses.jsonl")
        argv = ["analyze", "--store", store, "--train", train, "--alpha", "0.30", "--splits", "2",
                "--sweep", "0.30", "--no-plots", *COMMON]
        cli.main(argv)
        frozen = json.loads((tmp_path / "clauses_alpha0.3_fallback_report.json").read_text(encoding="utf-8"))
        assert frozen["grader"] == "short_answer" and frozen["error_rate"] == pytest.approx(0.25)
        cli.main([*argv, "--grader", "clause", "--tag", "clause"])
        later = json.loads((tmp_path / "clauses_clause_alpha0.3_fallback_report.json").read_text(encoding="utf-8"))
        assert later["grader"] == "clause" and later["error_rate"] == 0.0
        assert cli.GRADER == "short_answer"  # the switch does not outlive the command


def write_looked_up_store(path, n, *, seed, prefix):
    """The same kind of store, where a wrong answer also tends to follow an ambiguous lookup."""
    rng = np.random.default_rng(seed)
    plain = Path(path).with_name("plain_" + Path(path).name)
    records = cli._load_records(write_store(plain, n, seed=seed, prefix=prefix))
    plain.unlink()
    with RecordStore(path) as store:
        for record in records:
            best = float(rng.uniform(15, 25))
            near = rng.uniform(0.8, 1.0) if not record.correct else rng.uniform(0.1, 0.5)
            record.meta["lookup"] = {"score": best, "runner_up": best * float(near), "terms": 4, "title": "t",
                                     "hit": bool(record.correct),
                                     "has_answer": bool(record.correct) or bool(rng.random() < 0.3)}
            store.append(record)
    return str(path)


class TestLookedUpPassages:
    """A store whose passages were looked up: two more scores, and a certificate that says so."""

    @pytest.fixture
    def looked(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "ARTIFACTS", tmp_path)
        return (write_looked_up_store(tmp_path / "found.jsonl", 600, seed=1, prefix="e"),
                write_looked_up_store(tmp_path / "found_train.jsonl", 500, seed=2, prefix="t"))

    def certify(self, store, train):
        cli.main(["certify", "--store", store, "--train", train, "--scorer", "fused", "--alpha", "0.10", *COMMON])

    def test_the_analysis_scores_the_lookup(self, looked, tmp_path):
        store, train = looked
        cli.main(["analyze", "--store", store, "--train", train, "--alpha", "0.10",
                  "--splits", "2", "--sweep", "0.10", "--no-plots", *COMMON])
        report = json.loads((tmp_path / "found_alpha0.1_fallback_report.json").read_text(encoding="utf-8"))
        names = {r["name"] for r in report["repeated_splits"]}
        assert {"lookup_ambiguity", "lookup_weakness", "fused"} <= names

    def test_the_certificate_records_that_its_passages_were_looked_up(self, looked, stores, tmp_path):
        self.certify(*looked)
        assert json.loads((tmp_path / "found.calib.json").read_text(encoding="utf-8"))["passage"] == "looked_up"
        self.certify(*stores)
        assert "passage" not in json.loads((tmp_path / "unit.calib.json").read_text(encoding="utf-8"))

    def test_ask_rebuilds_the_lookup_scores_from_the_certificate(self, looked, tmp_path):
        store, train = looked
        self.certify(store, train)
        certificate = json.loads((tmp_path / "found.calib.json").read_text(encoding="utf-8"))
        scorer, _ = cli._scorer_for_certificate(certificate, tmp_path, SecondReader(lambda: None))
        assert "lookup_ambiguity" in [scorer.members[i].name for i in scorer.used]
        scores = scorer.score_many(cli._load_records(store))
        assert np.mean(scores <= certificate["threshold"]) == pytest.approx(certificate["coverage"])

    def test_ask_refuses_the_wrong_kind_of_certificate_before_loading_a_model(self, looked, stores, tmp_path):
        self.certify(*looked)
        self.certify(*stores)
        with pytest.raises(SystemExit, match="--lookup squad"):
            cli.main(["ask", "Who?", "--calibration", str(tmp_path / "found.calib.json")])
        with pytest.raises(SystemExit, match="came with their passage"):
            cli.main(["ask", "Who?", "--calibration", str(tmp_path / "unit.calib.json"), "--lookup", "squad"])
        with pytest.raises(SystemExit, match="no --context"):
            cli.main(["ask", "Who?", "--calibration", str(tmp_path / "found.calib.json"),
                      "--lookup", "squad", "--context", "A passage."])

    def test_a_lookup_certificate_cannot_be_checked_on_questions_nothing_was_looked_up_for(self, looked, stores, tmp_path):
        self.certify(*looked)
        plain, _ = stores
        with pytest.raises(SystemExit, match="lookup_"):
            cli.main(["check", "--calibration", str(tmp_path / "found.calib.json"), "--store", plain, *COMMON[:1]])

    def test_a_lookup_certificate_checks_on_looked_up_questions(self, looked, tmp_path):
        store, train = looked
        self.certify(store, train)
        other = write_looked_up_store(tmp_path / "later.jsonl", 300, seed=5, prefix="l")
        cli.main(["check", "--calibration", str(tmp_path / "found.calib.json"), "--store", other, *COMMON[:1]])
        result = json.loads((tmp_path / "check_found_on_later.json").read_text(encoding="utf-8"))
        assert result["n"] == 300 and result["answered"] > 0 and result["verdict"]


class TestLoad:
    """`abstain.load`: the few-line way in, which `abstain ask` is built on."""

    class FakeBackend:
        def __init__(self, model, **kw):
            self.model, self.kw = model, kw

    def test_a_certificate_loads_into_a_ready_abstainer(self, stores, tmp_path, monkeypatch):
        import abstain
        import abstain.generators

        store, train = stores
        cli.main(["certify", "--store", store, "--train", train, "--scorer", "fused", "--alpha", "0.10", *COMMON])
        monkeypatch.setattr(abstain.generators, "HFBackend", self.FakeBackend)
        ai = abstain.load(tmp_path / "unit.calib.json", model="some/model")
        certificate = json.loads((tmp_path / "unit.calib.json").read_text(encoding="utf-8"))
        assert ai.backend.model == "some/model" and ai.scorer_digest == certificate["scorer_sha256"]
        assert ai.calibration.threshold == pytest.approx(certificate["threshold"])
        assert "10.0%" in ai.guarantee

    @pytest.mark.parametrize("name, alpha", [("squad-passage-5", 0.05), ("squad-passage-3", 0.03)])
    def test_a_shipped_certificate_loads_by_name_and_says_it_was_refuted(self, name, alpha, monkeypatch):
        import abstain
        import abstain.generators

        monkeypatch.setattr(abstain.generators, "HFBackend", self.FakeBackend)
        with pytest.warns(UserWarning, match="Refuted in round 10"):
            ai = abstain.load(name, model="Qwen/Qwen2.5-1.5B-Instruct")
        assert ai.calibration.alpha == alpha and ai.calibration.n_calibration == 7029
        assert "Refuted in round 10" in ai.guarantee

    def test_shipped_certificates_copy_the_issued_ones_and_add_only_key_and_note(self):
        from abstain.api import SHIPPED, certificate_path

        root = Path(__file__).resolve().parent.parent / "artifacts" / "fresh"
        issued = {"squad-passage-5": "squad_open_fresh", "squad-passage-3": "squad_open_fresh_3pct"}
        assert set(issued) == set(SHIPPED)
        for name, stem in issued.items():
            shipped = json.loads(certificate_path(name).read_text(encoding="utf-8"))
            key, note = shipped.pop("answer_key"), shipped.pop("note")
            assert shipped == json.loads((root / f"{stem}.calib.json").read_text(encoding="utf-8"))
            assert key["questions"] == 7029 and "Refuted" in note

    def test_certificates_loaded_together_share_one_entailment_judge(self, monkeypatch):
        import abstain.api as api
        import abstain.entailment

        built = []

        class FakeJudge:
            def __init__(self, name, *, device):
                built.append((name, device))

        monkeypatch.setattr(abstain.entailment, "NLIEntailment", FakeJudge)
        monkeypatch.setattr(api, "_JUDGES", {})
        first = api._shared_judge("some/judge", "cpu")
        assert api._shared_judge("some/judge", "cpu") is first
        assert api._shared_judge("other/judge", "cpu") is not first
        assert built == [("some/judge", "cpu"), ("other/judge", "cpu")]

    def test_the_wrong_kind_of_certificate_is_refused_before_a_model_loads(self, stores, tmp_path, monkeypatch):
        import abstain
        import abstain.generators

        def no_model(*a, **kw):
            raise AssertionError("a model was loaded for a certificate that cannot be served")

        store, train = stores
        cli.main(["certify", "--store", store, "--train", train, "--scorer", "fused", "--alpha", "0.10", *COMMON])
        monkeypatch.setattr(abstain.generators, "HFBackend", no_model)
        with pytest.raises(abstain.CertificateError, match="came with their passage"):
            abstain.load(tmp_path / "unit.calib.json", lookup="squad")
        certificate = json.loads((tmp_path / "unit.calib.json").read_text(encoding="utf-8"))
        (tmp_path / "found.calib.json").write_text(json.dumps({**certificate, "passage": "looked_up"}), encoding="utf-8")
        with pytest.raises(abstain.CertificateError, match="lookup='squad'"):
            abstain.load(tmp_path / "found.calib.json")
