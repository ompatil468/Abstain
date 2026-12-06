"""A fitted scorer saved to disk, a certificate tied to it, and the live path that uses both."""

import json

import numpy as np
import pytest

from abstain.abstainer import Abstainer
from abstain.records import Generation, RecordStore
from abstain.scorers import (
    FIXED_SCORERS,
    ActivationProbe,
    Fused,
    LexicalDiversity,
    LinearReadout,
    NegMeanLogprob,
    SecondReader,
    SelfCheck,
    file_digest,
    fixed_scorer,
)
from conftest import make_record


def labelled(n=500, seed=5, dim=10, start=0):
    """Records with three honest signals: disagreement, a self-check, and activations."""
    rng = np.random.default_rng(seed)
    records = []
    for i in range(start, start + n):
        wrong = bool(rng.random() < 0.3)
        scattered = wrong and rng.random() < 0.5
        texts = tuple(f"city{j % 4}" for j in range(6)) if scattered else ("city0",) * 6
        record = make_record(qid=f"q{i}", correct=not wrong, sample_texts=texts)
        gap = rng.normal(1.5 if wrong else -1.5, 1.0)
        record.meta["check"] = {"informed": [0.0, float(gap)], "plain": [0.0, float(gap)]}
        record.greedy.hidden_state = rng.normal(0.8 if wrong else -0.8, 1.0, size=dim).astype(np.float32)
        records.append(record)
    return records


@pytest.fixture
def fitted():
    train = labelled(500)
    held = labelled(300, seed=6, start=1000)
    fused = Fused([LexicalDiversity(), SelfCheck(), NegMeanLogprob(), ActivationProbe()]).fit(train)
    return fused, train, held


class TestLinearReadout:
    def test_reproduces_the_fitted_estimator(self, fitted):
        fused, _, held = fitted
        X = fused._impute(fused._matrix(held))
        assert np.allclose(fused.readout.probability(X), fused.pipeline.predict_proba(X)[:, 1])

    def test_probe_scores_go_through_the_same_arithmetic(self):
        train, held = labelled(300), labelled(100, seed=9, start=5000)
        probe = ActivationProbe().fit(train)
        X = probe._matrix(held)
        assert np.allclose(probe.score_many(held), probe.pipeline.predict_proba(X)[:, 1], atol=1e-9)

    def test_rejects_a_matrix_of_the_wrong_width(self, fitted):
        fused, _, _ = fitted
        with pytest.raises(ValueError, match="features per row"):
            fused.readout.probability(np.zeros((3, 99)))

    def test_round_trips_through_plain_arrays(self):
        readout = LinearReadout(np.array([1.0, 2.0]), np.array([0.5, 2.0]), np.array([0.3, -0.7]), 0.25)
        again = LinearReadout.from_arrays(readout.arrays("x"), "x")
        X = np.array([[0.0, 1.0], [3.0, -2.0]])
        assert np.array_equal(again.probability(X), readout.probability(X))


class TestSavedScorer:
    def rebuild(self, path):
        return Fused.load(path, fixed_scorer)

    def test_a_reloaded_scorer_gives_the_same_scores_to_the_last_bit(self, fitted, tmp_path):
        """The certificate is a threshold on these numbers; "close" would not do."""
        fused, _, held = fitted
        fused.save(tmp_path / "fused.npz")
        again = self.rebuild(tmp_path / "fused.npz")
        assert np.array_equal(again.score_many(held), fused.score_many(held))
        assert again.weights == fused.weights
        assert again.name == "fused"

    def test_nothing_is_pickled_and_unused_members_are_not_stored(self, tmp_path):
        from abstain.scorers import NotInPassage

        # no record here has a passage, so the fit leaves that member out
        fused = Fused([LexicalDiversity(), NotInPassage(), SelfCheck(), ActivationProbe()])
        fused.fit(labelled(400)).save(tmp_path / "fused.npz")
        with np.load(tmp_path / "fused.npz", allow_pickle=False) as archive:
            header = json.loads(str(archive["header"]))
            assert all(archive[key].dtype.kind in "fU" for key in archive.files)
        assert [m["name"] for m in header["members"]] == [
            "lexical_diversity", "self_check", "activation_probe",
        ]
        held = labelled(50, seed=8, start=3000)
        assert np.array_equal(self.rebuild(tmp_path / "fused.npz").score_many(held), fused.score_many(held))

    def test_the_leak_guard_survives_the_round_trip(self, fitted, tmp_path):
        fused, train, _ = fitted
        fused.save(tmp_path / "fused.npz")
        with pytest.raises(ValueError, match="training"):
            self.rebuild(tmp_path / "fused.npz").score_many(train[:3])

    def test_missing_signals_are_filled_the_same_way_after_reloading(self, fitted, tmp_path):
        fused, _, held = fitted
        for record in held[::5]:
            del record.meta["check"]
        fused.save(tmp_path / "fused.npz")
        again = self.rebuild(tmp_path / "fused.npz")
        assert np.array_equal(again.score_many(held), fused.score_many(held))

    def test_the_digest_identifies_the_fit(self, fitted, tmp_path):
        fused, train, _ = fitted
        first = fused.save(tmp_path / "a.npz")
        assert first == file_digest(tmp_path / "a.npz")
        refit = Fused([LexicalDiversity(), SelfCheck(), ActivationProbe()]).fit(train[:400])
        assert refit.save(tmp_path / "b.npz") != first

    def test_an_unfitted_scorer_cannot_be_saved(self, tmp_path):
        with pytest.raises(RuntimeError, match="unfitted"):
            Fused([LexicalDiversity()]).save(tmp_path / "x.npz")

    def test_a_file_that_is_not_a_fused_scorer_is_refused(self, tmp_path):
        np.savez(tmp_path / "other.npz", header=np.array(json.dumps({"format": 99})), x=np.zeros(2))
        with pytest.raises(ValueError, match="not a fused scorer"):
            self.rebuild(tmp_path / "other.npz")


class TestRegistry:
    @pytest.mark.parametrize("name", [n for n in FIXED_SCORERS if "semantic" not in n and "grounding" not in n])
    def test_every_simple_name_builds_a_scorer_of_that_name(self, name):
        scorer = fixed_scorer(name)
        assert scorer.name == name and not scorer.needs_fit

    def test_scorers_that_read_meaning_share_one_lazily_built_judge(self):
        built = []

        class Judge:
            def probabilities(self, premises, hypotheses):
                return np.tile([0.8, 0.1], (len(premises), 1))

        def factory():
            built.append(1)
            return Judge()

        reader = SecondReader(factory)
        grounding = fixed_scorer("grounding", reader)
        contradicted = fixed_scorer("grounding_contradicted", reader)
        assert not built  # nothing is loaded until a score is asked for
        record = make_record(question="Where?")
        record.meta["context"] = "It was signed in Vienna."
        assert grounding.score(record) == pytest.approx(0.2)
        assert contradicted.score(record) == pytest.approx(0.1)
        assert built == [1]

    def test_a_judge_is_required_only_by_scorers_that_use_one(self):
        record = make_record(question="Where?")
        record.meta["context"] = "It was signed in Vienna."
        with pytest.raises(RuntimeError, match="entailment model"):
            fixed_scorer("grounding").score(record)

    def test_unknown_names_are_refused(self):
        with pytest.raises(KeyError, match="no fixed scorer"):
            fixed_scorer("vibes")


class LiveBackend:
    """A batched backend that answers confidently unless told the question is hard."""

    name = "live-fake"
    probe_layers = (3, 5)
    check_layer = 5

    def __init__(self, dim=10):
        self.dim = dim
        self.seeds = []

    def build_prompt(self, question, context=""):
        return f"{context}\n\nQuestion: {question}"

    def build_raw_prompt(self, user_content, system=None):
        return user_content

    def answer_and_sample_many(self, prompts, *, n, temperature, seeds, with_hidden_state=True):
        self.seeds += seeds
        out = []
        for prompt in prompts:
            hard = "hard" in prompt
            greedy = Generation(text="city0", token_logprobs=[-0.2, -0.2])
            greedy.hidden_state = np.full(self.dim, 0.8 if hard else -0.8, dtype=np.float32)
            texts = [f"city{j % 4}" for j in range(n)] if hard else ["city0"] * n
            out.append((greedy, [Generation(text=t, token_logprobs=[-0.2]) for t in texts]))
        return out

    def yes_no_many(self, prompts, *, with_hidden_state=True):
        return [((-2.0, -0.2) if "hard" in p else (-0.2, -2.0)) + (np.zeros(4, np.float32),) for p in prompts]


class TestLiveWrapper:
    def certified(self, fitted, tmp_path):
        fused, _, held = fitted
        digest = fused.save(tmp_path / "unit.scorer.npz")
        issuer = Abstainer(LiveBackend(), fused, k=6, scorer_digest=digest)
        issuer.calibrate(held, alpha=0.10, delta=0.1, method="fallback")
        issuer.save_calibration(tmp_path / "unit.calib.json", scorer_file="unit.scorer.npz")
        return digest

    def test_a_certificate_for_a_fitted_scorer_is_served_from_its_file(self, fitted, tmp_path):
        digest = self.certified(fitted, tmp_path)
        certificate = json.loads((tmp_path / "unit.calib.json").read_text(encoding="utf-8"))
        assert certificate["scorer"] == "fused" and certificate["scorer_sha256"] == digest
        assert certificate["scorer_file"] == "unit.scorer.npz" and certificate["method"] == "fallback"

        scorer = Fused.load(tmp_path / "unit.scorer.npz", fixed_scorer)
        live = Abstainer(LiveBackend(), scorer, k=6, scorer_digest=file_digest(tmp_path / "unit.scorer.npz"))
        live.load_calibration(tmp_path / "unit.calib.json")
        easy = live.ask("What is the capital of France?")
        hard = live.ask("A hard question?")
        assert easy.answered and easy.text == "city0"
        assert not hard.answered and hard.text is None
        assert hard.score > live.calibration.threshold >= easy.score

    def test_a_refitted_scorer_cannot_borrow_the_certificate(self, fitted, tmp_path):
        self.certified(fitted, tmp_path)
        _, train, _ = fitted
        refit = Fused([LexicalDiversity(), SelfCheck(), ActivationProbe()]).fit(train[:300])
        other = Abstainer(LiveBackend(), refit, k=6, scorer_digest=refit.save(tmp_path / "other.npz"))
        with pytest.raises(ValueError, match="different fitted scorer"):
            other.load_calibration(tmp_path / "unit.calib.json")

    def test_a_fixed_scorer_cannot_load_a_certificate_issued_for_a_file(self, fitted, tmp_path):
        self.certified(fitted, tmp_path)
        fused, _, _ = fitted
        unverified = Abstainer(LiveBackend(), fused, k=6)  # same name, digest never checked
        with pytest.raises(ValueError, match="different fitted scorer"):
            unverified.load_calibration(tmp_path / "unit.calib.json")

    def test_naming_a_scorer_file_requires_knowing_its_digest(self, fitted, tmp_path):
        fused, _, held = fitted
        ab = Abstainer(LiveBackend(), fused, k=6)
        ab.calibrate(held, alpha=0.10, delta=0.1)
        with pytest.raises(ValueError, match="digest"):
            ab.save_calibration(tmp_path / "c.json", scorer_file="somewhere.npz")

    def test_live_records_carry_the_signals_the_calibration_records_had(self):
        record = Abstainer(LiveBackend(), LexicalDiversity(), k=6).record_for("Where?", "A passage.")
        assert record.meta["check"]["informed"] == [-0.2, -2.0]
        assert record.meta["hidden_layers"] == [3, 5] and "check_hidden" in record.meta
        assert record.greedy.hidden_state is not None and len(record.samples) == 6
        assert "verbalized" not in record.meta
        assert record.prompt == "A passage.\n\nQuestion: Where?"

    def test_asking_twice_draws_the_same_samples(self):
        backend = LiveBackend()
        ab = Abstainer(backend, LexicalDiversity(), k=6)
        first = ab.record_for("Where?", "A passage.")
        second = ab.record_for("Where?", "A passage.")
        other = ab.record_for("Where?", "Another passage.")
        assert backend.seeds[0] == backend.seeds[1] != backend.seeds[2]
        assert first.qid == second.qid != other.qid and first.qid.startswith("live:")


class TestStoreAfterAKilledWriter:
    def test_a_resumed_run_does_not_weld_its_first_record_onto_a_fragment(self, tmp_path):
        path = tmp_path / "s.jsonl"
        with RecordStore(path) as store:
            store.append(make_record(qid="good"))
        with path.open("a", encoding="utf-8") as handle:
            handle.write('{"qid": "half", "question": "wh')  # the writer died here
        with RecordStore(path) as store:
            store.append(make_record(qid="next"))
        assert [r.qid for r in RecordStore(path)] == ["good", "next"]

    def test_a_clean_file_gains_no_blank_lines(self, tmp_path):
        path = tmp_path / "s.jsonl"
        for qid in ("a", "b", "c"):
            with RecordStore(path) as store:
                store.append(make_record(qid=qid))
        assert path.read_text(encoding="utf-8").count("\n") == 3
