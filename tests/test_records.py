import json

import numpy as np
import pytest

from abstain.records import Generation, QueryRecord, RecordStore
from conftest import make_record


class TestGeneration:
    def test_mean_logprob_is_length_normalised(self):
        short = Generation("a", [-1.0])
        long = Generation("a b c", [-1.0, -1.0, -1.0])
        assert short.mean_logprob == long.mean_logprob == -1.0
        assert short.sum_logprob == -1.0
        assert long.sum_logprob == -3.0

    def test_missing_logprobs_are_nan_not_zero(self):
        # zero would read as perfect confidence; NaN propagates and gets caught
        g = Generation("a", None)
        assert np.isnan(g.mean_logprob)
        assert np.isnan(g.sum_logprob)
        assert g.n_tokens == 0

    def test_empty_logprob_list_is_nan(self):
        assert np.isnan(Generation("", []).mean_logprob)

    def test_round_trip_without_hidden_state(self):
        g = Generation("Paris", [-0.1, -0.25], finish_reason="stop")
        back = Generation.from_dict(json.loads(json.dumps(g.to_dict())))
        assert back.text == "Paris"
        assert back.token_logprobs == pytest.approx([-0.1, -0.25])
        assert back.finish_reason == "stop"
        assert back.hidden_state is None

    def test_raw_completion_survives_the_round_trip(self):
        g = Generation("G. H. Hardy", [-0.2], raw_text="G. H. Hardy. He was a mathematician.")
        back = Generation.from_dict(json.loads(json.dumps(g.to_dict())))
        assert back.text == "G. H. Hardy"
        assert back.raw_text == "G. H. Hardy. He was a mathematician."

    def test_raw_completion_is_not_duplicated_on_disk_when_identical(self):
        g = Generation("Paris", [-0.1], raw_text="Paris")
        assert "raw" not in g.to_dict()
        assert Generation.from_dict(g.to_dict()).raw_text == "Paris"

    def test_round_trip_preserves_hidden_state_within_fp16(self):
        vec = np.random.default_rng(0).normal(size=128).astype(np.float32)
        g = Generation("x", [-0.5], hidden_state=vec)
        back = Generation.from_dict(json.loads(json.dumps(g.to_dict())))
        assert back.hidden_state.shape == (128,)
        # stored as fp16 to halve the file; tolerance reflects that choice
        assert np.allclose(back.hidden_state, vec, atol=1e-3)


class TestQueryRecord:
    def test_loss_inverts_correct(self):
        assert make_record(correct=True).loss == 0.0
        assert make_record(correct=False).loss == 1.0

    def test_ungraded_record_raises_rather_than_defaulting(self):
        rec = make_record()
        rec.correct = None
        with pytest.raises(ValueError, match="not been graded"):
            _ = rec.loss

    def test_round_trip(self):
        rec = make_record(qid="q7", sample_texts=("a", "b", "a"), dim=8, verbalized="CONFIDENCE: 80")
        back = QueryRecord.from_dict(json.loads(json.dumps(rec.to_dict())))
        assert back.qid == "q7"
        assert back.sample_texts == ["a", "b", "a"]
        assert back.gold == rec.gold
        assert back.group == rec.group
        assert back.correct is True
        assert back.meta["verbalized"] == "CONFIDENCE: 80"
        assert back.greedy.hidden_state.shape == (8,)


class TestRecordStore:
    def test_append_and_load(self, tmp_path):
        path = tmp_path / "s.jsonl"
        with RecordStore(path) as store:
            store.extend([make_record(qid=f"q{i}") for i in range(5)])
        loaded = RecordStore(path).load()
        assert [r.qid for r in loaded] == [f"q{i}" for i in range(5)]
        assert len(RecordStore(path)) == 5

    def test_missing_file_is_empty_not_an_error(self, tmp_path):
        store = RecordStore(tmp_path / "nope.jsonl")
        assert store.load() == []
        assert store.existing_qids() == set()

    def test_reopening_appends_rather_than_truncating(self, tmp_path):
        path = tmp_path / "s.jsonl"
        with RecordStore(path) as s:
            s.append(make_record(qid="a"))
        with RecordStore(path) as s:
            s.append(make_record(qid="b"))
        assert {r.qid for r in RecordStore(path)} == {"a", "b"}

    def test_existing_qids_enables_resume(self, tmp_path):
        path = tmp_path / "s.jsonl"
        with RecordStore(path) as s:
            s.extend([make_record(qid=f"q{i}") for i in range(3)])
        assert RecordStore(path).existing_qids() == {"q0", "q1", "q2"}

    def test_survives_a_line_truncated_by_a_crash(self, tmp_path):
        path = tmp_path / "s.jsonl"
        with RecordStore(path) as s:
            s.extend([make_record(qid="good1"), make_record(qid="good2")])
        # simulate the process dying mid-write
        with path.open("a", encoding="utf-8") as fh:
            fh.write('{"qid": "half", "question": "wh')
        loaded = RecordStore(path).load()
        assert [r.qid for r in loaded] == ["good1", "good2"]

    def test_a_second_writer_is_refused(self, tmp_path):
        """Two runs appending to one store duplicate work and corrupt the splits."""
        path = tmp_path / "s.jsonl"
        first = RecordStore(path)
        first.append(make_record(qid="a"))
        second = RecordStore(path)
        with pytest.raises(RuntimeError, match="already being written"):
            second.append(make_record(qid="b"))
        first.close()

    def test_the_lock_is_released_on_close(self, tmp_path):
        path = tmp_path / "s.jsonl"
        with RecordStore(path) as first:
            first.append(make_record(qid="a"))
        with RecordStore(path) as second:
            second.append(make_record(qid="b"))
        assert {r.qid for r in RecordStore(path)} == {"a", "b"}
        assert not RecordStore(path).lock_path.exists()

    def test_reading_never_needs_the_lock(self, tmp_path):
        path = tmp_path / "s.jsonl"
        writer = RecordStore(path)
        writer.append(make_record(qid="a"))
        # a run in progress can be inspected without interrupting it
        assert [r.qid for r in RecordStore(path)] == ["a"]
        writer.close()

    def test_duplicate_question_ids_are_yielded_once(self, tmp_path):
        path = tmp_path / "s.jsonl"
        with RecordStore(path) as s:
            s.append(make_record(qid="a", sample_texts=("first",)))
            s.append(make_record(qid="b"))
            s.append(make_record(qid="a", sample_texts=("second",)))
        store = RecordStore(path)
        loaded = store.load()
        assert [r.qid for r in loaded] == ["a", "b"]
        assert loaded[0].sample_texts == ["first"]
        assert store.duplicates_skipped == 1
        assert len(store) == 2

    def test_blank_lines_are_skipped(self, tmp_path):
        path = tmp_path / "s.jsonl"
        with RecordStore(path) as s:
            s.append(make_record(qid="a"))
        with path.open("a", encoding="utf-8") as fh:
            fh.write("\n\n")
        assert len(RecordStore(path).load()) == 1

    def test_unicode_survives_the_round_trip(self, tmp_path):
        path = tmp_path / "s.jsonl"
        rec = make_record(qid="u", question="Où est Paris ?", gold=("Paris", "Île-de-France"))
        with RecordStore(path) as s:
            s.append(rec)
        back = RecordStore(path).load()[0]
        assert back.question == "Où est Paris ?"
        assert "Île-de-France" in back.gold
