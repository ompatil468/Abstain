"""The status file a generation run writes for whoever is watching.

A run of 15,412 questions died one dataset from the end because of this file:
on Windows a file cannot be replaced while another process has it open, the
status page was reading it at that instant, and the error went straight up
through the generator. The records were safe (they are appended, never
replaced). The run was not.
"""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "bench" / "generate_all.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("generate_all", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def refuse(times, real):
    """An `os.replace` that is refused `times` times, the way an open file refuses it."""
    calls = {"n": 0}

    def replace(source, target):
        calls["n"] += 1
        if calls["n"] <= times:
            raise PermissionError(5, "Access is denied")
        real(source, target)

    return replace, calls


def test_the_status_is_written_whole(script, tmp_path):
    path = tmp_path / "generation.status.json"
    assert script.write_status(path, {"state": "running", "done": 3}) is True
    assert json.loads(path.read_text(encoding="utf-8")) == {"state": "running", "done": 3}
    assert script.write_status(path, {"state": "done"}) is True
    assert json.loads(path.read_text(encoding="utf-8")) == {"state": "done"}


def test_a_reader_holding_the_file_delays_the_write_and_does_not_stop_the_run(script, tmp_path, monkeypatch):
    path = tmp_path / "generation.status.json"
    script.write_status(path, {"done": 1})
    replace, calls = refuse(2, script.os.replace)
    monkeypatch.setattr(script.os, "replace", replace)
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)
    assert script.write_status(path, {"done": 2}) is True
    assert calls["n"] == 3
    assert json.loads(path.read_text(encoding="utf-8")) == {"done": 2}


def test_a_file_that_stays_locked_is_skipped_not_fatal(script, tmp_path, monkeypatch):
    path = tmp_path / "generation.status.json"
    script.write_status(path, {"done": 1})
    replace, calls = refuse(10**6, script.os.replace)
    monkeypatch.setattr(script.os, "replace", replace)
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)
    assert script.write_status(path, {"done": 2}, attempts=4) is False
    assert calls["n"] == 4
    # the last status that did get through is still there, and still whole
    assert json.loads(path.read_text(encoding="utf-8")) == {"done": 1}


def test_a_folder_that_cannot_be_written_is_not_fatal_either(script, tmp_path):
    assert script.write_status(tmp_path / "missing" / "generation.status.json", {"done": 1}) is False


class TestFromMemoryExamples:
    """Which worked examples a question without a passage is shown."""

    def test_general_knowledge_gets_general_examples_and_nothing_else_changes(self, script):
        from abstain.generators.hf import CLOSED_EXAMPLES, GENERAL_EXAMPLES

        assert script.from_memory_examples("trivia_fresh") is GENERAL_EXAMPLES
        assert script.from_memory_examples("trivia_train") is GENERAL_EXAMPLES
        for name, _, _ in script.PLAN:
            if not name.startswith("trivia"):
                assert script.from_memory_examples(name) is CLOSED_EXAMPLES, name

    def test_the_general_examples_are_not_science_questions_and_are_three(self):
        from abstain.generators.hf import CLOSED_EXAMPLES, GENERAL_EXAMPLES

        assert len(GENERAL_EXAMPLES) == len(CLOSED_EXAMPLES) == 3
        assert not set(GENERAL_EXAMPLES) & set(CLOSED_EXAMPLES)
        assert [answer for _, answer in GENERAL_EXAMPLES] == ["William Shakespeare", "Canberra", "1945"]

