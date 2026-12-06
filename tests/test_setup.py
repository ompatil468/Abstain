"""`abstain setup` end to end against a pretend model on this machine: no network, no key, no GPU."""

import hashlib
import json
import random
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import abstain
from abstain.attach import MIN_QUESTIONS, read_questions
from abstain.cli import main
from abstain.generators.remote import OpenAIBackend


class PretendModel:
    """A server for a model that knows some questions and guesses at the rest.

    Whether it knows one is fixed by the number in the question. It repeats itself on what it
    knows and says something different each time on what it does not, as real models do, which
    is what gives abstain something to read. It gives no probabilities.
    """

    WORDS = ["beta", "gamma", "delta", "epsilon", "zeta", "theta", "kappa", "lambda"]

    def __init__(self, *, model="pretend-v1", fail_every=0, knows=0.7):
        self.model, self.fail_every, self.knows = model, fail_every, knows
        self.calls = 0
        self.rng = random.Random(0)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self._send(200, {"data": [{"id": "pretend-v1"}, {"id": "another"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self._send(*outer.reply(body))

            def _send(self, status, answer):
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def knows_question(self, number: int) -> bool:
        digest = hashlib.sha1(str(number).encode()).digest()[0]
        return digest < self.knows * 256

    def reply(self, body):
        self.calls += 1
        if self.fail_every and self.calls % self.fail_every == 0:
            return 400, {"error": {"message": "this one is not allowed"}}
        text = body["messages"][-1]["content"]
        found = re.findall(r"question (\d+)", text)
        known = self.knows_question(int(found[-1])) if found else True
        if body["max_tokens"] <= 4:  # the self-check
            word = lambda: "Yes" if (known and self.rng.random() < 0.9) or self.rng.random() < 0.2 else "No"  # noqa: E731
        else:
            word = lambda: "alpha" if known else self.rng.choice(self.WORDS)  # noqa: E731
        choices = [{"message": {"content": word()}, "finish_reason": "stop"} for _ in range(body.get("n", 1))]
        return 200, {"model": self.model, "choices": choices, "usage": {"prompt_tokens": 30, "completion_tokens": 2}}

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def model():
    server = PretendModel()
    yield server
    server.close()


@pytest.fixture
def questions(tmp_path):
    path = tmp_path / "mine.jsonl"
    rows = [{"question": f"What is the word for question {i}?", "answers": ["alpha"]} for i in range(400)]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def run_setup(server, questions, folder, *extra):
    main(["setup", "--provider", "openai", "--model", "pretend", "--base-url", server.url, "--questions-file",
          str(questions), "--folder", str(folder), "--no-semantic", "--alpha", "0.1", *extra])


def test_setup_gives_a_certificate_that_abstain_load_can_use(model, questions, tmp_path, monkeypatch):
    folder = tmp_path / "attached"
    monkeypatch.setenv("OPENAI_API_KEY", "secret-value")
    run_setup(model, questions, folder)

    path = folder / "mine-10.calib.json"
    certificate = json.loads(path.read_text(encoding="utf-8"))
    assert certificate["feasible"] and certificate["n_calibration"] == 300
    assert certificate["connector"]["base_url"] == model.url and certificate["signals"] == "text only"
    assert certificate["connector"]["served_model"] == "pretend-v1"
    # the key goes nowhere: not in the certificate and not in anything else kept
    for kept in folder.iterdir():
        if kept.suffix == ".json" or kept.suffix == ".jsonl":
            assert "secret-value" not in kept.read_text(encoding="utf-8")

    ai = abstain.load(path)
    assert isinstance(ai.backend, OpenAIBackend) and ai.backend.base_url == model.url
    known = next(i for i in range(1000, 2000) if model.knows_question(i))
    unknown = next(i for i in range(1000, 2000) if not model.knows_question(i))
    said = ai.ask(f"What is the word for question {known}?")
    assert said.answered and said.text == "alpha"
    assert not ai.ask(f"What is the word for question {unknown}?").answered
    assert "at most 10.0%" in ai.guarantee


def test_a_stopped_setup_picks_up_without_asking_again(model, questions, tmp_path, capsys):
    folder = tmp_path / "attached"
    run_setup(model, questions, folder)
    calls = model.calls
    capsys.readouterr()
    run_setup(model, questions, folder)
    assert model.calls - calls == 1  # the one question that finds out what the model allows


def test_records_from_another_version_are_not_mixed_in(model, questions, tmp_path):
    folder = tmp_path / "attached"
    run_setup(model, questions, folder)
    model.model = "pretend-v2"
    with pytest.raises(SystemExit, match="cannot mix"):
        run_setup(model, questions, folder)


def test_too_many_failures_stop_before_anything_is_certified(questions, tmp_path):
    server = PretendModel(fail_every=7)
    try:
        with pytest.raises(SystemExit, match="never got an answer"):
            run_setup(server, questions, tmp_path / "attached")
        assert not list((tmp_path / "attached").glob("*.calib.json"))
    finally:
        server.close()


def test_a_promise_that_cannot_be_made_is_reported_and_saves_nothing(questions, tmp_path, capsys):
    server = PretendModel(knows=0.03)  # too few right answers to promise anything about
    try:
        with pytest.raises(SystemExit, match="no promise could be made"):
            run_setup(server, questions, tmp_path / "attached", "--alpha", "0.02")
        assert "not possible on these questions" in capsys.readouterr().out
        assert not list((tmp_path / "attached").glob("*.calib.json"))
    finally:
        server.close()


@pytest.mark.parametrize("knows, says", [(0.0, "fitting questions wrong"), (1.0, "fitting questions right")])
def test_a_model_always_wrong_or_always_right_is_told_why(questions, tmp_path, knows, says):
    server = PretendModel(knows=knows)
    try:
        with pytest.raises(SystemExit, match=says):
            run_setup(server, questions, tmp_path / "attached")
    finally:
        server.close()


def test_a_paid_service_is_not_called_until_someone_agrees(tmp_path, monkeypatch, questions):
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    called = []
    monkeypatch.setattr(OpenAIBackend, "_post", lambda self, body: called.append(body))
    with pytest.raises(SystemExit, match="nothing was sent"):
        main(["setup", "--provider", "openai", "--model", "m", "--questions-file", str(questions),
              "--folder", str(tmp_path / "attached")])
    assert not called


def test_no_one_at_the_keyboard_is_told_what_to_pass(tmp_path, monkeypatch):
    def nobody(prompt):
        raise EOFError

    monkeypatch.setattr("builtins.input", nobody)
    with pytest.raises(SystemExit, match="--provider and --model"):
        main(["setup", "--folder", str(tmp_path / "attached")])


def test_setup_asks_which_model_and_lists_what_the_server_has(model, questions, tmp_path, monkeypatch, capsys):
    replies = iter(["2", "pretend"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    # the second choice is any server speaking the protocol, here the one on this machine
    main(["setup", "--base-url", model.url, "--questions-file", str(questions), "--folder", str(tmp_path / "attached"),
          "--no-semantic", "--alpha", "0.1"])
    out = capsys.readouterr().out
    assert "Which model should abstain attach to?" in out and "This server has: another, pretend-v1" in out
    assert (tmp_path / "attached" / "mine-10.calib.json").exists()


def test_attaching_to_a_server_needs_no_torch_transformers_or_datasets(model, questions, tmp_path):
    """What `pip install abstain` promises someone with an API and no GPU, in a process that has none of them."""
    folder = tmp_path / "attached"
    script = f"""
import sys
for missing in ("torch", "transformers", "datasets", "accelerate", "anthropic", "sentence_transformers"):
    sys.modules[missing] = None
import abstain
from abstain.cli import main
main(["setup", "--provider", "openai", "--model", "pretend", "--base-url", {model.url!r},
      "--questions-file", {str(questions)!r}, "--folder", {str(folder)!r}, "--alpha", "0.1"])
ai = abstain.load({str(folder / "mine-10.calib.json")!r})
print(ai.ask("What is the word for question 1?").status)
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=240)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "the entailment signals are off" in done.stdout
    assert done.stdout.strip().splitlines()[-1] in ("answered", "refused")


class TestYourOwnQuestions:
    def test_a_line_without_answers_is_named(self, tmp_path):
        path = tmp_path / "q.jsonl"
        path.write_text('{"question": "Q?", "answers": ["a"]}\n{"question": "R?"}\n', encoding="utf-8")
        with pytest.raises(SystemExit, match=r"q\.jsonl:2"):
            read_questions(path)

    def test_repeats_are_dropped_and_one_answer_may_be_given_alone(self, tmp_path):
        path = tmp_path / "q.jsonl"
        path.write_text('{"question": "Q?", "answer": "a"}\n{"question": "Q?", "answer": "a"}\n', encoding="utf-8")
        examples = read_questions(path)
        assert len(examples) == 1 and examples[0].gold == ["a"]

    def test_too_few_are_refused_before_anything_is_spent(self, model, tmp_path):
        path = tmp_path / "few.jsonl"
        path.write_text("\n".join(json.dumps({"question": f"Q{i}?", "answers": ["a"]}) for i in range(MIN_QUESTIONS - 1)),
                        encoding="utf-8")
        calls = model.calls
        with pytest.raises(SystemExit, match=f"at least {MIN_QUESTIONS}"):
            run_setup(model, path, tmp_path / "attached")
        assert model.calls - calls <= 1
