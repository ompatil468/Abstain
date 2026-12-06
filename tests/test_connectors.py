"""The connectors, against fake servers on this machine: no network, no key, no model."""

import json
import math
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from abstain.generators.remote import (
    ABSENT_LOGPROB, ClaudeBackend, ConnectorError, OpenAIBackend, _replies_to_pair, connect, from_spec,
)
from abstain.pipeline import CHECK_SYSTEM, _records_batched, check_request
from abstain.data import Example


class FakeServer:
    """An OpenAI-style server whose quirks a test can set."""

    def __init__(self, *, refuses=(), one_reply_at_a_time=False, logprobs=True, fail_first=0, requires_new_limit=False,
                 model="served-v1", reply="Paris"):
        self.requests, self.headers = [], []
        self.refuses, self.one_at_a_time, self.logprobs = set(refuses), one_reply_at_a_time, logprobs
        self.fail_first, self.requires_new_limit, self.model, self.reply = fail_first, requires_new_limit, model, reply
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                outer.headers.append(dict(self.headers))
                status, answer = outer.respond(body)
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if status == 429:
                    self.send_header("Retry-After", "0")
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def respond(self, body):
        if self.fail_first > 0:
            self.fail_first -= 1
            return 429, {"error": {"message": "slow down"}}
        for name in self.refuses:
            if name in body:
                return 400, {"error": {"message": f"Unsupported parameter: '{name}'"}}
        if self.requires_new_limit and "max_tokens" in body:
            return 400, {"error": {"message": "Use 'max_completion_tokens' instead."}}
        if body.get("top_logprobs"):
            entries = [{"token": "Yes", "logprob": -0.1}, {"token": " yes", "logprob": -3.0}, {"token": "No", "logprob": -2.5}]
            choice = {"message": {"content": "Yes"}, "finish_reason": "length",
                      "logprobs": {"content": [{"token": "Yes", "logprob": -0.1, "top_logprobs": entries}]}}
            return 200, {"model": self.model, "choices": [choice], "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
        n = 1 if self.one_at_a_time else body.get("n", 1)
        choice = {"message": {"content": self.reply}, "finish_reason": "stop"}
        if self.logprobs and body.get("logprobs"):
            choice["logprobs"] = {"content": [{"token": "Paris", "logprob": -0.25}]}
        return 200, {"model": self.model, "choices": [choice] * n, "usage": {"prompt_tokens": 10, "completion_tokens": 2}}

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def serve():
    servers = []

    def start(**kwargs):
        servers.append(FakeServer(**kwargs))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def backend_for(server, **kwargs):
    return OpenAIBackend("some-model", base_url=server.url, **kwargs)


class TestOpenAIStyle:
    def test_samples_come_back_with_their_probabilities(self, serve):
        server = serve()
        backend = backend_for(server)
        samples = backend.generate(backend.build_prompt("Capital of France?"), n=4, seed=3)
        assert [s.text for s in samples] == ["Paris"] * 4
        assert samples[0].token_logprobs == [-0.25] and backend.returns_logprobs
        sent = server.requests[0]
        assert sent["n"] == 4 and sent["temperature"] == 1.0 and sent["seed"] == 3 and sent["logprobs"] is True

    def test_a_server_that_returns_no_probabilities_is_treated_as_text_only(self, serve):
        server = serve(logprobs=False)
        backend = backend_for(server)
        assert backend.generate(backend.build_prompt("Q?"), n=2)[0].token_logprobs is None
        assert backend.returns_logprobs is False
        backend.generate(backend.build_prompt("Q?"), n=1)
        assert "logprobs" not in server.requests[-1]

    def test_a_server_that_refuses_a_parameter_is_not_sent_it_again(self, serve):
        server = serve(refuses=("temperature", "seed"))
        backend = backend_for(server)
        assert backend.generate(backend.build_prompt("Q?"), n=2, seed=1)[0].text == "Paris"
        backend.generate(backend.build_prompt("Q?"), n=2, seed=1)
        assert "temperature" not in server.requests[-1] and "seed" not in server.requests[-1]
        assert len(server.requests) == 4  # two refusals, once each, then two good requests

    def test_a_server_that_wants_the_newer_token_limit_gets_it(self, serve):
        server = serve(requires_new_limit=True)
        backend = backend_for(server)
        backend.generate(backend.build_prompt("Q?"))
        assert server.requests[-1]["max_completion_tokens"] == backend.sample_max_new_tokens
        assert "max_tokens" not in server.requests[-1]

    def test_a_server_that_gives_one_reply_at_a_time_is_asked_again_with_new_seeds(self, serve):
        server = serve(one_reply_at_a_time=True)
        backend = backend_for(server)
        assert len(backend.generate(backend.build_prompt("Q?"), n=3, seed=10)) == 3
        assert [r["seed"] for r in server.requests] == [10, 11, 12]

    def test_a_busy_server_is_retried_and_other_errors_are_not(self, serve):
        server = serve(fail_first=2)
        backend = backend_for(server)
        assert backend.generate(backend.build_prompt("Q?"))[0].text == "Paris"
        assert len(server.requests) == 3
        worse = backend_for(serve(refuses=("model",)))
        with pytest.raises(ConnectorError, match="refused the request"):
            worse.generate(worse.build_prompt("Q?"))

    def test_the_self_check_reads_probabilities_when_it_can(self, serve):
        backend = backend_for(serve(), logprobs=True)
        (log_yes, log_no, hidden), = backend.yes_no_many([backend.build_raw_prompt("Right?", system=CHECK_SYSTEM)])
        # "Yes" and " yes" are one answer; "No" is the other
        assert log_yes == pytest.approx(math.log(math.exp(-0.1) + math.exp(-3.0))) and log_no == pytest.approx(-2.5)
        assert hidden is None

    def test_the_self_check_asks_several_times_when_it_cannot(self, serve):
        server = serve(logprobs=False, reply="No.")
        backend = backend_for(server, logprobs=False, check_replies=3)
        (log_yes, log_no, _), = backend.yes_no_many([backend.build_raw_prompt("Right?", system=CHECK_SYSTEM)])
        assert server.requests[-1]["n"] == 3
        assert (log_yes, log_no) == pytest.approx(_replies_to_pair(["no", "no", "no"]))

    def test_a_key_is_sent_when_set_and_refused_when_a_hosted_server_needs_one(self, serve, monkeypatch):
        server = serve()
        monkeypatch.setenv("SOME_KEY", "secret-value")
        backend = backend_for(server, api_key_env="SOME_KEY")
        backend.generate(backend.build_prompt("Q?"))
        assert server.headers[-1]["Authorization"] == "Bearer secret-value"
        assert "secret-value" not in json.dumps(backend.spec())
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        hosted = connect("openai", "gpt-something")
        with pytest.raises(ConnectorError, match="OPENAI_API_KEY"):
            hosted.generate(hosted.build_prompt("Q?"))

    def test_an_unreachable_server_says_so(self):
        backend = OpenAIBackend("m", base_url="http://127.0.0.1:9/v1", retries=0, timeout=2)
        with pytest.raises(ConnectorError, match="could not reach"):
            backend.generate(backend.build_prompt("Q?"))

    def test_a_certificate_can_reach_the_same_server_again(self, serve):
        server = serve()
        backend = backend_for(server, logprobs=True, check_replies=5)
        backend.generate(backend.build_prompt("Q?"))
        again = from_spec(json.loads(json.dumps(backend.spec())))
        assert isinstance(again, OpenAIBackend) and again.base_url == server.url and again.model == "some-model"
        assert again.returns_logprobs and again.check_replies == 5 and again.pinned_model == "served-v1"

    def test_a_different_version_on_the_server_is_warned_about_once(self, serve):
        backend = backend_for(serve(model="served-v2"), served_model="served-v1")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            backend.generate(backend.build_prompt("Q?"))
            backend.generate(backend.build_prompt("Q?"))
        assert len(caught) == 1 and "calibrate this one again" in str(caught[0].message)


class TestRecords:
    """The connector drives the same pipeline a local model goes through."""

    def test_a_record_needs_no_activations(self, serve):
        backend = backend_for(serve(), logprobs=True)
        example = Example(qid="q1", question="Capital of France?", gold=["Paris"], context="Paris is in France.",
                          dataset="unit", group="what")
        record, = _records_batched([example], backend, k=4, temperature=1.0, with_verbalized=False,
                                   with_hidden_state=False, with_self_check=True, seed=0)
        assert record.greedy.text == "Paris" and len(record.samples) == 4
        assert record.greedy.hidden_state is None and "check_hidden" not in record.meta
        assert set(record.meta["check"]) == {"plain", "informed"}
        messages = json.loads(record.prompt)
        assert messages[0]["role"] == "system" and "Capital of France?" in messages[-1]["content"]

    def test_the_cost_of_a_question_is_counted(self, serve):
        backend = backend_for(serve(), logprobs=False, check_replies=3)
        prompt = backend.build_prompt("Q?")
        backend.answer_and_sample_many([prompt], n=10)
        backend.yes_no_many([backend.build_raw_prompt(check_request("Q?", "A"), system=CHECK_SYSTEM)] * 2)
        assert backend.usage["calls"] == 4  # the samples together, the answer, each check together
        assert backend.usage["input_tokens"] == 40 and backend.usage["output_tokens"] == 8


class FakeClaude:
    """The documented shape of `client.messages.create`, and what it was asked."""

    def __init__(self, text="Paris", stop_reason="end_turn", model="claude-test"):
        self.calls, self.text, self.stop_reason, self.model = [], text, stop_reason, model
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **request):
        self.calls.append(request)
        content = [SimpleNamespace(type="thinking", thinking="")]
        if self.text:
            content.append(SimpleNamespace(type="text", text=self.text))
        return SimpleNamespace(content=content, stop_reason=self.stop_reason, model=self.model,
                               usage=SimpleNamespace(input_tokens=7, output_tokens=3))


class TestClaude:
    def test_each_sample_is_its_own_request_and_no_sampling_parameter_is_sent(self):
        fake = FakeClaude()
        backend = ClaudeBackend("claude-test", client=fake)
        prompt = backend.build_prompt("Capital of France?")
        assert [s.text for s in backend.generate(prompt, n=3, temperature=1.0, seed=4)] == ["Paris"] * 3
        assert backend.greedy(prompt).text == "Paris"
        assert len(fake.calls) == 4
        for call in fake.calls:
            assert not {"temperature", "top_p", "top_k", "seed", "n", "fallbacks", "betas"} & set(call)
        assert fake.calls[0]["system"] and all(m["role"] != "system" for m in fake.calls[0]["messages"])

    def test_it_returns_no_probabilities_and_the_self_check_asks_three_times(self):
        fake = FakeClaude(text="Yes")
        backend = ClaudeBackend("claude-test", client=fake)
        (log_yes, log_no, hidden), = backend.yes_no_many([backend.build_raw_prompt("Right?", system=CHECK_SYSTEM)])
        assert len(fake.calls) == 3 and backend.returns_logprobs is False and hidden is None
        assert (log_yes, log_no) == pytest.approx(_replies_to_pair(["yes"] * 3))

    def test_a_request_declined_gives_no_text_and_no_error(self):
        backend = ClaudeBackend("claude-test", client=FakeClaude(text="", stop_reason="refusal"))
        answer = backend.greedy(backend.build_prompt("Q?"))
        assert answer.text == "" and answer.finish_reason == "refusal"

    def test_a_reply_cut_off_while_thinking_is_counted(self):
        backend = ClaudeBackend("claude-test", client=FakeClaude(text="", stop_reason="max_tokens"))
        backend.greedy(backend.build_prompt("Q?"))
        assert backend.usage["cut_short"] == 1

    def test_effort_is_sent_only_when_chosen_and_the_certificate_keeps_it(self):
        fake = FakeClaude()
        backend = ClaudeBackend("claude-test", client=fake, effort="low")
        backend.greedy(backend.build_prompt("Q?"))
        assert fake.calls[0]["output_config"] == {"effort": "low"}
        spec = backend.spec()
        assert spec["effort"] == "low" and spec["served_model"] == "claude-test"
        assert isinstance(from_spec(spec), ClaudeBackend) and from_spec(spec).effort == "low"

    def test_the_sdk_is_asked_for_only_when_used(self, monkeypatch):
        import builtins

        real = builtins.__import__

        def no_sdk(name, *args, **kwargs):
            if name == "anthropic":
                raise ImportError
            return real(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_sdk)
        backend = ClaudeBackend("claude-test")
        with pytest.raises(ConnectorError, match=r"abstain\[claude\]"):
            backend.greedy(backend.build_prompt("Q?"))


class TestConnect:
    def test_providers_reach_their_usual_servers(self):
        assert connect("ollama", "m").base_url == "http://localhost:11434/v1"
        assert connect("lmstudio", "m").base_url == "http://localhost:1234/v1"
        assert connect("openai", "m", base_url="http://elsewhere/v1/").base_url == "http://elsewhere/v1"
        assert isinstance(connect("claude", "m"), ClaudeBackend)

    def test_an_unknown_provider_is_refused(self):
        with pytest.raises(ValueError, match="unknown provider"):
            connect("nonsense", "m")
        with pytest.raises(ValueError, match="base_url"):
            connect("claude", "m", base_url="http://x")


def test_a_written_reply_counts_by_its_first_word():
    log_yes, log_no = _replies_to_pair(["Yes.", "no", "No, it is not", "I cannot say"])
    assert log_yes > ABSENT_LOGPROB and log_no > log_yes
