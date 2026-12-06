"""The test server of round 11, with the connector at the other end and a stand-in for the model."""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
from serve_openai import make_handler  # noqa: E402

from abstain.generators.remote import ConnectorError, OpenAIBackend  # noqa: E402
from abstain.records import Generation  # noqa: E402


def said():
    return Generation(text="trimmed", raw_text=" Paris. And more", token_logprobs=[-0.5, -0.25], finish_reason="stop")


class StandIn:
    name = "models/Stand-In-3B"
    max_new_tokens = 32
    sample_max_new_tokens = 12

    def __init__(self):
        self.calls = []

    def generate(self, prompt, *, n, temperature, max_new_tokens, seed, with_hidden_state, trim):
        self.calls.append(("alone", n, temperature, max_new_tokens, seed))
        return [said() for _ in range(n)]

    def greedy_many(self, prompts, *, trim):
        self.calls.append(("greedy", len(prompts)))
        return [said() for _ in prompts]

    def sample_many(self, prompts, *, n, temperature, seeds, trim):
        self.calls.append(("sample", len(prompts), n, temperature, seeds))
        return [[said() for _ in range(n)] for _ in prompts]

    def yes_no_many(self, prompts, *, with_hidden_state):
        self.calls.append(("yes_no", len(prompts)))
        return [(-0.2, -1.8, None) for _ in prompts]


@pytest.fixture
def serve():
    servers = []

    def start(**kwargs):
        stand_in = StandIn()
        handler = make_handler(stand_in, prompt_for=lambda messages: json.dumps(messages), **kwargs)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        backend = OpenAIBackend("Stand-In-3B", base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", retries=1)
        return backend, stand_in

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_the_connector_reads_what_a_local_model_gives(serve):
    backend, stand_in = serve(logprobs=True)
    samples = backend.generate(backend.build_prompt("Capital of France?"), n=3, temperature=1.0, seed=5)
    assert len(samples) == 3 and samples[0].token_logprobs == [-0.5, -0.25]
    assert samples[0].raw_text == " Paris. And more"
    assert stand_in.calls[0] == ("sample", 1, 3, 1.0, [5])
    assert backend.greedy(backend.build_prompt("Q?")).token_logprobs == [-0.5, -0.25]
    assert stand_in.calls[1] == ("greedy", 1)
    (log_yes, log_no, _), = backend.yes_no_many([backend.build_raw_prompt("Right?", system="Say yes or no.")])
    assert (log_yes, log_no) == pytest.approx((-0.2, -1.8))
    assert backend.served_model == "Stand-In-3B" and backend.available_models() == ["Stand-In-3B"]


def test_without_logprobs_the_same_model_is_text_only(serve):
    backend, stand_in = serve(logprobs=False)
    assert backend.generate(backend.build_prompt("Q?"), n=2)[0].token_logprobs is None
    assert backend.returns_logprobs is False
    backend.yes_no_many([backend.build_raw_prompt("Right?", system="Say yes or no.")])
    assert stand_in.calls[-1] == ("alone", 3, 1.0, 4, None)  # three written replies, no probabilities


def test_requests_that_arrive_together_share_a_pass(serve):
    backend, stand_in = serve(logprobs=True)
    prompts = [backend.build_prompt(f"Question {i}?") for i in range(8)]
    with ThreadPoolExecutor(8) as pool:
        replies = list(pool.map(lambda p: backend.generate(p, n=10, temperature=1.0, seed=1), prompts))
    assert all(len(r) == 10 and r[0].raw_text == " Paris. And more" for r in replies)
    sizes = [call[1] for call in stand_in.calls]
    assert sum(sizes) == 8 and max(sizes) <= 4 and len(sizes) < 8  # together, and never more than four


def test_a_failed_batch_is_heard_by_the_request_that_asked(serve):
    backend, stand_in = serve(logprobs=True)
    backend.retries = 0

    def fails(prompts, *, trim):
        raise RuntimeError("out of memory")

    stand_in.greedy_many = fails
    with pytest.raises((ConnectorError, Exception), match="out of memory|503"):
        backend.greedy(backend.build_prompt("Q?"))
    assert backend.generate(backend.build_prompt("Q?"))[0].raw_text == " Paris. And more"  # the worker lives on


def test_too_hot_is_a_503_the_connector_waits_on(serve):
    class TooHot:
        calls = 0

        def check(self):
            type(self).calls += 1
            if type(self).calls == 1:
                raise RuntimeError("the card is at 86 C")

    backend, _ = serve(logprobs=True, guard=TooHot())
    assert backend.generate(backend.build_prompt("Q?"))[0].raw_text == " Paris. And more"
    assert TooHot.calls == 2
