"""A model on this machine, behind the OpenAI chat protocol: what `abstain setup` talks to in round 11.

    python bench/serve_openai.py models/Qwen2.5-3B-Instruct --quantize 4bit        # http://127.0.0.1:8791/v1

This is our own thin server, written for the test: it is not Ollama or vLLM, and a pass here says
the connector drives a real model over real HTTP, not that every server behaves like this one.
It reports the probabilities the local backend reads. `--no-logprobs` leaves them out, which turns
the same model into a text-only one.

Requests that arrive together are decoded together, up to four questions at a time, as vLLM and
llama.cpp also do: one request at a time ran at 0.08 questions a second, since the card then cannot
share a pass between questions. Each batch runs under the heat guard. When the card will not cool it
answers 503, and the connector waits and tries again. It serves only this machine and takes no key.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, "src")


def kind_of(body: dict, backend, *, logprobs: bool) -> tuple:
    """Which requests can share a pass: those asking for the same thing in the same shape."""
    n, temperature = int(body.get("n", 1)), float(body.get("temperature", 1.0))
    limit = int(body.get("max_tokens", 32))
    if logprobs and body.get("top_logprobs") and limit == 1:  # the self-check: read off the next token
        return ("check",)
    if temperature == 0.0 and n == 1 and limit == backend.max_new_tokens:
        return ("greedy",)
    if temperature > 0.0 and limit == backend.sample_max_new_tokens:
        return ("sample", n, temperature)
    return ("alone", id(body))


def run_batch(kind: tuple, bodies: list[dict], backend, *, logprobs: bool, prompt_for) -> list[dict]:
    """The responses to chat requests of one kind. `prompt_for` turns messages into the model's prompt."""
    prompts = [prompt_for(body["messages"]) for body in bodies]
    if kind[0] == "check":
        replies = []
        for log_yes, log_no, _ in backend.yes_no_many(prompts, with_hidden_state=False):
            listed = [{"token": "Yes", "logprob": log_yes}, {"token": "No", "logprob": log_no}]
            top = max(listed, key=lambda entry: entry["logprob"])
            choices = [{"message": {"role": "assistant", "content": top["token"]}, "finish_reason": "length",
                        "logprobs": {"content": [{**top, "top_logprobs": listed}]}}]
            replies.append({"choices": choices, "usage": {"prompt_tokens": 0, "completion_tokens": 1}})
        return replies
    if kind[0] == "greedy":
        generated = [[g] for g in backend.greedy_many(prompts, trim=False)]
    elif kind[0] == "sample":
        generated = backend.sample_many(prompts, n=kind[1], temperature=kind[2], seeds=[b.get("seed") for b in bodies], trim=False)
    else:
        body = bodies[0]
        generated = [backend.generate(prompts[0], n=int(body.get("n", 1)), temperature=float(body.get("temperature", 1.0)),
                                      max_new_tokens=int(body.get("max_tokens", 32)), seed=body.get("seed"),
                                      with_hidden_state=False, trim=False)]
    return [as_reply(generations, body, logprobs=logprobs) for generations, body in zip(generated, bodies)]


def as_reply(generations: list, body: dict, *, logprobs: bool) -> dict:
    choices = []
    for generation in generations:
        choice = {"message": {"role": "assistant", "content": generation.raw_text or generation.text},
                  "finish_reason": generation.finish_reason or "stop"}
        if logprobs and body.get("logprobs") and generation.token_logprobs is not None:
            choice["logprobs"] = {"content": [{"token": "", "logprob": float(value)} for value in generation.token_logprobs]}
        choices.append(choice)
    used = sum(len(g.token_logprobs or ()) for g in generations)
    return {"choices": choices, "usage": {"prompt_tokens": 0, "completion_tokens": used}}


class Batcher:
    """One worker on the card. Requests wait here, and those that arrive together go together."""

    def __init__(self, backend, *, logprobs: bool, prompt_for, guard=None, most: int = 4, gather_seconds: float = 0.05):
        self.backend, self.logprobs, self.prompt_for, self.guard = backend, logprobs, prompt_for, guard
        self.most, self.gather_seconds = most, gather_seconds
        self.waiting: queue.Queue = queue.Queue()
        threading.Thread(target=self._work, daemon=True).start()

    def ask(self, body: dict) -> dict:
        """The reply to one request, once its batch has run. Raises what the batch raised."""
        slot = {"body": body, "ready": threading.Event()}
        self.waiting.put(slot)
        slot["ready"].wait()
        if "error" in slot:
            raise slot["error"]
        return slot["reply"]

    def _gather(self) -> dict:
        first = self.waiting.get()
        groups: dict[tuple, list] = {kind_of(first["body"], self.backend, logprobs=self.logprobs): [first]}
        ends = time.monotonic() + self.gather_seconds
        while True:
            left = ends - time.monotonic()
            try:
                slot = self.waiting.get(timeout=left) if left > 0 else self.waiting.get_nowait()
            except queue.Empty:
                return groups
            groups.setdefault(kind_of(slot["body"], self.backend, logprobs=self.logprobs), []).append(slot)

    def _work(self) -> None:
        while True:
            for kind, slots in self._gather().items():
                for start in range(0, len(slots), self.most):
                    self._run(kind, slots[start:start + self.most])

    def _run(self, kind: tuple, slots: list[dict]) -> None:
        try:
            if self.guard is not None:
                self.guard.check()
            replies = run_batch(kind, [s["body"] for s in slots], self.backend, logprobs=self.logprobs,
                                prompt_for=self.prompt_for)
            for slot, reply in zip(slots, replies):
                slot["reply"] = reply
        except Exception as exc:  # noqa: BLE001 - too hot, or out of memory: every request in the batch hears it
            for slot in slots:
                slot["error"] = exc
        if hasattr(self.backend, "free_cache"):
            self.backend.free_cache()
        for slot in slots:
            slot["ready"].set()


def make_handler(backend, *, logprobs: bool, prompt_for, guard=None):
    name = Path(backend.name).name
    batcher = Batcher(backend, logprobs=logprobs, prompt_for=prompt_for, guard=guard)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status: int, answer: dict) -> None:
            data = json.dumps(answer).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send(200, {"data": [{"id": name}]} if self.path.endswith("/models") else {"status": "ok"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not self.path.endswith("/chat/completions"):
                self._send(404, {"error": {"message": "only /v1/chat/completions is served"}})
                return
            try:
                self._send(200, {**batcher.ask(body), "model": name})
            except Exception as exc:  # noqa: BLE001 - the connector tries again
                print(f"[503] {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                self._send(503, {"error": {"message": f"{type(exc).__name__}: {str(exc)[:200]}"}})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--quantize", default=None)
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--no-logprobs", action="store_true")
    args = parser.parse_args()

    from abstain.generators import HFBackend
    from abstain.thermal import ThermalGuard

    guard = ThermalGuard(pause_at=75, resume_at=68, stop_at=86, max_pause_seconds=600, poll_seconds=5, strict=True)
    backend = HFBackend(args.model, quantize=args.quantize)
    print(backend.memory_plan(), flush=True)

    def prompt_for(messages):
        return backend.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    handler = make_handler(backend, logprobs=not args.no_logprobs, prompt_for=prompt_for, guard=guard)
    print(f"serving {args.model} on http://127.0.0.1:{args.port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()
