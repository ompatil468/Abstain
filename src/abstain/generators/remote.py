"""Connectors: any model behind an API, driven the way the local backend is driven.

The answer always comes from the model. abstain asks it the same questions it asks a local model
(the answer, ten samples, two self-checks) and decides whether to pass the answer on. What differs
between models is how much they let it see:

    local Hugging Face model    activations and probabilities (`hf.HFBackend`)
    OpenAI-style server         probabilities, when the server returns them; otherwise text
    Claude                      text

A score is fitted on whichever signals the model allows, and its certificate is that model's
alone. Weaker access costs answers, not honesty: `artifacts/round11/check_samples.json` and the
registered test of round 11 measure how much.

Without probabilities the self-check is asked `check_replies` times and the share of "No" stands
in for them (three replies: round 11's measurement on training questions, where five added little).

API keys are read from the environment by name and never stored: a certificate records the
provider, the model and the server, which is what its promise is about, and nothing else.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from abstain.generators.hf import CLOSED_EXAMPLES, question_messages
from abstain.records import Generation
from abstain.text import ANSWER_MAX_WORDS, SAMPLE_MAX_WORDS, extract_short_answer

__all__ = ["ClaudeBackend", "ConnectorError", "OpenAIBackend", "PROVIDERS", "connect", "from_spec"]

CHECK_REPLIES = 3
# The log-probability given to "Yes" or "No" when it is not among the tokens a server lists.
ABSENT_LOGPROB = -20.0
# Servers that speak the OpenAI protocol, and where they usually listen.
SERVERS = {
    "openai": "https://api.openai.com/v1",
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
    "llamacpp": "http://localhost:8080/v1",
}
_YES_OR_NO = re.compile(r"[a-z]+")
_RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}
# What an OpenAI-style server may refuse by name, and is then simply not sent again.
_DROPPABLE = ("top_logprobs", "logprobs", "temperature", "seed", "n")


class ConnectorError(RuntimeError):
    """The model could not be reached, or would not answer as asked."""


@dataclass
class _Reply:
    text: str
    token_logprobs: list[float] | None = None
    finish_reason: str = ""


def _is_local(url: str) -> bool:
    return urllib.parse.urlsplit(url).hostname in ("localhost", "127.0.0.1", "::1")


def _replies_to_pair(replies: list[str]) -> tuple[float, float]:
    """The [log yes, log no] estimated from written replies, with a half added to each count."""
    words = [(_YES_OR_NO.findall(reply.lower()) or [""])[0] for reply in replies]
    return math.log(words.count("yes") + 0.5), math.log(words.count("no") + 0.5)


class _ChatBackend:
    """What every connector shares: the prompts, the concurrency and the bookkeeping."""

    provider = ""
    returns_hidden_states = False
    returns_logprobs = False
    probe_layers: tuple[int, ...] = ()
    check_layer = None

    def __init__(self, model: str, *, max_new_tokens: int = 32, sample_max_new_tokens: int = 12,
                 check_replies: int = CHECK_REPLIES, concurrency: int = 8, closed_examples: tuple = CLOSED_EXAMPLES,
                 served_model: str | None = None):
        if check_replies < 1:
            raise ValueError("the self-check needs at least one reply")
        self.model = self.name = model
        self.max_new_tokens = max_new_tokens
        self.sample_max_new_tokens = sample_max_new_tokens
        self.check_replies = check_replies
        self.concurrency = concurrency
        self.closed_examples = closed_examples
        # The version the server said it ran when the certificate was issued, if one was.
        self.pinned_model = served_model
        self.served_model = served_model
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cut_short": 0}
        self._lock = threading.Lock()
        self._warned = False

    # the text a prompt is stored as: the conversation itself, since no local template applies
    def build_prompt(self, question: str, context: str = "", system: str | None = None) -> str:
        return json.dumps(question_messages(question, context, system=system, closed_examples=self.closed_examples))

    def build_raw_prompt(self, user_content: str, system: str | None = None) -> str:
        return json.dumps([{"role": "system", "content": system or ""}, {"role": "user", "content": user_content}])

    def _call(self, messages: list[dict], *, n: int, temperature: float, max_tokens: int,
              seed: int | None) -> list[_Reply]:
        raise NotImplementedError

    def _check_pair(self, messages: list[dict]) -> tuple[float, float]:
        replies = self._call(messages, n=self.check_replies, temperature=1.0, max_tokens=4, seed=None)
        return _replies_to_pair([r.text for r in replies])

    def _note(self, served: str | None, input_tokens: int, output_tokens: int, cut_short: bool = False) -> None:
        with self._lock:
            self.usage["calls"] += 1
            self.usage["input_tokens"] += input_tokens
            self.usage["output_tokens"] += output_tokens
            self.usage["cut_short"] += int(cut_short)
            if served:
                self.served_model = served
            changed = served and self.pinned_model and served != self.pinned_model and not self._warned
            if changed:
                self._warned = True
        if changed:
            warnings.warn(
                f"the server now runs {served}, and this certificate was issued for {self.pinned_model}: "
                "a certificate belongs to one version of a model, so calibrate this one again",
                stacklevel=3,
            )

    def _map(self, fn, items: list) -> list:
        if len(items) <= 1 or self.concurrency <= 1:
            return [fn(item) for item in items]
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(items))) as pool:
            return list(pool.map(fn, items))

    @staticmethod
    def _generation(reply: _Reply, *, answer: bool, trim: bool = True) -> Generation:
        limit = ANSWER_MAX_WORDS if answer else SAMPLE_MAX_WORDS
        return Generation(
            text=extract_short_answer(reply.text, limit) if trim else reply.text.strip(),
            token_logprobs=reply.token_logprobs,
            finish_reason=reply.finish_reason,
            raw_text=reply.text,
        )

    def generate(self, prompt: str, *, n: int = 1, temperature: float = 1.0, max_new_tokens: int | None = None,
                 seed: int | None = None, trim: bool = True) -> list[Generation]:
        replies = self._call(json.loads(prompt), n=n, temperature=temperature,
                             max_tokens=max_new_tokens or self.sample_max_new_tokens, seed=seed)
        return [self._generation(r, answer=False, trim=trim) for r in replies]

    def greedy(self, prompt: str, *, with_hidden_state: bool = False, max_new_tokens: int | None = None,
               trim: bool = True) -> Generation:
        reply = self._call(json.loads(prompt), n=1, temperature=0.0,
                           max_tokens=max_new_tokens or self.max_new_tokens, seed=None)[0]
        return self._generation(reply, answer=True, trim=trim)

    def greedy_many(self, prompts: list[str], *, max_new_tokens: int | None = None, trim: bool = True):
        return self._map(lambda p: self.greedy(p, max_new_tokens=max_new_tokens, trim=trim), list(prompts))

    def answer_and_sample_many(self, prompts: list[str], *, n: int = 10, temperature: float = 1.0, seeds=None,
                               with_hidden_state: bool = False):
        """For each prompt, the answer and n samples."""
        seeds = list(seeds) if seeds is not None else [None] * len(prompts)

        def one(item):
            prompt, seed = item
            samples = self.generate(prompt, n=n, temperature=temperature, seed=seed) if n else []
            return self.greedy(prompt), samples

        return self._map(one, list(zip(prompts, seeds)))

    def yes_no_many(self, prompts: list[str], *, with_hidden_state: bool = False):
        """For each prompt: log p("Yes"), log p("No"), and no activation."""
        return self._map(lambda p: (*self._check_pair(json.loads(p)), None), list(prompts))

    def describe(self) -> dict:
        """What this model lets abstain see, found out with one short question."""
        self.greedy(self.build_prompt("What is the capital of France?"))
        return {"logprobs": self.returns_logprobs, "served_model": self.served_model}

    def spec(self) -> dict:
        """What a certificate records, to reach this model again. Never a key."""
        return {"provider": self.provider, "model": self.model, "check_replies": self.check_replies,
                "logprobs": self.returns_logprobs, "served_model": self.served_model}


class OpenAIBackend(_ChatBackend):
    """Any server speaking the OpenAI chat protocol: OpenAI, Ollama, LM Studio, llama.cpp, vLLM and others.

    Servers differ in what they honour, so nothing is assumed. A parameter a server refuses by
    name is dropped and not sent again; a server that returns one reply where several were asked
    is asked again. `logprobs=None` finds out, on first use, whether probabilities come back.
    """

    provider = "openai"

    def __init__(self, model: str, *, base_url: str = SERVERS["openai"], api_key_env: str = "OPENAI_API_KEY",
                 logprobs: bool | None = None, timeout: float = 120.0, retries: int = 6, **kwargs):
        super().__init__(model, **kwargs)
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.retries = retries
        self.returns_logprobs = bool(logprobs)
        self._logprobs_known = logprobs is not None
        self._unsupported: set[str] = set()
        self._token_limit = "max_tokens"

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        elif not _is_local(self.base_url):
            raise ConnectorError(f"{self.base_url} needs an API key: set the environment variable {self.api_key_env}")
        request = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode("utf-8"),
                                         headers=headers, method="POST")
        delay = 1.0
        for attempt in range(self.retries + 1):
            last = attempt == self.retries
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
                if exc.code not in _RETRYABLE or last:
                    raise _Refused(exc.code, detail) from None
                wait = exc.headers.get("retry-after")
                time.sleep(float(wait) if wait and wait.replace(".", "", 1).isdigit() else delay)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if last:
                    raise ConnectorError(f"could not reach {self.base_url}: {exc}") from None
                time.sleep(delay)
            delay = min(delay * 2, 60.0)
        raise ConnectorError(f"no answer from {self.base_url}")  # pragma: no cover

    def _complete(self, body: dict) -> dict:
        """One request, adapted to whatever this server has refused so far."""
        while True:
            sent = {k: v for k, v in body.items() if k not in self._unsupported}
            sent[self._token_limit] = sent.pop("max_tokens")
            try:
                return self._post(sent)
            except _Refused as exc:
                if exc.code == 400 and "max_completion_tokens" in exc.detail and self._token_limit == "max_tokens":
                    self._token_limit = "max_completion_tokens"
                    continue
                named = next((p for p in _DROPPABLE if p in sent and re.search(rf"\b{p}\b", exc.detail)), None)
                if exc.code not in (400, 422) or named is None:
                    raise ConnectorError(f"{self.base_url} refused the request ({exc.code}): {exc.detail}") from None
                self._unsupported.add(named)
                if named == "logprobs":
                    self._unsupported.add("top_logprobs")

    def _body(self, messages, *, n, temperature, max_tokens, seed, top_logprobs=None) -> dict:
        body = {"model": self.model, "messages": [m for m in messages if m["content"]], "n": n,
                "temperature": temperature, "max_tokens": max_tokens}
        if seed is not None:
            body["seed"] = seed
        if self.returns_logprobs or not self._logprobs_known:
            body["logprobs"] = True
            if top_logprobs:
                body["top_logprobs"] = top_logprobs
        return body

    def _call(self, messages, *, n, temperature, max_tokens, seed):
        replies: list[_Reply] = []
        round_seed = seed
        while len(replies) < n:
            payload = self._complete(self._body(messages, n=n - len(replies), temperature=temperature,
                                                max_tokens=max_tokens, seed=round_seed))
            choices = payload.get("choices") or []
            if not choices:
                raise ConnectorError(f"{self.base_url} returned no choices")
            usage = payload.get("usage") or {}
            self._note(payload.get("model"), usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
            for choice in choices:
                content = (choice.get("logprobs") or {}).get("content")
                logprobs = [float(t["logprob"]) for t in content] if content else None
                self._learn_logprobs(logprobs)
                replies.append(_Reply((choice.get("message") or {}).get("content") or "", logprobs,
                                      choice.get("finish_reason") or ""))
            # a server that gives one reply at a time would otherwise repeat the same one
            round_seed = None if seed is None else round_seed + 1
        return replies[:n]

    def _learn_logprobs(self, logprobs) -> None:
        with self._lock:
            if not self._logprobs_known:
                self.returns_logprobs, self._logprobs_known = logprobs is not None, True

    def available_models(self) -> list[str]:
        """The models this server says it has, or nothing if it will not say."""
        request = urllib.request.Request(f"{self.base_url}/models")
        key = os.environ.get(self.api_key_env)
        if key:
            request.add_header("Authorization", f"Bearer {key}")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return sorted(m["id"] for m in json.loads(response.read().decode("utf-8")).get("data", []))
        except (OSError, ValueError, KeyError, TypeError):
            return []

    def _check_pair(self, messages):
        if not self.returns_logprobs or "top_logprobs" in self._unsupported:
            return super()._check_pair(messages)
        payload = self._complete(self._body(messages, n=1, temperature=0.0, max_tokens=1, seed=None, top_logprobs=20))
        usage = payload.get("usage") or {}
        self._note(payload.get("model"), usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        content = ((payload.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
        listed = (content[0].get("top_logprobs") or []) if content else []
        if not listed:
            return super()._check_pair(messages)
        totals = {"yes": 0.0, "no": 0.0}
        for entry in listed:
            word = entry["token"].strip().lower()
            if word in totals:
                totals[word] += math.exp(float(entry["logprob"]))
        pair = tuple(math.log(totals[w]) if totals[w] > 0 else ABSENT_LOGPROB for w in ("yes", "no"))
        return pair

    def spec(self) -> dict:
        return {**super().spec(), "base_url": self.base_url, "api_key_env": self.api_key_env}


class _Refused(Exception):
    def __init__(self, code: int, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


class ClaudeBackend(_ChatBackend):
    """Claude, through the official SDK (`pip install "abstain[claude]"`).

    Claude returns no probabilities and current models take no sampling parameters, so samples
    are separate requests at the model's own temperature, the answer is one more of them, and a
    certificate says what `temperature` could not. Three things are deliberate:

    - No server-side `fallbacks`. A fallback has another model write the answer, and the
      certificate is about this one. A request Claude declines comes back with no text, which
      counts as a wrong answer in calibration and as a refusal in `ask`.
    - `max_tokens` is well above the length of an answer, because thinking counts against it and
      a request cut off while thinking returns no text at all. `usage["cut_short"]` counts those.
    - The SDK resolves the credentials and does the retrying.
    """

    provider = "claude"

    def __init__(self, model: str, *, client=None, effort: str | None = None, max_tokens: int = 2048, **kwargs):
        super().__init__(model, **kwargs)
        self.effort = effort
        self.reply_tokens = max_tokens
        self._client = client
        self._gate = threading.BoundedSemaphore(self.concurrency)

    @property
    def client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError:
                raise ConnectorError('the Claude connector needs the SDK: pip install "abstain[claude]"') from None
            self._client = anthropic.Anthropic(max_retries=5)
        return self._client

    def _one(self, messages: list[dict]) -> _Reply:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system" and m["content"])
        request = {"model": self.model, "max_tokens": self.reply_tokens,
                   "messages": [m for m in messages if m["role"] != "system"]}
        if system:
            request["system"] = system
        if self.effort:
            request["output_config"] = {"effort": self.effort}
        with self._gate:  # questions run side by side, and so do the requests of one question
            response = self.client.messages.create(**request)
        text = "".join(block.text for block in response.content if block.type == "text")
        cut_short = response.stop_reason == "max_tokens" and not text
        self._note(response.model, response.usage.input_tokens, response.usage.output_tokens, cut_short)
        return _Reply(text, None, response.stop_reason or "")

    def _call(self, messages, *, n, temperature, max_tokens, seed):
        return self._map(lambda _: self._one(messages), list(range(n)))

    def spec(self) -> dict:
        return {**super().spec(), "effort": self.effort, "max_tokens": self.reply_tokens}


PROVIDERS = (*SERVERS, "claude")


def connect(provider: str, model: str, *, base_url: str | None = None, **kwargs) -> _ChatBackend:
    """A connector by provider name: "claude", "openai", "ollama", "lmstudio" or "llamacpp".

    Any other OpenAI-style server is "openai" with its `base_url`.
    """
    if provider == "claude":
        if base_url:
            raise ValueError("the Claude connector takes no base_url")
        return ClaudeBackend(model, **kwargs)
    if provider not in SERVERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {', '.join(PROVIDERS)}")
    return OpenAIBackend(model, base_url=base_url or SERVERS[provider], **kwargs)


def from_spec(spec: dict) -> _ChatBackend:
    """The connector a certificate was issued for, from what it recorded."""
    common = {"check_replies": spec.get("check_replies", CHECK_REPLIES), "served_model": spec.get("served_model")}
    if spec["provider"] == "claude":
        return ClaudeBackend(spec["model"], effort=spec.get("effort"), max_tokens=spec.get("max_tokens", 2048), **common)
    return OpenAIBackend(spec["model"], base_url=spec["base_url"], api_key_env=spec.get("api_key_env", "OPENAI_API_KEY"),
                         logprobs=spec.get("logprobs", False), **common)
