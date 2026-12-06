"""What `abstain` needs from a model backend."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from abstain.records import Generation

__all__ = ["Backend"]


@runtime_checkable
class Backend(Protocol):
    """A text generator that can be asked for k samples and, ideally, introspected.

    Scorers degrade rather than fail when a backend withholds information: without
    logprobs the likelihood scorers return NaN but discrete semantic entropy still
    works, and without hidden states the probe is simply unavailable. Capability is
    reported per-backend rather than assumed so a benchmark can say which scorers
    it was able to run instead of silently dropping them.
    """

    name: str
    returns_logprobs: bool
    returns_hidden_states: bool

    def build_prompt(self, question: str, context: str = "") -> str:
        """Apply whatever chat template this model expects, returning the exact
        string that will be tokenised. Stored verbatim on each record so a run can
        be reproduced without guessing the template."""
        ...

    def generate(
        self,
        prompt: str,
        *,
        n: int = 1,
        temperature: float = 1.0,
        max_new_tokens: int | None = None,
        seed: int | None = None,
    ) -> list[Generation]: ...
