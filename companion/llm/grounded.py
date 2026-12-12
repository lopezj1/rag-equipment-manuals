"""Grounded (citing) generation: an optional capability on top of the ``LLM`` protocol.

An LLM that can cite natively (``AnthropicLLM``: ``search_result`` blocks with citations on)
implements ``GroundedLLM``. The chat service checks for it with ``isinstance`` and falls back
to a plain prompt with numbered excerpts for any other ``LLM``.

Both paths raise or emit the same refusal signal, so callers handle one shape.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from companion.llm.base import Message


@dataclass(frozen=True)
class Source:
    """One citable passage handed to the model."""

    #: Where the passage comes from; also echoed back in citations.
    url: str
    title: str
    text: str


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class Cited:
    """The text block that just ended cites ``sources[index]``."""

    index: int
    cited_text: str = ""


@dataclass(frozen=True)
class Refused:
    """The model (and any fallback model) declined. Already streamed text is partial."""

    category: str | None = None
    explanation: str | None = None


@dataclass(frozen=True)
class FellBack:
    """A server-side fallback model took over the answer."""

    model: str


GroundedEvent = TextDelta | Cited | Refused | FellBack


class LLMRefusalError(Exception):
    """Raised by ``LLM.complete`` / ``LLM.stream`` / ``LLM.structured`` on a refusal."""

    def __init__(self, category: str | None = None, explanation: str | None = None) -> None:
        super().__init__(explanation or f"the model declined (category: {category})")
        self.category = category
        self.explanation = explanation


@runtime_checkable
class GroundedLLM(Protocol):
    def stream_grounded(
        self,
        messages: list[Message],
        sources: list[Source],
        *,
        system: str,
        context: str | None = None,
        max_tokens: int = 16000,
    ) -> AsyncIterator[GroundedEvent]:
        """Answer the last user message from ``sources``, streaming text and citations.

        ``system`` is the stable instruction prompt and ``context`` per-item facts; both are
        cacheable prefix. ``sources`` are attached to the last user message.
        """
        ...
