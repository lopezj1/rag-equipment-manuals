"""A stand-in for ``anthropic.AsyncAnthropic`` that replays scripted stream events.

Events and messages are real SDK models (validated from wire-shaped dicts), so the code under
test reads them exactly as it would read API responses. Nothing touches the network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from anthropic.types.beta import BetaMessage, BetaRawMessageStreamEvent
from pydantic import TypeAdapter

_events = TypeAdapter(BetaRawMessageStreamEvent)


def text(index: int, s: str) -> list[dict]:
    """A text block streamed as one delta."""
    return [
        {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": ""},
        },
        {"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": s}},
        {"type": "content_block_stop", "index": index},
    ]


def cited_text(index: int, s: str, *, source: str, result_index: int, title: str = "") -> list:
    """A text block that cites ``search_result`` number ``result_index``."""
    citation = {
        "type": "search_result_location",
        "cited_text": s,
        "search_result_index": result_index,
        "source": source,
        "title": title,
        "start_block_index": 0,
        "end_block_index": 1,
    }
    start, delta, stop = text(index, s)
    cite = {
        "type": "content_block_delta",
        "index": index,
        "delta": {"type": "citations_delta", "citation": citation},
    }
    return [start, cite, delta, stop]


def fallback(index: int, to: str = "claude-opus-4-8") -> list[dict]:
    block = {
        "type": "fallback",
        "from": {"model": "claude-opus-5-5"},
        "to": {"model": to},
        "trigger": {"type": "refusal"},
    }
    return [
        {"type": "content_block_start", "index": index, "content_block": block},
        {"type": "content_block_stop", "index": index},
    ]


def message(
    content: list[dict] | None = None,
    *,
    stop_reason: str = "end_turn",
    category: str | None = None,
) -> BetaMessage:
    data: dict[str, Any] = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content or [],
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    if stop_reason == "refusal":
        data["stop_details"] = {"type": "refusal", "category": category, "explanation": None}
    return BetaMessage.model_validate(data)


class _Stream:
    def __init__(self, events: list[dict], final: BetaMessage) -> None:
        self._events = [_events.validate_python(e) for e in events]
        self._final = final

    async def __aenter__(self) -> _Stream:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def __aiter__(self):
        async def gen():
            for e in self._events:
                yield e

        return gen()

    async def get_final_message(self) -> BetaMessage:
        return self._final


@dataclass
class _Parsed:
    parsed_output: Any
    stop_reason: str = "end_turn"
    stop_details: Any = None


@dataclass
class _BetaMessages:
    scripts: list[tuple[list[dict], BetaMessage]] = field(default_factory=list)
    parsed: list[_Parsed] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)

    def stream(self, **kwargs: Any) -> _Stream:
        self.calls.append(kwargs)
        events, final = self.scripts.pop(0)
        return _Stream(events, final)

    async def parse(self, **kwargs: Any) -> _Parsed:
        self.calls.append(kwargs)
        return self.parsed.pop(0)


class FakeAnthropic:
    """``client.beta.messages.stream`` / ``.parse`` replay ``script`` / ``parsed`` in order."""

    def __init__(self) -> None:
        self.messages = _BetaMessages()
        self.beta = self

    def script(self, events: list[dict], final: BetaMessage | None = None) -> FakeAnthropic:
        self.messages.scripts.append((events, final or message()))
        return self

    @property
    def calls(self) -> list[dict]:
        return self.messages.calls
