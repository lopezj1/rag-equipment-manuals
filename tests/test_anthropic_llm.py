"""AnthropicLLM against a scripted client: request shape, streaming, citations, refusals."""

from __future__ import annotations

from typing import Literal

import pytest
from pydantic import BaseModel

from companion.config import LLMProvider, LLMSettings
from companion.llm import LLM, Message
from companion.llm.anthropic import FALLBACK_BETA, AnthropicLLM
from companion.llm.factory import build_llm
from companion.llm.grounded import (
    Cited,
    FellBack,
    GroundedLLM,
    LLMRefusalError,
    Refused,
    Source,
    TextDelta,
)
from tests.anthropic_fake import FakeAnthropic, _Parsed, cited_text, fallback, message, text

Q = [Message(role="user", content="What oil?")]


def make(client: FakeAnthropic, **settings) -> AnthropicLLM:
    return AnthropicLLM(LLMSettings(**settings), client=client)  # type: ignore[arg-type]


def test_implements_protocols_and_factory():
    llm = build_llm(LLMSettings())
    assert isinstance(llm, AnthropicLLM)
    assert isinstance(llm, LLM) and isinstance(llm, GroundedLLM)
    with pytest.raises(NotImplementedError):
        build_llm(LLMSettings(provider=LLMProvider.openai_compat))


async def test_stream_request_shape():
    client = FakeAnthropic().script(text(0, "SAE 10W-30"))
    llm = make(client)
    out = [d async for d in llm.stream(Q, system="be brief", max_tokens=900)]
    assert out == ["SAE 10W-30"]
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["max_tokens"] == 900
    assert call["output_config"] == {"effort": "low"}
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    assert "thinking" not in call and "temperature" not in call
    assert call["system"] == [
        {"type": "text", "text": "be brief", "cache_control": {"type": "ephemeral"}}
    ]
    assert call["messages"] == [{"role": "user", "content": "What oil?"}]


async def test_settings_change_model_effort_and_fallbacks():
    client = FakeAnthropic().script(text(0, "ok"))
    llm = make(client, model="claude-sonnet-5-5", chat_effort="medium", fallbacks=False)
    assert await llm.complete(Q) == "ok"
    call = client.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    assert call["output_config"] == {"effort": "medium"}
    assert "fallbacks" not in call and "betas" not in call
    assert "system" not in call


async def test_refusal_raises_after_partial_stream():
    client = FakeAnthropic().script(
        text(0, "Partial"), message(stop_reason="refusal", category="cyber")
    )
    llm = make(client)
    got = []
    with pytest.raises(LLMRefusalError) as exc:
        async for d in llm.stream(Q):
            got.append(d)
    assert got == ["Partial"]
    assert exc.value.category == "cyber"


async def test_grounded_stream_maps_citations_and_caches_item_facts():
    sources = [
        Source(url="/manuals/att-mower.pdf#page=7", title="Mower manual", text="Clean deck."),
        Source(url="/manuals/att-tractor.pdf#page=42", title="Tractor manual", text="10W-30."),
    ]
    client = FakeAnthropic().script(
        [
            *fallback(0),
            *text(1, "Use "),
            *cited_text(2, "SAE 10W-30", source=sources[1].url, result_index=1),
            *text(3, "."),
        ]
    )
    llm = make(client)
    history = [Message(role="user", content="hi"), Message(role="assistant", content="hello")]
    events = [
        e
        async for e in llm.stream_grounded(
            [*history, Message(role="user", content="What oil?")],
            sources,
            system="SYSTEM",
            context="ITEM FACTS",
        )
    ]
    assert events == [
        FellBack("claude-opus-4-8"),
        TextDelta("Use "),
        TextDelta("SAE 10W-30"),
        Cited(1, "SAE 10W-30"),
        TextDelta("."),
    ]
    call = client.calls[0]
    assert [b["text"] for b in call["system"]] == ["SYSTEM", "ITEM FACTS"]
    assert all(b["cache_control"] == {"type": "ephemeral"} for b in call["system"])
    *hist, last = call["messages"]
    assert hist == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    blocks = last["content"]
    assert [b["type"] for b in blocks] == ["search_result", "search_result", "text"]
    assert blocks[1] == {
        "type": "search_result",
        "source": "/manuals/att-tractor.pdf#page=42",
        "title": "Tractor manual",
        "content": [{"type": "text", "text": "10W-30."}],
        "citations": {"enabled": True},
    }
    assert blocks[2] == {"type": "text", "text": "What oil?"}


async def test_grounded_refusal_is_an_event():
    client = FakeAnthropic().script([], message(stop_reason="refusal", category="bio"))
    events = [e async for e in make(client).stream_grounded(Q, [], system="S")]
    assert events == [Refused(category="bio")]


class Interval(BaseModel):
    task: str
    hours: int


async def test_structured_uses_parse_with_schema():
    client = FakeAnthropic()
    client.messages.parsed.append(_Parsed(Interval(task="oil", hours=50)))
    out = await make(client).structured(Q, Interval, system="extract")
    assert out == Interval(task="oil", hours=50)
    call = client.calls[0]
    assert call["output_format"] is Interval
    assert call["output_config"] == {"effort": "high"}
    assert call["fallbacks"] == "default"


async def test_structured_refusal():
    client = FakeAnthropic()
    client.messages.parsed.append(_Parsed(None, stop_reason="refusal"))
    with pytest.raises(LLMRefusalError):
        await make(client).structured(Q, Interval)


class Task(BaseModel):
    name: str
    unit: Literal["hours", "days", "months"]
    every: int
    page: int | None = None


class Extraction(BaseModel):
    tasks: list[Task]


async def test_structured_nested_list_schema_passes_max_tokens():
    result = Extraction(tasks=[Task(name="Change oil", unit="hours", every=50, page=42)])
    client = FakeAnthropic()
    client.messages.parsed.append(_Parsed(result))
    out = await make(client).structured(Q, Extraction, system="extract", max_tokens=8192)
    assert out.tasks[0].unit == "hours" and out.tasks[0].page == 42
    call = client.calls[0]
    assert call["output_format"] is Extraction
    assert call["max_tokens"] == 8192
    assert call["system"][0]["text"] == "extract"
    # The SDK turns the nested schema into a strict JSON schema without complaint.
    from anthropic.lib._parse._transform import to_json_output_format

    schema = to_json_output_format(Extraction)["schema"]
    assert schema["$defs"]["Task"]["properties"]["unit"]["enum"] == ["hours", "days", "months"]


async def test_structured_truncated_output_is_an_error():
    client = FakeAnthropic()
    client.messages.parsed.append(_Parsed(None, stop_reason="max_tokens"))
    with pytest.raises(ValueError, match="max_tokens=8192"):
        await make(client).structured(Q, Extraction, max_tokens=8192)
