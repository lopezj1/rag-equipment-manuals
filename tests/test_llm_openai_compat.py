"""OpenAICompatLLM against a mocked OpenAI-compatible server, and the factory."""

from __future__ import annotations

import json

import httpx2
import pytest
from pydantic import BaseModel

from companion.config import LLMProvider, LLMSettings
from companion.llm import LLM, Message
from companion.llm.factory import UnavailableLLM, build_llm
from companion.llm.openai_compat import EmptyCompletion, OpenAICompatLLM

BASE = "http://ollama.test/v1"
MSGS = [Message(role="user", content="How much oil?")]


def settings(key: str | None = None) -> LLMSettings:
    # api_key is only settable through its env aliases (LLM_API_KEY / ANTHROPIC_API_KEY).
    extra = {"LLM_API_KEY": key} if key else {}
    return LLMSettings(provider=LLMProvider.openai_compat, model="qwen3:8b", base_url=BASE, **extra)


def completion(content: str | None, finish: str = "stop") -> dict:
    return {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": "qwen3:8b",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish,
            }
        ],
    }


class Server:
    """An OpenAI-compatible endpoint (the SDK's own HTTP client with a mock transport)."""

    def __init__(self, *responses: httpx2.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        assert str(request.url) == f"{BASE}/chat/completions"
        self.requests.append(request)
        return self.responses.pop(0)

    def llm(self, key: str | None = None) -> OpenAICompatLLM:
        client = httpx2.AsyncClient(transport=httpx2.MockTransport(self.handler))
        return OpenAICompatLLM(settings(key), http_client=client)

    def body(self, i: int = 0) -> dict:
        return json.loads(self.requests[i].content)


def test_factory():
    llm = build_llm(settings())
    assert isinstance(llm, OpenAICompatLLM) and isinstance(llm, LLM)
    with pytest.raises(NotImplementedError):
        build_llm(LLMSettings(provider=LLMProvider.anthropic))
    assert isinstance(UnavailableLLM("x"), LLM)


async def test_complete_sends_system_and_history():
    server = Server(httpx2.Response(200, json=completion("2.5 quarts")))
    llm = server.llm(key="sk-provider")
    history = [Message(role="user", content="hi"), Message(role="assistant", content="hello")]
    assert await llm.complete([*history, *MSGS], system="Be brief.", max_tokens=100) == "2.5 quarts"
    body = server.body()
    assert body["model"] == "qwen3:8b" and body["max_tokens"] == 100
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert server.requests[0].headers["authorization"] == "Bearer sk-provider"


async def test_anthropic_key_is_never_sent_to_another_provider():
    server = Server(httpx2.Response(200, json=completion("ok")))
    await server.llm(key="sk-ant-secret").complete(MSGS)
    assert "sk-ant" not in server.requests[0].headers["authorization"]


async def test_empty_reply_raises():
    server = Server(httpx2.Response(200, json=completion(None, "content_filter")))
    with pytest.raises(EmptyCompletion, match="content_filter"):
        await server.llm().complete(MSGS)


async def test_stream_yields_deltas():
    events = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"index": 0, "delta": {"content": "2.5 "}}]},
        {"choices": [{"index": 0, "delta": {"content": "quarts"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    sse = "".join(
        "data: "
        + json.dumps(
            {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m", **e}
        )
        + "\n\n"
        for e in events
    )
    server = Server(
        httpx2.Response(
            200, text=sse + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"}
        )
    )
    deltas = [d async for d in server.llm().stream(MSGS)]
    assert "".join(deltas) == "2.5 quarts"
    assert server.body()["stream"] is True


class Interval(BaseModel):
    task: str
    hours: int


async def test_structured_uses_json_schema_and_validates():
    server = Server(
        httpx2.Response(200, json=completion('{"task": "oil change", "hours": 100}')),
        httpx2.Response(200, json=completion('Sure:\n```json\n{"task": "x", "hours": 5}\n```')),
    )
    llm = server.llm()
    assert await llm.structured(MSGS, Interval) == Interval(task="oil change", hours=100)
    body = server.body()
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"]["required"] == ["task", "hours"]
    assert (await llm.structured(MSGS, Interval)).hours == 5
