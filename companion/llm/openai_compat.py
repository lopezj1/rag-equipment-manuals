"""``OpenAICompatLLM``: the ``LLM`` protocol over any OpenAI-compatible chat completions API.

For Ollama (``LLM_BASE_URL=http://ollama:11434/v1``), vLLM / llama.cpp servers and hosted
open-weight providers. Claude is not reached through this class: it has its own native
implementation (``companion.llm.anthropic``, #5).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel

from companion.config import LLMSettings
from companion.llm.base import Message

T = TypeVar("T", bound=BaseModel)

#: Ollama and most local servers ignore the key, but the SDK requires one.
PLACEHOLDER_KEY = "not-needed"


class EmptyCompletion(RuntimeError):
    """The server returned no text (content filter, length 0, or a server bug)."""


def _messages(messages: list[Message], system: str | None) -> list[dict[str, str]]:
    out = [{"role": "system", "content": system}] if system else []
    out.extend({"role": m.role, "content": m.content} for m in messages)
    return out


class OpenAICompatLLM:
    def __init__(self, settings: LLMSettings, *, http_client: Any = None) -> None:
        """``http_client``: an ``httpx2.AsyncClient`` for the SDK (proxies, tests)."""
        self.model = settings.model
        key = settings.api_key.get_secret_value() if settings.api_key else ""
        if key.startswith("sk-ant-"):
            # LLM_API_KEY falls back to ANTHROPIC_API_KEY; never send that key elsewhere.
            key = ""
        self.client = AsyncOpenAI(
            base_url=settings.base_url, api_key=key or PLACEHOLDER_KEY, http_client=http_client
        )

    async def _create(self, messages, system, max_tokens, **kwargs: Any):
        return await self.client.chat.completions.create(
            model=self.model,
            messages=_messages(messages, system),
            max_tokens=max_tokens,
            **kwargs,
        )

    async def complete(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> str:
        response = await self._create(messages, system, max_tokens)
        choice = response.choices[0] if response.choices else None
        text = choice.message.content if choice else None
        if not text:
            reason = choice.finish_reason if choice else "no choices"
            raise EmptyCompletion(f"{self.model} returned no text (finish_reason={reason})")
        return text

    async def stream(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> AsyncIterator[str]:
        stream = await self._create(messages, system, max_tokens, stream=True)
        async for event in stream:
            if event.choices and (delta := event.choices[0].delta.content):
                yield delta

    async def structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> T:
        """JSON-schema constrained output (``response_format``), validated with ``schema``.

        Supported by Ollama >= 0.5, vLLM and most hosted providers.
        """
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "schema": schema.model_json_schema(),
            },
        }
        response = await self._create(messages, system, max_tokens, response_format=response_format)
        text = response.choices[0].message.content if response.choices else None
        if not text:
            raise EmptyCompletion(f"{self.model} returned no JSON")
        try:
            return schema.model_validate_json(text)
        except ValueError:
            # Some servers wrap the object in prose or a code fence; take the outermost object.
            start, end = text.find("{"), text.rfind("}")
            if start == -1 or end <= start:
                raise
            return schema.model_validate(json.loads(text[start : end + 1]))
