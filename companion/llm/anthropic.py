"""``LLM`` (and ``GroundedLLM``) on the native Anthropic SDK.

- Model and effort come from ``LLMSettings`` (default ``claude-opus-5-5``, effort ``low`` for
  chat, ``high`` for structured extraction). Thinking is adaptive and always on for this
  model, so no ``thinking`` parameter is sent.
- Server-side refusal fallbacks are on by default (``fallbacks: "default"`` with the
  ``server-side-fallback-2026-07-01`` beta). If the whole chain still declines,
  ``stop_reason == "refusal"`` surfaces as ``LLMRefusalError`` (or a ``Refused`` event).
- The system prompt and per-item facts are sent as two cached system blocks, so repeated
  questions about one item reuse the prefix.
- ``stream_grounded`` passes retrieved chunks as ``search_result`` blocks with citations on;
  each citation is mapped back to the index of the source it cites.
- ``structured`` uses ``messages.parse`` with the Pydantic schema as ``output_format``
  (citations and structured outputs cannot be combined, so it sends no sources).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel

from companion.config import LLMSettings
from companion.llm.base import Message
from companion.llm.grounded import (
    Cited,
    FellBack,
    GroundedEvent,
    LLMRefusalError,
    Refused,
    Source,
    TextDelta,
)

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic

T = TypeVar("T", bound=BaseModel)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _text_of(message: Any) -> str:
    return "".join(b.text for b in message.content if b.type == "text")


def _refusal(message: Any) -> Refused | None:
    if message.stop_reason != "refusal":
        return None
    details = message.stop_details
    return Refused(
        category=getattr(details, "category", None),
        explanation=getattr(details, "explanation", None),
    )


class AnthropicLLM:
    """Claude via ``anthropic.AsyncAnthropic`` (``client.beta.messages`` for fallbacks)."""

    def __init__(self, settings: LLMSettings, client: AsyncAnthropic | None = None) -> None:
        self.settings = settings
        self._client = client

    @property
    def client(self) -> AsyncAnthropic:
        # Built lazily so the app starts (and tests run) without credentials. With no key in
        # settings the SDK resolves ANTHROPIC_API_KEY or an `ant auth login` profile.
        if self._client is None:
            from anthropic import AsyncAnthropic

            key = self.settings.api_key.get_secret_value() if self.settings.api_key else None
            self._client = AsyncAnthropic(api_key=key or None)
        return self._client

    # --- request pieces ------------------------------------------------------------------

    def _base(self, effort: str) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "model": self.settings.model,
            "output_config": {"effort": effort},
        }
        if self.settings.fallbacks:
            kw["betas"] = [FALLBACK_BETA]
            kw["fallbacks"] = "default"
        return kw

    @staticmethod
    def _system(system: str | None, context: str | None = None) -> list[dict[str, Any]] | None:
        """Stable instructions first, then item facts; each ends a cacheable prefix."""
        blocks = []
        for text in (system, context):
            if text:
                blocks.append(
                    {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}
                )
        return blocks or None

    @staticmethod
    def _messages(messages: list[Message]) -> list[dict[str, Any]]:
        return [{"role": m.role, "content": m.content} for m in messages]

    def _kwargs(
        self,
        messages: list[dict[str, Any]],
        system: list[dict[str, Any]] | None,
        max_tokens: int,
        effort: str,
    ) -> dict[str, Any]:
        kw = self._base(effort)
        kw["max_tokens"] = max_tokens
        kw["messages"] = messages
        if system:
            kw["system"] = system
        return kw

    # --- LLM protocol --------------------------------------------------------------------

    async def complete(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> str:
        return "".join(
            [d async for d in self.stream(messages, system=system, max_tokens=max_tokens)]
        )

    async def stream(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> AsyncIterator[str]:
        kw = self._kwargs(
            self._messages(messages), self._system(system), max_tokens, self.settings.chat_effort
        )
        async with self.client.beta.messages.stream(**kw) as stream:
            async for event in stream:
                if event.type == "content_block_delta" and event.delta.type == "text_delta":
                    yield event.delta.text
            final = await stream.get_final_message()
        if refused := _refusal(final):
            raise LLMRefusalError(refused.category, refused.explanation)

    async def structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> T:
        kw = self._kwargs(
            self._messages(messages),
            self._system(system),
            max_tokens,
            self.settings.structured_effort,
        )
        response = await self.client.beta.messages.parse(output_format=schema, **kw)
        if refused := _refusal(response):
            raise LLMRefusalError(refused.category, refused.explanation)
        if response.stop_reason == "max_tokens":
            # A truncated JSON body is never a valid result; the caller should raise max_tokens.
            raise ValueError(f"structured output truncated at max_tokens={max_tokens}")
        parsed = response.parsed_output
        if parsed is None:
            raise ValueError(f"no structured output (stop_reason={response.stop_reason})")
        return parsed

    # --- GroundedLLM ---------------------------------------------------------------------

    @staticmethod
    def search_results(sources: list[Source]) -> list[dict[str, Any]]:
        return [
            {
                "type": "search_result",
                "source": s.url,
                "title": s.title,
                "content": [{"type": "text", "text": s.text}],
                "citations": {"enabled": True},
            }
            for s in sources
        ]

    async def stream_grounded(
        self,
        messages: list[Message],
        sources: list[Source],
        *,
        system: str,
        context: str | None = None,
        max_tokens: int = 16000,
    ) -> AsyncIterator[GroundedEvent]:
        *history, last = messages
        api_messages = self._messages(history)
        api_messages.append(
            {
                "role": "user",
                "content": [
                    *self.search_results(sources),
                    {"type": "text", "text": last.content},
                ],
            }
        )
        by_url = {s.url: i for i, s in enumerate(sources)}
        kw = self._kwargs(
            api_messages, self._system(system, context), max_tokens, self.settings.chat_effort
        )
        pending: dict[int, str] = {}
        async with self.client.beta.messages.stream(**kw) as stream:
            async for event in stream:
                if event.type == "content_block_start":
                    pending = {}
                    block = event.content_block
                    if block.type == "fallback":
                        yield FellBack(model=str(block.to.model))
                elif event.type == "content_block_delta":
                    delta = event.delta
                    if delta.type == "text_delta":
                        yield TextDelta(delta.text)
                    elif delta.type == "citations_delta":
                        idx = _source_index(delta.citation, by_url, len(sources))
                        if idx is not None and idx not in pending:
                            pending[idx] = getattr(delta.citation, "cited_text", "") or ""
                elif event.type == "content_block_stop":
                    # Citations arrive with their text block; emit them once it is complete
                    # so markers land after the cited sentence.
                    for idx, cited in pending.items():
                        yield Cited(idx, cited)
                    pending = {}
            final = await stream.get_final_message()
        if refused := _refusal(final):
            yield refused


def _source_index(citation: Any, by_url: dict[str, int], n: int) -> int | None:
    if getattr(citation, "type", None) != "search_result_location":
        return None
    idx = getattr(citation, "search_result_index", None)
    if isinstance(idx, int) and 0 <= idx < n:
        return idx
    return by_url.get(getattr(citation, "source", ""))
