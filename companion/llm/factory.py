"""Pick the ``LLM`` implementation from ``LLMSettings.provider``."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TypeVar

from pydantic import BaseModel

from companion.config import LLMProvider, LLMSettings
from companion.llm.base import LLM, Message

T = TypeVar("T", bound=BaseModel)


def build_llm(settings: LLMSettings) -> LLM:
    """The configured LLM. Builds clients only; makes no network call."""
    if settings.provider is LLMProvider.openai_compat:
        from companion.llm.openai_compat import OpenAICompatLLM

        return OpenAICompatLLM(settings)
    if settings.provider is LLMProvider.anthropic:
        # The native Anthropic implementation (companion.llm.anthropic) arrives with #5.
        raise NotImplementedError("LLM_PROVIDER=anthropic is implemented by #5 (chat)")
    raise ValueError(f"unknown LLM_PROVIDER: {settings.provider!r}")


class UnavailableLLM:
    """Stands in when no LLM can be built, so the app (indexing, health, PDFs) still starts.

    Every call raises ``RuntimeError`` with the reason; chat shows it as an error.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def _fail(self) -> RuntimeError:
        return RuntimeError(f"no LLM available: {self.reason}")

    async def complete(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> str:
        raise self._fail()

    async def stream(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> AsyncIterator[str]:
        raise self._fail()
        yield  # pragma: no cover - makes this an async generator

    async def structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> T:
        raise self._fail()
