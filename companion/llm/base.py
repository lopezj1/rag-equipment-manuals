"""The ``LLM`` protocol."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


@runtime_checkable
class LLM(Protocol):
    """A chat model. ``system`` is the system prompt; ``messages`` alternate user/assistant
    and end with a user message."""

    async def complete(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> str:
        """The full reply text."""
        ...

    def stream(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> AsyncIterator[str]:
        """The reply as text deltas (an async generator)."""
        ...

    async def structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> T:
        """A reply parsed into ``schema`` (structured output)."""
        ...
