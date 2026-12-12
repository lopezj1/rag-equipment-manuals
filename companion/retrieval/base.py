"""The ``Retriever`` protocol."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A retrieved passage of a manual."""

    text: str
    item_id: str | None = None
    attachment_id: str
    #: 1-based page in the source PDF, when the index knows it. Citations link to
    #: ``/manuals/{attachment_id}.pdf#page={page}`` (#5).
    page: int | None = None
    #: Higher is better; only comparable within one search.
    score: float = 0.0
    metadata: dict[str, str] = Field(default_factory=dict)


@runtime_checkable
class Retriever(Protocol):
    async def search(self, query: str, *, item_id: str | None = None, k: int = 5) -> list[Chunk]:
        """Best ``k`` chunks for ``query``, best first.

        With ``item_id`` only chunks of that item's manuals are returned (an empty list when
        none match; falling back to all manuals is the caller's decision).
        """
        ...
