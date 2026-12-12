"""The ``Indexer`` protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable


@runtime_checkable
class Indexer(Protocol):
    """Turns a manual PDF into searchable chunks.

    Callers must not index the same content twice: ``IngestService`` checks the content hash
    first. ``metadata`` always carries ``content_hash`` (sha256 hex) and ``filename``.
    """

    async def index(
        self, attachment_id: str, item_id: str | None, pdf_path: Path, metadata: dict[str, str]
    ) -> None:
        """Parse, chunk and embed ``pdf_path``. Raises on failure."""
        ...

    async def delete(self, attachment_id: str) -> None:
        """Remove everything indexed for ``attachment_id``. A no-op if unknown."""
        ...

    async def is_indexed(self, content_hash: str) -> bool:
        """Whether a document with this sha256 content hash is already in the index."""
        ...
