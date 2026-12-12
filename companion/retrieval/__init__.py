"""Retrieval: the ``Retriever`` protocol and its ``Chunk`` result.

``legacy_raganything`` is a temporary implementation until #4 adds per-item indexing.
"""

from companion.retrieval.base import Chunk, Retriever

__all__ = ["Chunk", "Retriever"]
