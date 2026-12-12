"""Retrieval: the ``Retriever`` protocol and its ``Chunk`` result.

``sqlite_vec`` holds the implementation (#4): chunks and vectors in the companion's SQLite
database, filtered by ``item_id``.
"""

from companion.retrieval.base import Chunk, Retriever

__all__ = ["Chunk", "Retriever"]
