"""Offline stand-ins for the indexing pipeline's model-backed parts."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from companion.ingest.indexer import ManualIndexer
from companion.ingest.parse import Element, PdfTextParser
from companion.retrieval.sqlite_vec import ChunkStore, SqliteVecRetriever

_STOP = {"the", "a", "an", "is", "of", "with", "what", "how", "for", "be", "should", "it", "to"}


class HashEmbedder:
    """Bag-of-words feature hashing, L2-normalised: similar wording -> similar vectors.

    Deterministic and instant, so retrieval tests need no model download.
    """

    model_name = "test/hash-bow"

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9.]+", text.lower()):
            word = word.strip(".")
            if not word or word in _STOP:
                continue
            h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest(), "big")
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@dataclass
class ListParser:
    """Returns fixed elements (and counts calls), whatever the PDF."""

    elements: list[Element]
    calls: list[Path] = field(default_factory=list)

    def parse(self, pdf_path: Path) -> list[Element]:
        self.calls.append(pdf_path)
        return list(self.elements)


@dataclass
class Pipeline:
    store: ChunkStore
    indexer: ManualIndexer
    retriever: SqliteVecRetriever
    embedder: HashEmbedder


def make_pipeline(tmp_path: Path, parser=None, embedder: HashEmbedder | None = None) -> Pipeline:
    embedder = embedder or HashEmbedder()
    store = ChunkStore(tmp_path / "companion.db", model=embedder.model_name, dim=embedder.dim)
    indexer = ManualIndexer(store, parser or PdfTextParser(), embedder, tmp_path / "manuals")
    return Pipeline(store, indexer, SqliteVecRetriever(store, embedder), embedder)
