"""Local CPU text embeddings (``fastembed``, ONNX Runtime). No API key, no torch.

The default model (BAAI/bge-small-en-v1.5, 384 dims, ~67 MB quantized) is downloaded on
first use into ``EmbeddingSettings.cache_dir``. Vectors are L2-normalised.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from fastembed import TextEmbedding

    from companion.config import EmbeddingSettings


@runtime_checkable
class Embedder(Protocol):
    #: Stored with the index, so a model change is detected.
    model_name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Blocking; call it in a thread."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Blocking; call it in a thread."""
        ...


class FastEmbedder:
    def __init__(self, settings: EmbeddingSettings, cache_dir: Path) -> None:
        self.model_name = settings.model
        self.dim = settings.dim
        self.threads = settings.threads
        self.batch_size = settings.batch_size
        self.cache_dir = settings.cache_dir or cache_dir
        self._model: TextEmbedding | None = None
        self._lock = threading.Lock()

    def _get(self) -> TextEmbedding:
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self.cache_dir.mkdir(parents=True, exist_ok=True)
                self._model = TextEmbedding(
                    self.model_name, cache_dir=str(self.cache_dir), threads=self.threads
                )
            return self._model

    def _check(self, vector) -> list[float]:
        if len(vector) != self.dim:
            raise ValueError(
                f"{self.model_name} returns {len(vector)} dims but EMBEDDING_DIM={self.dim}"
            )
        return [float(x) for x in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get()
        return [self._check(v) for v in model.passage_embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return self._check(next(iter(self._get().query_embed([text]))))
