"""TEMPORARY legacy adapter: the original RAGAnything/LightRAG + OpenAI pipeline behind the
``Indexer``, ``Retriever`` and ``LLM`` protocols, so the app keeps working until #4 (per-item
indexing) and #5 (Claude chat) replace it. Delete this module then.

Limits: LightRAG cannot filter by item, so ``item_id`` is applied after retrieval; chunks carry
no page numbers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel

from companion.config import LegacyRagSettings
from companion.llm.base import Message
from companion.retrieval.base import Chunk

if TYPE_CHECKING:
    from raganything import RAGAnything

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class MissingAPIKey(RuntimeError):
    pass


def _require_key(settings: LegacyRagSettings) -> str:
    key = settings.openai_api_key.get_secret_value()
    if not key:
        raise MissingAPIKey("the legacy pipeline needs OPENAI_API_KEY (or LEGACY_OPENAI_API_KEY)")
    return key


class LegacyOpenAILLM:
    """``LLM`` protocol over LightRAG's OpenAI helper (the prototype's model config)."""

    def __init__(self, settings: LegacyRagSettings) -> None:
        self.settings = settings

    async def _call(
        self, prompt: str, system: str | None, history: list[dict[str, str]] | None, **kw: Any
    ) -> str:
        from lightrag.llm.openai import openai_complete_if_cache

        return await openai_complete_if_cache(
            self.settings.llm_model,
            prompt,
            system_prompt=system,
            history_messages=history or [],
            api_key=_require_key(self.settings),
            base_url=self.settings.openai_base_url,
            **kw,
        )

    async def complete(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> str:
        *history, last = messages
        return await self._call(
            last.content,
            system,
            [m.model_dump() for m in history],
            max_tokens=max_tokens,
        )

    async def stream(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> AsyncIterator[str]:
        # The legacy path does not stream; yield the whole reply once.
        yield await self.complete(messages, system=system, max_tokens=max_tokens)

    async def structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        system: str | None = None,
        max_tokens: int = 4096,
    ) -> T:
        instruction = "Reply with only a JSON object matching this JSON Schema:\n" + json.dumps(
            schema.model_json_schema()
        )
        system = f"{system}\n\n{instruction}" if system else instruction
        text = await self.complete(messages, system=system, max_tokens=max_tokens)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return schema.model_validate_json(match.group(0) if match else text)


class LegacyRagAnything:
    """``Indexer`` + ``Retriever`` over one RAGAnything working dir.

    RAGAnything is built lazily on first use, so creating the app needs no API key.
    """

    def __init__(self, settings: LegacyRagSettings, work_dir: Path, llm: LegacyOpenAILLM) -> None:
        self.settings = settings
        self.work_dir = work_dir
        self.llm = llm
        self._rag: RAGAnything | None = None
        self._init_lock = asyncio.Lock()
        work_dir.mkdir(parents=True, exist_ok=True)
        self._db_lock = threading.Lock()
        self._db = sqlite3.connect(work_dir / "documents.db", check_same_thread=False)
        with self._db_lock, self._db:
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS documents (
                       attachment_id TEXT PRIMARY KEY,
                       item_id       TEXT,
                       content_hash  TEXT NOT NULL,
                       file_name     TEXT NOT NULL)"""
            )

    async def _get_rag(self) -> RAGAnything:
        async with self._init_lock:
            if self._rag is None:
                self._rag = self._build()
                await self._rag._ensure_lightrag_initialized()
            return self._rag

    def _build(self) -> RAGAnything:
        from lightrag.llm.openai import openai_embed
        from lightrag.utils import EmbeddingFunc
        from raganything import RAGAnything, RAGAnythingConfig

        s = self.settings
        llm = self.llm

        async def llm_model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
            return await llm._call(prompt, system_prompt, history_messages, **kwargs)

        async def embed(texts: list[str]):
            return await openai_embed(
                texts, model=s.embedding_model, api_key=_require_key(s), base_url=s.openai_base_url
            )

        config = RAGAnythingConfig(
            working_dir=str(self.work_dir / "rag_storage"),
            parser=s.parser,
            parse_method=s.parse_method,
            enable_image_processing=False,
            enable_table_processing=False,
            enable_equation_processing=False,
        )
        return RAGAnything(
            config=config,
            llm_model_func=llm_model_func,
            embedding_func=EmbeddingFunc(
                embedding_dim=s.embedding_dim, max_token_size=8192, func=embed
            ),
        )

    # --- Indexer ---------------------------------------------------------------------------

    async def index(
        self, attachment_id: str, item_id: str | None, pdf_path: Path, metadata: dict[str, str]
    ) -> None:
        _require_key(self.settings)
        rag = await self._get_rag()
        # A previous failed attempt leaves a doc-status entry that would block a retry.
        previous = await rag.lightrag.doc_status.get_by_id(attachment_id)
        if previous and previous.get("status") != "processed":
            await rag.lightrag.adelete_by_doc_id(attachment_id)
        await rag.process_document_complete(
            file_path=str(pdf_path),
            output_dir=str(self.work_dir / "output"),
            parse_method=self.settings.parse_method,
            doc_id=attachment_id,
        )
        # LightRAG logs extraction errors instead of raising; read the outcome back.
        status = await rag.lightrag.doc_status.get_by_id(attachment_id)
        if not status or status.get("status") != "processed":
            error = (status or {}).get("error_msg") or "no document status recorded"
            raise RuntimeError(f"LightRAG did not process {pdf_path.name}: {error}")
        with self._db_lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO documents VALUES (?, ?, ?, ?)",
                (attachment_id, item_id, metadata["content_hash"], pdf_path.name),
            )

    async def delete(self, attachment_id: str) -> None:
        rag = await self._get_rag()
        await rag.lightrag.adelete_by_doc_id(attachment_id)
        with self._db_lock, self._db:
            self._db.execute("DELETE FROM documents WHERE attachment_id = ?", (attachment_id,))

    async def is_indexed(self, content_hash: str) -> bool:
        with self._db_lock:
            row = self._db.execute(
                "SELECT 1 FROM documents WHERE content_hash = ?", (content_hash,)
            ).fetchone()
        return row is not None

    # --- Retriever -------------------------------------------------------------------------

    async def search(self, query: str, *, item_id: str | None = None, k: int = 5) -> list[Chunk]:
        from lightrag import QueryParam

        with self._db_lock:
            rows = self._db.execute(
                "SELECT attachment_id, item_id, file_name FROM documents"
            ).fetchall()
        if not rows:
            return []
        by_file = {Path(f).name: (a, i) for a, i, f in rows}

        rag = await self._get_rag()
        result = await rag.lightrag.aquery_data(
            query, param=QueryParam(mode=self.settings.query_mode, chunk_top_k=k * 2)
        )
        chunks: list[Chunk] = []
        raw = result.get("data", {}).get("chunks", [])
        for rank, c in enumerate(raw):
            name = Path(str(c.get("file_path", ""))).name
            attachment_id, chunk_item = by_file.get(name, (name or "unknown", None))
            if item_id is not None and chunk_item != item_id:
                continue
            chunks.append(
                Chunk(
                    text=c.get("content", ""),
                    item_id=chunk_item,
                    attachment_id=attachment_id,
                    score=1.0 / (rank + 1),
                    metadata={"chunk_id": str(c.get("chunk_id", ""))},
                )
            )
        return chunks[:k]

    async def close(self) -> None:
        if self._rag is not None:
            await self._rag.finalize_storages()
        self._db.close()
