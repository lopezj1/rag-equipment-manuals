"""``ManualIndexer``: the per-item ``Indexer`` (#4).

``index`` stores the PDF under its attachment id, parses it (page numbers and tables kept),
chunks it by section, embeds the chunks locally and replaces the attachment's chunks in the
sqlite-vec store in one transaction.

Idempotency, keyed by the attachment's content hash:
- same attachment, same bytes: nothing is parsed or embedded again (item metadata such as a
  changed asset id is updated in place);
- same attachment, new bytes: re-indexed, the old chunks are replaced;
- another attachment with the same bytes (one PDF attached to two items): its chunks and
  vectors are copied, so each attachment is searchable under its own item;
- ``delete``: chunks and the stored PDF are removed.

``metadata`` keys read by ``index``: ``content_hash`` and ``filename`` (always present), and
optionally ``asset_id``, ``manufacturer`` and ``model``, copied onto every chunk. The Homebox
sync (#3) passes them from the ``Item``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import uuid
from pathlib import Path

from companion.config import Settings
from companion.ingest.chunking import chunk_elements
from companion.ingest.embed import Embedder
from companion.ingest.parse import Parser
from companion.retrieval.sqlite_vec import ITEM_FIELDS, ChunkStore, DocumentRecord

log = logging.getLogger(__name__)

#: Homebox attachment ids are UUIDs; local uploads use ``local-<hash prefix>``.
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class EmptyManual(ValueError):
    """The PDF has no extractable text (a scan without OCR?)."""


def manuals_dir(settings: Settings) -> Path:
    """Where source PDFs are kept, one file per attachment id."""
    return settings.data_dir / "manuals"


def is_safe_attachment_id(attachment_id: str) -> bool:
    return bool(_SAFE_ID.match(attachment_id)) and ".." not in attachment_id


def manual_path(directory: Path, attachment_id: str) -> Path:
    if not is_safe_attachment_id(attachment_id):
        raise ValueError(f"invalid attachment id: {attachment_id!r}")
    return directory / f"{attachment_id}.pdf"


class ManualIndexer:
    def __init__(
        self,
        store: ChunkStore,
        parser: Parser,
        embedder: Embedder,
        pdf_dir: Path,
        *,
        max_chunk_chars: int = 1500,
    ) -> None:
        self.store = store
        self.parser = parser
        self.embedder = embedder
        self.pdf_dir = pdf_dir
        self.max_chunk_chars = max_chunk_chars

    def _store_pdf(self, attachment_id: str, source: Path) -> Path:
        dest = manual_path(self.pdf_dir, attachment_id)
        if dest.exists() and source.resolve() == dest.resolve():
            return dest
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.pdf_dir / f".{attachment_id}.{uuid.uuid4().hex}.part"
        try:
            try:
                os.link(source, tmp)  # same filesystem: no second copy on disk
            except OSError:
                shutil.copyfile(source, tmp)
            os.replace(tmp, dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return dest

    async def index(
        self, attachment_id: str, item_id: str | None, pdf_path: Path, metadata: dict[str, str]
    ) -> None:
        content_hash = metadata["content_hash"]
        record = DocumentRecord(
            attachment_id=attachment_id,
            item_id=item_id,
            content_hash=content_hash,
            filename=metadata.get("filename", pdf_path.name),
            item_meta={f: metadata[f] for f in ITEM_FIELDS if metadata.get(f)},
        )
        existing = await asyncio.to_thread(self.store.get_document, attachment_id)
        if existing is not None and existing["content_hash"] == content_hash:
            await asyncio.to_thread(self._store_pdf, attachment_id, pdf_path)
            await asyncio.to_thread(self.store.update_item, record)
            log.info("%s unchanged (%s), not re-indexed", attachment_id, content_hash[:12])
            return

        # The same PDF attached to another item: reuse its chunks and vectors, so each
        # attachment is searchable under its own item without parsing twice.
        twin = await asyncio.to_thread(
            self.store.other_attachment_with_hash, content_hash, attachment_id
        )
        if twin is not None:
            await asyncio.to_thread(self._store_pdf, attachment_id, pdf_path)
            copied = await asyncio.to_thread(self.store.copy_document, twin, record)
            if copied:
                log.info("indexed %s from %s (same bytes): %d chunks", attachment_id, twin, copied)
                return

        elements = await asyncio.to_thread(self.parser.parse, pdf_path)
        chunks = chunk_elements(elements, max_chars=self.max_chunk_chars)
        if not chunks:
            raise EmptyManual(f"no text found in {record.filename}")
        record.pages = max(el.page for el in elements)
        vectors = await asyncio.to_thread(
            self.embedder.embed_documents, [c.embedding_text for c in chunks]
        )
        # The PDF is swapped only once the new chunks exist, so citations of the chunks still
        # stored always point at the file they came from.
        await asyncio.to_thread(self._store_pdf, attachment_id, pdf_path)
        await asyncio.to_thread(self.store.replace, record, chunks, vectors)
        log.info(
            "indexed %s: %d chunks over %d pages (%d tables)",
            attachment_id,
            len(chunks),
            record.pages,
            sum(c.kind == "table" for c in chunks),
        )

    async def delete(self, attachment_id: str) -> None:
        await asyncio.to_thread(self.store.delete, attachment_id)
        if is_safe_attachment_id(attachment_id):
            manual_path(self.pdf_dir, attachment_id).unlink(missing_ok=True)

    async def is_indexed(self, content_hash: str) -> bool:
        return await asyncio.to_thread(self.store.has_content_hash, content_hash)
