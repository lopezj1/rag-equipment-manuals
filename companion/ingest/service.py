"""Upload intake: store by content hash, index once.

This is the fix for the Streamlit re-processing bug: indexing is keyed on the sha256 of the
file's bytes (persisted in ``IngestLedger``), not on a filename or on a UI event.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import tempfile
from pathlib import Path

from companion.ingest.base import Indexer
from companion.ingest.ledger import Document, DocumentStatus, IngestLedger

log = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"


class InvalidUpload(ValueError):
    """The upload is not an acceptable PDF."""


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def local_attachment_id(content_hash: str) -> str:
    """Attachment id for a manual uploaded straight to the companion (not via Homebox)."""
    return f"local-{content_hash[:16]}"


class IngestService:
    def __init__(self, ledger: IngestLedger, indexer: Indexer, uploads_dir: Path) -> None:
        self.ledger = ledger
        self.indexer = indexer
        self.uploads_dir = uploads_dir
        # One document at a time: parsing is CPU-bound and the legacy index is single-writer.
        self._index_lock = asyncio.Lock()

    def path_for(self, content_hash: str) -> Path:
        return self.uploads_dir / f"{content_hash}.pdf"

    def _store(self, content_hash: str, data: bytes) -> Path:
        """Write the file under its hash (atomic; a no-op when already stored)."""
        dest = self.path_for(content_hash)
        if dest.exists():
            return dest
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.uploads_dir, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, dest)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return dest

    async def submit(
        self, filename: str, data: bytes, *, item_id: str | None = None
    ) -> tuple[Document, bool]:
        """Store an uploaded PDF. Returns the ledger entry and whether it needs indexing
        (False when the same bytes were uploaded before). Call ``index`` when True."""
        if not data.startswith(PDF_MAGIC):
            raise InvalidUpload("not a PDF file")
        content_hash = sha256_hex(data)
        await asyncio.to_thread(self._store, content_hash, data)
        attachment_id = local_attachment_id(content_hash)

        existing = self.ledger.get(content_hash)
        if existing is None and await self.indexer.is_indexed(content_hash):
            # Indexed before the ledger existed (or by another process): adopt it.
            self.ledger.claim(
                content_hash,
                attachment_id=attachment_id,
                item_id=item_id,
                filename=filename,
                size=len(data),
            )
            self.ledger.set_status(content_hash, DocumentStatus.indexed)
            return self.ledger.get(content_hash), False  # type: ignore[return-value]

        claimed = self.ledger.claim(
            content_hash,
            attachment_id=attachment_id,
            item_id=item_id,
            filename=filename,
            size=len(data),
        )
        return self.ledger.get(content_hash), claimed  # type: ignore[return-value]

    async def index(self, content_hash: str) -> None:
        """Index a claimed document. Safe to run as a background task."""
        doc = self.ledger.get(content_hash)
        if doc is None or doc.status != DocumentStatus.pending:
            return
        async with self._index_lock:
            self.ledger.set_status(content_hash, DocumentStatus.indexing)
            try:
                await self.indexer.index(
                    doc.attachment_id,
                    doc.item_id,
                    self.path_for(content_hash),
                    {"content_hash": content_hash, "filename": doc.filename},
                )
            except Exception as exc:
                log.exception("indexing %s (%s) failed", doc.filename, content_hash[:12])
                self.ledger.set_status(content_hash, DocumentStatus.failed, str(exc)[:500])
            else:
                self.ledger.set_status(content_hash, DocumentStatus.indexed)
                log.info("indexed %s (%s)", doc.filename, content_hash[:12])

    def documents(self) -> list[Document]:
        return self.ledger.list()
