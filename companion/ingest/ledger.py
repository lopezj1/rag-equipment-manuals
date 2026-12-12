"""SQLite ledger of ingested documents, keyed by sha256 content hash.

It is the persisted guard against re-processing: a hash that is pending, indexing or indexed
is never handed to the indexer again, across requests and restarts.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    content_hash  TEXT PRIMARY KEY,
    attachment_id TEXT NOT NULL,
    item_id       TEXT,
    filename      TEXT NOT NULL,
    size          INTEGER NOT NULL,
    status        TEXT NOT NULL,
    error         TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
"""


class DocumentStatus(StrEnum):
    pending = "pending"
    indexing = "indexing"
    indexed = "indexed"
    failed = "failed"


#: States in which a document must not be submitted to the indexer again.
ACTIVE = (DocumentStatus.pending, DocumentStatus.indexing, DocumentStatus.indexed)


class Document(BaseModel):
    content_hash: str
    attachment_id: str
    item_id: str | None
    filename: str
    size: int
    status: DocumentStatus
    error: str | None
    created_at: datetime
    updated_at: datetime


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class IngestLedger:
    """Thread-safe; one connection guarded by a lock (writes are tiny and rare)."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def get(self, content_hash: str) -> Document | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE content_hash = ?", (content_hash,)
            ).fetchone()
        return Document(**dict(row)) if row else None

    def list(self) -> list[Document]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
        return [Document(**dict(r)) for r in rows]

    def claim(
        self,
        content_hash: str,
        *,
        attachment_id: str,
        item_id: str | None,
        filename: str,
        size: int,
    ) -> bool:
        """Record a document as ``pending``. Returns False if the hash is already active
        (pending, indexing or indexed); a failed document is re-claimed for a retry."""
        now = _now()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT status FROM documents WHERE content_hash = ?", (content_hash,)
            ).fetchone()
            if row and DocumentStatus(row["status"]) in ACTIVE:
                return False
            self._conn.execute(
                """INSERT INTO documents (content_hash, attachment_id, item_id, filename, size,
                                          status, error, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)
                   ON CONFLICT(content_hash) DO UPDATE SET
                       status = excluded.status, error = NULL, updated_at = excluded.updated_at""",
                (
                    content_hash,
                    attachment_id,
                    item_id,
                    filename,
                    size,
                    DocumentStatus.pending,
                    now,
                    now,
                ),
            )
            return True

    def set_status(
        self, content_hash: str, status: DocumentStatus, error: str | None = None
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE documents SET status = ?, error = ?, updated_at = ? WHERE content_hash = ?",
                (status, error, _now(), content_hash),
            )

    def fail_interrupted(self) -> int:
        """Mark documents left pending/indexing by a crash or restart as failed, so a new
        upload retries them. Call once at startup."""
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE documents SET status = ?, error = ?, updated_at = ? WHERE status IN (?, ?)",
                (
                    DocumentStatus.failed,
                    "interrupted by a restart",
                    _now(),
                    DocumentStatus.pending,
                    DocumentStatus.indexing,
                ),
            )
            return cur.rowcount
