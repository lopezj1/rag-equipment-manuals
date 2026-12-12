"""SQLite cache of Homebox items and their indexed manual attachments.

Lives in the companion DB (``Settings.db_path``) next to the ingest ledger, in its own tables.
The sync job writes it; other features may read it for fast item lookups without calling
Homebox (``get_item``, ``by_asset_id``, ``items``).
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel

from companion.homebox.models import Item

SCHEMA = """
CREATE TABLE IF NOT EXISTS homebox_items (
    id            TEXT PRIMARY KEY,
    asset_id      TEXT,
    name          TEXT NOT NULL,
    manufacturer  TEXT,
    model_number  TEXT,
    serial_number TEXT,
    location      TEXT,
    last_synced   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS homebox_items_asset ON homebox_items(asset_id);
CREATE TABLE IF NOT EXISTS homebox_attachments (
    id            TEXT PRIMARY KEY,
    item_id       TEXT NOT NULL,
    title         TEXT NOT NULL,
    fingerprint   TEXT,
    content_hash  TEXT,
    status        TEXT NOT NULL,
    error         TEXT,
    last_synced   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS homebox_attachments_item ON homebox_attachments(item_id);
"""


class AttachmentStatus(StrEnum):
    indexed = "indexed"
    failed = "failed"


class CachedItem(BaseModel):
    id: str
    asset_id: str | None
    name: str
    manufacturer: str | None
    model_number: str | None
    serial_number: str | None
    location: str | None
    last_synced: datetime

    def to_item(self) -> Item:
        return Item(**self.model_dump(exclude={"last_synced"}))


class CachedAttachment(BaseModel):
    id: str
    item_id: str
    title: str
    fingerprint: str | None
    content_hash: str | None
    status: AttachmentStatus
    error: str | None
    last_synced: datetime


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ItemCache:
    """Thread-safe; one connection guarded by a lock."""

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

    # --- items -----------------------------------------------------------------------------

    def upsert_item(self, item: Item) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """INSERT INTO homebox_items (id, asset_id, name, manufacturer, model_number,
                                              serial_number, location, last_synced)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                       asset_id = excluded.asset_id, name = excluded.name,
                       manufacturer = excluded.manufacturer,
                       model_number = excluded.model_number,
                       serial_number = excluded.serial_number, location = excluded.location,
                       last_synced = excluded.last_synced""",
                (
                    item.id,
                    item.asset_id,
                    item.name,
                    item.manufacturer,
                    item.model_number,
                    item.serial_number,
                    item.location,
                    _now(),
                ),
            )

    def get_item(self, item_id: str) -> CachedItem | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM homebox_items WHERE id = ?", (item_id,)
            ).fetchone()
        return CachedItem(**dict(row)) if row else None

    def by_asset_id(self, asset_id: str) -> CachedItem | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM homebox_items WHERE asset_id = ?", (asset_id,)
            ).fetchone()
        return CachedItem(**dict(row)) if row else None

    def items(self) -> list[CachedItem]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM homebox_items ORDER BY name").fetchall()
        return [CachedItem(**dict(r)) for r in rows]

    def delete_item(self, item_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM homebox_items WHERE id = ?", (item_id,))

    # --- attachments -----------------------------------------------------------------------

    def attachments(self, item_id: str | None = None) -> list[CachedAttachment]:
        sql, args = "SELECT * FROM homebox_attachments", ()
        if item_id is not None:
            sql, args = sql + " WHERE item_id = ?", (item_id,)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY id", args).fetchall()
        return [CachedAttachment(**dict(r)) for r in rows]

    def get_attachment(self, attachment_id: str) -> CachedAttachment | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM homebox_attachments WHERE id = ?", (attachment_id,)
            ).fetchone()
        return CachedAttachment(**dict(row)) if row else None

    def set_attachment(
        self,
        attachment_id: str,
        *,
        item_id: str,
        title: str,
        fingerprint: str | None,
        content_hash: str | None,
        status: AttachmentStatus,
        error: str | None = None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """INSERT INTO homebox_attachments (id, item_id, title, fingerprint, content_hash,
                                                    status, error, last_synced)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                       item_id = excluded.item_id, title = excluded.title,
                       fingerprint = excluded.fingerprint, content_hash = excluded.content_hash,
                       status = excluded.status, error = excluded.error,
                       last_synced = excluded.last_synced""",
                (attachment_id, item_id, title, fingerprint, content_hash, status, error, _now()),
            )

    def delete_attachment(self, attachment_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM homebox_attachments WHERE id = ?", (attachment_id,))
