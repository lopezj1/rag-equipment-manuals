"""Chunk store and ``Retriever`` on sqlite-vec, inside the companion's SQLite database.

Tables (all prefixed ``manual_``, next to the ingest ledger in ``companion.db``):

- ``manual_index_meta``: embedding model and dimension the vectors were made with.
- ``manual_documents``: one row per indexed attachment (content hash, item metadata).
- ``manual_chunks``: chunk text with ``item_id``, ``asset_id``, ``manufacturer``, ``model``,
  ``attachment_id``, ``page``, ``section``, ``kind`` and the document's ``content_hash``.
- ``manual_vectors``: a ``vec0`` virtual table (cosine distance) keyed by chunk id, with
  ``item_id`` as a metadata column so the KNN query itself filters by item.

The corpus is a household's manuals (thousands of chunks), so vec0's exact brute-force KNN
answers in milliseconds.
"""

from __future__ import annotations

import asyncio
import sqlite3
import struct
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import sqlite_vec

from companion.ingest.chunking import ChunkDraft
from companion.ingest.embed import Embedder
from companion.retrieval.base import Chunk

#: Item metadata copied onto every chunk (from ``Indexer.index``'s ``metadata``).
ITEM_FIELDS = ("asset_id", "manufacturer", "model")

SCHEMA = """
CREATE TABLE IF NOT EXISTS manual_index_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS manual_documents (
    attachment_id   TEXT PRIMARY KEY,
    item_id         TEXT,
    asset_id        TEXT,
    manufacturer    TEXT,
    model           TEXT,
    content_hash    TEXT NOT NULL,
    filename        TEXT,
    pages           INTEGER,
    chunks          INTEGER NOT NULL,
    embedding_model TEXT NOT NULL,
    indexed_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS manual_documents_hash ON manual_documents (content_hash);
CREATE TABLE IF NOT EXISTS manual_chunks (
    id            INTEGER PRIMARY KEY,
    attachment_id TEXT NOT NULL,
    item_id       TEXT,
    asset_id      TEXT,
    manufacturer  TEXT,
    model         TEXT,
    page          INTEGER NOT NULL,
    section       TEXT NOT NULL,
    kind          TEXT NOT NULL,
    text          TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    chunk_hash    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS manual_chunks_attachment ON manual_chunks (attachment_id);
CREATE INDEX IF NOT EXISTS manual_chunks_item ON manual_chunks (item_id);
"""


class IndexModelMismatch(RuntimeError):
    """The index was built with another embedding model or dimension."""


@dataclass
class DocumentRecord:
    attachment_id: str
    item_id: str | None
    content_hash: str
    filename: str = ""
    pages: int | None = None
    #: ``asset_id``, ``manufacturer``, ``model`` (missing keys are stored as NULL).
    item_meta: dict[str, str] = field(default_factory=dict)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ChunkStore:
    """Thread-safe: one connection guarded by a lock."""

    def __init__(self, db_path: Path, *, model: str, dim: int) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.dim = dim
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.enable_load_extension(True)
        sqlite_vec.load(self._conn)
        self._conn.enable_load_extension(False)
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            self._conn.execute(
                f"""CREATE VIRTUAL TABLE IF NOT EXISTS manual_vectors USING vec0(
                        chunk_id  INTEGER PRIMARY KEY,
                        embedding float[{int(dim)}] distance_metric=cosine,
                        item_id   TEXT
                    )"""
            )
            self._check_meta()

    def _check_meta(self) -> None:
        rows = dict(self._conn.execute("SELECT key, value FROM manual_index_meta").fetchall())
        if not rows:
            self._conn.executemany(
                "INSERT INTO manual_index_meta (key, value) VALUES (?, ?)",
                [("embedding_model", self.model), ("embedding_dim", str(self.dim))],
            )
            return
        if rows.get("embedding_model") != self.model or rows.get("embedding_dim") != str(self.dim):
            raise IndexModelMismatch(
                f"the manual index was built with {rows.get('embedding_model')} "
                f"({rows.get('embedding_dim')} dims), not {self.model} ({self.dim} dims). "
                "Set EMBEDDING_MODEL/EMBEDDING_DIM back, or drop the manual_* tables from "
                "companion.db and re-index."
            )

    def close(self) -> None:
        self._conn.close()

    # --- documents -------------------------------------------------------------------------

    def get_document(self, attachment_id: str) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM manual_documents WHERE attachment_id = ?", (attachment_id,)
            ).fetchone()

    def documents(self) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(
                "SELECT * FROM manual_documents ORDER BY attachment_id"
            ).fetchall()

    def has_content_hash(self, content_hash: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM manual_documents WHERE content_hash = ?", (content_hash,)
            ).fetchone()
        return row is not None

    def chunk_count(self, item_id: str | None = None) -> int:
        with self._lock:
            if item_id is None:
                row = self._conn.execute("SELECT count(*) FROM manual_chunks").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT count(*) FROM manual_chunks WHERE item_id = ?", (item_id,)
                ).fetchone()
        return row[0]

    def replace(
        self, doc: DocumentRecord, chunks: list[ChunkDraft], vectors: list[list[float]]
    ) -> None:
        """Atomically replace everything stored for ``doc.attachment_id``."""
        if len(chunks) != len(vectors):
            raise ValueError("one vector per chunk")
        meta = [doc.item_meta.get(f) or None for f in ITEM_FIELDS]
        with self._lock, self._conn:
            self._delete_locked(doc.attachment_id)
            self._conn.execute(
                """INSERT INTO manual_documents (attachment_id, item_id, asset_id, manufacturer,
                       model, content_hash, filename, pages, chunks, embedding_model, indexed_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    doc.attachment_id,
                    doc.item_id,
                    *meta,
                    doc.content_hash,
                    doc.filename,
                    doc.pages,
                    len(chunks),
                    self.model,
                    _now(),
                ),
            )
            for chunk, vector in zip(chunks, vectors, strict=True):
                cur = self._conn.execute(
                    """INSERT INTO manual_chunks (attachment_id, item_id, asset_id, manufacturer,
                           model, page, section, kind, text, content_hash, chunk_hash)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        doc.attachment_id,
                        doc.item_id,
                        *meta,
                        chunk.page,
                        chunk.section,
                        chunk.kind,
                        chunk.text,
                        doc.content_hash,
                        chunk.hash,
                    ),
                )
                self._conn.execute(
                    "INSERT INTO manual_vectors (chunk_id, embedding, item_id) VALUES (?, ?, ?)",
                    (cur.lastrowid, sqlite_vec.serialize_float32(vector), doc.item_id or ""),
                )

    def other_attachment_with_hash(self, content_hash: str, attachment_id: str) -> str | None:
        """Another attachment already indexed from the same bytes (same PDF, other item)."""
        with self._lock:
            row = self._conn.execute(
                """SELECT attachment_id FROM manual_documents
                   WHERE content_hash = ? AND attachment_id != ? LIMIT 1""",
                (content_hash, attachment_id),
            ).fetchone()
        return row[0] if row else None

    def copy_document(self, source_attachment_id: str, doc: DocumentRecord) -> int:
        """Index ``doc`` with the chunks and vectors of an attachment with the same bytes,
        without parsing or embedding again. Returns the number of chunks copied."""
        with self._lock:
            rows = self._conn.execute(
                """SELECT c.page, c.section, c.kind, c.text, c.chunk_hash, v.embedding
                   FROM manual_chunks c JOIN manual_vectors v ON v.chunk_id = c.id
                   WHERE c.attachment_id = ? ORDER BY c.id""",
                (source_attachment_id,),
            ).fetchall()
            pages = self._conn.execute(
                "SELECT pages FROM manual_documents WHERE attachment_id = ?",
                (source_attachment_id,),
            ).fetchone()
        if not rows:
            return 0
        doc.pages = pages[0] if pages else None
        chunks = [ChunkDraft(r["text"], r["page"], r["section"], r["kind"]) for r in rows]
        vectors = [list(struct.unpack(f"{self.dim}f", r["embedding"])) for r in rows]
        self.replace(doc, chunks, vectors)
        return len(chunks)

    def update_item(self, doc: DocumentRecord) -> None:
        """Re-point an unchanged document at new item metadata (no re-embedding)."""
        meta = [doc.item_meta.get(f) or None for f in ITEM_FIELDS]
        with self._lock, self._conn:
            self._conn.execute(
                """UPDATE manual_documents SET item_id = ?, asset_id = ?, manufacturer = ?,
                       model = ?, filename = ? WHERE attachment_id = ?""",
                (doc.item_id, *meta, doc.filename, doc.attachment_id),
            )
            self._conn.execute(
                """UPDATE manual_chunks SET item_id = ?, asset_id = ?, manufacturer = ?, model = ?
                   WHERE attachment_id = ?""",
                (doc.item_id, *meta, doc.attachment_id),
            )
            self._conn.execute(
                """UPDATE manual_vectors SET item_id = ? WHERE chunk_id IN
                       (SELECT id FROM manual_chunks WHERE attachment_id = ?)""",
                (doc.item_id or "", doc.attachment_id),
            )

    def delete(self, attachment_id: str) -> bool:
        with self._lock, self._conn:
            return self._delete_locked(attachment_id)

    def _delete_locked(self, attachment_id: str) -> bool:
        self._conn.execute(
            """DELETE FROM manual_vectors WHERE chunk_id IN
                   (SELECT id FROM manual_chunks WHERE attachment_id = ?)""",
            (attachment_id,),
        )
        self._conn.execute("DELETE FROM manual_chunks WHERE attachment_id = ?", (attachment_id,))
        cur = self._conn.execute(
            "DELETE FROM manual_documents WHERE attachment_id = ?", (attachment_id,)
        )
        return cur.rowcount > 0

    # --- search ----------------------------------------------------------------------------

    def search(self, vector: list[float], *, item_id: str | None = None, k: int = 5) -> list[Chunk]:
        """Nearest ``k`` chunks by cosine distance; with ``item_id`` only that item's."""
        sql = """SELECT c.*, v.distance FROM manual_vectors v
                 JOIN manual_chunks c ON c.id = v.chunk_id
                 WHERE v.embedding MATCH ? AND v.k = ?"""
        params: list[object] = [sqlite_vec.serialize_float32(vector), int(k)]
        if item_id is not None:
            sql += " AND v.item_id = ?"
            params.append(item_id)
        sql += " ORDER BY v.distance"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [_to_chunk(r) for r in rows]


def _to_chunk(row: sqlite3.Row) -> Chunk:
    metadata = {
        key: str(row[key])
        for key in ("section", "kind", *ITEM_FIELDS, "content_hash")
        if row[key] not in (None, "")
    }
    return Chunk(
        text=row["text"],
        item_id=row["item_id"],
        attachment_id=row["attachment_id"],
        page=row["page"],
        score=1.0 - float(row["distance"]),
        metadata=metadata,
    )


class SqliteVecRetriever:
    """``Retriever`` over a ``ChunkStore``: embed the query locally, KNN with an item filter."""

    def __init__(self, store: ChunkStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    async def search(self, query: str, *, item_id: str | None = None, k: int = 5) -> list[Chunk]:
        # An empty index (or item) answers without loading the embedding model.
        if await asyncio.to_thread(self.store.chunk_count, item_id) == 0:
            return []
        vector = await asyncio.to_thread(self.embedder.embed_query, query)
        return await asyncio.to_thread(self.store.search, vector, item_id=item_id, k=k)
