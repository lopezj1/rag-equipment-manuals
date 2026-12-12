"""Sync Homebox items and their manual PDFs into the item cache and the index.

One pass (``HomeboxSync.run_once``):

1. List all items; for each, fetch details and attachments and refresh the item cache.
2. Indexable attachments (``manual``/``attachment`` type, PDF) that are new or whose content
   changed are downloaded, stored under their sha256 (``IngestService.path_for``) and handed to
   the ``Indexer`` with the item's metadata. A changed file is first deleted from the index.
3. Attachments that disappeared (deleted, retyped, or their item is gone) are deleted from the
   index and the cache.

Change detection uses ``Attachment.fingerprint`` (Homebox's content-addressed storage path), so
unchanged manuals are never downloaded again. Without a fingerprint the file is downloaded and
its sha256 compared. A failed index run is retried only when the file changes or on
``run_once(retry_failed=True)``; a failed download is retried on the next pass.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from companion.homebox.cache import AttachmentStatus, ItemCache
from companion.homebox.client import HomeboxClient
from companion.homebox.models import Attachment, Item
from companion.ingest.service import PDF_MAGIC, IngestService

log = logging.getLogger(__name__)

#: Homebox attachment types that may hold a manual. ``attachment`` is Homebox's generic type.
INDEXED_TYPES = frozenset({"manual", "attachment"})


def is_indexable(att: Attachment) -> bool:
    """Manuals/documents that are PDFs (images with OCR may follow later)."""
    is_pdf = (att.mime_type or "").lower() == "application/pdf" or (
        att.mime_type is None and att.title.lower().endswith(".pdf")
    )
    return att.type in INDEXED_TYPES and is_pdf


def index_metadata(item: Item, att: Attachment, content_hash: str) -> dict[str, str]:
    """Metadata passed to ``Indexer.index`` (only non-empty values)."""
    meta = {
        "content_hash": content_hash,
        "filename": att.title,
        "source": "homebox",
        "attachment_id": att.id,
        "attachment_type": att.type,
        "item_id": item.id,
        "item_name": item.name,
        "asset_id": item.asset_id,
        "manufacturer": item.manufacturer,
        "model": item.model_number,
        "location": item.location,
    }
    return {k: v for k, v in meta.items() if v}


@dataclass
class SyncReport:
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    items: int = 0
    indexed: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    unchanged: int = 0
    failed: dict[str, str] = field(default_factory=dict)
    error: str | None = None

    def as_dict(self) -> dict:
        return {
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "finished_at": self.finished_at.isoformat(timespec="seconds")
            if self.finished_at
            else None,
            "items": self.items,
            "indexed": self.indexed,
            "deleted": self.deleted,
            "unchanged": self.unchanged,
            "failed": self.failed,
            "error": self.error,
        }


class SyncAlreadyRunning(RuntimeError):
    pass


class HomeboxSync:
    def __init__(self, homebox: HomeboxClient, cache: ItemCache, ingest: IngestService) -> None:
        self.homebox = homebox
        self.cache = cache
        self.ingest = ingest
        self.last_report: SyncReport | None = None
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None
        self._pending: asyncio.Task | None = None
        #: Called with each synced item's id after its attachments are processed (e.g. the
        #: maintenance recurrence hook of #6). Errors are logged, never fatal to the sync.
        self.item_hooks: list[Callable[[str], Awaitable[None]]] = []

    @property
    def running(self) -> bool:
        return self._lock.locked()

    # --- one pass --------------------------------------------------------------------------

    async def run_once(self, *, retry_failed: bool = False) -> SyncReport:
        """One full sync. Raises ``SyncAlreadyRunning`` if a pass is in progress."""
        if self._lock.locked():
            raise SyncAlreadyRunning
        async with self._lock:
            report = SyncReport()
            try:
                await self._sync(report, retry_failed)
            except Exception as exc:
                log.exception("Homebox sync failed")
                report.error = f"{type(exc).__name__}: {exc}"[:500]
            report.finished_at = datetime.now(UTC)
            self.last_report = report
            if report.indexed or report.deleted or report.failed:
                log.info(
                    "Homebox sync: %d items, %d indexed, %d deleted, %d failed",
                    report.items,
                    len(report.indexed),
                    len(report.deleted),
                    len(report.failed),
                )
            return report

    async def _item_detail(self, item_id: str) -> tuple[Item, list[Attachment]]:
        combined = getattr(self.homebox, "get_item_with_attachments", None)
        if combined is not None:
            return await combined(item_id)
        return await self.homebox.get_item(item_id), await self.homebox.list_attachments(item_id)

    async def _sync(self, report: SyncReport, retry_failed: bool) -> None:
        # If listing fails we abort before touching anything: never mass-delete on an outage.
        summaries = await self.homebox.list_items()
        seen_items: set[str] = set()
        seen_atts: set[str] = set()
        for summary in summaries:
            try:
                item, atts = await self._item_detail(summary.id)
            except KeyError:
                continue  # deleted between list and get: treated as gone below
            seen_items.add(item.id)
            report.items += 1
            self.cache.upsert_item(item)
            for att in atts:
                if not is_indexable(att):
                    continue
                seen_atts.add(att.id)
                await self._sync_attachment(item, att, report, retry_failed)
            for hook in self.item_hooks:
                try:
                    await hook(item.id)
                except Exception:
                    log.exception("item hook %r failed for %s", hook, item.id)

        for cached in self.cache.attachments():
            if cached.id not in seen_atts:
                await self._remove(cached.id, report)
        for cached_item in self.cache.items():
            if cached_item.id not in seen_items:
                self.cache.delete_item(cached_item.id)

    async def _sync_attachment(
        self, item: Item, att: Attachment, report: SyncReport, retry_failed: bool
    ) -> None:
        known = self.cache.get_attachment(att.id)
        same_file = (
            known is not None
            and att.fingerprint is not None
            and known.fingerprint == att.fingerprint
        )
        if same_file and (known.status == AttachmentStatus.indexed or not retry_failed):
            report.unchanged += 1
            return

        try:
            content_hash, path = await self._download(item, att)
        except Exception as exc:
            log.warning("downloading %s (%s) failed: %s", att.title, att.id, exc)
            report.failed[att.id] = f"download: {exc}"[:300]
            return  # not cached: retried on the next pass

        if (
            known is not None
            and known.content_hash == content_hash
            and (known.status == AttachmentStatus.indexed or not retry_failed)
        ):
            # Same bytes (no fingerprint told us earlier); just remember the fingerprint.
            self.cache.set_attachment(
                att.id,
                item_id=item.id,
                title=att.title,
                fingerprint=att.fingerprint,
                content_hash=content_hash,
                status=known.status,
                error=known.error,
            )
            report.unchanged += 1
            return

        indexer = self.ingest.indexer
        async with self._index_lock():
            try:
                if known is not None:
                    await indexer.delete(att.id)  # replace stale chunks
                await indexer.index(att.id, item.id, path, index_metadata(item, att, content_hash))
            except Exception as exc:
                log.exception("indexing %s (%s) failed", att.title, att.id)
                status, error = AttachmentStatus.failed, str(exc)[:500]
                report.failed[att.id] = error
            else:
                status, error = AttachmentStatus.indexed, None
                report.indexed.append(att.id)
        self.cache.set_attachment(
            att.id,
            item_id=item.id,
            title=att.title,
            fingerprint=att.fingerprint,
            content_hash=content_hash,
            status=status,
            error=error,
        )

    def _index_lock(self) -> contextlib.AbstractAsyncContextManager:
        # Share the upload path's lock: the index may be single-writer.
        lock = getattr(self.ingest, "_index_lock", None)
        return lock if lock is not None else contextlib.nullcontext()

    async def _download(self, item: Item, att: Attachment) -> tuple[str, Path]:
        """Download into the content-addressed upload store; returns (sha256, path)."""
        uploads = self.ingest.uploads_dir
        uploads.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=uploads, suffix=".part")
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            await self.homebox.download_attachment(item.id, att.id, tmp)
            content_hash = await asyncio.to_thread(_sha256_file, tmp)
            with tmp.open("rb") as f:
                if not f.read(len(PDF_MAGIC)) == PDF_MAGIC:
                    raise ValueError("not a PDF file")
            dest = self.ingest.path_for(content_hash)
            if dest.exists():
                tmp.unlink()
            else:
                os.replace(tmp, dest)
            return content_hash, dest
        finally:
            tmp.unlink(missing_ok=True)

    async def _remove(self, attachment_id: str, report: SyncReport) -> None:
        async with self._index_lock():
            try:
                await self.ingest.indexer.delete(attachment_id)
            except Exception as exc:
                log.exception("deleting %s from the index failed", attachment_id)
                report.failed[attachment_id] = f"delete: {exc}"[:300]
                return
        self.cache.delete_attachment(attachment_id)
        report.deleted.append(attachment_id)

    # --- background loop -------------------------------------------------------------------

    async def run_forever(self, interval: float) -> None:
        """Sync now and then every ``interval`` seconds until cancelled."""
        while True:
            with contextlib.suppress(SyncAlreadyRunning):
                await self.run_once()
            await asyncio.sleep(interval)

    def start(self, interval: float) -> asyncio.Task:
        self._task = asyncio.create_task(self.run_forever(interval), name="homebox-sync")
        return self._task

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    def trigger(self, *, retry_failed: bool = False) -> bool:
        """Start a pass in the background. False if one is already running."""
        if self.running:
            return False
        task = asyncio.create_task(self._safe_run(retry_failed))
        self._pending = task  # keep a reference until done
        return True

    async def _safe_run(self, retry_failed: bool) -> None:
        with contextlib.suppress(SyncAlreadyRunning):
            await self.run_once(retry_failed=retry_failed)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
