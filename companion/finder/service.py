"""Manual finder workflow: search, preview, attach to Homebox; plus direct uploads to Homebox."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from companion.config import Settings
from companion.finder.base import Candidate, SearchError, SearchProvider
from companion.finder.fetch import FetchError, PdfFetcher
from companion.finder.preview import InvalidPdf, inspect_pdf
from companion.finder.query import build_queries, rank_candidates
from companion.homebox.client import HomeboxClient
from companion.homebox.models import Attachment, Item

log = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"
#: Downloaded previews kept on disk (oldest are deleted first).
CACHE_KEEP = 20
_KEY = re.compile(r"^[0-9a-f]{32}$")


class FinderError(RuntimeError):
    """A user-facing failure of the finder (message is safe to show)."""


@dataclass(frozen=True)
class Preview:
    key: str
    url: str
    final_url: str
    page_count: int
    size: int
    sha256: str


def url_key(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:32]


def safe_filename(name: str, default: str = "manual") -> str:
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "", Path(name).stem).strip(" .-_")[:80]
    return f"{stem or default}.pdf"


def build_search_provider(settings: Settings) -> SearchProvider:
    """The provider named by ``SEARCH_PROVIDER``. Construction makes no network calls."""
    if settings.search.provider == "claude_web_search":
        from companion.finder.claude import ClaudeWebSearchProvider

        return ClaudeWebSearchProvider(settings.llm, settings.search)
    raise ValueError(f"unknown SEARCH_PROVIDER: {settings.search.provider!r}")


class FinderService:
    def __init__(
        self,
        settings: Settings,
        homebox: HomeboxClient | None,
        provider: SearchProvider | None,
        fetcher: PdfFetcher | None = None,
    ) -> None:
        self.settings = settings
        self.homebox = homebox
        self.provider = provider
        self.fetcher = fetcher or PdfFetcher(settings.search)
        self.cache_dir = settings.data_dir / "finder"

    # --- items -----------------------------------------------------------------------------

    def _homebox(self) -> HomeboxClient:
        if self.homebox is None:
            raise FinderError("Homebox is not configured (set HOMEBOX_URL and its login)")
        return self.homebox

    async def resolve_item(self, asset_id: str) -> Item:
        """Item by Homebox asset id (``000-123``), or by item id. Raises ``KeyError``."""
        homebox = self._homebox()
        for item in await homebox.list_items():
            if item.asset_id == asset_id or item.id == asset_id:
                return item
        return await homebox.get_item(asset_id)

    async def manuals(self, item: Item) -> list[Attachment]:
        return [a for a in await self._homebox().list_attachments(item.id) if a.type == "manual"]

    # --- search ----------------------------------------------------------------------------

    async def search(self, item: Item, query: str | None = None) -> list[Candidate]:
        if self.provider is None:
            raise FinderError("no search provider configured (SEARCH_PROVIDER)")
        queries = [query.strip()] if query and query.strip() else build_queries(item)
        limit = self.settings.search.max_results
        try:
            found = await self.provider.search(queries, limit=limit * 2)
        except SearchError as exc:
            raise FinderError(f"Search failed: {exc}") from exc
        return rank_candidates(found, item.manufacturer)[:limit]

    # --- preview ---------------------------------------------------------------------------

    def _paths(self, key: str) -> tuple[Path, Path, Path]:
        base = self.cache_dir / key
        return base.with_suffix(".pdf"), base.with_suffix(".png"), base.with_suffix(".json")

    def thumbnail(self, key: str) -> Path | None:
        if not _KEY.match(key):
            return None
        png = self._paths(key)[1]
        return png if png.is_file() else None

    async def preview(self, url: str) -> Preview:
        """Download (once) and inspect a candidate. Raises ``FinderError``."""
        key = url_key(url)
        pdf, png, meta = self._paths(key)
        if pdf.is_file() and png.is_file() and meta.is_file():
            return Preview(key=key, url=url, **json.loads(meta.read_text()))
        try:
            fetched = await self.fetcher.fetch_pdf(url, pdf)
            info = await asyncio.to_thread(inspect_pdf, pdf, png)
        except (FetchError, InvalidPdf) as exc:
            self._drop(key)
            raise FinderError(str(exc)) from exc
        data = {
            "final_url": fetched.url,
            "page_count": info.page_count,
            "size": fetched.size,
            "sha256": fetched.sha256,
        }
        meta.write_text(json.dumps(data))
        self._prune()
        return Preview(key=key, url=url, **data)

    def _drop(self, key: str) -> None:
        for p in self._paths(key):
            p.unlink(missing_ok=True)

    def _prune(self) -> None:
        metas = sorted(self.cache_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
        for old in metas[:-CACHE_KEEP]:
            self._drop(old.stem)

    # --- attach ----------------------------------------------------------------------------

    async def attach(self, item: Item, url: str, title: str) -> Attachment:
        """Attach a previewed (or freshly downloaded) PDF to the item as a manual and record
        where it came from."""
        homebox = self._homebox()
        preview = await self.preview(url)
        pdf = self._paths(preview.key)[0]
        candidate = Candidate(title=title or url, url=preview.final_url)
        att_title = f"{candidate.title.strip()[:90]} ({candidate.domain})"
        with tempfile.TemporaryDirectory(dir=self.cache_dir) as tmp:
            upload = Path(tmp) / safe_filename(candidate.title)
            upload.write_bytes(await asyncio.to_thread(pdf.read_bytes))
            attachment = await homebox.upload_attachment(
                item.id, upload, title=att_title, type="manual"
            )
        await self.record_source(item, attachment, preview)
        self._drop(preview.key)
        return attachment

    async def record_source(self, item: Item, attachment: Attachment, preview: Preview) -> None:
        """Keep the source URL traceable.

        Always appended to ``<data_dir>/finder/sources.jsonl``. When the Homebox client offers
        ``append_item_notes(item_id, text)`` (optional, not part of the ``HomeboxClient``
        protocol), a line is also added to the item's notes in Homebox.
        """
        now = datetime.now(UTC).replace(microsecond=0)
        record = {
            "item_id": item.id,
            "attachment_id": attachment.id,
            "title": attachment.title,
            "url": preview.final_url,
            "requested_url": preview.url,
            "sha256": preview.sha256,
            "fetched_at": now.isoformat(),
        }
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with (self.cache_dir / "sources.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        append_notes = getattr(self.homebox, "append_item_notes", None)
        if callable(append_notes):
            note = f"Manual '{attachment.title}' from {preview.final_url} ({now.date()})"
            try:
                await append_notes(item.id, note)
            except Exception:  # noqa: BLE001 - the attachment is in; the note is a nice-to-have
                log.exception("could not add the manual's source to the item notes")

    # --- direct upload ---------------------------------------------------------------------

    async def upload(self, item_id: str, filename: str, data: bytes) -> Attachment:
        """Attach an uploaded PDF to a Homebox item. Raises ``FinderError``/``KeyError``."""
        homebox = self._homebox()
        if PDF_MAGIC not in data[:1024]:
            raise FinderError(f"{filename}: not a PDF file")
        name = safe_filename(filename)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.cache_dir) as tmp:
            path = Path(tmp) / name
            await asyncio.to_thread(path.write_bytes, data)
            return await homebox.upload_attachment(
                item_id, path, title=Path(name).stem, type="manual"
            )
