"""App factory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from companion import __version__
from companion.chat.service import ChatService
from companion.config import Settings, get_settings
from companion.homebox.cache import ItemCache
from companion.homebox.client import HomeboxClient
from companion.homebox.sync import HomeboxSync
from companion.ingest.base import Indexer
from companion.ingest.ledger import IngestLedger
from companion.ingest.service import IngestService
from companion.llm.base import LLM
from companion.retrieval.base import Retriever
from companion.web.deps import STATIC_DIR, Services
from companion.web.routes import (
    calendar,
    chat,
    documents,
    finder,
    health,
    items,
    labels,
    maintenance,
)
from companion.web.routes import homebox as homebox_routes

log = logging.getLogger(__name__)

#: Every feature router, registered in this order. A new feature adds its module here.
ROUTERS = [health, chat, documents, items, maintenance, calendar, finder, labels, homebox_routes]


def _build_backend(settings: Settings) -> tuple[Indexer, Retriever, LLM, object]:
    """Indexer, retriever, LLM and an object with ``async close()`` (or None)."""
    if settings.retrieval_backend == "legacy_raganything":
        from companion.retrieval.legacy_raganything import LegacyOpenAILLM, LegacyRagAnything

        llm = LegacyOpenAILLM(settings.legacy)
        rag = LegacyRagAnything(settings.legacy, settings.data_dir / "legacy", llm)
        return rag, rag, llm, rag
    raise ValueError(f"unknown COMPANION_RETRIEVAL_BACKEND: {settings.retrieval_backend!r}")


def _build_homebox(
    settings: Settings, homebox: HomeboxClient | None, ingest: IngestService
) -> tuple[HomeboxClient | None, HomeboxSync | None, ItemCache | None, bool]:
    """Client, sync, item cache and whether to run the background sync loop.

    The client is built from settings when credentials are set. The loop runs only then (and
    with ``HOMEBOX_SYNC_INTERVAL > 0``), so tests that inject a fake never sync on startup.
    """
    configured = settings.homebox.configured
    if homebox is None and configured:
        from companion.homebox.http import HomeboxHTTPClient

        homebox = HomeboxHTTPClient(settings.homebox)
    if homebox is None:
        return None, None, None, False
    cache = ItemCache(settings.db_path)
    sync = HomeboxSync(homebox, cache, ingest)
    return homebox, sync, cache, configured and settings.homebox.sync_interval > 0


def _maintenance_hook(services: Services):
    """Per-item sync hook of the maintenance feature (#6), once it exists."""

    async def hook(item_id: str) -> None:
        maintenance = getattr(services, "maintenance", None)
        if maintenance is None:
            return
        from companion.maintenance.recurrence import on_item_synced

        await on_item_synced(maintenance, item_id)

    return hook


def create_app(
    settings: Settings | None = None,
    *,
    indexer: Indexer | None = None,
    retriever: Retriever | None = None,
    llm: LLM | None = None,
    homebox: HomeboxClient | None = None,
) -> FastAPI:
    """Build the app. Tests pass fakes; anything not passed is built from ``settings``."""
    settings = settings or get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)

    closer: object = None
    if indexer is None or retriever is None or llm is None:
        b_indexer, b_retriever, b_llm, closer = _build_backend(settings)
        indexer = indexer or b_indexer
        retriever = retriever or b_retriever
        llm = llm or b_llm

    ledger = IngestLedger(settings.db_path)
    ingest = IngestService(ledger, indexer, settings.uploads_dir)
    homebox_owned = homebox is None
    homebox, homebox_sync, item_cache, run_sync_loop = _build_homebox(settings, homebox, ingest)
    services = Services(
        settings=settings,
        ingest=ingest,
        chat=ChatService(retriever, llm),
        homebox=homebox,
        homebox_sync=homebox_sync,
    )

    if homebox_sync is not None:
        homebox_sync.item_hooks.append(_maintenance_hook(services))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if n := ledger.fail_interrupted():
            log.warning("%d document(s) were interrupted mid-indexing; re-upload to retry", n)
        if run_sync_loop and homebox_sync is not None:
            homebox_sync.start(settings.homebox.sync_interval)
        yield
        if homebox_sync is not None:
            await homebox_sync.stop()
        aclose = getattr(homebox, "aclose", None)
        if aclose is not None and homebox_owned:
            await aclose()
        if item_cache is not None:
            item_cache.close()
        close = getattr(closer, "close", None)
        if close is not None:
            await close()
        ledger.close()

    app = FastAPI(title="Homebox companion", version=__version__, lifespan=lifespan)
    app.state.services = services
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    for module in ROUTERS:
        app.include_router(module.router)
    return app
