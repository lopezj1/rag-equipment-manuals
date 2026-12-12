"""App factory."""

from __future__ import annotations

import inspect
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from companion import __version__
from companion.chat.service import ChatService
from companion.config import Settings, get_settings
from companion.homebox.client import HomeboxClient
from companion.ingest.base import Indexer
from companion.ingest.ledger import IngestLedger
from companion.ingest.service import IngestService
from companion.llm.base import LLM
from companion.llm.factory import UnavailableLLM, build_llm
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
    manuals,
)

log = logging.getLogger(__name__)

#: Every feature router, registered in this order. A new feature adds its module here.
ROUTERS = [health, chat, documents, items, maintenance, calendar, finder, labels, manuals]


def _build_backend(settings: Settings) -> tuple[Indexer, Retriever, LLM, object]:
    """Indexer, retriever, LLM and an object with ``close()`` (or None).

    Nothing here downloads a model or calls a network: the parser and the embedding model
    load on first use, and the LLM client connects on the first request.
    """
    if settings.retrieval_backend == "sqlite_vec":
        from companion.ingest.embed import FastEmbedder
        from companion.ingest.indexer import ManualIndexer, manuals_dir
        from companion.ingest.parse import build_parser
        from companion.retrieval.sqlite_vec import ChunkStore, SqliteVecRetriever

        emb = settings.embedding
        store = ChunkStore(settings.db_path, model=emb.model, dim=emb.dim)
        embedder = FastEmbedder(emb, cache_dir=settings.data_dir / "cache" / "fastembed")
        indexer = ManualIndexer(
            store,
            build_parser(emb),
            embedder,
            manuals_dir(settings),
            max_chunk_chars=emb.max_chunk_chars,
        )
        retriever = SqliteVecRetriever(store, embedder)
    else:
        raise ValueError(f"unknown COMPANION_RETRIEVAL_BACKEND: {settings.retrieval_backend!r}")

    try:
        llm: LLM = build_llm(settings.llm)
    except NotImplementedError as exc:
        log.warning("%s; chat answers are unavailable until then", exc)
        llm = UnavailableLLM(str(exc))
    return indexer, retriever, llm, store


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
    services = Services(
        settings=settings,
        ingest=IngestService(ledger, indexer, settings.uploads_dir),
        chat=ChatService(retriever, llm),
        homebox=homebox,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if n := ledger.fail_interrupted():
            log.warning("%d document(s) were interrupted mid-indexing; re-upload to retry", n)
        yield
        close = getattr(closer, "close", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                await result
        ledger.close()

    app = FastAPI(title="Homebox companion", version=__version__, lifespan=lifespan)
    app.state.services = services
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    for module in ROUTERS:
        app.include_router(module.router)
    return app
