"""Source PDFs of indexed manuals, for citations: ``/manuals/{attachment_id}.pdf#page=N``.

Served inline (not as a download) so the browser's PDF viewer opens it and honours the
``#page=N`` fragment.

Where the file is looked up, in order:
1. the Homebox item cache (#3): synced manuals are stored by content hash at
   ``IngestService.path_for(hash)``, the hash coming from the cached attachment;
2. the indexer's own copy, ``<data>/manuals/<attachment_id>.pdf``;
3. the ingest ledger (direct uploads, ``local-<hash>`` ids).
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from companion.ingest.indexer import is_safe_attachment_id, manual_path, manuals_dir
from companion.web.deps import Services, ServicesDep

router = APIRouter(tags=["manuals"])


def manual_url(attachment_id: str, page: int | None = None) -> str:
    """Link to a manual page; the contract chat citations (#5) use."""
    return f"/manuals/{attachment_id}.pdf" + (f"#page={page}" if page else "")


def resolve_manual(services: Services, attachment_id: str) -> Path | None:
    """The stored PDF of ``attachment_id``, or None."""
    if not is_safe_attachment_id(attachment_id):
        return None
    candidates: list[Path] = []

    # 1. Homebox item cache (``services.homebox_sync.cache``, added by #3).
    cache = getattr(getattr(services, "homebox_sync", None), "cache", None)
    if cache is not None:
        try:
            attachment = cache.get_attachment(attachment_id)
        except KeyError:
            attachment = None
        content_hash = getattr(attachment, "content_hash", None)
        if content_hash:
            candidates.append(services.ingest.path_for(content_hash))

    # 2. The indexer's copy by attachment id.
    candidates.append(manual_path(manuals_dir(services.settings), attachment_id))

    # 3. Direct uploads recorded in the ledger.
    candidates.extend(
        services.ingest.path_for(doc.content_hash)
        for doc in services.ingest.documents()
        if doc.attachment_id == attachment_id
    )
    return next((path for path in candidates if path.is_file()), None)


@router.get("/manuals/{attachment_id}.pdf", response_class=FileResponse)
async def manual_pdf(attachment_id: str, services: ServicesDep) -> FileResponse:
    path = resolve_manual(services, attachment_id)
    if path is None:
        raise HTTPException(404, "manual not found")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=f"{attachment_id}.pdf",
        content_disposition_type="inline",
        headers={"Cache-Control": "private, max-age=300", "X-Content-Type-Options": "nosniff"},
    )
