"""Source PDFs of indexed manuals, for citations: ``/manuals/{attachment_id}.pdf#page=N``.

Served inline (not as a download) so the browser's PDF viewer opens it and honours the
``#page=N`` fragment.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from companion.ingest.indexer import is_safe_attachment_id, manual_path, manuals_dir
from companion.web.deps import ServicesDep

router = APIRouter(tags=["manuals"])


def manual_url(attachment_id: str, page: int | None = None) -> str:
    """Link to a manual page; the contract chat citations (#5) use."""
    return f"/manuals/{attachment_id}.pdf" + (f"#page={page}" if page else "")


@router.get("/manuals/{attachment_id}.pdf", response_class=FileResponse)
async def manual_pdf(attachment_id: str, services: ServicesDep) -> FileResponse:
    if not is_safe_attachment_id(attachment_id):
        raise HTTPException(404, "manual not found")
    path = manual_path(manuals_dir(services.settings), attachment_id)
    if not path.is_file():
        raise HTTPException(404, "manual not found")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=f"{attachment_id}.pdf",
        content_disposition_type="inline",
        headers={"Cache-Control": "private, max-age=300", "X-Content-Type-Options": "nosniff"},
    )
