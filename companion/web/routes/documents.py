"""Manual uploads straight to the companion.

Temporary entry point: from #3 on, manuals come from Homebox attachments.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, File, Request, UploadFile
from fastapi.responses import HTMLResponse

from companion.ingest.service import InvalidUpload
from companion.web.deps import ServicesDep, templates

router = APIRouter(tags=["documents"])


def _list(
    request: Request, services: ServicesDep, message: str | None = None, error: str | None = None
) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "partials/documents.html",
        {"documents": services.ingest.documents(), "message": message, "error": error},
    )


@router.get("/documents", response_class=HTMLResponse)
async def list_documents(request: Request, services: ServicesDep) -> HTMLResponse:
    return _list(request, services)


@router.post("/documents", response_class=HTMLResponse)
async def upload(
    request: Request,
    services: ServicesDep,
    background: BackgroundTasks,
    file: Annotated[UploadFile, File()],
) -> HTMLResponse:
    limit = services.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        return _list(request, services, error=f"File is larger than {limit // 2**20} MB.")
    name = file.filename or "manual.pdf"
    try:
        doc, needs_index = await services.ingest.submit(name, data)
    except InvalidUpload as exc:
        return _list(request, services, error=f"{name}: {exc}.")
    if needs_index:
        background.add_task(services.ingest.index, doc.content_hash)
        message = f"{name}: indexing started."
    else:
        message = f"{name}: already uploaded ({doc.status}), not indexed again."
    return _list(request, services, message=message)
