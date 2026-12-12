"""Manual uploads.

With Homebox configured (``Services.homebox``), an upload picks an item and goes to Homebox as a
``manual`` attachment; Homebox sync (#3) then indexes it. Without Homebox, the PDF is stored and
indexed locally (the pre-Homebox fallback).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse

from companion.finder.service import FinderError
from companion.ingest.service import InvalidUpload
from companion.web.deps import ServicesDep, templates
from companion.web.routes.finder import SYNC_PATH, get_finder, sync_available

router = APIRouter(tags=["documents"])


def _list(
    request: Request, services: ServicesDep, message: str | None = None, error: str | None = None
) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "partials/documents.html",
        {
            "documents": services.ingest.documents(),
            "message": message,
            "error": error,
            "homebox": services.homebox is not None,
        },
    )


@router.get("/documents", response_class=HTMLResponse)
async def list_documents(request: Request, services: ServicesDep) -> HTMLResponse:
    return _list(request, services)


@router.get("/documents/upload", response_class=HTMLResponse)
async def upload_page(
    request: Request, services: ServicesDep, item_id: str | None = None
) -> HTMLResponse:
    """Upload form with an item picker (Homebox), or the plain local form."""
    items = []
    if services.homebox is not None:
        items = sorted(await services.homebox.list_items(), key=lambda i: i.name.lower())
    return templates.TemplateResponse(
        request,
        "finder/upload.html",
        {"items": items, "homebox": services.homebox is not None, "selected": item_id},
    )


async def _read_limited(services: ServicesDep, file: UploadFile) -> bytes | None:
    limit = services.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    return None if len(data) > limit else data


@router.post("/documents", response_class=HTMLResponse)
async def upload(
    request: Request,
    services: ServicesDep,
    background: BackgroundTasks,
    file: Annotated[UploadFile, File()],
    item_id: Annotated[str, Form()] = "",
) -> HTMLResponse:
    name = file.filename or "manual.pdf"
    if services.homebox is not None:
        return await _upload_to_homebox(request, services, file, name, item_id)

    data = await _read_limited(services, file)
    if data is None:
        return _list(
            request, services, error=f"File is larger than {services.settings.max_upload_mb} MB."
        )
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


async def _upload_to_homebox(
    request: Request, services: ServicesDep, file: UploadFile, name: str, item_id: str
) -> HTMLResponse:
    def result(error: str | None = None, attachment=None, item=None) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "finder/upload_result.html",
            {
                "error": error,
                "attachment": attachment,
                "item": item,
                "sync": attachment is not None and sync_available(request),
                "sync_path": SYNC_PATH,
            },
        )

    if not item_id:
        return result("Pick the Homebox item this manual belongs to.")
    data = await _read_limited(services, file)
    if data is None:
        return result(f"File is larger than {services.settings.max_upload_mb} MB.")
    finder = get_finder(services)
    try:
        item = await services.homebox.get_item(item_id)
        attachment = await finder.upload(item.id, name, data)
    except KeyError:
        return result(f"No Homebox item {item_id!r}.")
    except FinderError as exc:
        return result(str(exc))
    return result(attachment=attachment, item=item)
