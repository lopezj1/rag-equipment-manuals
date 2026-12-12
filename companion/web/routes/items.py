"""Item pages (``/item/{asset_id}``), the landing page of QR labels.

Owned by #5. ``item.html`` includes ``partials/next_maintenance.html`` and
``partials/item_actions.html``, which #8 provides; both get ``item`` in their context.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response

from companion.chat.service import manual_url
from companion.web.deps import ServicesDep, templates

log = logging.getLogger(__name__)

router = APIRouter(tags=["items"])


@router.get("/item/{asset_id}", response_class=HTMLResponse)
async def item_page(request: Request, services: ServicesDep, asset_id: str) -> Response:
    if services.homebox is None:
        raise HTTPException(503, "Homebox is not configured")
    item = await services.chat.items.by_asset_id(asset_id)
    if item is None:
        raise HTTPException(404, f"no item with asset id {asset_id}")
    manuals = []
    try:
        attachments = await services.homebox.list_attachments(item.id)
        manuals = [
            {"title": a.title, "url": manual_url(a.id)}
            for a in sorted(attachments, key=lambda a: (not a.primary, a.title.lower()))
            if a.type == "manual"
        ]
    except Exception:
        log.exception("could not list attachments of %s", item.id)
    items = await services.chat.items.items()
    return templates.TemplateResponse(
        request,
        "item.html",
        {
            "item": item,
            "manuals": manuals,
            "items": items,
            "selected_item_id": item.id,
            "purchase_date": getattr(item, "purchase_date", None),
        },
    )
