"""Item pages (``/item/{asset_id}``), the landing page of QR labels.

Owned by #5. ``item.html`` includes ``partials/next_maintenance.html`` and
``partials/item_actions.html``, which #8 provides. Their context is ``item`` plus whatever
``companion.labels.context.item_page_context`` (#8) returns, when that module exists.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response

from companion.chat.service import manual_url
from companion.web.deps import ServicesDep, templates

try:  # #8 (QR) provides the context of its item-page partials; absent until it merges.
    from companion.labels.context import item_page_context
except ImportError:  # pragma: no cover - depends on merge order
    item_page_context = None

log = logging.getLogger(__name__)

router = APIRouter(tags=["items"])


@router.get("/item/{asset_id}", response_class=HTMLResponse)
async def item_page(
    request: Request, services: ServicesDep, asset_id: str, q: str | None = None
) -> Response:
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
    labels_ctx: dict = {}
    if item_page_context is not None:
        try:
            labels_ctx = await item_page_context(item, services.homebox, services.settings)
        except Exception:
            log.exception("item page context from labels failed for %s", item.id)
    context = {
        "manuals": manuals,
        "items": items,
        "selected_item_id": item.id,
        "question_prefill": (q or "")[:2000],
        "purchase_date": getattr(item, "purchase_date", None),
        "item": item,
        **labels_ctx,
    }
    return templates.TemplateResponse(request, "item.html", context)
