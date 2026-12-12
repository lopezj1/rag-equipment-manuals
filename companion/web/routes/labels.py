"""QR label sheets (#8): pick items, a location and the label stock; get a PDF.

``GET /labels``      picker page (``?asset_id=`` preselects items)
``GET /labels.pdf``  ``?asset_id=<id>&asset_id=...&location=<name>&stock=<key>&start=<n>``

Each label's QR code opens ``<LABELS_BASE_URL>/item/<asset id>`` (see docs/adr/0003-qr-target.md).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response

from companion.homebox.models import Item
from companion.labels.pdf import LabelData, render_labels
from companion.labels.stock import STOCKS, get_stock
from companion.labels.urls import item_url
from companion.web.deps import ServicesDep, templates

router = APIRouter(tags=["labels"])

NO_LOCATION = "(no location)"


def _base_url(request: Request, configured: str) -> tuple[str, bool]:
    """The base URL for QR codes and whether it is configured (else taken from the request)."""
    if configured:
        return configured, True
    return str(request.base_url), False


def _sort_key(item: Item) -> tuple[str, str, str]:
    return (item.location or NO_LOCATION, item.asset_id or "", item.name.lower())


async def _items(services: ServicesDep) -> list[Item]:
    if services.homebox is None:
        raise HTTPException(503, "Homebox is not connected (set HOMEBOX_URL and its login)")
    return sorted(await services.homebox.list_items(), key=_sort_key)


@router.get("/labels", response_class=HTMLResponse)
async def labels_page(
    request: Request,
    services: ServicesDep,
    asset_id: Annotated[list[str], Query()] = [],  # noqa: B006 - FastAPI copies defaults
) -> HTMLResponse:
    items = await _items(services)
    by_location: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        if item.asset_id:
            by_location[item.location or NO_LOCATION].append(item)
    base_url, configured = _base_url(request, services.settings.labels.base_url)
    return templates.TemplateResponse(
        request,
        "labels.html",
        {
            "by_location": dict(by_location),
            "without_asset_id": [i for i in items if not i.asset_id],
            "selected": set(asset_id),
            "stocks": STOCKS.values(),
            "default_stock": services.settings.labels.default_stock,
            "example_url": item_url(base_url, "000-001"),
            "base_url_configured": configured,
        },
    )


@router.get("/labels.pdf")
async def labels_pdf(
    request: Request,
    services: ServicesDep,
    asset_id: Annotated[list[str], Query()] = [],  # noqa: B006
    location: str = "",
    stock: str = "",
    start: Annotated[int, Query(ge=0)] = 0,
) -> Response:
    try:
        label_stock = get_stock(stock or services.settings.labels.default_stock)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    if start >= label_stock.per_page:
        raise HTTPException(400, f"start must be below {label_stock.per_page} for this stock")

    wanted = set(asset_id)
    chosen = [
        i
        for i in await _items(services)
        if i.asset_id
        and (i.asset_id in wanted or (location and (i.location or NO_LOCATION) == location))
    ]
    if not chosen:
        raise HTTPException(400, "no items with an asset id selected")

    base_url, _ = _base_url(request, services.settings.labels.base_url)
    labels = [LabelData(i.name, i.asset_id, item_url(base_url, i.asset_id)) for i in chosen]
    pdf = render_labels(labels, label_stock, start=start, title=f"Labels ({label_stock.key})")
    return Response(
        pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="labels-{label_stock.key}.pdf"'},
    )
