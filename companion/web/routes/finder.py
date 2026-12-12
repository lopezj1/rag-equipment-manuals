"""Manual finder (#9): search the web for an item's manual and attach it to Homebox.

Flow (HTMX): ``GET /finder/{asset_id}`` page -> ``POST .../search`` candidate list ->
``POST .../preview`` per candidate (download, page count, first-page thumbnail) ->
``POST .../attach`` uploads it to the Homebox item, then asks Homebox sync (#3) to index it.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse

from companion.finder.query import build_queries
from companion.finder.service import FinderError, FinderService, build_search_provider
from companion.homebox.models import Item
from companion.web.deps import Services, ServicesDep, templates

router = APIRouter(tags=["finder"])

SYNC_PATH = "/homebox/sync"


def get_finder(services: Services) -> FinderService:
    finder = services.finder
    if finder is None:
        finder = FinderService(
            services.settings, services.homebox, build_search_provider(services.settings)
        )
        services.finder = finder
    # ``Services.homebox`` is the source of truth (#3 may set it after the finder was built).
    finder.homebox = services.homebox
    return finder


def sync_available(request: Request) -> bool:
    """Whether the app has #3's on-demand sync endpoint (``POST /homebox/sync``)."""
    return any(
        getattr(r, "path", None) == SYNC_PATH and "POST" in (getattr(r, "methods", None) or ())
        for r in request.app.router.routes
    )


async def _item(finder: FinderService, asset_id: str) -> Item:
    try:
        return await finder.resolve_item(asset_id)
    except KeyError:
        raise HTTPException(404, f"No Homebox item {asset_id!r}") from None
    except FinderError as exc:
        raise HTTPException(503, str(exc)) from None


def _fragment(request: Request, name: str, **context) -> HTMLResponse:
    return templates.TemplateResponse(request, f"finder/{name}.html", context)


@router.get("/finder/{asset_id}", response_class=HTMLResponse)
async def finder_page(request: Request, services: ServicesDep, asset_id: str) -> HTMLResponse:
    finder = get_finder(services)
    if finder.homebox is None:
        return _fragment(request, "page", item=None, asset_id=asset_id, manuals=[], queries=[])
    item = await _item(finder, asset_id)
    return _fragment(
        request,
        "page",
        item=item,
        asset_id=asset_id,
        manuals=await finder.manuals(item),
        queries=build_queries(item),
    )


@router.post("/finder/{asset_id}/search", response_class=HTMLResponse)
async def search(
    request: Request,
    services: ServicesDep,
    asset_id: str,
    query: Annotated[str, Form()] = "",
) -> HTMLResponse:
    finder = get_finder(services)
    item = await _item(finder, asset_id)
    try:
        candidates = await finder.search(item, query or None)
    except FinderError as exc:
        return _fragment(request, "results", asset_id=asset_id, candidates=[], error=str(exc))
    return _fragment(request, "results", asset_id=asset_id, candidates=candidates, error=None)


@router.post("/finder/{asset_id}/preview", response_class=HTMLResponse)
async def preview(
    request: Request,
    services: ServicesDep,
    asset_id: str,
    url: Annotated[str, Form()],
    title: Annotated[str, Form()] = "",
) -> HTMLResponse:
    finder = get_finder(services)
    try:
        p = await finder.preview(url)
    except FinderError as exc:
        return _fragment(request, "preview", asset_id=asset_id, preview=None, error=str(exc))
    return _fragment(
        request, "preview", asset_id=asset_id, preview=p, title=title or url, error=None
    )


@router.get("/finder/thumb/{key}.png")
async def thumbnail(services: ServicesDep, key: str) -> FileResponse:
    path = get_finder(services).thumbnail(key)
    if path is None:
        raise HTTPException(404)
    return FileResponse(path, media_type="image/png")


@router.post("/finder/{asset_id}/attach", response_class=HTMLResponse)
async def attach(
    request: Request,
    services: ServicesDep,
    asset_id: str,
    url: Annotated[str, Form()],
    title: Annotated[str, Form()] = "",
) -> HTMLResponse:
    finder = get_finder(services)
    item = await _item(finder, asset_id)
    try:
        attachment = await finder.attach(item, url, title)
    except FinderError as exc:
        return _fragment(request, "attached", attachment=None, error=str(exc), sync=False)
    return _fragment(
        request,
        "attached",
        item=item,
        attachment=attachment,
        error=None,
        sync=sync_available(request),
        sync_path=SYNC_PATH,
    )
