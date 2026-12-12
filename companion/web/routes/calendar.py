"""ICS feed and defer endpoints (#7).

Public (through the opt-in Cloudflare tunnel, see ``docs/calendar.md``):

- ``GET /calendar.ics?token=...``: the feed; 404 unless ``token`` equals the feed token.
- ``GET /calendar/defer?t=...``: confirm page for a signed link from a calendar event. It never
  changes anything, so link previewers and crawlers cannot defer by fetching it.
- ``POST /calendar/defer`` (form ``t``): performs the deferral the signed link names.

LAN only:

- ``POST /calendar/defer/{entry_id}`` (form ``offset`` = ``1d|1w|1m|<n>d``, optional
  ``item_id``): the defer button; returns an HTMX fragment.
"""

from __future__ import annotations

import hmac
import logging
from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response

from companion.calendar import links
from companion.calendar.defer import DeferError, defer_entry, find_entry
from companion.calendar.feed import build_calendar, scheduled_entries
from companion.calendar.offsets import PRESETS, local_today, parse_offset
from companion.homebox.client import HomeboxClient
from companion.web.deps import Services, ServicesDep, templates

log = logging.getLogger(__name__)

router = APIRouter(tags=["calendar"])

#: Headers for everything reachable through the tunnel.
_PRIVATE = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Robots-Tag": "noindex, nofollow",
}


def _homebox(services: Services) -> HomeboxClient:
    if services.homebox is None:
        raise HTTPException(503, "Homebox is not configured")
    return services.homebox


def _token_ok(given: str, expected: str) -> bool:
    return bool(expected) and hmac.compare_digest(given.encode(), expected.encode())


@router.get("/calendar.ics", include_in_schema=False)
async def calendar_feed(
    request: Request, services: ServicesDep, token: Annotated[str, Query()] = ""
) -> Response:
    cfg = services.settings.calendar
    if not _token_ok(token, cfg.feed_token.get_secret_value()):
        raise HTTPException(404)
    entries = await scheduled_entries(_homebox(services))
    cal = build_calendar(entries, cfg, base_url=str(request.base_url))
    return Response(
        cal.to_ical(),
        media_type="text/calendar; charset=utf-8",
        headers={**_PRIVATE, "Content-Disposition": 'inline; filename="maintenance.ics"'},
    )


def _page(request: Request, status: int = 200, **ctx) -> HTMLResponse:
    return templates.TemplateResponse(
        request, "calendar/defer_page.html", ctx, status_code=status, headers=_PRIVATE
    )


def _verify(services: Services, token: str) -> links.DeferLink:
    secret = services.settings.calendar.defer_secret.get_secret_value()
    if not secret:
        raise HTTPException(404)
    try:
        return links.verify(secret, token)
    except links.ExpiredLink:
        raise HTTPException(410, "This defer link has expired.") from None
    except links.InvalidLink:
        raise HTTPException(404) from None


def _link_errors(request: Request, exc: HTTPException) -> HTMLResponse:
    if exc.status_code == 410:
        return _page(
            request,
            410,
            error="This defer link has expired. Use a newer one from the "
            "calendar, or defer from the item page.",
        )
    raise exc


@router.get("/calendar/defer", include_in_schema=False)
async def defer_confirm(
    request: Request, services: ServicesDep, t: Annotated[str, Query()] = ""
) -> HTMLResponse:
    try:
        link = _verify(services, t)
    except HTTPException as exc:
        return _link_errors(request, exc)
    homebox = _homebox(services)
    try:
        entry = await find_entry(homebox, link.entry_id, link.item_id)
        item = await homebox.get_item(link.item_id)
    except KeyError:
        return _page(request, 404, error="This maintenance entry no longer exists.")
    offset = parse_offset(link.offset)
    ctx = {
        "entry": entry,
        "item": item,
        "offset": link.offset,
        "offset_label": PRESETS.get(link.offset, link.offset),
        "token": t,
    }
    if entry.completed_date is not None:
        return _page(request, 409, error="This maintenance is already completed.", **ctx)
    if entry.scheduled_date != link.scheduled_date:
        return _page(
            request,
            409,
            error="This maintenance has already been moved to "
            f"{entry.scheduled_date}. Nothing to do.",
            **ctx,
        )
    return _page(request, new_date=offset.apply(entry.scheduled_date), **ctx)


@router.post("/calendar/defer", include_in_schema=False)
async def defer_by_link(
    request: Request, services: ServicesDep, t: Annotated[str, Form()] = ""
) -> HTMLResponse:
    try:
        link = _verify(services, t)
    except HTTPException as exc:
        return _link_errors(request, exc)
    cfg = services.settings.calendar
    try:
        updated = await defer_entry(
            _homebox(services),
            link.item_id,
            link.entry_id,
            link.offset,
            today=local_today(cfg.timezone),
            expected_date=link.scheduled_date,
        )
    except KeyError:
        return _page(request, 404, error="This maintenance entry no longer exists.")
    except DeferError as e:
        return _page(request, 409, error=f"Not deferred: {e}.")
    log.info("deferred %s by %s via calendar link", updated.id, link.offset)
    return _page(
        request,
        done=True,
        entry=updated,
        offset=link.offset,
        offset_label=PRESETS.get(link.offset, link.offset),
    )


@router.post("/calendar/defer/{entry_id}", response_class=HTMLResponse)
async def defer_button(
    request: Request,
    entry_id: str,
    services: ServicesDep,
    offset: Annotated[str, Form()],
    item_id: Annotated[str | None, Form()] = None,
) -> HTMLResponse:
    """Defer from the companion UI (LAN). Errors return 4xx with an error fragment."""
    cfg = services.settings.calendar
    ctx: dict = {"entry_id": entry_id}
    status = 200
    try:
        ctx["entry"] = await defer_entry(
            _homebox(services),
            item_id or None,
            entry_id,
            offset,
            today=local_today(cfg.timezone),
        )
        ctx["offset"] = str(parse_offset(offset))
    except KeyError:
        status, ctx["error"] = 404, "Maintenance entry not found."
    except DeferError as e:
        status, ctx["error"] = 409, f"Not deferred: {e}."
    except ValueError as e:
        status, ctx["error"] = 422, str(e)
    return templates.TemplateResponse(request, "calendar/_deferred.html", ctx, status_code=status)
