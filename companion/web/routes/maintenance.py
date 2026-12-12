"""Maintenance review and meter pages (#6).

- ``GET  /maintenance/review/{asset_id}``          review screen
- ``POST /maintenance/review/{asset_id}/extract``  extract proposals from the item's manuals
- ``POST /maintenance/tasks/{task_id}/save|accept|reject``  per-task HTMX actions
- ``POST /maintenance/recur/{asset_id}``           follow up completed entries (recurrence)
- ``GET|POST /maintenance/meter/{asset_id}``       meter readings for usage-based intervals

``asset_id`` is the Homebox asset id (``000-123``); an item id is accepted as well.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse

from companion.homebox.models import Item
from companion.maintenance.schedule import usage_rate
from companion.maintenance.schema import USAGE_UNITS, IntervalUnit, TaskStatus
from companion.maintenance.service import MaintenanceError, MaintenanceService
from companion.web.deps import Services, ServicesDep, templates

log = logging.getLogger(__name__)

router = APIRouter(prefix="/maintenance", tags=["maintenance"])

OptStr = Annotated[str | None, Form()]


def _service(services: Services) -> MaintenanceService:
    if services.maintenance is None or services.homebox is None:
        raise HTTPException(503, "Homebox is not configured")
    return services.maintenance


async def _item(services: Services, asset_id: str) -> Item:
    """Resolve a Homebox asset id (or item id) to an item."""
    hb = services.homebox
    if hb is None:
        raise HTTPException(503, "Homebox is not configured")
    # ``get_item_by_asset_id`` arrives with the #3 client (GET /v1/assets/{assetId}).
    lookup = getattr(hb, "get_item_by_asset_id", None)
    if lookup is not None and (item := await lookup(asset_id)) is not None:
        return item
    for item in await hb.list_items():
        if item.asset_id == asset_id or item.id == asset_id:
            return item
    raise HTTPException(404, f"No Homebox item with asset id {asset_id!r}")


def _float(raw: str | None, what: str) -> float | None:
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw.replace(",", ""))
    except ValueError as e:
        raise MaintenanceError(f"{what} must be a number.") from e


def _date(raw: str | None, what: str) -> date | None:
    if raw is None or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as e:
        raise MaintenanceError(f"{what} must be a date (YYYY-MM-DD).") from e


def _edits(
    task: str | None,
    interval_value: str | None,
    interval_unit: str | None,
    parts_fluids: str | None,
    notes: str | None,
) -> dict[str, object]:
    edits: dict[str, object] = {}
    if task is not None:
        edits["task"] = task.strip()
    if (v := _float(interval_value, "The interval")) is not None:
        edits["interval_value"] = v
    if interval_unit:
        try:
            edits["interval_unit"] = IntervalUnit(interval_unit)
        except ValueError as e:
            raise MaintenanceError(f"Unknown interval unit {interval_unit!r}.") from e
    if parts_fluids is not None:
        edits["parts_fluids"] = parts_fluids.strip()
    if notes is not None:
        edits["notes"] = notes.strip()
    return edits


def _task_fragment(request: Request, svc: MaintenanceService, task_id: int, error: str | None):
    task = svc.store.get_task(task_id)
    return templates.TemplateResponse(
        request,
        "maintenance/_task.html",
        {"t": task, "task_error": error, "units": list(IntervalUnit), "today": svc.today()},
    )


# --- review --------------------------------------------------------------------------------


@router.get("/review/{asset_id}", response_class=HTMLResponse)
async def review_page(request: Request, services: ServicesDep, asset_id: str) -> HTMLResponse:
    svc = _service(services)
    item = await _item(services, asset_id)
    return templates.TemplateResponse(
        request,
        "maintenance/review.html",
        {
            "item": item,
            "asset_id": asset_id,
            "tasks": svc.tasks(item.id),
            "units": list(IntervalUnit),
            "today": svc.today(),
        },
    )


@router.post("/review/{asset_id}/extract", response_class=HTMLResponse)
async def extract(request: Request, services: ServicesDep, asset_id: str) -> HTMLResponse:
    svc = _service(services)
    item = await _item(services, asset_id)
    message, error = None, None
    try:
        new = await svc.propose(item)
        message = (
            f"{len(new)} new task(s) proposed."
            if new
            else "No new maintenance tasks found in this item's indexed manuals."
        )
    except Exception:
        log.exception("maintenance extraction failed for %s", item.id)
        error = "Extraction failed. Check the server logs."
    return templates.TemplateResponse(
        request,
        "maintenance/_tasks.html",
        {
            "tasks": svc.tasks(item.id),
            "message": message,
            "error": error,
            "units": list(IntervalUnit),
            "today": svc.today(),
        },
    )


@router.post("/tasks/{task_id}/save", response_class=HTMLResponse)
async def save_task(
    request: Request,
    services: ServicesDep,
    task_id: int,
    task: OptStr = None,
    interval_value: OptStr = None,
    interval_unit: OptStr = None,
    parts_fluids: OptStr = None,
    notes: OptStr = None,
) -> HTMLResponse:
    svc = _service(services)
    error = None
    try:
        svc.edit(task_id, **_edits(task, interval_value, interval_unit, parts_fluids, notes))
    except KeyError as e:
        raise HTTPException(404, "No such task") from e
    except MaintenanceError as e:
        error = str(e)
    return _task_fragment(request, svc, task_id, error)


@router.post("/tasks/{task_id}/accept", response_class=HTMLResponse)
async def accept_task(
    request: Request,
    services: ServicesDep,
    task_id: int,
    task: OptStr = None,
    interval_value: OptStr = None,
    interval_unit: OptStr = None,
    parts_fluids: OptStr = None,
    notes: OptStr = None,
    last_done_date: OptStr = None,
    last_done_reading: OptStr = None,
) -> HTMLResponse:
    """Apply the row's edits, then accept: this is the only path that writes to Homebox."""
    svc = _service(services)
    error = None
    try:
        edits = _edits(task, interval_value, interval_unit, parts_fluids, notes)
        done_date = _date(last_done_date, "Last done")
        done_reading = _float(last_done_reading, "Last done at")
        if done_date and done_date > svc.today():
            raise MaintenanceError("Last done cannot be in the future.")
        svc.edit(task_id, **edits)
        await svc.accept(task_id, last_done_date=done_date, last_done_reading=done_reading)
    except KeyError as e:
        raise HTTPException(404, "No such task") from e
    except MaintenanceError as e:
        error = str(e)
    except Exception:
        log.exception("writing maintenance task %d to Homebox failed", task_id)
        error = "Writing to Homebox failed; the task is still proposed. Check the server logs."
    return _task_fragment(request, svc, task_id, error)


@router.post("/tasks/{task_id}/reject", response_class=HTMLResponse)
async def reject_task(request: Request, services: ServicesDep, task_id: int) -> HTMLResponse:
    svc = _service(services)
    error = None
    try:
        svc.reject(task_id)
    except KeyError as e:
        raise HTTPException(404, "No such task") from e
    except MaintenanceError as e:
        error = str(e)
    return _task_fragment(request, svc, task_id, error)


@router.post("/recur/{asset_id}", response_class=HTMLResponse)
async def recur(request: Request, services: ServicesDep, asset_id: str) -> HTMLResponse:
    """Run the recurrence step for one item now (the sync job does the same per item)."""
    svc = _service(services)
    item = await _item(services, asset_id)
    message, error = None, None
    try:
        created = await svc.roll_forward(item.id)
        message = (
            f"Scheduled {len(created)} follow-up entr{'y' if len(created) == 1 else 'ies'}."
            if created
            else "No completed tasks to follow up."
        )
    except Exception:
        log.exception("maintenance recurrence failed for %s", item.id)
        error = "Checking Homebox failed. Check the server logs."
    return templates.TemplateResponse(
        request,
        "maintenance/_tasks.html",
        {
            "tasks": svc.tasks(item.id),
            "message": message,
            "error": error,
            "units": list(IntervalUnit),
            "today": svc.today(),
        },
    )


# --- meter readings ------------------------------------------------------------------------


def _meter_context(svc: MaintenanceService, item: Item, asset_id: str) -> dict[str, object]:
    readings = svc.readings(item.id)
    usage_tasks = [
        t
        for t in svc.tasks(item.id)
        if t.status is TaskStatus.accepted and t.interval_unit.is_usage
    ]
    default_unit = (
        readings[-1].unit
        if readings
        else (usage_tasks[0].interval_unit if usage_tasks else IntervalUnit.hours)
    )
    return {
        "item": item,
        "asset_id": asset_id,
        "readings": list(reversed(readings)),
        "rate": usage_rate(readings, default_unit),
        "unit": default_unit,
        "units": [u for u in IntervalUnit if u in USAGE_UNITS],
        "usage_tasks": usage_tasks,
        "today": svc.today(),
    }


@router.get("/meter/{asset_id}", response_class=HTMLResponse)
async def meter_page(request: Request, services: ServicesDep, asset_id: str) -> HTMLResponse:
    svc = _service(services)
    item = await _item(services, asset_id)
    return templates.TemplateResponse(
        request, "maintenance/meter.html", _meter_context(svc, item, asset_id)
    )


@router.post("/meter/{asset_id}", response_class=HTMLResponse)
async def add_reading(
    request: Request,
    services: ServicesDep,
    asset_id: str,
    value: Annotated[str, Form()],
    unit: Annotated[str, Form()],
    reading_date: OptStr = None,
) -> HTMLResponse:
    svc = _service(services)
    item = await _item(services, asset_id)
    message, error = None, None
    try:
        v = _float(value, "The reading")
        if v is None:
            raise MaintenanceError("Enter a reading.")
        try:
            u = IntervalUnit(unit)
        except ValueError as e:
            raise MaintenanceError(f"Unknown unit {unit!r}.") from e
        if u not in USAGE_UNITS:
            raise MaintenanceError("Meter units are hours, miles or km.")
        await svc.add_reading(item.id, v, u, _date(reading_date, "The date"))
        message = f"Saved {v:g} {u}."
    except MaintenanceError as e:
        error = str(e)
    except Exception:
        log.exception("saving meter reading for %s failed", item.id)
        error = "Saving the reading or updating Homebox failed. Check the server logs."
    ctx = _meter_context(svc, item, asset_id) | {"message": message, "error": error}
    return templates.TemplateResponse(request, "maintenance/_meter.html", ctx)
