"""Homebox sync endpoints (#3).

- ``POST /homebox/sync``: start a sync pass in the background (202), or with ``?wait=true``
  run it and return the report. ``?retry_failed=true`` re-indexes manuals that failed before.
- ``GET /homebox/sync``: whether a pass is running and the last report.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from companion.homebox.sync import HomeboxSync, SyncAlreadyRunning
from companion.web.deps import ServicesDep

router = APIRouter(prefix="/homebox", tags=["homebox"])


def _sync(services) -> HomeboxSync:
    if services.homebox_sync is None:
        raise HTTPException(503, "Homebox is not configured (set HOMEBOX_URL and HOMEBOX_API_KEY)")
    return services.homebox_sync


def _state(sync: HomeboxSync) -> dict:
    return {
        "running": sync.running,
        "last": sync.last_report.as_dict() if sync.last_report else None,
    }


@router.get("/sync")
async def sync_status(services: ServicesDep) -> dict:
    return _state(_sync(services))


@router.post("/sync")
async def sync_now(services: ServicesDep, wait: bool = False, retry_failed: bool = False):
    sync = _sync(services)
    if wait:
        try:
            report = await sync.run_once(retry_failed=retry_failed)
        except SyncAlreadyRunning:
            raise HTTPException(409, "a sync is already running") from None
        return report.as_dict()
    if not sync.trigger(retry_failed=retry_failed):
        raise HTTPException(409, "a sync is already running")
    return JSONResponse(_state(sync), status_code=202)
